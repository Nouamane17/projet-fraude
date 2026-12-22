"""Détection de fraude en temps réel avec Spark Structured Streaming.

Chaque micro-lot de transactions reçu de Kafka passe par :
  1. le calcul des variables (historique des destinataires conservé en mémoire) ;
  2. le modèle Gradient Boosted Trees sauvegardé par modele_final.py ;
  3. la décision : accepter, vérifier ou bloquer, selon les deux seuils de seuils.json ;
  4. l'enregistrement : PostgreSQL (alertes et métriques), topic Kafka « alertes »,
     fichiers Parquet (historique de toutes les transactions scorées).

Le job s'arrête seul après INACTIVITE_S secondes sans nouvelle transaction et affiche un bilan.

Reprise après panne : relancer la même commande. La position dans Kafka (checkpoint) et les
transactions déjà traitées (Parquet) sont conservées dans HISTORIQUE_DIR. Une nouvelle exécution
(tout effacer) a lieu quand le topic a été recréé (producteur_kafka.py --preparer) ou avec
l'option --nouveau. Les alertes du topic Kafka « alertes » peuvent être envoyées deux fois
après une panne ; PostgreSQL et Parquet ne contiennent pas de doublon.
SOURCE=fichiers remplace Kafka par un dossier de fichiers JSON (tests sans Kafka).
"""
import glob
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd
from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import (DoubleType, IntegerType, LongType, StringType, StructField,
                               StructType)

from variables import VARIABLES, EtatDestinataires, lire_csv

SOURCE = os.environ.get("SOURCE", "kafka")
DATA_CSV = os.environ.get("DATA_CSV", "/data/paysim.csv")
MODELE_DIR = os.environ.get("MODELE_DIR", "/models")
HISTORIQUE_DIR = os.environ.get("HISTORIQUE_DIR", "/historique")
KAFKA_SERVERS = os.environ.get("KAFKA_SERVERS", "kafka:19092")
TOPIC = os.environ.get("TOPIC_TRANSACTIONS", "transactions")
TOPIC_ALERTES = os.environ.get("TOPIC_ALERTES", "alertes")
DOSSIER_ENTREE = os.environ.get("DOSSIER_ENTREE", "/tmp/flux")
MAX_PAR_LOT = int(os.environ.get("MAX_PAR_LOT", "20000"))
INACTIVITE_S = float(os.environ.get("INACTIVITE_S", "60"))
MEMOIRE = os.environ.get("SPARK_DRIVER_MEMORY", "4g")
PG_HOST = os.environ.get("PG_HOST", "")           # vide = pas de PostgreSQL
PG_PORT = int(os.environ.get("PG_PORT", "5432"))
PG_DB = os.environ.get("PG_DB", "fraude")
PG_USER = os.environ.get("PG_USER", "fraude")
PG_PASSWORD = os.environ.get("PG_PASSWORD", "fraude")
CHECKPOINT = os.path.join(HISTORIQUE_DIR, "_checkpoint")      # « _ » : ignoré par Spark SQL
EXECUTION = os.path.join(HISTORIQUE_DIR, "_execution.json")

SCHEMA_MESSAGE = StructType([
    StructField("id", LongType()), StructField("step", IntegerType()),
    StructField("type", StringType()), StructField("amount", DoubleType()),
    StructField("nameOrig", StringType()), StructField("nameDest", StringType()),
    StructField("isFraud", IntegerType()), StructField("ts_envoi", DoubleType()),
    StructField("oldbalanceOrg", DoubleType()), StructField("oldbalanceDest", DoubleType()),
])

DDL = """
CREATE TABLE IF NOT EXISTS alertes (
    id BIGINT PRIMARY KEY, step INT, type TEXT, montant DOUBLE PRECISION,
    origine TEXT, destinataire TEXT, score DOUBLE PRECISION, niveau TEXT,
    fraude_reelle INT, latence_s DOUBLE PRECISION, horodatage TIMESTAMPTZ DEFAULT now());
CREATE TABLE IF NOT EXISTS metriques (
    id_lot INT PRIMARY KEY, horodatage TIMESTAMPTZ DEFAULT now(), step_max INT,
    nb_transactions INT, nb_verifier INT, nb_bloquer INT, fraudes_reelles INT,
    fraudes_detectees INT, latence_moy_s DOUBLE PRECISION, latence_max_s DOUBLE PRECISION,
    duree_lot_s DOUBLE PRECISION);
"""


class BaseResultats:
    """PostgreSQL : alertes et métriques par micro-lot (désactivé si PG_HOST est vide)."""

    def __init__(self, vider):
        self.conn = None
        if not PG_HOST:
            print("PostgreSQL désactivé (PG_HOST vide).")
            return
        import psycopg2
        derniere = None
        for _ in range(30):
            try:
                self.conn = psycopg2.connect(host=PG_HOST, port=PG_PORT, dbname=PG_DB, user=PG_USER,
                                             password=PG_PASSWORD)
                break
            except psycopg2.OperationalError as erreur:
                derniere = erreur
                time.sleep(2)
        if self.conn is None:
            raise RuntimeError(f"PostgreSQL injoignable sur {PG_HOST} : {derniere}")
        self.conn.autocommit = True
        with self.conn.cursor() as c:
            c.execute(DDL)
            if vider:
                c.execute("TRUNCATE alertes, metriques")  # nouvelle exécution = tables vides

    def ecrire(self, alertes, metrique):
        if self.conn is None:
            return
        from psycopg2.extras import execute_values
        with self.conn.cursor() as c:
            if len(alertes):
                execute_values(c, """INSERT INTO alertes (id, step, type, montant, origine,
                    destinataire, score, niveau, fraude_reelle, latence_s) VALUES %s
                    ON CONFLICT (id) DO NOTHING""", alertes)
            c.execute("""INSERT INTO metriques (id_lot, step_max, nb_transactions, nb_verifier,
                nb_bloquer, fraudes_reelles, fraudes_detectees, latence_moy_s, latence_max_s,
                duree_lot_s) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT (id_lot) DO NOTHING""", metrique)


def charger_historique(spark, etat, dernier_pas):
    """Historique des destinataires jusqu'au pas dernier_pas (période d'entraînement et validation)."""
    df = lire_csv(spark, DATA_CSV).filter(F.col("step") <= dernier_pas)
    totaux = (df.groupBy("nameDest")
                .agg(F.count("*"), F.sum("amount")).collect())
    recents = (df.filter(F.col("step") >= dernier_pas - 24)
                 .select("nameDest", "step", "amount").collect())
    etat.charger(totaux, recents, dernier_pas)
    print(f"Historique chargé : {len(totaux)} destinataires (pas 1 à {dernier_pas}).", flush=True)


def preparer_execution(source_id):
    """Renvoie True s'il faut reprendre l'exécution précédente, sinon efface tout."""
    ancien = None
    if os.path.exists(EXECUTION):
        with open(EXECUTION, encoding="utf-8") as f:
            ancien = json.load(f).get("source")
    if source_id is not None and ancien == source_id and "--nouveau" not in sys.argv:
        return True
    shutil.rmtree(HISTORIQUE_DIR, ignore_errors=True)
    os.makedirs(HISTORIQUE_DIR, exist_ok=True)
    with open(EXECUTION, "w", encoding="utf-8") as f:
        json.dump({"source": source_id}, f)
    return False


def restaurer(etat, bilan):
    """Rejoue les transactions déjà traitées pour retrouver l'historique et le bilan."""
    for fichier in sorted(glob.glob(os.path.join(HISTORIQUE_DIR, "lot_*.parquet"))):
        lot = pd.read_parquet(fichier)
        for r in lot.itertuples():
            etat.traiter(int(r.step), r.type, float(r.amount), r.nameDest,
                         float(r.oldbalanceOrg), float(r.oldbalanceDest))
        ajouter_au_bilan(bilan, lot)


def ajouter_au_bilan(bilan, lot):
    alerte = lot["niveau"] != "accepter"
    bilan["tx"] += len(lot)
    bilan["alertes"] += int(alerte.sum())
    bilan["bloquees"] += int((lot["niveau"] == "bloquer").sum())
    bilan["fraudes"] += int(lot["isFraud"].sum())
    bilan["detectees"] += int((alerte & (lot["isFraud"] == 1)).sum())
    bilan["fausses"] += int((alerte & (lot["isFraud"] == 0)).sum())
    bilan["latences"].extend(lot["latence_s"].tolist())


def main():
    with open(os.path.join(MODELE_DIR, "seuils.json"), encoding="utf-8") as f:
        meta = json.load(f)
    seuil_verifier, seuil_bloquer = meta["seuil_verifier"], meta["seuil_bloquer"]
    print(f"Seuils : vérifier à partir de {seuil_verifier}, bloquer à partir de {seuil_bloquer}")

    builder = (SparkSession.builder.appName("ScoringTempsReel").master("local[*]")
               .config("spark.driver.memory", MEMOIRE)
               .config("spark.sql.shuffle.partitions", "8")
               .config("spark.sql.session.timeZone", "UTC"))
    if SOURCE == "kafka":
        import pyspark
        builder = builder.config(
            "spark.jars.packages", f"org.apache.spark:spark-sql-kafka-0-10_2.13:{pyspark.__version__}")
    spark = builder.getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    modele = PipelineModel.load(os.path.join(MODELE_DIR, "gbt"))
    etat = EtatDestinataires()
    charger_historique(spark, etat, meta["dernier_pas_historique"])
    producteur_alertes = None
    source_id = None                    # mode fichiers : toujours une nouvelle exécution
    if SOURCE == "kafka":
        from confluent_kafka import Producer
        from kafka_outils import identifiant_topic, preparer_topic
        preparer_topic(TOPIC)
        preparer_topic(TOPIC_ALERTES)
        producteur_alertes = Producer({"bootstrap.servers": KAFKA_SERVERS})
        source_id = identifiant_topic(TOPIC)
    reprise = preparer_execution(source_id)
    base = BaseResultats(vider=not reprise)

    bilan = {"tx": 0, "alertes": 0, "bloquees": 0, "fraudes": 0, "detectees": 0,
             "fausses": 0, "latences": [], "duree_calcul": 0.0, "desordre": 0,
             "tx_session": 0, "en_cours": False, "derniere_activite": time.time()}
    if reprise:
        restaurer(etat, bilan)
        print(f"REPRISE : {bilan['tx']} transactions déjà traitées, historique reconstruit "
              f"(pas {etat.pas_courant}).", flush=True)

    def traiter_lot(lot_df, id_lot):
        bilan["en_cours"] = True
        try:
            scorer_lot(lot_df, id_lot)
        finally:
            bilan["en_cours"] = False
            bilan["derniere_activite"] = time.time()

    def scorer_lot(lot_df, id_lot):
        debut = time.time()
        fichier = os.path.join(HISTORIQUE_DIR, f"lot_{int(id_lot):06d}.parquet")
        if os.path.exists(fichier):     # lot terminé juste avant la panne : déjà restauré
            return
        pdf = lot_df.toPandas()
        if pdf.empty:
            return
        pdf = pdf.sort_values("id").reset_index(drop=True)
        if int(pdf["step"].min()) < etat.pas_courant or not pdf["step"].is_monotonic_increasing:
            bilan["desordre"] += 1          # le calcul des variables suppose l'ordre des pas
            print(f"ATTENTION lot {id_lot} : transactions reçues dans le désordre", flush=True)

        # 1. variables : même calcul qu'à l'entraînement (vérifié par test_coherence.py)
        X = np.array([etat.traiter(int(r.step), r.type, float(r.amount), r.nameDest,
                                   float(r.oldbalanceOrg), float(r.oldbalanceDest))
                      for r in pdf.itertuples()])
        variables = pd.DataFrame(X, columns=VARIABLES)
        variables["idx"] = np.arange(len(pdf))

        # 2. score par le modèle Spark
        scores = (modele.transform(spark.createDataFrame(variables))
                  .select("idx", vector_to_array("probability")[1].alias("score"))
                  .toPandas().sort_values("idx"))
        pdf["score"] = scores["score"].to_numpy()

        # 3. décision et latence (de l'envoi par le producteur à la décision)
        pdf["niveau"] = np.where(pdf["score"] >= seuil_bloquer, "bloquer",
                                 np.where(pdf["score"] >= seuil_verifier, "verifier", "accepter"))
        pdf["latence_s"] = time.time() - pdf["ts_envoi"]
        alerte = pdf["niveau"] != "accepter"

        # 4. enregistrement
        alertes = pdf.loc[alerte, ["id", "step", "type", "amount", "nameOrig", "nameDest",
                                   "score", "niveau", "isFraud", "latence_s"]]
        lignes = list(alertes.astype(object).itertuples(index=False, name=None))
        metrique = (int(id_lot), int(pdf["step"].max()), len(pdf),
                    int((pdf["niveau"] == "verifier").sum()), int((pdf["niveau"] == "bloquer").sum()),
                    int(pdf["isFraud"].sum()), int((alerte & (pdf["isFraud"] == 1)).sum()),
                    float(pdf["latence_s"].mean()), float(pdf["latence_s"].max()),
                    time.time() - debut)
        base.ecrire(lignes, metrique)
        if producteur_alertes is not None:
            for ligne in alertes.itertuples():
                producteur_alertes.produce(TOPIC_ALERTES, json.dumps({
                    "id": int(ligne.id), "step": int(ligne.step), "type": ligne.type,
                    "montant": float(ligne.amount), "destinataire": ligne.nameDest,
                    "score": float(ligne.score), "niveau": ligne.niveau}).encode("utf-8"))
            producteur_alertes.flush(10)
        complet = pd.concat([pdf, variables.drop(columns="idx")], axis=1)
        # écrit en dernier et d'un seul coup : sa présence signifie « lot terminé »
        temporaire = os.path.join(HISTORIQUE_DIR, "_en_cours.parquet")
        complet.to_parquet(temporaire, index=False)
        os.replace(temporaire, fichier)

        ajouter_au_bilan(bilan, pdf)
        bilan["tx_session"] += len(pdf)
        bilan["duree_calcul"] += time.time() - debut
        print(f"lot {id_lot} : {len(pdf)} transactions (pas {int(pdf['step'].min())} à "
              f"{int(pdf['step'].max())}), {int(alerte.sum())} alertes, "
              f"latence moyenne {pdf['latence_s'].mean():.1f} s", flush=True)

    if SOURCE == "kafka":
        brut = (spark.readStream.format("kafka")
                .option("kafka.bootstrap.servers", KAFKA_SERVERS).option("subscribe", TOPIC)
                .option("startingOffsets", "earliest").option("failOnDataLoss", "false")
                .option("maxOffsetsPerTrigger", MAX_PAR_LOT).load())
        flux = brut.select(F.from_json(F.col("value").cast("string"), SCHEMA_MESSAGE)
                           .alias("m")).select("m.*")
    else:
        os.makedirs(DOSSIER_ENTREE, exist_ok=True)
        flux = (spark.readStream.schema(SCHEMA_MESSAGE).option("maxFilesPerTrigger", 5)
                .json(DOSSIER_ENTREE))

    requete = (flux.writeStream.foreachBatch(traiter_lot)
               .option("checkpointLocation", CHECKPOINT)
               .trigger(processingTime="1 second").start())
    print(f"En attente des transactions (source : {SOURCE}). Arrêt automatique après "
          f"{INACTIVITE_S:.0f} s sans nouveau message.", flush=True)

    while requete.isActive:
        requete.awaitTermination(2)
        inactif = time.time() - bilan["derniere_activite"] > INACTIVITE_S
        if bilan["tx"] and inactif and not bilan["en_cours"]:
            requete.stop()
    requete.awaitTermination()

    # ------------------------------------------------------------------ bilan
    lat = np.array(bilan["latences"]) if bilan["latences"] else np.zeros(1)
    print("\n=== Bilan du scoring en continu ===")
    print(f"Transactions scorées : {bilan['tx']}")
    print(f"Alertes : {bilan['alertes']} (dont {bilan['bloquees']} blocages)")
    print(f"Fraudes réelles : {bilan['fraudes']} | détectées : {bilan['detectees']} | "
          f"manquées : {bilan['fraudes'] - bilan['detectees']} | fausses alertes : {bilan['fausses']}")
    print(f"Latence de bout en bout : moyenne {lat.mean():.2f} s, médiane {np.median(lat):.2f} s, "
          f"95e centile {np.percentile(lat, 95):.2f} s, maximum {lat.max():.2f} s")
    if bilan["desordre"]:
        print(f"ATTENTION : {bilan['desordre']} lot(s) reçus dans le désordre, résultats à vérifier.")
    if bilan["duree_calcul"] > 0:
        print(f"Débit de traitement : {bilan['tx_session'] / bilan['duree_calcul']:.0f} "
              "transactions par seconde")
    spark.stop()


if __name__ == "__main__":
    main()

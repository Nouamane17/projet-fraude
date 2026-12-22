"""Expérience : de nouvelles variables améliorent-elles la détection ?

Ce script N'ENREGISTRE RIEN : il ne touche ni au modèle ni aux seuils en production.
Il entraîne le même modèle (GBT, mêmes réglages, mêmes transactions d'entraînement) avec
quatre jeux de variables et compare les résultats :

  base      : les 9 variables sans soldes (historique du destinataire)
  émetteur  : base + 3 variables sur l'argent que l'émetteur a REÇU récemment
  soldes    : base + 3 variables sur les soldes AVANT la transaction (connus au moment de décider)
  tout      : base + émetteur + soldes

Comparaison à nombre d'alertes égal : on regarde combien de fraudes se trouvent parmi les
2,3 % de transactions les mieux notées (c'est le volume d'alertes de la démo actuelle).
Le choix se fait sur la VALIDATION ; le test sert à confirmer.
"""
import os

from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession, functions as F

from variables import SCHEMA_CSV, TYPES_SCORES, VARIABLES_BASE, variables_spark

DATA_CSV = os.environ.get("DATA_CSV", "/data/paysim.csv")
MEMOIRE = os.environ.get("SPARK_DRIVER_MEMORY", "4g")
FIN_ENTRAINEMENT, FIN_VALIDATION = 500, 600
PART_NORMALES = 0.05
PART_ALERTES = 0.023           # part de transactions signalées (≈ 1 000 sur 43 550)

VAR_EMETTEUR = ["orig_recu_nb", "orig_recu_24h", "orig_ratio_recu"]
VAR_SOLDES = ["solde_orig_log", "ratio_solde_orig", "solde_dest_log"]
JEUX = {
    "base": VARIABLES_BASE,
    "émetteur": VARIABLES_BASE + VAR_EMETTEUR,
    "soldes": VARIABLES_BASE + VAR_SOLDES,
    "tout": VARIABLES_BASE + VAR_EMETTEUR + VAR_SOLDES,
}


def preparer(spark):
    brut = spark.read.csv(DATA_CSV, header=True, schema=SCHEMA_CSV)
    df = (brut.filter(F.col("type").isin(*TYPES_SCORES))
          .select("step", "type", "amount", "nameOrig", "nameDest",
                  "oldbalanceOrg", "oldbalanceDest", "isFraud")
          .withColumn("id", F.monotonically_increasing_id()))
    df = variables_spark(df)

    # Argent reçu par l'émetteur lors de pas STRICTEMENT antérieurs (jamais le futur).
    emetteurs = df.select(F.col("nameOrig").alias("cpt")).distinct()
    recus = (df.select(F.col("nameDest").alias("cpt_rec"), F.col("step").alias("pas_rec"),
                       F.col("amount").alias("m_rec"))
             .join(emetteurs, F.col("cpt_rec") == F.col("cpt"), "left_semi"))
    cond = (F.col("nameOrig") == F.col("cpt_rec")) & (F.col("pas_rec") < F.col("step"))
    agg = (df.select("id", "nameOrig", "step").join(recus, cond, "left")
           .groupBy("id")
           .agg(F.count("m_rec").alias("orig_recu_nb"),
                F.coalesce(F.sum(F.when(F.col("pas_rec") >= F.col("step") - 24, F.col("m_rec"))),
                           F.lit(0.0)).alias("orig_recu_24h")))
    df = (df.join(agg, "id", "left")
          .withColumn("orig_ratio_recu",
                      F.when(F.col("orig_recu_24h") > 0, F.col("amount") / F.col("orig_recu_24h"))
                      .otherwise(0.0))
          # soldes d'avant la transaction (jamais ceux d'après)
          .withColumn("solde_orig_log", F.log1p("oldbalanceOrg"))
          .withColumn("ratio_solde_orig",
                      F.when(F.col("oldbalanceOrg") > 0, F.col("amount") / F.col("oldbalanceOrg"))
                      .otherwise(-1.0))
          .withColumn("solde_dest_log", F.log1p("oldbalanceDest")))
    return df


def evaluer(modele, jeu, nom_jeu):
    pred = (modele.transform(jeu).withColumn("score", vector_to_array("probability")[1]))
    auc_pr = BinaryClassificationEvaluator(labelCol="isFraud", rawPredictionCol="probability",
                                           metricName="areaUnderPR").evaluate(pred)
    pdf = pred.select("score", "isFraud").toPandas().sort_values("score", ascending=False)
    k = int(round(len(pdf) * PART_ALERTES))
    top = pdf.head(k)
    detectees = int(top["isFraud"].sum())
    total = int(pdf["isFraud"].sum())
    return {"auc_pr": auc_pr, "k": k, "detectees": detectees, "total": total,
            "rappel": detectees / total if total else 0.0,
            "precision": detectees / k if k else 0.0}


def main():
    spark = (SparkSession.builder.appName("ExperienceVariables").master("local[*]")
             .config("spark.driver.memory", MEMOIRE)
             .config("spark.sql.shuffle.partitions", "64")
             .config("spark.sql.session.timeZone", "UTC").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    print("Calcul des variables (quelques minutes)...", flush=True)
    df = preparer(spark).persist()
    train = df.filter(F.col("step") <= FIN_ENTRAINEMENT)
    valid = df.filter((F.col("step") > FIN_ENTRAINEMENT) & (F.col("step") <= FIN_VALIDATION))
    test = df.filter(F.col("step") > FIN_VALIDATION)
    echantillon = (train.filter("isFraud = 1")
                   .union(train.filter("isFraud = 0").sample(fraction=PART_NORMALES, seed=42))
                   ).persist()
    print(f"Entraînement : {echantillon.count()} transactions", flush=True)

    resultats = {}
    for nom, colonnes in JEUX.items():
        print(f"Entraînement du jeu « {nom} » ({len(colonnes)} variables)...", flush=True)
        modele = Pipeline(stages=[
            VectorAssembler(inputCols=colonnes, outputCol="features", handleInvalid="keep"),
            GBTClassifier(labelCol="isFraud", maxIter=30, maxDepth=5, seed=42),
        ]).fit(echantillon)
        resultats[nom] = (evaluer(modele, valid, "validation"), evaluer(modele, test, "test"))

    for idx, titre in ((0, "VALIDATION (pas 501-600)"), (1, "TEST (pas 601 et plus)")):
        r0 = next(iter(resultats.values()))[idx]
        print(f"\n=== {titre} : {r0['k']} alertes (les {PART_ALERTES:.1%} mieux notées), "
              f"{r0['total']} fraudes ===")
        print(f"{'Jeu de variables':<14}{'AUC-PR':>9}{'Détectées':>11}{'Rappel':>9}{'Précision':>11}")
        for nom, r in resultats.items():
            m = r[idx]
            print(f"{nom:<14}{m['auc_pr']:>9.4f}{m['detectees']:>11}{m['rappel']:>9.1%}"
                  f"{m['precision']:>11.1%}")
    spark.stop()


if __name__ == "__main__":
    main()

"""Expérience : des vols partiels ARTIFICIELS aident-ils à détecter ce type de fraude ?

Ce script N'ENREGISTRE RIEN : ni le modèle ni les seuils en production ne sont touchés.
PaySim ne contient presque aucun vol partiel. On en invente pour l'ENTRAÎNEMENT seulement,
selon une hypothèse : 10 à 70 % du solde envoyés à un destinataire jamais vu, au solde nul.
Le modèle apprend donc NOTRE scénario, pas le comportement de vrais fraudeurs.

Mesures :
  - sur le test réel (aucune donnée artificielle) : détections et fausses alertes ;
  - sur des vols partiels artificiels à part : le scénario est-il reconnu ?

  docker compose run --rm --no-deps spark python experience_vols_partiels.py
"""
import os

import numpy as np
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession, functions as F

from modele_final import FIN_ENTRAINEMENT, FIN_VALIDATION, choisir_seuils, mesures
from variables import TYPES_SCORES, VARIABLES, lire_csv, variables_spark

DATA_CSV = os.environ.get("DATA_CSV", "/data/paysim.csv")
MEMOIRE = os.environ.get("SPARK_DRIVER_MEMORY", "4g")
ARBRES, PROFONDEUR, PART_NORMALES = 60, 5, 0.05      # réglage du modèle en production
QUANTITES = [0, 500, 2000]                           # nombre de vols artificiels ajoutés


def vols_artificiels(spark, soldes, pas, n, graine, prefixe):
    """n vols partiels : soldes et heures tirés des vraies fraudes d'entraînement."""
    rng = np.random.default_rng(graine)
    solde = rng.choice(soldes, n)
    montant = np.minimum(solde * rng.uniform(0.10, 0.70, n), 1e7)
    df = pd.DataFrame({
        "step": rng.choice(pas, n).astype("int32"),
        "type": rng.choice(list(TYPES_SCORES), n),
        "amount": montant,
        "nameOrig": [f"{prefixe}_O{i}" for i in range(n)],
        "nameDest": [f"{prefixe}_D{i}" for i in range(n)],   # destinataire jamais vu
        "oldbalanceOrg": solde,
        "oldbalanceDest": np.zeros(n),
        "isFraud": np.ones(n, dtype="int32"),
    })
    return variables_spark(spark.createDataFrame(df))


def noter(modele, jeu):
    p = (modele.transform(jeu).withColumn("score", vector_to_array("probability")[1])
         .select("score", "isFraud", "amount", "oldbalanceOrg").toPandas())
    return p


def main():
    spark = (SparkSession.builder.appName("VolsPartiels").master("local[*]")
             .config("spark.driver.memory", MEMOIRE)
             .config("spark.sql.shuffle.partitions", "64")
             .config("spark.sql.session.timeZone", "UTC").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    df = variables_spark(lire_csv(spark, DATA_CSV)).persist()
    train = df.filter(F.col("step") <= FIN_ENTRAINEMENT)
    valid = df.filter((F.col("step") > FIN_ENTRAINEMENT) & (F.col("step") <= FIN_VALIDATION))
    test = df.filter(F.col("step") > FIN_VALIDATION)
    base = (train.filter("isFraud = 1")
            .union(train.filter("isFraud = 0").sample(fraction=PART_NORMALES, seed=42))).persist()

    reelles = train.filter("isFraud = 1").select("oldbalanceOrg", "step").toPandas()
    soldes = reelles["oldbalanceOrg"][reelles["oldbalanceOrg"] > 0].to_numpy()
    pas = reelles["step"].to_numpy()
    a_part = vols_artificiels(spark, soldes, pas, 1000, graine=999, prefixe="TEST").persist()

    for n in QUANTITES:
        jeu = base
        if n:
            jeu = base.unionByName(vols_artificiels(spark, soldes, pas, n, 1, "APPR"))
        modele = Pipeline(stages=[
            VectorAssembler(inputCols=VARIABLES, outputCol="features"),
            GBTClassifier(labelCol="isFraud", maxIter=ARBRES, maxDepth=PROFONDEUR, seed=42),
        ]).fit(jeu)

        v = noter(modele, valid)
        seuil, _, _ = choisir_seuils(v["score"].to_numpy(), v["isFraud"].to_numpy())
        t = noter(modele, test)
        _, _, _, vp, fp, fn = mesures(t["score"].to_numpy(), t["isFraud"].to_numpy(), seuil)
        partiel = ((t["isFraud"] == 1) & (t["oldbalanceOrg"] > t["amount"])
                   & (t["amount"] < 9_999_999))
        art = noter(modele, a_part)["score"]
        print(f"RES ajoutés={n} seuil={seuil} | TEST RÉEL détectées={vp} manquées={fn} "
              f"fausses={fp} vrais_partiels={int((t[partiel]['score'] >= seuil).sum())}/"
              f"{int(partiel.sum())} | ARTIFICIELS reconnus={int((art >= seuil).sum())}/1000",
              flush=True)
    spark.stop()


if __name__ == "__main__":
    main()

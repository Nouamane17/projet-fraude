"""Vérifie que les variables du temps réel sont identiques à celles de l'entraînement.

Calcule les variables de deux façons sur les premiers pas du jeu de données :
fonctions de fenêtre Spark (entraînement) et calcul incrémental Python (temps réel).
Usage : python test_coherence.py [nombre_de_pas]
"""
import os
import sys

import numpy as np
from pyspark.sql import SparkSession, functions as F

from variables import VARIABLES, EtatDestinataires, lire_csv, variables_spark

DATA_CSV = os.environ.get("DATA_CSV", "/data/paysim.csv")
MEMOIRE = os.environ.get("SPARK_DRIVER_MEMORY", "4g")
N_PAS = int(sys.argv[1]) if len(sys.argv) > 1 else 150

spark = (SparkSession.builder.appName("TestCoherence").master("local[*]")
         .config("spark.driver.memory", MEMOIRE)
         .config("spark.sql.shuffle.partitions", "16").getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

df = (lire_csv(spark, DATA_CSV).filter(F.col("step") <= N_PAS)
      .withColumn("idx", F.monotonically_increasing_id()))
attendu = variables_spark(df).orderBy("step", "idx").toPandas()
print(f"{len(attendu)} transactions comparées (pas 1 à {N_PAS})")

etat = EtatDestinataires()
obtenu = np.array([etat.traiter(int(r.step), r.type, float(r.amount), r.nameDest,
                                float(r.oldbalanceOrg), float(r.oldbalanceDest))
                   for r in attendu.itertuples()])

ok = True
print(f"\n{'Variable':<18}{'Écart maximal':>16}")
for i, nom in enumerate(VARIABLES):
    ref = attendu[nom].to_numpy(dtype=float)
    ecart = float(np.max(np.abs(ref - obtenu[:, i]) / np.maximum(1.0, np.abs(ref))))
    ok &= ecart < 1e-6
    print(f"{nom:<18}{ecart:>16.2e}")
print("\nRÉSULTAT :", "variables identiques, entraînement et temps réel sont cohérents."
      if ok else "ÉCART DÉTECTÉ, ne pas poursuivre.")
spark.stop()
sys.exit(0 if ok else 1)

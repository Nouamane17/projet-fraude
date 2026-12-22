"""Étape 1 : exploration du dataset PaySim avec PySpark."""
from pyspark.sql import SparkSession, functions as F

# Adaptez ce chemin à l'emplacement de votre fichier
CHEMIN = "PS_20174392719_1491204439457_log.csv"

spark = (SparkSession.builder
         .appName("ExplorationPaySim")
         .master("local[*]")
         .config("spark.driver.memory", "4g")
         .getOrCreate())
spark.sparkContext.setLogLevel("WARN")

df = spark.read.csv(CHEMIN, header=True, inferSchema=True)
df.cache()

print("\n=== 1. Structure ===")
df.printSchema()
total = df.count()
print("Nombre de lignes :", total)
df.show(5)

print("\n=== 2. Valeurs manquantes ===")
df.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in df.columns]).show()

print("\n=== 3. Déséquilibre des classes ===")
(df.groupBy("isFraud").count()
   .withColumn("pourcentage", F.round(F.col("count") / total * 100, 3))
   .show())

print("\n=== 4. Fraude par type de transaction ===")
(df.groupBy("type")
   .agg(F.count("*").alias("transactions"),
        F.sum("isFraud").alias("fraudes"),
        F.round(F.avg("isFraud") * 100, 3).alias("taux_fraude_pct"))
   .orderBy(F.desc("fraudes"))
   .show())

print("\n=== 5. Montants selon la classe ===")
(df.groupBy("isFraud")
   .agg(F.round(F.avg("amount"), 2).alias("moyenne"),
        F.round(F.percentile_approx("amount", 0.5), 2).alias("mediane"),
        F.round(F.max("amount"), 2).alias("maximum"))
   .show())

print("\n=== 6. Fraude par heure de la journée ===")
(df.withColumn("heure", F.col("step") % 24)
   .groupBy("heure")
   .agg(F.count("*").alias("transactions"),
        F.sum("isFraud").alias("fraudes"),
        F.round(F.avg("isFraud") * 100, 3).alias("taux_fraude_pct"))
   .orderBy("heure")
   .show(24))

print("\n=== 7. Historique par compte ===")
for colonne in ["nameOrig", "nameDest"]:
    comptes = df.groupBy(colonne).count()
    print(colonne)
    comptes.agg(F.count("*").alias("comptes_distincts"),
                F.round(F.avg("count"), 2).alias("transactions_moyennes"),
                F.max("count").alias("maximum")).show()

# Sauvegarde en Parquet : plus rapide pour les étapes suivantes
# df.write.mode("overwrite").parquet("data/paysim.parquet")
# print("Données enregistrées dans data/paysim.parquet")

spark.stop()

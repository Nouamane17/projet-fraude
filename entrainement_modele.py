"""Étape 2 : création des variables et entraînement des modèles."""
from pyspark.sql import SparkSession, Window, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import (LogisticRegression, RandomForestClassifier,
                                       GBTClassifier)
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array

CHEMIN = "PS_20174392719_1491204439457_log.csv"

spark = (SparkSession.builder
         .appName("EntrainementFraude")
         .master("local[*]")
         .config("spark.driver.memory", "4g")
         .config("spark.sql.shuffle.partitions", "64")
         .getOrCreate())
spark.sparkContext.setLogLevel("ERROR")

df = spark.read.csv(CHEMIN, header=True, inferSchema=True)

# La fraude n'existe que dans ces deux types
df = df.filter(F.col("type").isin("TRANSFER", "CASH_OUT"))
# On n'utilise ni les soldes ni isFlaggedFraud (fuite de données)
df = df.select("step", "type", "amount", "nameDest", "isFraud")

# Historique du destinataire : uniquement les heures PASSÉES
passe = (Window.partitionBy("nameDest").orderBy("step")
         .rangeBetween(Window.unboundedPreceding, -1))
jour = Window.partitionBy("nameDest").orderBy("step").rangeBetween(-24, -1)

df = (df
      .withColumn("heure", F.col("step") % 24)
      .withColumn("log_montant", F.log1p("amount"))
      .withColumn("est_transfer", (F.col("type") == "TRANSFER").cast("int"))
      .withColumn("dest_nb_passe", F.count("amount").over(passe))
      .withColumn("dest_moy_passe", F.avg("amount").over(passe))
      .withColumn("dest_nb_24h", F.count("amount").over(jour))
      .withColumn("dest_somme_24h", F.sum("amount").over(jour))
      .withColumn("dest_nouveau", (F.col("dest_nb_passe") == 0).cast("int"))
      .withColumn("ratio_montant",
                  F.when(F.col("dest_moy_passe") > 0,
                         F.col("amount") / F.col("dest_moy_passe")))
      .fillna(0, subset=["dest_moy_passe", "dest_somme_24h", "ratio_montant"]))

VARIABLES = ["heure", "log_montant", "est_transfer", "dest_nb_passe",
             "dest_moy_passe", "dest_nb_24h", "dest_somme_24h",
             "dest_nouveau", "ratio_montant"]

# Découpage temporel : passé -> entraînement, futur -> test
train = df.filter(F.col("step") <= 500)
valid = df.filter((F.col("step") > 500) & (F.col("step") <= 600)).cache()
test = df.filter(F.col("step") > 600).cache()

# Sous-échantillonnage des transactions normales (entraînement seulement)
train = (train.filter("isFraud = 1")
         .union(train.filter("isFraud = 0").sample(fraction=0.05, seed=42))
         .cache())

for nom, jeu in [("Entraînement", train), ("Validation", valid), ("Test", test)]:
    r = jeu.agg(F.count("*").alias("n"), F.sum("isFraud").alias("f")).first()
    print(f"{nom} : {r['n']} transactions, dont {r['f']} fraudes")

assembleur = VectorAssembler(inputCols=VARIABLES, outputCol="features")
modeles = {
    "Régression logistique": LogisticRegression(labelCol="isFraud", maxIter=50),
    "Random Forest": RandomForestClassifier(labelCol="isFraud", numTrees=50,
                                            maxDepth=8, seed=42),
    "Gradient Boosted Trees": GBTClassifier(labelCol="isFraud", maxIter=30,
                                            maxDepth=5, seed=42),
}
evaluateur = BinaryClassificationEvaluator(labelCol="isFraud",
                                           rawPredictionCol="probability",
                                           metricName="areaUnderPR")


def compter(pred, seuil):
    """Vrais positifs, faux positifs et faux négatifs pour un seuil."""
    alerte = F.col("score") >= seuil
    fraude = F.col("isFraud") == 1
    r = pred.agg(F.sum((alerte & fraude).cast("int")).alias("vp"),
                 F.sum((alerte & ~fraude).cast("int")).alias("fp"),
                 F.sum((~alerte & fraude).cast("int")).alias("fn")).first()
    return r["vp"], r["fp"], r["fn"]


def mesures(vp, fp, fn):
    precision = vp / (vp + fp) if vp + fp else 0.0
    rappel = vp / (vp + fn) if vp + fn else 0.0
    f1 = 2 * vp / (2 * vp + fp + fn) if vp else 0.0
    return precision, rappel, f1


def noter(modele, jeu):
    return (modele.transform(jeu)
            .withColumn("score", vector_to_array("probability")[1])
            .cache())


for nom, algo in modeles.items():
    print(f"\n=== {nom} ===")
    modele = Pipeline(stages=[assembleur, algo]).fit(train)

    # Le seuil est choisi sur la validation, jamais sur le test
    pv = noter(modele, valid)
    seuils = [0.1, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99]
    seuil = max(seuils, key=lambda s: mesures(*compter(pv, s))[2])

    pt = noter(modele, test)
    vp, fp, fn = compter(pt, seuil)
    precision, rappel, f1 = mesures(vp, fp, fn)
    print(f"AUC-PR (test)      : {evaluateur.evaluate(pt):.4f}")
    print(f"Seuil choisi       : {seuil}")
    print(f"Précision          : {precision:.4f}")
    print(f"Rappel             : {rappel:.4f}")
    print(f"F1-score           : {f1:.4f}")
    print(f"Fraudes détectées  : {vp} | manquées : {fn} | fausses alertes : {fp}")

    if nom == "Random Forest":
        print("Importance des variables :")
        poids = modele.stages[-1].featureImportances.toArray()
        for v, p in sorted(zip(VARIABLES, poids), key=lambda x: -x[1]):
            print(f"  {v:<16} {p:.3f}")
    pv.unpersist()
    pt.unpersist()

spark.stop()

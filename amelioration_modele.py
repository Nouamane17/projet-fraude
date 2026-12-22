"""Étape 3 : amélioration du modèle Gradient Boosted Trees."""
from pyspark.sql import SparkSession, Window, functions as F
from pyspark.ml import Pipeline
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import (LogisticRegression, RandomForestClassifier,
                                       GBTClassifier)
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array

CHEMIN = "PS_20174392719_1491204439457_log.csv"

spark = (SparkSession.builder
         .appName("AmeliorationFraude")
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

# Nouvelles variables (toujours basées sur le passé ou la transaction elle-même)
avant = Window.partitionBy("nameDest").orderBy("step").rangeBetween(Window.unboundedPreceding, -1)
df = (df
      .withColumn("montant_rond", (F.col("amount") % 1000 == 0).cast("int"))
      .withColumn("delai_dest", F.col("step") - F.max("step").over(avant))
      .withColumn("dest_max_passe", F.max("amount").over(avant))
      .fillna(-1, subset=["delai_dest"])
      .fillna(0, subset=["dest_max_passe"]))

BASE = ["heure", "log_montant", "est_transfer", "dest_nb_passe",
        "dest_moy_passe", "dest_nb_24h", "dest_somme_24h",
        "dest_nouveau", "ratio_montant"]
PLUS = BASE + ["montant_rond", "delai_dest", "dest_max_passe"]

train = df.filter(F.col("step") <= 500).cache()
valid = df.filter((F.col("step") > 500) & (F.col("step") <= 600)).cache()
test = df.filter(F.col("step") > 600).cache()

# (nom, variables, part des normales gardées, nombre d'arbres, profondeur)
ESSAIS = [
    ("A. Référence", BASE, 0.05, 30, 5),
    ("B. Nouvelles variables", PLUS, 0.05, 30, 5),
    ("C. Plus de normales (20 %)", PLUS, 0.20, 30, 5),
    ("D. Plus d'arbres", PLUS, 0.05, 60, 5),
    ("E. Arbres plus profonds", PLUS, 0.05, 30, 7),
]
SEUILS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
evaluateur = BinaryClassificationEvaluator(labelCol="isFraud",
                                           rawPredictionCol="probability",
                                           metricName="areaUnderPR")


def noter(modele, jeu):
    return (modele.transform(jeu)
            .withColumn("score", vector_to_array("probability")[1])
            .cache())


def mesures(pred, seuil):
    alerte = F.col("score") >= seuil
    fraude = F.col("isFraud") == 1
    r = pred.agg(F.sum((alerte & fraude).cast("int")).alias("vp"),
                 F.sum((alerte & ~fraude).cast("int")).alias("fp"),
                 F.sum((~alerte & fraude).cast("int")).alias("fn")).first()
    vp, fp, fn = r["vp"], r["fp"], r["fn"]
    precision = vp / (vp + fp) if vp + fp else 0.0
    rappel = vp / (vp + fn) if vp + fn else 0.0
    f1 = 2 * vp / (2 * vp + fp + fn) if vp else 0.0
    return precision, rappel, f1, vp, fp, fn


resultats, meilleur = [], None
for nom, variables, part, arbres, profondeur in ESSAIS:
    print(f"Essai en cours : {nom}", flush=True)
    echantillon = (train.filter("isFraud = 1")
                   .union(train.filter("isFraud = 0").sample(fraction=part, seed=42)))
    modele = Pipeline(stages=[
        VectorAssembler(inputCols=variables, outputCol="features"),
        GBTClassifier(labelCol="isFraud", maxIter=arbres,
                      maxDepth=profondeur, seed=42)]).fit(echantillon)
    pv = noter(modele, valid)
    auc = evaluateur.evaluate(pv)
    seuil = max(SEUILS, key=lambda s: mesures(pv, s)[2])
    f1 = mesures(pv, seuil)[2]
    pv.unpersist()
    resultats.append((nom, auc, f1, seuil))
    # Le meilleur essai est choisi sur la VALIDATION
    if meilleur is None or auc > meilleur[0]:
        meilleur = (auc, nom, modele, seuil)

print("\n=== Comparaison sur la validation ===")
print(f"{'Essai':<30}{'AUC-PR':>8}{'F1':>8}{'Seuil':>7}")
for nom, auc, f1, seuil in resultats:
    print(f"{nom:<30}{auc:>8.4f}{f1:>8.4f}{seuil:>7}")

_, nom, modele, seuil = meilleur
pt = noter(modele, test)
print(f"\n=== Résultat final sur le test : {nom} ===")
print(f"AUC-PR : {evaluateur.evaluate(pt):.4f}")
print(f"\n{'Seuil':<7}{'Précision':>10}{'Rappel':>8}{'F1':>8}{'Détectées':>11}{'Manquées':>10}{'Fausses':>9}")
for s in SEUILS:
    p, r, f1, vp, fp, fn = mesures(pt, s)
    marque = "  <- choisi sur la validation" if s == seuil else ""
    print(f"{s:<7}{p:>10.3f}{r:>8.3f}{f1:>8.3f}{vp:>11}{fn:>10}{fp:>9}{marque}")

spark.stop()

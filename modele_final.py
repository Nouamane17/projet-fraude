"""Entraîne le modèle final (Gradient Boosted Trees), fixe les deux seuils et sauvegarde le tout.

Découpage dans le temps : entraînement pas 1-500, validation 501-600, test 601 et plus.
Les réglages et les seuils sont choisis sur la validation, jamais sur le test.

Trois détecteurs sont comparés sur le test : l'ancien modèle (sans soldes), la règle simple
« le montant vide le compte » et le modèle avec les soldes d'avant la transaction (sauvegardé).
"""
import datetime
import json
import os

import numpy as np
from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.functions import vector_to_array
from pyspark.sql import SparkSession, functions as F

from variables import VARIABLES, VARIABLES_BASE, lire_csv, variables_spark

DATA_CSV = os.environ.get("DATA_CSV", "/data/paysim.csv")
MODELE_DIR = os.environ.get("MODELE_DIR", "/models")
MEMOIRE = os.environ.get("SPARK_DRIVER_MEMORY", "4g")

FIN_ENTRAINEMENT, FIN_VALIDATION = 500, 600
# réglages essayés : (arbres, profondeur, part des transactions normales gardée)
REGLAGES = [(30, 5, 0.05), (60, 5, 0.05), (60, 6, 0.05), (60, 6, 0.20)]
RAPPEL_VISE = 0.99              # part des fraudes à signaler (seuil « vérifier »)
PRECISION_BLOCAGE = 0.90        # précision visée pour bloquer automatiquement
MIN_FRAUDES_BLOCAGE = 10        # nombre minimal de fraudes détectées pour fixer ce seuil
GRILLE = np.concatenate([[0.001, 0.002, 0.005, 0.01, 0.02, 0.03, 0.04],
                         np.round(np.arange(0.05, 1.0, 0.01), 2)])


def mesures(score, fraude, seuil):
    """Précision, rappel, F1 et comptes pour un seuil (tableaux numpy)."""
    alerte = score >= seuil
    vp = int(np.sum(alerte & (fraude == 1)))
    fp = int(np.sum(alerte & (fraude == 0)))
    fn = int(np.sum(~alerte & (fraude == 1)))
    precision = vp / (vp + fp) if vp + fp else 0.0
    rappel = vp / (vp + fn) if vp + fn else 0.0
    f1 = 2 * vp / (2 * vp + fp + fn) if vp else 0.0
    return precision, rappel, f1, vp, fp, fn


def choisir_seuils(score, fraude):
    """Seuil « vérifier » = plus haut seuil atteignant le rappel visé (à défaut : meilleur F1) ;
    seuil « bloquer » = plus petit seuil assez précis."""
    resultats = {float(s): mesures(score, fraude, s) for s in GRILLE}
    assez = [s for s, r in resultats.items() if r[1] >= RAPPEL_VISE]
    if assez:
        seuil_verifier = max(assez)
    else:
        seuil_verifier = max(resultats, key=lambda s: resultats[s][2])
        print(f"ATTENTION : rappel de {RAPPEL_VISE:.0%} impossible à atteindre sur la "
              "validation, seuil « vérifier » choisi au meilleur F1.")
    candidats = [s for s, (p, _, _, vp, _, _) in resultats.items()
                 if p >= PRECISION_BLOCAGE and vp >= MIN_FRAUDES_BLOCAGE]
    if candidats:
        seuil_bloquer, regle = min(candidats), "precision_atteinte"
    else:
        seuil_bloquer, regle = float(GRILLE[-1]), "precision_non_atteinte"
    seuil_verifier = min(seuil_verifier, seuil_bloquer)
    return seuil_verifier, seuil_bloquer, regle


def main():
    spark = (SparkSession.builder.appName("ModeleFinal").master("local[*]")
             .config("spark.driver.memory", MEMOIRE)
             .config("spark.sql.shuffle.partitions", "64")
             .config("spark.sql.session.timeZone", "UTC").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    print("Lecture des données et calcul des variables...", flush=True)
    df = variables_spark(lire_csv(spark, DATA_CSV)).persist()
    train = df.filter(F.col("step") <= FIN_ENTRAINEMENT)
    valid = df.filter((F.col("step") > FIN_ENTRAINEMENT) & (F.col("step") <= FIN_VALIDATION))
    test = df.filter(F.col("step") > FIN_VALIDATION)

    def entrainer(colonnes, arbres, profondeur, part):
        echantillon = (train.filter("isFraud = 1")
                       .union(train.filter("isFraud = 0").sample(fraction=part, seed=42)))
        return Pipeline(stages=[
            VectorAssembler(inputCols=colonnes, outputCol="features"),
            GBTClassifier(labelCol="isFraud", maxIter=arbres, maxDepth=profondeur, seed=42),
        ]).fit(echantillon)

    def noter(modele, jeu):
        return (modele.transform(jeu)
                .withColumn("score", vector_to_array("probability")[1]))

    evaluateur = BinaryClassificationEvaluator(
        labelCol="isFraud", rawPredictionCol="probability", metricName="areaUnderPR")

    def tableaux(jeu):
        p = jeu.select("score", "isFraud").toPandas()
        return p["score"].to_numpy(), p["isFraud"].to_numpy()

    print("Référence : modèle sans soldes...", flush=True)
    ancien = entrainer(VARIABLES_BASE, *REGLAGES[0])
    sv, yv = tableaux(noter(ancien, valid))
    seuil_ancien = max(GRILLE, key=lambda x: mesures(sv, yv, x)[2])
    comparaison = {"sans soldes (ancien modèle)":
                   mesures(*tableaux(noter(ancien, test)), seuil_ancien)}

    meilleur = None
    for reglage in REGLAGES:
        candidat = entrainer(VARIABLES, *reglage)
        auc_valid = evaluateur.evaluate(noter(candidat, valid))
        print(f"Avec soldes, arbres/profondeur/normales = {reglage} : "
              f"AUC-PR validation {auc_valid:.4f}", flush=True)
        if meilleur is None or auc_valid > meilleur[0]:
            meilleur = (auc_valid, reglage, candidat)
    _, reglage_choisi, modele = meilleur
    print(f"Réglage retenu : {reglage_choisi}", flush=True)

    print("Choix des seuils sur la validation...", flush=True)
    seuil_verifier, seuil_bloquer, regle = choisir_seuils(*tableaux(noter(modele, valid)))

    pt_df = noter(modele, test)
    auc_pr = evaluateur.evaluate(pt_df)
    s, y = tableaux(pt_df)

    vide = test.select((F.abs(F.col("ratio_solde_orig") - 1) < 1e-9).cast("double").alias("score"),
                       "isFraud")
    comparaison["règle « vide le compte »"] = mesures(*tableaux(vide), 0.5)
    comparaison["avec soldes (modèle retenu)"] = mesures(s, y, seuil_verifier)
    print("\n=== Comparaison sur le test ===")
    print(f"{'Détecteur':<30}{'Rappel':>8}{'Précision':>11}{'Détectées':>11}"
          f"{'Manquées':>10}{'Fausses':>9}")
    for nom, (p, r, _, vp_, fp_, fn_) in comparaison.items():
        print(f"{nom:<30}{r:>8.1%}{p:>11.1%}{vp_:>11}{fn_:>10}{fp_:>9}")

    print("\n=== Résultats sur le test (jamais vu pendant l'entraînement ni le choix des seuils) ===")
    print(f"AUC-PR : {auc_pr:.4f}")
    print(f"Seuil vérifier : {seuil_verifier}   Seuil bloquer : {seuil_bloquer}"
          f"   (règle : {regle})")
    niveaux = {"accepter": s < seuil_verifier,
               "verifier": (s >= seuil_verifier) & (s < seuil_bloquer),
               "bloquer": s >= seuil_bloquer}
    print(f"\n{'Niveau':<10}{'Transactions':>14}{'Fraudes':>10}{'Part de fraudes':>18}")
    detail = {}
    for nom, masque in niveaux.items():
        n, f = int(masque.sum()), int(y[masque].sum())
        detail[nom] = {"transactions": n, "fraudes": f}
        print(f"{nom:<10}{n:>14}{f:>10}{(f / n if n else 0):>18.1%}")
    total_f = int(y.sum())
    alertes = s >= seuil_verifier
    precision, rappel, f1, vp, fp, fn = mesures(s, y, seuil_verifier)
    print(f"\nAlertes (vérifier + bloquer) : précision {precision:.3f}, rappel {rappel:.3f}, "
          f"F1 {f1:.3f}")
    print(f"Fraudes détectées : {vp} sur {total_f} | manquées : {fn} | fausses alertes : {fp}")

    print("\nSauvegarde du modèle...", flush=True)
    os.makedirs(MODELE_DIR, exist_ok=True)
    modele.write().overwrite().save(os.path.join(MODELE_DIR, "gbt"))
    meta = {
        "seuil_verifier": seuil_verifier, "seuil_bloquer": seuil_bloquer,
        "regle_seuil_bloquer": regle, "dernier_pas_historique": FIN_VALIDATION,
        "variables": VARIABLES, "reglage": reglage_choisi, "rappel_vise": RAPPEL_VISE, "date": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "test": {"auc_pr": auc_pr, "precision_alertes": precision, "rappel_alertes": rappel,
                 "f1_alertes": f1, "fraudes_total": total_f, "detectees": vp,
                 "manquees": fn, "fausses_alertes": fp, "par_niveau": detail},
    }
    ancienne_copie = os.path.join(MODELE_DIR, "seuils_initiaux.json")
    if os.path.exists(ancienne_copie):           # copie de regler_seuils.py, devenue périmée
        os.remove(ancienne_copie)
    with open(os.path.join(MODELE_DIR, "seuils.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"Modèle enregistré dans {MODELE_DIR}/gbt et seuils dans {MODELE_DIR}/seuils.json")
    spark.stop()


if __name__ == "__main__":
    main()

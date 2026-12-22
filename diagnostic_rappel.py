"""Pourquoi des fraudes sont-elles manquées ? Analyse des scores de la dernière exécution.

Lit les fichiers Parquet écrits par streaming_scoring.py (un score par transaction) et répond à :
  1. Si on baissait le seuil, que gagnerait-on, et à quel prix ?
  2. Les fraudes manquées ont-elles un score proche du seuil ou un score très bas ?
"""
import glob
import json
import os

import pandas as pd

HIST = os.environ.get("HISTORIQUE_DIR", "/historique")
MODELE_DIR = os.environ.get("MODELE_DIR", "/models")

fichiers = sorted(glob.glob(os.path.join(HIST, "lot_*.parquet")))
if not fichiers:
    raise SystemExit("Aucun résultat trouvé : lancez d'abord streaming_scoring.py.")
df = pd.concat((pd.read_parquet(f, columns=["step", "type", "amount", "isFraud", "score"])
                for f in fichiers), ignore_index=True)

seuil_verifier = 0.74
chemin_seuils = os.path.join(MODELE_DIR, "seuils.json")
if os.path.exists(chemin_seuils):
    with open(chemin_seuils, encoding="utf-8") as f:
        seuil_verifier = json.load(f)["seuil_verifier"]

fraudes = df[df["isFraud"] == 1]
print(f"{len(df)} transactions, dont {len(fraudes)} fraudes ({100 * len(fraudes) / len(df):.1f} %)\n")

# ------------------------------------------------------------------ 1. effet du seuil
print("=== 1. Effet du seuil de décision ===")
print(f"{'Seuil':>6} {'Alertes':>8} {'Fraudes détectées':>18} {'Rappel':>8} {'Précision':>10} {'Fausses alertes':>16}")
for s in sorted({0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, seuil_verifier}):
    alerte = df["score"] >= s
    vp = int((alerte & (df["isFraud"] == 1)).sum())
    fp = int((alerte & (df["isFraud"] == 0)).sum())
    rappel = vp / len(fraudes)
    precision = vp / (vp + fp) if vp + fp else 0.0
    marque = "  <- seuil actuel" if s == seuil_verifier else ""
    print(f"{s:>6.3f} {vp + fp:>8} {vp:>18} {100 * rappel:>7.1f}% {100 * precision:>9.1f}% {fp:>16}{marque}")

# ------------------------------------------------------------------ 2. scores des fraudes
print("\n=== 2. Scores obtenus par les fraudes et par les transactions normales ===")
tranches = sorted({0, 0.05, 0.1, 0.2, 0.5, seuil_verifier, 1.0001})
df["tranche"] = pd.cut(df["score"], tranches, right=False)
tableau = df.groupby("tranche", observed=False)["isFraud"].agg(
    transactions="count", fraudes="sum")
tableau["part de fraudes"] = (100 * tableau["fraudes"] / tableau["transactions"]).round(1).astype(str) + " %"
print(tableau.to_string())

manquees = fraudes[fraudes["score"] < seuil_verifier]
if len(manquees):
    tres_bas = int((manquees["score"] < 0.1).sum())
    proches = int((manquees["score"] >= 0.2).sum())
    print(f"\nFraudes manquées (score < {seuil_verifier}) : {len(manquees)}")
    print(f"  - score très bas (< 0,1) : {tres_bas} ({100 * tres_bas / len(manquees):.0f} %) "
          "-> le modèle les juge normales")
    print(f"  - score entre 0,2 et le seuil : {proches} ({100 * proches / len(manquees):.0f} %) "
          "-> récupérables en baissant le seuil")
    print("\nMontant médian :")
    print(f"  fraudes détectées : {fraudes[fraudes['score'] >= seuil_verifier]['amount'].median():,.0f}")
    print(f"  fraudes manquées  : {manquees['amount'].median():,.0f}")
    print(f"  transactions normales : {df[df['isFraud'] == 0]['amount'].median():,.0f}")
    print("\nFraudes manquées par type :")
    print(manquees["type"].value_counts().to_string())

"""À quoi ressemblent les fraudes que le modèle rate, comparées aux transactions normales ?

Ne modifie rien. Il faut avoir lancé streaming_scoring.py avant (il écrit un score par
transaction dans /historique). Le script compare trois groupes :
  - fraudes détectées  : fraudes dont le score dépasse le seuil « vérifier »
  - fraudes manquées   : fraudes dont le score est sous ce seuil
  - normales           : transactions non frauduleuses
sur plusieurs indices, dont les soldes d'AVANT la transaction (enregistrés par le rejeu).
Plus un indice est différent entre « manquées » et « normales », plus il aiderait le modèle.
"""
import glob
import json
import os

import numpy as np
import pandas as pd

HIST = os.environ.get("HISTORIQUE_DIR", "/historique")
MODELE_DIR = os.environ.get("MODELE_DIR", "/models")

# ------------------------------------------------------------------ scores du rejeu
fichiers = sorted(glob.glob(os.path.join(HIST, "lot_*.parquet")))
if not fichiers:
    raise SystemExit("Aucun résultat trouvé : lancez d'abord streaming_scoring.py.")
df = pd.concat((pd.read_parquet(f) for f in fichiers), ignore_index=True)

seuil = 0.74
chemin = os.path.join(MODELE_DIR, "seuils.json")
if os.path.exists(chemin):
    with open(chemin, encoding="utf-8") as f:
        seuil = json.load(f)["seuil_verifier"]

# ------------------------------------------------------------------ indices
df["vide_compte"] = (df["oldbalanceOrg"] > 0) & (df["amount"] >= 0.99 * df["oldbalanceOrg"])
df["solde_orig_nul"] = df["oldbalanceOrg"] == 0
df["solde_dest_nul"] = df["oldbalanceDest"] == 0
df["montant_plafond"] = df["amount"] >= 9_990_000
df["est_transfer"] = df["type"] == "TRANSFER"
df["dest_nouveau"] = df["dest_nouveau"] == 1
df["nuit"] = df["heure"].between(0, 6)

groupes = {
    "détectées": df[(df["isFraud"] == 1) & (df["score"] >= seuil)],
    "manquées": df[(df["isFraud"] == 1) & (df["score"] < seuil)],
    "normales": df[df["isFraud"] == 0],
}
print(f"\nSeuil « vérifier » utilisé : {seuil}")
print("Effectifs : " + " | ".join(f"{nom} {len(g)}" for nom, g in groupes.items()))

indices = [
    ("vide_compte", "Le montant vide le compte de l'émetteur (≥ 99 % du solde)"),
    ("solde_orig_nul", "Solde de l'émetteur avant = 0"),
    ("solde_dest_nul", "Solde du destinataire avant = 0"),
    ("dest_nouveau", "Destinataire jamais vu avant"),
    ("est_transfer", "Type TRANSFER (sinon CASH_OUT)"),
    ("montant_plafond", "Montant d'au moins 9,99 millions (plafond du simulateur)"),
    ("nuit", "Transaction entre 0 h et 6 h"),
]
print("\n=== Part de chaque groupe qui présente l'indice (en %) ===")
print(f"{'Indice':<62}{'détectées':>10}{'manquées':>10}{'normales':>10}")
for col, libelle in indices:
    valeurs = [100 * g[col].mean() for g in groupes.values()]
    print(f"{libelle:<62}{valeurs[0]:>10.1f}{valeurs[1]:>10.1f}{valeurs[2]:>10.1f}")

print("\n=== Valeurs médianes ===")
print(f"{'Mesure':<62}{'détectées':>10}{'manquées':>10}{'normales':>10}")
for col, libelle in (("amount", "Montant"), ("oldbalanceOrg", "Solde de l'émetteur avant"),
                     ("dest_nb_passe", "Nombre de transactions passées du destinataire")):
    valeurs = [g[col].median() for g in groupes.values()]
    print(f"{libelle:<62}{valeurs[0]:>10,.0f}{valeurs[1]:>10,.0f}{valeurs[2]:>10,.0f}".replace(",", " "))

# ------------------------------------------------------------------ lecture des résultats
manq = groupes["manquées"]
if len(manq):
    for col, libelle in indices[:2]:
        print(f"\nParmi les {len(manq)} fraudes manquées, {100 * manq[col].mean():.0f} % : {libelle.lower()}"
              f" (contre {100 * groupes['normales'][col].mean():.1f} % des normales).")
    # Si l'indice « vide le compte » sépare bien, combien de normales le partagent ?
    vides = df[df["vide_compte"]]
    if len(vides):
        print(f"\nTransactions qui vident le compte : {len(vides)}, "
              f"dont {int(vides['isFraud'].sum())} fraudes "
              f"({100 * vides['isFraud'].mean():.1f} % de fraudes).")

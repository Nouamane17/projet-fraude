"""Envoie une transaction saisie à la main et affiche la décision du modèle.

streaming_scoring.py doit tourner dans un autre terminal.

  python envoyer_transaction.py                     pose les questions une par une
  python envoyer_transaction.py --type TRANSFER --montant 500000 --solde 500000 \\
         --destinataire C123 --solde-destinataire 0

La transaction est datée de la dernière heure simulée déjà traitée : mieux vaut l'envoyer
après le rejeu, pas pendant. Elle n'a pas de vraie étiquette de fraude (isFraud = 0) : le
tableau de bord compte donc une alerte sur elle comme une « fausse alerte ».
"""
import argparse
import glob
import json
import os
import time

import pandas as pd
from confluent_kafka import Producer

from explications import motif_refus

HIST = os.environ.get("HISTORIQUE_DIR", "/historique")
KAFKA_SERVERS = os.environ.get("KAFKA_SERVERS", "kafka:19092")
TOPIC = os.environ.get("TOPIC_TRANSACTIONS", "transactions")
TYPES_SCORES = ("TRANSFER", "CASH_OUT")   # copie de variables.py, qui exige PySpark
PREMIER_PAS = 601               # première heure simulée après l'historique d'entraînement
ATTENTE_S = 90
DECISIONS = {"accepter": "ACCEPTÉE", "verifier": "À VÉRIFIER", "bloquer": "BLOQUÉE"}


def nombre(texte, minimum=0.0):
    valeur = float(str(texte).replace(" ", "").replace(",", "."))
    if not minimum <= valeur < float("inf"):
        raise ValueError
    return valeur


def demander(question, convertir):
    """Repose la question tant que la réponse n'est pas valable."""
    while True:
        try:
            return convertir(input(question).strip())
        except ValueError:
            print("  Réponse non valable, recommencez.")


def type_transaction(texte):
    texte = texte.upper()
    if texte not in TYPES_SCORES:
        raise ValueError
    return texte


def compte(texte):
    if not texte:
        raise ValueError
    return texte


def montant_positif(texte):
    return nombre(texte, 0.01)


def dernier_pas():
    """Heure simulée la plus avancée déjà traitée par le streaming."""
    pas = [int(pd.read_parquet(f, columns=["step"])["step"].max())
           for f in glob.glob(os.path.join(HIST, "lot_*.parquet"))]
    return max(pas, default=PREMIER_PAS)


def attendre_resultat(identifiant, attente=ATTENTE_S):
    """Cherche la transaction dans l'historique écrit par le streaming."""
    vus, fin = set(), time.time() + attente
    while time.time() < fin:
        for fichier in set(glob.glob(os.path.join(HIST, "lot_*.parquet"))) - vus:
            lot = pd.read_parquet(fichier)
            vus.add(fichier)
            ligne = lot[lot["id"] == identifiant]
            if len(ligne):
                return ligne.iloc[0]
        time.sleep(1)
    return None


def envoyer(genre, montant, solde, dest, solde_dest):
    """Envoie la transaction dans Kafka et renvoie son identifiant."""
    identifiant = time.time_ns() // 1_000_000       # unique, et loin des numéros du rejeu
    message = {"id": identifiant, "step": dernier_pas(), "type": genre, "amount": montant,
               "nameOrig": "CLIENT_DEMO", "nameDest": dest, "isFraud": 0,
               "oldbalanceOrg": solde, "oldbalanceDest": solde_dest, "ts_envoi": time.time()}
    producteur = Producer({"bootstrap.servers": KAFKA_SERVERS, "message.timeout.ms": 15000})
    producteur.produce(TOPIC, json.dumps(message).encode("utf-8"))
    if producteur.flush(20):
        raise RuntimeError("Kafka injoignable : la transaction n'a pas été envoyée.")
    return identifiant


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--type", type=type_transaction)
    p.add_argument("--montant", type=montant_positif)
    p.add_argument("--solde", type=nombre, help="solde de l'émetteur avant la transaction")
    p.add_argument("--destinataire", type=compte)
    p.add_argument("--solde-destinataire", type=nombre, help="solde du destinataire avant")
    a = p.parse_args()

    genre = a.type or demander("Type (TRANSFER / CASH_OUT) : ", type_transaction)
    montant = a.montant if a.montant is not None else demander("Montant : ", montant_positif)
    solde = a.solde if a.solde is not None else demander(
        "Solde de l'émetteur avant : ", nombre)
    refus = motif_refus(montant, solde)
    if refus:
        print(f"\nDécision : REFUSÉE, {refus}. Non envoyée au modèle.")
        return
    dest = a.destinataire or demander("Destinataire (ex. C123456) : ", compte)
    solde_dest = (a.solde_destinataire if a.solde_destinataire is not None
                  else demander("Solde du destinataire avant : ", nombre))

    try:
        identifiant = envoyer(genre, montant, solde, dest, solde_dest)
    except RuntimeError as erreur:
        raise SystemExit(str(erreur))
    print("Transaction envoyée, attente de la décision...", flush=True)

    ligne = attendre_resultat(identifiant)
    if ligne is None:
        raise SystemExit(f"Pas de réponse après {ATTENTE_S} s : vérifiez que "
                         "streaming_scoring.py tourne.")
    print(f"\nDécision : {DECISIONS[ligne['niveau']]}   (score {ligne['score']:.4f})")
    part = f"{montant / solde:.0%}" if solde > 0 else "solde nul"
    print(f"Part du solde envoyée : {part} | transactions passées du destinataire : "
          f"{int(ligne['dest_nb_passe'])}")


if __name__ == "__main__":
    main()

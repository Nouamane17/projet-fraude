"""Rejoue les transactions PaySim comme un flux en temps réel.

Un « pas » du jeu de données (une heure simulée) est envoyé en 1 / vitesse secondes.
Par défaut, on rejoue la période de test (pas 601 à 743), que le modèle n'a jamais vue.

  python producteur_kafka.py --preparer            recrée les topics vides, puis s'arrête
  python producteur_kafka.py                       envoie les transactions dans Kafka
  python producteur_kafka.py --sortie fichiers     écrit des fichiers JSON (tests sans Kafka)

Le champ isFraud est joint au message uniquement pour mesurer les performances dans le
tableau de bord : le modèle ne l'utilise jamais.
"""
import argparse
import json
import os
import time

import pandas as pd

DATA_CSV = os.environ.get("DATA_CSV", "/data/paysim.csv")
TOPIC = os.environ.get("TOPIC_TRANSACTIONS", "transactions")
TOPIC_ALERTES = os.environ.get("TOPIC_ALERTES", "alertes")
TYPES = ("TRANSFER", "CASH_OUT")
COLONNES = ["step", "type", "amount", "nameOrig", "nameDest",
            "oldbalanceOrg", "oldbalanceDest", "isFraud"]


def lire(pas_min, pas_max, limite):
    """Transactions à rejouer, triées par pas ; l'ordre du fichier est conservé dans un pas."""
    morceaux = []
    for bloc in pd.read_csv(DATA_CSV, usecols=COLONNES, chunksize=500_000):
        masque = bloc["type"].isin(TYPES) & (bloc["step"] >= pas_min) & (bloc["step"] <= pas_max)
        morceaux.append(bloc[masque])
    df = pd.concat(morceaux, ignore_index=True).sort_values("step", kind="stable")
    df = df.reset_index(drop=True)
    if limite:
        df = df.head(limite)
    df.insert(0, "id", range(1, len(df) + 1))
    return df


def message(ligne):
    return json.dumps({"id": int(ligne.id), "step": int(ligne.step), "type": ligne.type,
                       "amount": float(ligne.amount), "nameOrig": ligne.nameOrig,
                       "nameDest": ligne.nameDest, "isFraud": int(ligne.isFraud),
                       "oldbalanceOrg": float(ligne.oldbalanceOrg),
                       "oldbalanceDest": float(ligne.oldbalanceDest),
                       "ts_envoi": time.time()})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--preparer", action="store_true", help="recrée les topics vides puis quitte")
    p.add_argument("--sortie", choices=["kafka", "fichiers"], default="kafka")
    p.add_argument("--dossier", default="/tmp/flux", help="dossier de sortie (mode fichiers)")
    p.add_argument("--vitesse", type=float, default=1.0,
                   help="pas rejoués par seconde (0 = le plus vite possible)")
    p.add_argument("--pas-min", type=int, default=601)
    p.add_argument("--pas-max", type=int, default=10_000)
    p.add_argument("--limite", type=int, default=0, help="nombre maximal de transactions")
    a = p.parse_args()

    if a.preparer:
        from kafka_outils import preparer_topic
        preparer_topic(TOPIC, vider=True)
        preparer_topic(TOPIC_ALERTES, vider=True)
        print(f"Topics « {TOPIC} » et « {TOPIC_ALERTES} » recréés, vides.")
        return

    print("Lecture du jeu de données...", flush=True)
    df = lire(a.pas_min, a.pas_max, a.limite)
    pas = sorted(df["step"].unique())
    print(f"{len(df)} transactions sur {len(pas)} pas "
          f"(pas {pas[0]} à {pas[-1]}), vitesse : {a.vitesse or 'maximale'} pas/s", flush=True)

    if a.sortie == "fichiers":
        os.makedirs(a.dossier, exist_ok=True)
    else:
        from confluent_kafka import Producer
        from kafka_outils import KAFKA_SERVERS, preparer_topic
        preparer_topic(TOPIC)
        producteur = Producer({"bootstrap.servers": KAFKA_SERVERS, "linger.ms": 20})

    debut_total, envoyees = time.time(), 0
    base_ns = time.time_ns()
    for numero, groupe in df.groupby("step", sort=True):
        debut_pas = time.time()
        if a.sortie == "fichiers":
            chemin = os.path.join(a.dossier, f"pas_{numero:05d}.json")
            with open(chemin + ".tmp", "w", encoding="utf-8") as f:
                f.write("\n".join(message(l) for l in groupe.itertuples()) + "\n")
            os.replace(chemin + ".tmp", chemin)       # le fichier apparaît d'un seul coup
            # Spark lit les fichiers par date de modification : on espace les dates de 10 ms
            os.utime(chemin, ns=(base_ns + int(numero) * 10_000_000,) * 2)
        else:
            for ligne in groupe.itertuples():
                while True:
                    try:
                        producteur.produce(TOPIC, message(ligne).encode("utf-8"))
                        break
                    except BufferError:               # file d'envoi pleine : on attend
                        producteur.poll(0.5)
                producteur.poll(0)
        envoyees += len(groupe)
        if a.vitesse > 0:
            reste = 1.0 / a.vitesse - (time.time() - debut_pas)
            if reste > 0:
                time.sleep(reste)
        if numero % 10 == 0:
            print(f"pas {numero} : {envoyees} transactions envoyées", flush=True)

    if a.sortie == "kafka":
        producteur.flush(30)
    duree = time.time() - debut_total
    print(f"Terminé : {envoyees} transactions en {duree:.0f} s ({envoyees / duree:.0f} par seconde).")


if __name__ == "__main__":
    main()

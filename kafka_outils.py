"""Petites fonctions Kafka partagées par le producteur et le job de scoring."""
import os
import time

from confluent_kafka import TopicCollection
from confluent_kafka.admin import AdminClient, NewTopic

KAFKA_SERVERS = os.environ.get("KAFKA_SERVERS", "kafka:19092")


def client_admin(attente_max=90):
    """Se connecte à Kafka ; réessaie jusqu'à ce que le broker soit prêt."""
    admin = AdminClient({"bootstrap.servers": KAFKA_SERVERS})
    debut = time.time()
    while True:
        try:
            admin.list_topics(timeout=5)
            return admin
        except Exception as erreur:
            if time.time() - debut > attente_max:
                raise RuntimeError(f"Kafka injoignable sur {KAFKA_SERVERS}") from erreur
            time.sleep(2)


def identifiant_topic(nom):
    """Identifiant unique du topic : il change quand le topic est supprimé puis recréé."""
    admin = client_admin()                 # gardé en vie jusqu'à la réponse
    futur = admin.describe_topics(TopicCollection([nom]))[nom]
    return str(futur.result(timeout=30).topic_id)


def preparer_topic(nom, vider=False):
    """Crée le topic (une seule partition, pour garder l'ordre) ; vider=True le recrée vide."""
    admin = client_admin()
    existe = nom in admin.list_topics(timeout=10).topics
    if existe and vider:
        for futur in admin.delete_topics([nom], operation_timeout=30).values():
            futur.result()
        for _ in range(30):                     # attendre la suppression effective
            if nom not in admin.list_topics(timeout=10).topics:
                break
            time.sleep(1)
        existe = False
    if existe:
        return
    derniere_erreur = None
    for _ in range(30):
        try:
            admin.create_topics([NewTopic(nom, num_partitions=1, replication_factor=1)])[nom].result()
            return
        except Exception as erreur:             # suppression encore en cours : on réessaie
            derniere_erreur = erreur
            time.sleep(1)
    raise RuntimeError(f"Création du topic {nom} impossible : {derniere_erreur}")

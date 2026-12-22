"""Variables du modèle de détection de fraude.

Deux versions qui doivent donner EXACTEMENT les mêmes valeurs :
  - variables_spark()      : calcul par lots avec des fonctions de fenêtre (entraînement) ;
  - EtatDestinataires      : calcul incrémental, transaction par transaction (temps réel).

Soldes : seuls ceux d'AVANT la transaction sont utilisés (connus au moment de décider),
jamais les soldes d'après (newbalance*). Attention : dans PaySim, presque toutes les fraudes
vident le compte de l'émetteur ; les résultats avec les soldes sont donc plus optimistes que
ce qu'on obtiendrait sur des données réelles. VARIABLES_BASE permet de comparer sans soldes.

Pour une transaction du pas s,
l'historique du destinataire ne contient que les transactions des pas strictement
inférieurs à s : celles du même pas ne sont pas visibles.
"""
import math

from pyspark.sql import Window, functions as F
from pyspark.sql.types import (DoubleType, IntegerType, StringType, StructField,
                               StructType)

TYPES_SCORES = ("TRANSFER", "CASH_OUT")      # seuls types où la fraude existe

VARIABLES_BASE = ["heure", "log_montant", "est_transfer", "dest_nb_passe",
                  "dest_moy_passe", "dest_nb_24h", "dest_somme_24h",
                  "dest_nouveau", "ratio_montant"]
VARIABLES_SOLDES = ["solde_orig_log", "ratio_solde_orig", "reste_orig", "solde_dest_log"]
VARIABLES = VARIABLES_BASE + VARIABLES_SOLDES

SCHEMA_CSV = StructType([
    StructField("step", IntegerType()), StructField("type", StringType()),
    StructField("amount", DoubleType()), StructField("nameOrig", StringType()),
    StructField("oldbalanceOrg", DoubleType()), StructField("newbalanceOrig", DoubleType()),
    StructField("nameDest", StringType()), StructField("oldbalanceDest", DoubleType()),
    StructField("newbalanceDest", DoubleType()), StructField("isFraud", IntegerType()),
    StructField("isFlaggedFraud", IntegerType()),
])


def lire_csv(spark, chemin):
    """Lit PaySim, ne garde que TRANSFER et CASH_OUT et les soldes d'avant la transaction."""
    df = spark.read.csv(chemin, header=True, schema=SCHEMA_CSV)
    return (df.filter(F.col("type").isin(*TYPES_SCORES))
              .select("step", "type", "amount", "nameOrig", "nameDest",
                      "oldbalanceOrg", "oldbalanceDest", "isFraud"))


# --------------------------------------------------------------------------- Spark
def variables_spark(df):
    """Ajoute les variables à un DataFrame (step, type, amount, nameDest, soldes d'avant...)."""
    passe = (Window.partitionBy("nameDest").orderBy("step")
             .rangeBetween(Window.unboundedPreceding, -1))
    jour = Window.partitionBy("nameDest").orderBy("step").rangeBetween(-24, -1)
    return (df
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
            .withColumn("solde_orig_log", F.log1p("oldbalanceOrg"))
            .withColumn("ratio_solde_orig",
                        F.when(F.col("oldbalanceOrg") > 0,
                               F.col("amount") / F.col("oldbalanceOrg")).otherwise(-1.0))
            .withColumn("reste_orig", F.col("oldbalanceOrg") - F.col("amount"))
            .withColumn("solde_dest_log", F.log1p("oldbalanceDest"))
            .fillna(0, subset=["dest_moy_passe", "dest_somme_24h", "ratio_montant"]))


# ------------------------------------------------------------------- temps réel
class EtatDestinataires:
    """Historique des destinataires, mis à jour au fil du flux.

    Les transactions doivent arriver dans l'ordre des pas (un seul partition Kafka).
    Les transactions du pas en cours restent « en attente » : elles ne deviennent
    visibles qu'à l'arrivée d'un pas supérieur, comme dans le calcul par fenêtres.
    Cela reste correct si un pas est coupé entre deux micro-lots.
    """

    def __init__(self):
        self.totaux = {}        # destinataire -> [nombre, somme] (pas déjà validés)
        self.recents = {}       # destinataire -> [(pas, montant)] des 24 derniers pas
        self.en_attente = []    # (destinataire, montant) du pas en cours
        self.pas_courant = -1

    # -- chargement de l'historique d'avant le rejeu
    def charger(self, totaux, recents, dernier_pas):
        for dest, nb, somme in totaux:
            self.totaux[dest] = [int(nb), float(somme)]
        for dest, pas, montant in recents:
            self.recents.setdefault(dest, []).append((int(pas), float(montant)))
        self.pas_courant = dernier_pas

    def _valider(self):
        """Rend visibles les transactions du pas courant."""
        pas = self.pas_courant
        for dest, montant in self.en_attente:
            t = self.totaux.setdefault(dest, [0, 0.0])
            t[0] += 1
            t[1] += montant
            liste = [e for e in self.recents.get(dest, ()) if e[0] >= pas - 24]
            liste.append((pas, montant))
            self.recents[dest] = liste
        self.en_attente = []

    def traiter(self, step, type_, montant, dest, solde_orig, solde_dest):
        """Renvoie les variables (dans l'ordre de VARIABLES) puis mémorise la transaction."""
        if step > self.pas_courant:
            self._valider()
            self.pas_courant = step
        nb, somme = self.totaux.get(dest, (0, 0.0))
        moyenne = somme / nb if nb else 0.0
        nb24, somme24 = 0, 0.0
        for pas, m in self.recents.get(dest, ()):
            if step - 24 <= pas <= step - 1:
                nb24 += 1
                somme24 += m
        self.en_attente.append((dest, montant))
        return [float(step % 24), math.log1p(montant),
                1.0 if type_ == "TRANSFER" else 0.0,
                float(nb), moyenne, float(nb24), somme24,
                1.0 if nb == 0 else 0.0,
                montant / moyenne if moyenne > 0 else 0.0,
                math.log1p(solde_orig),
                montant / solde_orig if solde_orig > 0 else -1.0,
                solde_orig - montant,
                math.log1p(solde_dest)]

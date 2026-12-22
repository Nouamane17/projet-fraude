"""Analyse des résultats du temps réel avec Spark SQL.

Lit l'historique Parquet écrit par streaming_scoring.py (toutes les transactions scorées)
et l'interroge en SQL. Une transaction est « signalée » si son niveau est vérifier ou bloquer.
Le champ isFraud (vérité du jeu simulé) ne sert qu'à mesurer, jamais à décider.

  docker compose run --rm --no-deps spark python analyse_sql.py
"""
import os

from pyspark.sql import SparkSession

HIST = os.environ.get("HISTORIQUE_DIR", "/historique")

# colonnes communes à plusieurs requêtes
MESURES = """
    COUNT(*)                                                    AS transactions,
    SUM(isFraud)                                                AS fraudes,
    SUM(CASE WHEN signalee AND isFraud = 1 THEN 1 ELSE 0 END)   AS detectees,
    SUM(CASE WHEN NOT signalee AND isFraud = 1 THEN 1 ELSE 0 END) AS manquees,
    SUM(CASE WHEN signalee AND isFraud = 0 THEN 1 ELSE 0 END)   AS fausses_alertes,
    ROUND(100 * SUM(CASE WHEN signalee AND isFraud = 1 THEN 1 ELSE 0 END)
          / NULLIF(SUM(isFraud), 0), 1)                         AS rappel_pct,
    ROUND(100 * SUM(CASE WHEN signalee AND isFraud = 1 THEN 1 ELSE 0 END)
          / NULLIF(SUM(CASE WHEN signalee THEN 1 ELSE 0 END), 0), 1) AS precision_pct
"""

REQUETES = {
    "Résultat global": f"SELECT {MESURES} FROM scores",
    "Par jour simulé": f"""
        SELECT CAST((step - 1) DIV 24 + 1 AS INT) AS jour, {MESURES}
        FROM scores GROUP BY 1 ORDER BY 1""",
    "Par type de transaction": f"SELECT type, {MESURES} FROM scores GROUP BY type ORDER BY type",
    "Fraudes manquées (30 plus gros montants)": """
        SELECT step, type, ROUND(amount, 2) AS montant,
               ROUND(oldbalanceOrg, 2) AS solde_emetteur_avant,
               ROUND(oldbalanceDest, 2) AS solde_destinataire_avant,
               ROUND(score, 4) AS score
        FROM scores WHERE isFraud = 1 AND NOT signalee
        ORDER BY amount DESC LIMIT 30""",
    "Destinataires les plus visés": """
        SELECT nameDest, COUNT(*) AS alertes, SUM(isFraud) AS fraudes,
               ROUND(SUM(amount), 2) AS montant_signale
        FROM scores WHERE signalee
        GROUP BY nameDest ORDER BY alertes DESC, montant_signale DESC LIMIT 10""",
    "Montants de fraude arrêtés et manqués": """
        SELECT CASE WHEN signalee THEN 'signalée' ELSE 'manquée' END AS fraude,
               COUNT(*) AS nombre, ROUND(SUM(amount), 2) AS montant_total
        FROM scores WHERE isFraud = 1 GROUP BY 1 ORDER BY 1 DESC""",
}


def main():
    spark = (SparkSession.builder.appName("AnalyseSQL").master("local[*]")
             .config("spark.sql.shuffle.partitions", "8").getOrCreate())
    spark.sparkContext.setLogLevel("ERROR")

    (spark.read.parquet(HIST)
     .selectExpr("*", "niveau <> 'accepter' AS signalee")
     .createOrReplaceTempView("scores"))

    for titre, requete in REQUETES.items():
        print(f"\n=== {titre} ===")
        spark.sql(requete).show(50, truncate=False)
    spark.stop()


if __name__ == "__main__":
    main()

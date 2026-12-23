# Détection de fraudes financières en temps réel

Détecter les transactions frauduleuses au fil de leur arrivée avec Spark Structured Streaming,
un modèle Gradient Boosted Trees et PostgreSQL. Les données sont simulées (jeu PaySim).

## Architecture

```
CSV PaySim
   │
producteur_kafka.py ──► Kafka « transactions » ──► streaming_scoring.py (Spark)
                                                     │  variables + modèle + seuils
                                                     ├──► PostgreSQL ──► dashboard.py (Streamlit)
                                                     ├──► Kafka « alertes »
                                                     └──► Parquet ──► analyse_sql.py (Spark SQL)
```

Chaque transaction reçoit un score entre 0 et 1, puis une décision :

| Décision | Condition | Signification |
|---|---|---|
| Accepter | score < 0,03 | la transaction passe |
| Vérifier | de 0,03 à moins de 0,5 | contrôle humain ou authentification renforcée |
| Bloquer | score ≥ 0,5 | transaction refusée |

## Données

PaySim : 6 362 620 transactions simulées, dont 8 213 fraudes, toutes de type `TRANSFER` ou
`CASH_OUT`. Seuls ces deux types sont analysés. Un « pas » représente une heure.

Le fichier `PS_20174392719_1491204439457_log.csv` (environ 490 Mo, disponible sur Kaggle sous
le nom « PaySim ») doit être placé à la racine du projet.

Découpage dans le temps :

| Jeu | Pas | Transactions | Fraudes | Usage |
|---|---|---|---|---|
| Entraînement | 1 à 500 | 2 645 779 | 5 561 | apprendre |
| Validation | 501 à 600 | 81 080 | 1 052 | choisir les réglages et les seuils |
| Test | 601 à 743 | 43 550 | 1 600 | mesurer, puis rejouer en temps réel |

## Variables du modèle

- **Transaction :** heure, montant (logarithme), type.
- **Historique du destinataire :** nombre et moyenne des transactions passées, activité des
  dernières 24 heures, nouveau destinataire, rapport montant / moyenne.
- **Soldes avant la transaction :** solde de l'émetteur, rapport montant / solde, solde restant,
  solde du destinataire.

Les soldes **après** la transaction ne sont jamais utilisés : ils ne sont pas connus au moment
de décider. Les variables sont calculées de la même façon à l'entraînement et en temps réel
(`variables.py`, vérifié par `test_coherence.py`).

## Lancer le projet

Prérequis : Docker Desktop démarré, et un accès à Internet au premier lancement (images,
bibliothèques et connecteur Kafka de Spark). Les commandes s'exécutent dans le dossier du projet.

**1. Construire les images**

```powershell
docker compose build
```

**2. Vérifier les variables (facultatif)**

```powershell
docker compose run --rm --no-deps spark python test_coherence.py
```

**3. Entraîner le modèle** (remplace le modèle enregistré)

```powershell
docker compose run --rm --no-deps spark python modele_final.py
```

**4. Fixer le seuil de blocage à 0,5** (à refaire après chaque entraînement)

```powershell
docker compose run --rm --no-deps spark python regler_seuils.py --verifier 0.03 --bloquer 0.5
```

**5. Démarrer les services**

```powershell
docker compose up -d kafka postgres dashboard
```

**6. Vider les topics Kafka**

```powershell
docker compose run --rm spark python producteur_kafka.py --preparer
```

**7. Lancer la détection** (terminal 1, attendre « En attente des transactions »)

```powershell
docker compose run --rm spark python streaming_scoring.py
```

**8. Envoyer les transactions** (terminal 2, environ 2 min 30)

```powershell
docker compose run --rm spark python producteur_kafka.py
```

Le tableau de bord est sur http://localhost:8501. La détection s'arrête seule après 60 secondes
sans nouvelle transaction.

**9. Analyser les résultats avec Spark SQL**

```powershell
docker compose run --rm --no-deps spark python analyse_sql.py
```

Pour arrêter les services : `docker compose stop`. Ne pas utiliser `docker compose down -v`,
qui efface le modèle et la base.

## Tester sa propre transaction

De préférence après le rejeu. Dans le terminal A, lancer la détection en la laissant active une
heure :

```powershell
docker compose run --rm -e INACTIVITE_S=3600 spark python streaming_scoring.py
```

Dans le terminal B, saisir la transaction (le script pose les questions) :

```powershell
docker compose run --rm spark python envoyer_transaction.py
```

| Exemple (`TRANSFER`) | Montant | Solde avant | Décision obtenue | Score |
|---|---|---|---|---|
| Vider un compte | 500 000 | 500 000 | Bloquée | 0,98 |
| Virement ordinaire | 2 000 | 50 000 | Acceptée | 0,02 |
| Gros virement partiel | 400 000 | 10 000 000 | Acceptée | 0,02 |

Destinataire jamais vu, avec un solde de 0. Le troisième exemple ressemble à la seule fraude
que le modèle rate. PaySim ne contient que 5 vrais vols partiels (3 à l'entraînement, 2 au test,
dont 1 détecté) : le modèle n'a pas assez d'exemples pour apprendre ce type de fraude. Une alerte sur une transaction saisie à la
main est comptée comme « fausse alerte » dans le tableau de bord, faute d'étiquette réelle.

### Règle appliquée avant le modèle

Une transaction saisie à la main dont le montant dépasse le solde de l'émetteur est **refusée
pour solde insuffisant**, sans être envoyée au modèle. La règle ne s'applique pas au rejeu :
beaucoup de transactions normales de PaySim dépassent le solde enregistré.

À l'inverse, vider son compte peut être légitime, alors que le modèle tend à signaler un tel
virement (particularité de PaySim). Un système réel demanderait plus d'informations.

### Depuis le tableau de bord

La détection étant lancée (terminal A ci-dessus), ouvrir http://localhost:8501, remplir
« Tester une transaction » et cliquer sur « Envoyer au modèle ». La décision, le score et des
indices lisibles s'affichent. La colonne « Pourquoi ? » de la liste des alertes donne les mêmes
indices : ce sont des faits observés sur la transaction, pas le calcul exact du modèle.

Après une mise à jour du tableau de bord : `docker compose build dashboard`, puis
`docker compose up -d dashboard`.

## Reprise après panne

Si `streaming_scoring.py` s'arrête (panne, fermeture du terminal), relancer **la même
commande**, sans `--preparer` :

```powershell
docker compose run --rm spark python streaming_scoring.py
```

Il affiche `REPRISE : ... transactions déjà traitées`, reconstruit l'historique des destinataires
à partir des fichiers Parquet et reprend les messages Kafka là où il s'était arrêté.

Une nouvelle exécution (tables et historique effacés) a lieu après `producteur_kafka.py
--preparer`, ou avec `streaming_scoring.py --nouveau`.

Testé en coupant le processus en plein rejeu : 43 550 transactions, aucun doublon, mêmes scores
que sans coupure. Les transactions envoyées pendant l'arrêt ont une latence élevée, ce qui
augmente la latence moyenne affichée.

## Résultats sur le test

| Détecteur | Rappel | Précision | Détectées | Manquées | Fausses alertes |
|---|---|---|---|---|---|
| Modèle sans soldes | 42,8 % | 88,7 % | 684 | 916 | 87 |
| Règle « le montant vide le compte » | 96,4 % | 100 % | 1542 | 58 | 0 |
| **Modèle avec soldes (retenu)** | **99,9 %** | **99,1 %** | **1599** | **1** | **14** |

- *Rappel* : part des fraudes détectées. *Précision* : part des alertes qui sont de vraies fraudes.
- En temps réel : mêmes détections. 1599 blocages (dont 2 à tort) et 14 vérifications
  (dont 2 fraudes). Latence moyenne d'environ 1,3 s sur la machine de développement.
- Le seuil 0,03 vise un rappel d'au moins 99 % sur la validation. Le seuil de blocage 0,5 a été
  choisi à la main après observation des résultats du test : sa répartition est indicative.

### Expérience : vols partiels artificiels

`experience_vols_partiels.py` ajoute à l'entraînement seulement des vols partiels inventés
(10 à 70 % du solde, destinataire jamais vu au solde nul). Le test reste entièrement réel.

| Vols artificiels ajoutés | Détectées | Manquées | Fausses alertes | Vrais vols partiels | Artificiels reconnus |
|---|---|---|---|---|---|
| 0 (modèle retenu) | 1599 | 1 | 14 | 1 sur 2 | 306 sur 1000 |
| 500 | 1599 | 1 | 87 | 2 sur 2 | 782 sur 1000 |
| 2000 | 1595 | 5 | 106 | 2 sur 2 | 777 sur 1000 |

**Modèle retenu inchangé** : aucune fraude de plus au total, pour beaucoup plus de fausses
alertes. La dernière colonne mesure seulement notre propre hypothèse.

## Limites

- **Résultats optimistes.** Dans PaySim, environ 97,6 % des fraudes prennent exactement tout le
  solde de l'émetteur. C'est une particularité du simulateur, qui explique l'essentiel du gain.
  La description du jeu déconseille d'ailleurs les colonnes de soldes. Sur des données réelles,
  les performances seraient très probablement plus faibles.
- **Reprise après panne limitée à une machine.** Le checkpoint et l'historique sont dans un
  volume Docker local. Le redémarrage n'est pas automatique, et les messages du topic « alertes »
  peuvent être envoyés deux fois après une panne.
- **Démonstration, pas production.** Une seule partition Kafka (pour garder l'ordre) et des
  identifiants de base de données d'exemple.

## Fichiers

| Fichier | Rôle |
|---|---|
| `variables.py` | variables du modèle (lots et temps réel) |
| `modele_final.py` | entraînement, comparaison, seuils, sauvegarde |
| `regler_seuils.py` | afficher ou modifier les seuils |
| `test_coherence.py` | mêmes variables à l'entraînement et en temps réel |
| `producteur_kafka.py`, `kafka_outils.py` | envoi des transactions |
| `envoyer_transaction.py` | envoi d'une transaction saisie à la main |
| `streaming_scoring.py` | détection en temps réel |
| `dashboard.py` | tableau de bord et saisie d'une transaction |
| `explications.py` | indices affichés sous « Pourquoi ? » |
| `analyse_sql.py` | analyse Spark SQL |
| `experience_vols_partiels.py` | essai avec des vols partiels artificiels (n'enregistre rien) |
| `diagnostic_rappel.py`, `analyse_fraudes_manquees.py` | étude des fraudes manquées |
| `exploration_paysim.py`, `entrainement_modele.py`, `amelioration_modele.py`, `experience_variables.py` | étapes d'exploration et d'essais (non nécessaires au lancement) |
| `docker-compose.yml`, `docker/` | services et images |

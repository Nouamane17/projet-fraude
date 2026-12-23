"""Tableau de bord de la plateforme de détection de fraude (Streamlit).

Lit les tables « alertes » et « metriques » de PostgreSQL, alimentées par streaming_scoring.py.
Lancement : docker compose up -d dashboard, puis http://localhost:8501
"""
import glob
import os
import time

import pandas as pd
import psycopg2
import streamlit as st

from envoyer_transaction import HIST, attendre_resultat, envoyer
from explications import indices, motif_refus

st.set_page_config(page_title="Détection de fraudes en temps réel", layout="wide")

PG = dict(host=os.environ.get("PG_HOST", "postgres"), port=int(os.environ.get("PG_PORT", "5432")),
          dbname=os.environ.get("PG_DB", "fraude"), user=os.environ.get("PG_USER", "fraude"),
          password=os.environ.get("PG_PASSWORD", "fraude"))


def lire(sql, params=None):
    """Exécute une requête et renvoie un DataFrame."""
    with psycopg2.connect(**PG, connect_timeout=5) as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        colonnes = [d[0] for d in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=colonnes)


@st.cache_data(max_entries=2000, show_spinner=False)
def lire_lot(fichier, date_modification):
    """Un fichier de l'historique ne change plus ; la date distingue deux exécutions."""
    return pd.read_parquet(fichier)


def explications_alertes(identifiants):
    """Indices de chaque alerte, lus dans l'historique du streaming."""
    textes = {}
    for fichier in glob.glob(os.path.join(HIST, "lot_*.parquet")):
        try:
            lot = lire_lot(fichier, os.path.getmtime(fichier))
        except OSError:                       # nouvelle exécution : fichier effacé entre-temps
            continue
        for _, ligne in lot[lot["id"].isin(identifiants)].iterrows():
            textes[ligne["id"]] = ", ".join(indices(ligne))
    return textes


def formulaire():
    """Saisie d'une transaction et affichage de la décision."""
    with st.expander("Tester une transaction", expanded=True):
        with st.form("saisie"):
            c1, c2 = st.columns(2)
            genre = c1.selectbox("Type", ["TRANSFER", "CASH_OUT"])
            dest = c2.text_input("Destinataire", "C123456")
            montant = c1.number_input("Montant", min_value=0.01, value=500000.0, step=1000.0)
            solde = c2.number_input("Solde de l'émetteur avant", min_value=0.0,
                                    value=500000.0, step=1000.0)
            solde_dest = c1.number_input("Solde du destinataire avant", min_value=0.0,
                                         value=0.0, step=1000.0)
            envoye = st.form_submit_button("Envoyer au modèle", type="primary")
        if not envoye:
            st.caption("La détection (streaming_scoring.py) doit tourner. Une transaction saisie "
                       "n'a pas de vraie étiquette : une alerte compte comme « fausse alerte ».")
            return
        refus = motif_refus(montant, solde)
        if refus:
            st.error(f"**REFUSÉE** · {refus}")
            st.caption("Règle bancaire appliquée avant le modèle : la transaction ne lui est pas "
                       "envoyée et ne change pas les compteurs.")
            return
        if not dest.strip():
            st.error("Indiquez un destinataire.")
            return
        try:
            with st.spinner("Envoi et attente de la décision..."):
                identifiant = envoyer(genre, montant, solde, dest.strip(), solde_dest)
                ligne = attendre_resultat(identifiant, 30)
        except Exception as erreur:
            st.error(f"Envoi impossible : {erreur}")
            return
        if ligne is None:
            st.warning("Pas de réponse après 30 s. Vérifiez que streaming_scoring.py tourne : la "
                       "transaction attend dans Kafka et sera traitée à son démarrage. Ne la "
                       "renvoyez pas.")
            return
        affichage, mot = {"accepter": (st.success, "ACCEPTÉE"),
                          "verifier": (st.warning, "À VÉRIFIER"),
                          "bloquer": (st.error, "BLOQUÉE")}[ligne["niveau"]]
        affichage(f"**{mot}** · score {ligne['score']:.4f}")
        st.markdown("**Indices observés :** " + ", ".join(indices(ligne)))
        st.caption("Ces indices aident à lire la transaction ; ils ne détaillent pas le calcul "
                   "du modèle.")


def nombre(x):
    return f"{int(x):,}".replace(",", " ")


def pourcent(x):
    return f"{100 * x:.1f} %".replace(".", ",")


st.title("Détection de fraudes financières en temps réel")
st.caption("Spark Structured Streaming + Gradient Boosted Trees · transactions rejouées depuis "
           "PaySim (données simulées)")

with st.sidebar:
    st.header("Affichage")
    auto = st.toggle("Actualisation automatique", value=True)
    intervalle = st.select_slider("Toutes les (secondes)", options=[2, 5, 10, 30], value=5)
    st.markdown("**Niveaux de décision**")
    st.markdown("- **Accepter** : score sous le seuil « vérifier »\n"
                "- **Vérifier** : contrôle humain ou authentification renforcée\n"
                "- **Bloquer** : transaction refusée")


formulaire()          # hors du bloc actualisé : la saisie n'est pas effacée


@st.fragment(run_every=intervalle if auto else None)
def tableau():
    try:
        lots = lire("""SELECT id_lot, step_max, nb_transactions, nb_verifier, nb_bloquer,
                              fraudes_reelles, fraudes_detectees, latence_moy_s, latence_max_s,
                              duree_lot_s FROM metriques ORDER BY id_lot""")
    except Exception as erreur:
        st.error(f"PostgreSQL injoignable : {erreur}")
        return
    if lots.empty:
        st.info("En attente de données : lancez streaming_scoring.py puis producteur_kafka.py.")
        return

    tx = int(lots["nb_transactions"].sum())
    verifier, bloquer = int(lots["nb_verifier"].sum()), int(lots["nb_bloquer"].sum())
    alertes = verifier + bloquer
    reelles, detectees = int(lots["fraudes_reelles"].sum()), int(lots["fraudes_detectees"].sum())
    fausses = alertes - detectees
    latence = float((lots["latence_moy_s"] * lots["nb_transactions"]).sum() / tx)

    st.subheader("Activité")
    c = st.columns(5)
    c[0].metric("Transactions scorées", nombre(tx))
    c[1].metric("Alertes", nombre(alertes))
    c[1].caption(f"{pourcent(alertes / tx)} des transactions")
    c[2].metric("Blocages", nombre(bloquer))
    c[3].metric("Latence moyenne", f"{latence:.2f} s".replace(".", ","))
    c[4].metric("Latence maximale", f"{lots['latence_max_s'].max():.2f} s".replace(".", ","))

    st.subheader("Performance du modèle")
    st.caption("Calculée avec l'étiquette de fraude du jeu simulé, que le modèle n'utilise jamais.")
    p = st.columns(5)
    p[0].metric("Fraudes réelles", nombre(reelles))
    p[1].metric("Détectées", nombre(detectees))
    if reelles:
        p[1].caption(f"{pourcent(detectees / reelles)} des fraudes réelles")
    p[2].metric("Manquées", nombre(reelles - detectees))
    p[3].metric("Fausses alertes", nombre(fausses))
    p[4].metric("Précision des alertes", pourcent(detectees / alertes) if alertes else "-")

    g1, g2 = st.columns(2)
    with g1:
        st.markdown("**Alertes par lot, selon le niveau**")
        st.bar_chart(lots.set_index("id_lot")[["nb_verifier", "nb_bloquer"]]
                     .rename(columns={"nb_verifier": "Vérifier", "nb_bloquer": "Bloquer"}),
                     color=["#F59E0B", "#DC2626"])
    with g2:
        st.markdown("**Latence de bout en bout par lot (secondes)**")
        st.line_chart(lots.set_index("id_lot")[["latence_moy_s", "latence_max_s"]]
                      .rename(columns={"latence_moy_s": "Moyenne", "latence_max_s": "Maximum"}),
                      color=["#2563EB", "#93C5FD"])
    st.markdown("**Transactions reçues par lot**")
    st.area_chart(lots.set_index("id_lot")[["nb_transactions"]]
                  .rename(columns={"nb_transactions": "Transactions"}))

    st.subheader("Alertes")
    f1, f2 = st.columns(2)
    niveau = f1.segmented_control("Niveau", ["Bloquer", "Vérifier"], selection_mode="multi",
                                  default=["Bloquer", "Vérifier"], key="niveau")
    tri = f2.segmented_control("Tri", ["Plus risquées", "Plus récentes"], default="Plus risquées",
                               key="tri")
    niveaux = [{"Bloquer": "bloquer", "Vérifier": "verifier"}[n] for n in (niveau or [])]
    ordre = "score DESC" if tri != "Plus récentes" else "id DESC"
    if niveaux:
        al = lire(f"""SELECT id, step, type, montant, destinataire, score, niveau, fraude_reelle
                      FROM alertes WHERE niveau = ANY(%s) ORDER BY {ordre} LIMIT 200""", (niveaux,))
        al["pourquoi"] = al["id"].map(explications_alertes(al["id"].tolist()))
        al["niveau"] = al["niveau"].map({"bloquer": "Bloquer", "verifier": "Vérifier"})
        al["fraude_reelle"] = al["fraude_reelle"].map({1: "Oui", 0: "Non"})
        st.dataframe(
            al.rename(columns={"id": "N°", "step": "Heure simulée", "type": "Type",
                               "montant": "Montant", "destinataire": "Destinataire",
                               "score": "Score", "niveau": "Décision",
                               "fraude_reelle": "Vraie fraude", "pourquoi": "Pourquoi ?"}),
            hide_index=True, use_container_width=True, height=360,
            column_order=["Décision", "Montant", "Score", "Pourquoi ?", "Type", "Destinataire",
                          "Heure simulée", "Vraie fraude", "N°"],
            column_config={"Score": st.column_config.ProgressColumn(
                               "Score", min_value=0.0, max_value=1.0, format="%.3f"),
                           "Montant": st.column_config.NumberColumn("Montant", format="%.0f")})
        st.caption("200 alertes au maximum affichées. « Pourquoi ? » liste des indices "
                   "observés, pas le calcul exact du modèle.")
    else:
        st.info("Sélectionnez au moins un niveau.")
    st.caption(f"Dernière actualisation : {time.strftime('%H:%M:%S')} · "
               f"{len(lots)} lots, heure simulée {int(lots['step_max'].max())}")


tableau()

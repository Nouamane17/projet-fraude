"""Indices lisibles sur une transaction scorée, pour aider la personne qui contrôle.

Ce ne sont pas les calculs du modèle : seulement des faits observés sur la transaction.
"""


def motif_refus(montant, solde):
    """Règle bancaire appliquée AVANT le modèle aux transactions saisies à la main.

    Elle n'est pas appliquée au rejeu : dans PaySim, beaucoup de transactions normales
    dépassent le solde enregistré. Renvoie None si la transaction peut être notée.
    """
    if montant > solde:
        m, s = (f"{x:,.2f}".replace(",", " ") for x in (montant, solde))
        return f"solde insuffisant (montant {m}, solde {s})"
    return None


def indices(t):
    """t : ligne de l'historique (amount, soldes d'avant et variables du modèle)."""
    montant, solde = float(t["amount"]), float(t["oldbalanceOrg"])
    faits = []
    if solde <= 0:
        faits.append("émetteur au solde nul")
    elif abs(montant / solde - 1) < 1e-9:
        faits.append("vide le compte")
    elif montant > solde:
        faits.append("montant supérieur au solde")
    else:
        faits.append(f"envoie {100 * montant / solde:.0f} % du solde")
    if t["dest_nb_passe"] == 0:
        faits.append("destinataire jamais vu")
    elif t["ratio_montant"] >= 5:
        faits.append(f"{t['ratio_montant']:.0f} fois la moyenne reçue par le destinataire")
    if float(t["oldbalanceDest"]) == 0:
        faits.append("destinataire au solde nul")
    if t["heure"] <= 6:
        faits.append("entre 0 h et 6 h")
    return faits

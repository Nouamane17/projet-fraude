"""Règle les deux seuils de décision sans réentraîner le modèle.

  python regler_seuils.py                           affiche les seuils actuels
  python regler_seuils.py --verifier 0.5 --bloquer 0.9
  python regler_seuils.py --initiaux                revient aux seuils choisis par modele_final.py

Un score >= seuil « bloquer » bloque la transaction, un score >= seuil « vérifier » la fait
contrôler, sinon elle est acceptée. Les modifications sont prises en compte au prochain
lancement de streaming_scoring.py.
"""
import argparse
import json
import os
import shutil

MODELE_DIR = os.environ.get("MODELE_DIR", "/models")
FICHIER = os.path.join(MODELE_DIR, "seuils.json")
SAUVEGARDE = os.path.join(MODELE_DIR, "seuils_initiaux.json")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--verifier", type=float)
    p.add_argument("--bloquer", type=float)
    p.add_argument("--initiaux", action="store_true")
    a = p.parse_args()

    if not os.path.exists(FICHIER):
        raise SystemExit("seuils.json introuvable : lancez d'abord modele_final.py.")

    if a.initiaux:
        if not os.path.exists(SAUVEGARDE):
            raise SystemExit("Aucune modification n'a été faite : rien à restaurer.")
        shutil.copyfile(SAUVEGARDE, FICHIER)
        print("Seuils initiaux restaurés.")
    elif a.verifier is not None or a.bloquer is not None:
        with open(FICHIER, encoding="utf-8") as f:
            meta = json.load(f)
        if not os.path.exists(SAUVEGARDE):            # on garde les seuils d'origine une seule fois
            shutil.copyfile(FICHIER, SAUVEGARDE)
        verifier = a.verifier if a.verifier is not None else meta["seuil_verifier"]
        bloquer = a.bloquer if a.bloquer is not None else meta["seuil_bloquer"]
        if not 0 < verifier < bloquer <= 1:
            raise SystemExit("Il faut 0 < seuil vérifier < seuil bloquer <= 1.")
        meta["seuil_verifier"], meta["seuil_bloquer"] = verifier, bloquer
        meta["regle_seuil_bloquer"] = "choix manuel après analyse (regler_seuils.py)"
        with open(FICHIER, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
        print("Seuils modifiés.")

    with open(FICHIER, encoding="utf-8") as f:
        meta = json.load(f)
    print(f"Seuil vérifier : {meta['seuil_verifier']}   Seuil bloquer : {meta['seuil_bloquer']}")
    print(f"Origine : {meta.get('regle_seuil_bloquer')}")


if __name__ == "__main__":
    main()

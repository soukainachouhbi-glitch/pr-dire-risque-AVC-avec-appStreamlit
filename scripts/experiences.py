"""Rejoue toutes les expériences du rapport avec les fonctions de src/.

Usage, depuis la racine du projet : python -m scripts.experiences
Produit resultats/*.csv, resultats/resume.json et models/modele_final.joblib.
"""
import json
from pathlib import Path

import pandas as pd

from src import chargement, evaluation, modeles, nettoyage, prediction
from src.config import BORNES_PLAUSIBLES, CODES_MANQUANTS, FICHIER_EXEMPLE, FICHIER_MODELE

RAPPEL_VISE = 0.80


def main():
    sortie = Path("resultats")
    sortie.mkdir(exist_ok=True)
    brut = chargement.lire_csv(Path(FICHIER_EXEMPLE).read_bytes(), ",", CODES_MANQUANTS)
    types = chargement.detecter_types(brut)
    options = {"a_retirer": ["id"], "doublons": True, "types": types, "bornes": BORNES_PLAUSIBLES, "corriger_impossibles": True}
    df, journal = nettoyage.nettoyer(brut, "stroke", options)
    y = chargement.coder_cible(df["stroke"], ["1"])
    X = df.drop(columns="stroke")
    num = [c for c in X if types[c] == "numérique"]
    cat = [c for c in X if types[c] == "catégorielle"]
    X_app, X_test, y_app, y_test, _ = modeles.decouper(X, y, 0.2)

    def pre():
        return modeles.preprocesseur(num, cat)

    defaut, regles, resume = {}, {}, {"journal": journal, "app": len(X_app), "test": len(X_test),
                                      "positifs_app": int(y_app.sum()), "positifs_test": int(y_test.sum())}

    def essai(nom, parametres):
        pipe, cv = modeles.entrainer(modeles.construire(nom, parametres, pre()), X_app, y_app, True)
        return {"pipeline": pipe, "cv": cv, "app": evaluation.evaluer(pipe, X_app, y_app, True)[0],
                "test": evaluation.evaluer(pipe, X_test, y_test, True)[0], "parametres": parametres}

    grilles = []
    for nom in modeles.NOMS:
        print(nom, flush=True)
        defaut[nom] = essai(nom, modeles.PAR_DEFAUT[nom])
        meilleur, moyenne, ecart, tableau = modeles.regler(nom, pre(), X_app, y_app, True)
        tableau.to_csv(sortie / f"grille_{modeles.NOMS.index(nom) + 1}.csv", index=False)
        grilles.append({"modèle": nom, "combinaisons": len(tableau), "meilleur": str(meilleur), "AUC VC": f"{moyenne:.3f} ± {ecart:.3f}"})
        regles[nom] = essai(nom, meilleur)
    pd.DataFrame(grilles).to_csv(sortie / "grilles.csv", index=False)
    evaluation.tableau_comparatif(defaut, True).to_csv(sortie / "comparaison_defaut.csv", index=False)
    evaluation.tableau_comparatif(regles, True).to_csv(sortie / "comparaison_regles.csv", index=False)
    pd.DataFrame([{"modèle": n, "réglage": lib, "AUC app": r["app"]["AUC"], "AUC test": r["test"]["AUC"]}
                  for lib, d in [("défaut", defaut), ("grille", regles)] for n, r in d.items()]).round(3).to_csv(sortie / "surapprentissage.csv", index=False)

    lignes = []
    for nom in modeles.PONDERABLES:
        for libelle, poids in [("standard", None), ("pondéré", "balanced")]:
            r = essai(nom, {**regles[nom]["parametres"], "class_weight": poids})
            lignes.append({"modèle": nom, "entraînement": libelle, "rappel VC": round(r["cv"]["rappel"][0], 3),
                           **{k: round(r["test"][k], 3) for k in ["rappel", "précision", "exactitude", "AUC"]}})
    pd.DataFrame(lignes).to_csv(sortie / "ponderation.csv", index=False)

    for nom in [modeles.ARBRE, modeles.MLP]:
        modeles.diagnostic_complexite(nom, modeles.PAR_DEFAUT[nom] | ({"min_samples_leaf": 1} if nom == modeles.ARBRE else {}),
                                      pre(), X_app, y_app, True).round(3).to_csv(sortie / f"complexite_{modeles.NOMS.index(nom) + 1}.csv", index=False)

    # Choix du modèle final sur la validation croisée, puis du seuil sur les probabilités hors pli.
    final = max(regles, key=lambda n: regles[n]["cv"]["AUC"][0])
    neuf = modeles.construire(final, regles[final]["parametres"], pre())
    hors_pli = modeles.probabilites_hors_pli(neuf, X_app, y_app)
    seuil = modeles.seuil_pour_rappel(y_app, hors_pli, RAPPEL_VISE)
    pipe = regles[final]["pipeline"]
    p_test = pipe.predict_proba(X_test)[:, 1]
    pd.DataFrame([{"seuil": t, **evaluation.metriques_binaires(y_test, p_test, t)} for t in [0.5, 0.2, 0.1, seuil, 0.03, 0.02]]
                 ).round(3).to_csv(sortie / "seuils.csv", index=False)
    evaluation.importance_permutation(pipe, X_test, y_test, True).round(4).to_csv(sortie / "permutation.csv", index=False)
    impurete = evaluation.importance_impurete(pipe)
    if impurete is not None:
        impurete.round(4).to_csv(sortie / "impurete.csv", index=False)
    metriques = evaluation.metriques_binaires(y_test, p_test, seuil)
    paquet = prediction.creer_paquet(pipe, prediction.decrire_colonnes(X_app, types), "stroke", True, ["négatif", "positif"],
                                     seuil, final, metriques)
    Path("models").mkdir(exist_ok=True)
    Path(FICHIER_MODELE).write_bytes(prediction.en_octets(paquet))
    X_test.sample(20, random_state=42).to_csv("data/nouveaux_patients.csv", index=False)
    resume |= {"final": final, "parametres": str(regles[final]["parametres"]), "seuil": seuil,
               "vc_au_seuil": evaluation.metriques_binaires(y_app, hors_pli, seuil), "test_au_seuil": metriques}
    (sortie / "resume.json").write_text(json.dumps(resume, ensure_ascii=False, indent=2, default=float))
    print(json.dumps(resume, ensure_ascii=False, indent=2, default=float))


if __name__ == "__main__":
    main()

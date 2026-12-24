"""Métriques, courbes et importance des variables (partie 5)."""
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.preprocessing import label_binarize

from src.config import GRAINE
from src.modeles import score_reglage


def predire_classe(probabilites, seuil):
    return (np.asarray(probabilites) >= seuil).astype(int)


def metriques_binaires(y, probabilites, seuil=0.5):
    predictions = predire_classe(probabilites, seuil)
    vn, fp, fn, vp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return {
        "exactitude": accuracy_score(y, predictions),
        "précision": precision_score(y, predictions, zero_division=0),
        "rappel": recall_score(y, predictions, zero_division=0),
        "spécificité": vn / (vn + fp) if vn + fp else 0.0,
        "F1": f1_score(y, predictions, zero_division=0),
        "AUC": roc_auc_score(y, probabilites),
        "AP": average_precision_score(y, probabilites),
        "VP": int(vp), "FP": int(fp), "FN": int(fn), "VN": int(vn),
    }


def metriques_multiclasses(y, probabilites, classes):
    predictions = np.asarray(classes, dtype=object)[np.argmax(probabilites, axis=1)]
    y = np.asarray(y, dtype=object)
    return {
        "exactitude": accuracy_score(y, predictions),
        "précision": precision_score(y, predictions, average="macro", zero_division=0),
        "rappel": recall_score(y, predictions, average="macro", zero_division=0),
        "F1": f1_score(y, predictions, average="macro", zero_division=0),
        "AUC": roc_auc_score(y, probabilites, multi_class="ovr", labels=list(classes)),
    }


def evaluer(pipeline, X, y, binaire, seuil=0.5):
    """Renvoie (métriques, matrice de confusion, probabilités)."""
    probabilites = pipeline.predict_proba(X)
    if binaire:
        p = probabilites[:, 1]
        return metriques_binaires(y, p, seuil), confusion_matrix(y, predire_classe(p, seuil), labels=[0, 1]), p
    classes = pipeline.classes_
    predictions = np.asarray(classes, dtype=object)[np.argmax(probabilites, axis=1)]
    matrice = confusion_matrix(np.asarray(y, dtype=object), predictions, labels=list(classes))
    return metriques_multiclasses(y, probabilites, classes), matrice, probabilites


def rapport_par_classe(y, probabilites, classes):
    predictions = np.asarray(classes, dtype=object)[np.argmax(probabilites, axis=1)]
    rapport = classification_report(np.asarray(y, dtype=object), predictions, output_dict=True, zero_division=0)
    lignes = [{"classe": c, "précision": rapport[c]["precision"], "rappel": rapport[c]["recall"],
               "F1": rapport[c]["f1-score"], "effectif": int(rapport[c]["support"])}
              for c in [*map(str, classes), "macro avg"]]
    return pd.DataFrame(lignes).replace("macro avg", "moyenne macro").round(3)


def points_roc(y, probabilites):
    fpr, tpr, _ = roc_curve(y, probabilites)
    return fpr, tpr


def points_roc_multiclasses(y, probabilites, classes):
    """Une courbe par classe : cette classe contre toutes les autres."""
    indicatrices = label_binarize(np.asarray(y, dtype=object).astype(str), classes=[str(c) for c in classes])
    return [(str(c), *points_roc(indicatrices[:, i], probabilites[:, i])) for i, c in enumerate(classes)]


def points_precision_rappel(y, probabilites):
    precision, rappel, _ = precision_recall_curve(y, probabilites)
    return rappel, precision


def tableau_comparatif(resultats, binaire):
    """Scores de test et de validation croisée. resultats : {nom: {"test": ..., "cv": ...}}"""
    colonnes = ["exactitude", "précision", "rappel", "spécificité", "F1", "AUC", "AP"] if binaire else \
        ["exactitude", "précision", "rappel", "F1", "AUC"]
    lignes = []
    for nom, r in resultats.items():
        ligne = {"modèle": nom}
        ligne.update({f"{c} (test)": round(r["test"][c], 3) for c in colonnes})
        ligne.update({f"{c} (VC)": f"{m:.3f} ± {e:.3f}" for c, (m, e) in r["cv"].items()})
        lignes.append(ligne)
    return pd.DataFrame(lignes)


def importance_permutation(pipeline, X, y, binaire, repetitions=10):
    """Baisse du score quand on mélange une variable d'origine."""
    r = permutation_importance(pipeline, X, y, scoring=score_reglage(binaire), n_repeats=repetitions,
                               random_state=GRAINE)
    return pd.DataFrame({"variable": X.columns, "importance": r.importances_mean, "écart-type": r.importances_std}
                        ).sort_values("importance", ascending=False, ignore_index=True)


def importance_impurete(pipeline):
    """Importance fondée sur l'impureté, ou None si le modèle n'est pas à base d'arbres."""
    modele = pipeline.named_steps["modele"]
    if not hasattr(modele, "feature_importances_"):
        return None
    noms = pipeline.named_steps["pretraitement"].get_feature_names_out()
    noms = [n.split("__", 1)[1] for n in noms]
    return pd.DataFrame({"variable": noms, "importance": modele.feature_importances_}
                        ).sort_values("importance", ascending=False, ignore_index=True).head(15)

"""Modèle final enregistré et prédiction pour de nouveaux patients (parties 5.5 et 6)."""
import io

import joblib
import numpy as np
import pandas as pd

from src.chargement import ErreurDonnees
from src.nettoyage import appliquer_types

CLES = {"pipeline", "schema", "cible", "binaire", "classes", "seuil", "nom_modele"}


def decrire_colonnes(X_app, types):
    """Bornes, médianes et modalités observées sur l'apprentissage : elles servent au formulaire."""
    schema = {}
    for col in X_app.columns:
        if types[col] == "numérique":
            s = X_app[col]
            entier = bool((s.dropna() % 1 == 0).all())
            schema[col] = {"type": "numérique", "min": float(s.min()), "max": float(s.max()),
                           "mediane": float(s.median()), "entier": entier}
        else:
            comptes = X_app[col].value_counts()
            schema[col] = {"type": "catégorielle", "modalites": sorted(comptes.index), "mode": comptes.index[0]}
    return schema


def creer_paquet(pipeline, schema, cible, binaire, classes, seuil, nom_modele, metriques=None, minuscules=False):
    """Tout ce qu'il faut pour prédire sans la session d'origine."""
    return {"pipeline": pipeline, "schema": schema, "cible": cible, "binaire": binaire, "classes": list(classes),
            "seuil": float(seuil), "nom_modele": nom_modele, "metriques": metriques or {}, "minuscules": minuscules}


def en_octets(paquet):
    tampon = io.BytesIO()
    joblib.dump(paquet, tampon, compress=3)
    return tampon.getvalue()


def charger_paquet(source):
    """source : chemin ou fichier ouvert. À n'utiliser qu'avec un fichier de confiance."""
    try:
        paquet = joblib.load(source)
    except Exception as erreur:
        raise ErreurDonnees("Ce fichier n'est pas un modèle lisible (.joblib).") from erreur
    if not isinstance(paquet, dict) or not CLES <= set(paquet):
        raise ErreurDonnees("Ce fichier .joblib n'a pas été créé par cette application.")
    return paquet


def preparer(df, paquet):
    """Vérifie les colonnes et applique les mêmes types que lors de l'apprentissage."""
    schema = paquet["schema"]
    absentes = [c for c in schema if c not in df.columns]
    if absentes:
        raise ErreurDonnees("Colonne(s) attendue(s) absente(s) : " + ", ".join(absentes))
    X = appliquer_types(df[list(schema)], {c: d["type"] for c, d in schema.items()})
    if paquet.get("minuscules"):
        for col, d in schema.items():
            if d["type"] == "catégorielle":
                X[col] = X[col].map(lambda v: v.lower() if isinstance(v, str) else v)
    return X


def avertissements(X, paquet):
    """Signale les cellules vides et les valeurs jamais vues pendant l'apprentissage."""
    messages = []
    for col, d in paquet["schema"].items():
        vides = int(X[col].isna().sum())
        if vides:
            messages.append(f"{col} : {vides} valeur(s) vide(s) ou illisible(s), complétée(s) par le prétraitement.")
        presentes = X[col].dropna()
        if d["type"] == "numérique":
            dehors = int(((presentes < d["min"]) | (presentes > d["max"])).sum())
            if dehors:
                messages.append(f"{col} : {dehors} valeur(s) hors de l'intervalle observé "
                                f"[{d['min']:g} ; {d['max']:g}], prédiction moins fiable.")
        else:
            inconnues = sorted(set(presentes) - set(d["modalites"]))
            if inconnues:
                messages.append(f"{col} : modalité(s) inconnue(s) {', '.join(inconnues)}, ignorée(s) par le modèle.")
    return messages


def predire(df, paquet):
    """Renvoie (prédictions, probabilités) ; en multiclasse, une colonne de probabilité par classe."""
    probabilites = paquet["pipeline"].predict_proba(preparer(df, paquet))
    if paquet["binaire"]:
        p = probabilites[:, 1]
        return np.where(p >= paquet["seuil"], "POSITIF", "NÉGATIF"), p
    classes = np.asarray(paquet["pipeline"].classes_, dtype=object)
    return classes[np.argmax(probabilites, axis=1)], probabilites


def predire_lot(df, paquet):
    """Ajoute au fichier les colonnes « prédiction » et « probabilité »."""
    predictions, p = predire(df, paquet)
    resultat = df.copy()
    resultat["prédiction"] = predictions
    resultat["probabilité"] = np.round(p if paquet["binaire"] else p.max(axis=1), 4)
    return resultat

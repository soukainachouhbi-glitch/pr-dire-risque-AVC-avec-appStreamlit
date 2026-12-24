"""Diagnostic de qualité et nettoyage (partie 3).

Règle suivie partout :
- ce qui n'estime aucun paramètre (doublons, colonnes retirées, types, codes)
  se fait ici, avant le découpage ;
- ce qui estime un paramètre (médiane, moyenne, écart-type, liste des modalités)
  se fait dans le Pipeline de src/modeles.py, ajusté sur l'apprentissage seulement.
"""
import pandas as pd

from src.chargement import en_modalites, est_numerique


# ---------- Diagnostic ----------

def valeurs_manquantes(df):
    nb = df.isna().sum()
    tableau = pd.DataFrame({"variable": nb.index, "manquantes": nb.values,
                            "pourcentage": (100 * nb / len(df)).round(1).values})
    return tableau.sort_values("manquantes", ascending=False, ignore_index=True)


def bornes_iqr(serie):
    q1, q3 = serie.quantile(0.25), serie.quantile(0.75)
    ecart = q3 - q1
    return q1 - 1.5 * ecart, q3 + 1.5 * ecart


def valeurs_aberrantes(df, colonnes):
    lignes = []
    for col in colonnes:
        serie = pd.to_numeric(df[col], errors="coerce")
        bas, haut = bornes_iqr(serie)
        nb = int(((serie < bas) | (serie > haut)).sum())
        lignes.append({"variable": col, "borne basse": round(bas, 2), "borne haute": round(haut, 2),
                       "aberrantes": nb, "pourcentage": round(100 * nb / len(df), 1)})
    return pd.DataFrame(lignes)


def masque_impossible(serie, bornes):
    valeurs = pd.to_numeric(serie, errors="coerce")
    return (valeurs < bornes[0]) | (valeurs > bornes[1])


def valeurs_impossibles(df, bornes):
    lignes = []
    for col, (mini, maxi) in bornes.items():
        if col in df.columns:
            lignes.append({"variable": col, "minimum plausible": mini, "maximum plausible": maxi,
                           "minimum observé": pd.to_numeric(df[col], errors="coerce").min(),
                           "maximum observé": pd.to_numeric(df[col], errors="coerce").max(),
                           "impossibles": int(masque_impossible(df[col], (mini, maxi)).sum())})
    return pd.DataFrame(lignes)


def incoherences_format(df):
    """Espaces parasites, casse variable, nombres stockés comme du texte."""
    lignes = []
    for col in df.columns:
        if est_numerique(df[col]):
            continue
        textes = df[col].dropna().astype(str)
        if textes.empty:
            continue
        propres = textes.str.strip()
        espaces = int((textes != propres).sum())
        if espaces:
            lignes.append({"variable": col, "problème": "espaces ou tabulations parasites", "lignes": espaces})
        if propres.str.lower().nunique() < propres.nunique():
            lignes.append({"variable": col, "problème": "même modalité écrite avec des casses différentes",
                           "lignes": int((propres != propres.str.lower()).sum())})
        nombres = pd.to_numeric(propres, errors="coerce")
        if nombres.notna().mean() > 0.8:
            lignes.append({"variable": col, "problème": "nombres enregistrés comme du texte",
                           "lignes": int(nombres.notna().sum())})
    return pd.DataFrame(lignes, columns=["variable", "problème", "lignes"])


# ---------- Traitements sans paramètre estimé ----------

def appliquer_types(df, types):
    """Convertit chaque colonne selon le type choisi (nombre illisible -> manquant)."""
    resultat = df.copy()
    for col, genre in types.items():
        if col not in resultat.columns:
            continue
        if genre == "numérique":
            resultat[col] = pd.to_numeric(resultat[col], errors="coerce").astype(float)
        else:
            resultat[col] = en_modalites(resultat[col])
    return resultat


def nettoyer(df, cible, options):
    """Applique les traitements choisis et renvoie (jeu nettoyé, journal).

    options : a_retirer, doublons, types, minuscules, bornes, corriger_impossibles
    """
    journal = []
    resultat = df.drop(columns=[c for c in options["a_retirer"] if c in df.columns])
    if options["a_retirer"]:
        journal.append("Colonnes retirées : " + ", ".join(options["a_retirer"]))

    types = {c: t for c, t in options["types"].items() if c != cible}
    resultat = appliquer_types(resultat, types)
    if options.get("minuscules"):
        for col, genre in types.items():
            if genre == "catégorielle" and col in resultat.columns:
                resultat[col] = resultat[col].map(lambda v: v.lower() if isinstance(v, str) else v)
        journal.append("Modalités mises en minuscules")

    if options.get("corriger_impossibles"):
        for col, bornes in options["bornes"].items():
            if types.get(col) == "numérique" and col in resultat.columns:
                masque = masque_impossible(resultat[col], bornes)
                resultat[col] = resultat[col].mask(masque)
                if masque.sum():
                    journal.append(f"{int(masque.sum())} valeur(s) impossible(s) de {col} remplacée(s) par « manquant »")

    sans_cible = int(resultat[cible].isna().sum())
    if sans_cible:
        resultat = resultat[resultat[cible].notna()]
        journal.append(f"{sans_cible} ligne(s) sans valeur de la cible supprimée(s)")

    if options.get("doublons"):
        avant = len(resultat)
        resultat = resultat.drop_duplicates()
        journal.append(f"{avant - len(resultat)} doublon(s) supprimé(s)")
    return resultat.reset_index(drop=True), journal

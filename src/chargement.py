"""Lecture du fichier CSV et description des variables (partie 1)."""
import io

import pandas as pd

from src.config import MAX_MODALITES


class ErreurDonnees(Exception):
    """Erreur prévue, dont le message est affiché tel quel à l'utilisateur."""


def lire_csv(contenu, separateur=",", codes_manquants=(), entete=True):
    """Transforme les octets d'un CSV en DataFrame, ou lève ErreurDonnees."""
    if not contenu:
        raise ErreurDonnees("Le fichier est vide.")
    try:
        texte = contenu.decode("utf-8-sig")
    except UnicodeDecodeError:
        texte = contenu.decode("latin-1")
    if "\x00" in texte:
        raise ErreurDonnees("Ce fichier n'est pas un fichier CSV (contenu binaire).")
    try:
        df = pd.read_csv(
            io.StringIO(texte),
            sep=None if separateur == "auto" else separateur,
            engine="python",
            na_values=list(codes_manquants),
            keep_default_na=False,  # seuls les codes choisis (et la cellule vide) comptent
            skipinitialspace=True,
            header=0 if entete else None,
        )
    except Exception as erreur:
        raise ErreurDonnees(f"Fichier illisible avec ces réglages ({erreur}).") from erreur
    if df.empty:
        raise ErreurDonnees("Le fichier ne contient aucune ligne de données.")
    if entete:
        df.columns = [str(c).strip() for c in df.columns]
    else:
        df.columns = [f"col_{i + 1}" for i in range(df.shape[1])]
    # keep_default_na=False laisse les cellules vides des colonnes de texte à "".
    return df.replace("", pd.NA).infer_objects()


def est_numerique(serie):
    return pd.api.types.is_numeric_dtype(serie) and not pd.api.types.is_bool_dtype(serie)


def detecter_types(df):
    """Propose « numérique » ou « catégorielle » pour chaque colonne.

    Un entier qui prend très peu de valeurs (0/1, codes 1 à 4) est une catégorie.
    """
    types = {}
    for col in df.columns:
        peu_de_valeurs = df[col].nunique() <= MAX_MODALITES
        numerique = est_numerique(df[col]) and not peu_de_valeurs
        types[col] = "numérique" if numerique else "catégorielle"
    return types


def tableau_types(df, types):
    return pd.DataFrame({
        "variable": df.columns,
        "type": [types[c] for c in df.columns],
        "type pandas": [str(df[c].dtype) for c in df.columns],
        "valeurs distinctes": [df[c].nunique() for c in df.columns],
        "manquantes": [int(df[c].isna().sum()) for c in df.columns],
    })


def en_modalites(serie):
    """Écrit les modalités sous forme de texte : 1 et 1.0 donnent tous deux « 1 »."""
    def convertir(valeur):
        if pd.isna(valeur):
            return None
        if isinstance(valeur, float) and valeur.is_integer():
            valeur = int(valeur)
        return str(valeur).strip()
    return pd.Series([convertir(v) for v in serie], index=serie.index, name=serie.name, dtype=object)


def coder_cible(serie, positives=None):
    """Renvoie la cible prête pour l'apprentissage et la liste des classes affichées.

    Binaire (positives donné) : 1 pour les modalités positives, 0 sinon.
    Multiclasse (positives vide) : le nom de la classe.
    """
    modalites = en_modalites(serie)
    if positives:
        return modalites.isin(positives).astype(int)
    return modalites


def repartition(cible):
    effectifs = cible.value_counts().sort_index()
    return pd.DataFrame({
        "classe": effectifs.index.astype(str),
        "effectif": effectifs.values,
        "pourcentage": (100 * effectifs / effectifs.sum()).round(1).values,
    })

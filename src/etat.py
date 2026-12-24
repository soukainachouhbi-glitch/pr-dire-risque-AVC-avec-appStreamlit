"""État partagé entre les pages (st.session_state).

Les réglages des widgets ont une clé qui commence par « p_ ». Streamlit oublie
la valeur d'un widget quand on change de page ; app.py les réécrit à chaque
exécution pour les conserver.
"""
from pathlib import Path

import streamlit as st

from src import chargement, modeles, nettoyage
from src.config import (AVERTISSEMENT, BORNES_PLAUSIBLES, CIBLES_CONNUES, CODES_MANQUANTS, COLONNES_A_RETIRER,
                        FICHIER_EXEMPLE)

RACINE = Path(__file__).resolve().parent.parent
AUCUN = "(aucune)"


@st.cache_data(show_spinner="Lecture du fichier…")
def lire(contenu, separateur, codes, entete):
    return chargement.lire_csv(contenu, separateur, codes, entete)


@st.cache_data
def contenu_exemple():
    return (RACINE / FICHIER_EXEMPLE).read_bytes()


def garder_reglages():
    for cle in list(st.session_state):
        if cle.startswith("p_"):
            st.session_state[cle] = st.session_state[cle]


def enregistrer_jeu(df, nom):
    """Mémorise un nouveau jeu et remet tous les réglages à leur valeur proposée."""
    for cle in list(st.session_state):
        if cle.startswith("p_") or cle in ("modeles", "signature", "paquet"):
            del st.session_state[cle]
    s = st.session_state
    s.df, s.nom_jeu = df, nom
    colonnes = list(df.columns)
    s.p_cible = next((c for c in CIBLES_CONNUES if c in colonnes), colonnes[-1])
    proposer_positives()
    types = chargement.detecter_types(df)
    s.p_categorielles = [c for c in colonnes if types[c] == "catégorielle" and c != s.p_cible]
    s.p_a_retirer = [c for c in COLONNES_A_RETIRER if c in colonnes and c != s.p_cible]
    s.p_doublons, s.p_impossibles, s.p_minuscules = True, True, False
    s.p_imputation, s.p_normaliser = "médiane", True
    s.p_test, s.p_groupe, s.p_suffixe = 20, AUCUN, False
    s.bornes = {c: b for c, b in BORNES_PLAUSIBLES.items() if c in colonnes}


def proposer_positives():
    """Binaire : la modalité la plus rare est proposée comme positive (0 = sain si présent)."""
    s = st.session_state
    comptes = chargement.en_modalites(s.df[s.p_cible]).value_counts()
    modalites = sorted(comptes.index)
    if len(modalites) == 2:
        s.p_mode = "binaire"
        s.p_positives = ["1"] if modalites == ["0", "1"] else [comptes.index[-1]]
    elif modalites[:1] == ["0"] and len(modalites) <= 6:
        s.p_mode = "binaire"  # par exemple Cleveland : 0 = sain, 1 à 4 = malade
        s.p_positives = modalites[1:]
    else:
        s.p_mode, s.p_positives = "multiclasse", []


def exiger_donnees():
    if "df" not in st.session_state:
        st.info("Commencez par charger un jeu de données.")
        st.page_link("pages/1_Donnees.py", label="Aller à la page Données")
        st.stop()


def types_choisis():
    s = st.session_state
    return {c: "catégorielle" if c in s.p_categorielles else "numérique" for c in s.df.columns}


def positives():
    return st.session_state.p_positives if st.session_state.p_mode == "binaire" else None


def classe_affichee(df):
    """Classe de chaque ligne, telle qu'elle est définie à la page Données."""
    s = st.session_state
    y = chargement.coder_cible(df[s.p_cible], positives())
    return y.map({0: "négatif", 1: "positif"}) if s.p_mode == "binaire" else y


def jeu_nettoye():
    s = st.session_state
    options = {"a_retirer": s.p_a_retirer, "doublons": s.p_doublons, "types": types_choisis(),
               "minuscules": s.p_minuscules, "bornes": s.bornes, "corriger_impossibles": s.p_impossibles}
    return nettoyage.nettoyer(s.df, s.p_cible, options)


def signature():
    """Empreinte de tout ce qui rend un modèle périmé quand on le modifie."""
    s = st.session_state
    return repr([s.nom_jeu, s.df.shape, s.p_cible, s.p_mode, sorted(s.p_positives), sorted(s.p_categorielles),
                 sorted(s.p_a_retirer), s.p_doublons, s.p_impossibles, s.p_minuscules, s.p_imputation,
                 s.p_normaliser, s.p_test, s.p_groupe, s.p_suffixe, sorted(s.bornes.items())])


def contexte():
    """Découpage et prétraitement courants ; lève ErreurDonnees si le jeu ne s'y prête pas."""
    s = st.session_state
    df, _ = jeu_nettoye()
    binaire = s.p_mode == "binaire"
    if binaire and not s.p_positives:
        raise chargement.ErreurDonnees("Choisissez au moins une modalité positive à la page Données.")
    y = chargement.coder_cible(df[s.p_cible], positives())
    groupes = None
    if s.p_groupe != AUCUN:
        if s.p_groupe not in df.columns:
            raise chargement.ErreurDonnees("La colonne qui identifie la personne a été retirée à la page Nettoyage.")
        groupes = df[s.p_groupe].astype(str)
        if s.p_suffixe:
            groupes = groupes.str.rsplit("_", n=1).str[0]
    X = df.drop(columns=[c for c in (s.p_cible, s.p_groupe) if c in df.columns])
    if X.shape[1] == 0:
        raise chargement.ErreurDonnees("Il ne reste aucune variable explicative.")
    types = types_choisis()
    numeriques = [c for c in X.columns if types[c] == "numérique"]
    categorielles = [c for c in X.columns if types[c] == "catégorielle"]
    X_app, X_test, y_app, y_test, g_app = modeles.decouper(X, y, s.p_test / 100, groupes)

    def pretraitement():
        strategie = {"médiane": "median", "moyenne": "mean"}[s.p_imputation]
        return modeles.preprocesseur(numeriques, categorielles, strategie, s.p_normaliser)

    return {"X_app": X_app, "X_test": X_test, "y_app": y_app, "y_test": y_test, "groupes": g_app,
            "binaire": binaire, "types": types, "pretraitement": pretraitement,
            "classes": ["négatif", "positif"] if binaire else sorted(y.unique())}


def contexte_ou_message():
    try:
        return contexte()
    except chargement.ErreurDonnees as erreur:
        st.error(str(erreur))
        st.stop()


def modeles_entraines():
    """Modèles de la session, vidés si les données ou le nettoyage ont changé depuis."""
    s = st.session_state
    if s.get("signature") != signature():
        if s.get("modeles"):
            st.warning("Les données ou leur traitement ont changé : les modèles précédents ont été effacés.")
        s.modeles, s.signature = {}, signature()
    return s.modeles


def desequilibre(y):
    return y.value_counts(normalize=True).min() < 0.2


def bandeau():
    st.caption(f"⚕️ {AVERTISSEMENT}")


def separateurs():
    return {"virgule ,": ",", "point-virgule ;": ";", "tabulation": "\t", "détection automatique": "auto"}


def codes_proposes():
    return CODES_MANQUANTS


def garder_option(cle, options, defaut=0):
    """Évite une erreur quand la valeur mémorisée n'existe plus dans la liste."""
    if st.session_state.get(cle) not in options:
        st.session_state[cle] = options[min(defaut, len(options) - 1)]

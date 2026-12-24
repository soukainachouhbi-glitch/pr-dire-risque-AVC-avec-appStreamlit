"""Partie 1 : chargement des données et choix de la cible."""
import streamlit as st

from src import chargement, etat, visualisation

st.title("Données")

# ---------- 1.1 Chargement ----------
source = st.radio("Source", ["Jeu d'exemple (AVC)", "Charger un fichier CSV"], horizontal=True)
c1, c2, c3 = st.columns([1, 2, 1])
separateur = c1.selectbox("Séparateur", list(etat.separateurs()))
codes = c2.multiselect("Codes de valeurs manquantes", etat.codes_proposes(), default=etat.codes_proposes(),
                       accept_new_options=True, help="Une cellule vide est toujours lue comme manquante.")
entete = c3.checkbox("Noms en première ligne", value=True)

fichier = None
if source == "Charger un fichier CSV":
    fichier = st.file_uploader("Fichier CSV", type=["csv", "txt", "data"])

if st.button("Charger les données", type="primary"):
    try:
        if source == "Charger un fichier CSV":
            if fichier is None:
                raise chargement.ErreurDonnees("Choisissez d'abord un fichier.")
            contenu, nom = fichier.getvalue(), fichier.name
        else:
            contenu, nom = etat.contenu_exemple(), "healthcare-dataset-stroke-data.csv"
        df = etat.lire(contenu, etat.separateurs()[separateur], tuple(codes), entete)
        if df.shape[1] < 2:
            raise chargement.ErreurDonnees("Une seule colonne a été lue : vérifiez le séparateur.")
        etat.enregistrer_jeu(df, nom)
        st.rerun()
    except chargement.ErreurDonnees as erreur:
        st.error(str(erreur))

if "df" not in st.session_state:
    st.info("Choisissez une source, puis cliquez sur « Charger les données ».")
    st.stop()

df = st.session_state.df
st.subheader(st.session_state.nom_jeu)
a, b, c = st.columns(3)
a.metric("Lignes", f"{df.shape[0]}")
b.metric("Colonnes", f"{df.shape[1]}")
c.metric("Cellules manquantes", f"{int(df.isna().sum().sum())}")

onglets = st.tabs(["Premières lignes", "Types des variables", "Résumé statistique"])
onglets[0].dataframe(df.head(10), width="stretch", hide_index=True)
onglets[1].dataframe(chargement.tableau_types(df, etat.types_choisis()), width="stretch", hide_index=True)
onglets[1].caption("Le type peut être corrigé à la page Nettoyage.")
numeriques = df.select_dtypes("number")
if not numeriques.empty:
    onglets[2].dataframe(numeriques.describe().T.round(2), width="stretch")
textes = df.select_dtypes(exclude="number")
if not textes.empty:
    onglets[2].dataframe(textes.astype(object).describe().T.astype(str), width="stretch")

# ---------- 1.2 Cible ----------
st.subheader("Variable cible")
c1, c2, c3 = st.columns(3)
c1.selectbox("Cible", list(df.columns), key="p_cible", on_change=etat.proposer_positives)
cible = st.session_state.p_cible
modalites = sorted(chargement.en_modalites(df[cible]).dropna().unique())
if len(modalites) < 2 or len(modalites) > 20:
    st.error(f"« {cible} » a {len(modalites)} valeur(s) distincte(s) : elle ne peut pas servir de cible de classification.")
    st.stop()
c2.radio("Problème", ["binaire", "multiclasse"], key="p_mode", horizontal=True)
if st.session_state.p_mode == "binaire":
    st.session_state.p_positives = [m for m in st.session_state.p_positives if m in modalites]
    c3.multiselect("Classe positive", modalites, key="p_positives",
                   help="Plusieurs modalités peuvent être regroupées (par exemple 1 à 4 pour Cleveland).")
    if not 0 < len(st.session_state.p_positives) < len(modalites):
        st.warning("Choisissez au moins une modalité positive, et laissez-en au moins une négative.")
        st.stop()

classe = etat.classe_affichee(df[df[cible].notna()])
tableau = chargement.repartition(classe)
g, d = st.columns([2, 1])
g.plotly_chart(visualisation.barres_classes(tableau), width="stretch")
d.dataframe(tableau, width="stretch", hide_index=True)
if etat.desequilibre(classe):
    st.warning("Classes déséquilibrées : l'exactitude sera trompeuse, regardez plutôt le rappel, l'AUC et la courbe précision-rappel.")

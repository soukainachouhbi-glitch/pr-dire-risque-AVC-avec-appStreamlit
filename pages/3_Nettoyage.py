"""Partie 3 : diagnostic de qualité et traitements."""
import pandas as pd
import streamlit as st

from src import etat, nettoyage

st.title("Nettoyage et prétraitement")
etat.exiger_donnees()
s = st.session_state
df = s.df
variables = [c for c in df.columns if c != s.p_cible]
types = etat.types_choisis()

# ---------- 3.1 Diagnostic ----------
st.subheader("Diagnostic de qualité")
sans_id = df.drop(columns=[c for c in s.p_a_retirer if c in df.columns])
a, b, c = st.columns(3)
a.metric("Cellules manquantes", int(df.isna().sum().sum()))
b.metric("Lignes en double", int(df.duplicated().sum()))
c.metric("Doublons sans les colonnes retirées", int(sans_id.duplicated().sum()))

onglets = st.tabs(["Valeurs manquantes", "Valeurs aberrantes", "Valeurs impossibles", "Formats"])
onglets[0].dataframe(nettoyage.valeurs_manquantes(df), width="stretch", hide_index=True)
numeriques = [c for c in variables if types[c] == "numérique" and c not in s.p_a_retirer]
if numeriques:
    onglets[1].dataframe(nettoyage.valeurs_aberrantes(df, numeriques), width="stretch", hide_index=True)
onglets[1].caption("Règle de l'écart interquartile : hors de [Q1 − 1,5 EIQ ; Q3 + 1,5 EIQ]. Une valeur aberrante est rare, "
                   "pas forcément fausse : elle est signalée mais jamais supprimée automatiquement.")
with onglets[2]:
    impossibles = nettoyage.valeurs_impossibles(df, s.bornes)
    if not impossibles.empty:
        st.dataframe(impossibles, width="stretch", hide_index=True)
    if numeriques:
        c1, c2, c3, c4 = st.columns([2, 1, 1, 1], vertical_alignment="bottom")
        col = c1.selectbox("Ajouter ou modifier une borne", numeriques)
        mini = c2.number_input("Minimum plausible", value=float(s.bornes.get(col, (0, 0))[0]), key=f"mini_{col}")
        maxi = c3.number_input("Maximum plausible", value=float(s.bornes.get(col, (0, 1000))[1]), key=f"maxi_{col}")
        if c4.button("Enregistrer la borne"):
            if mini < maxi:
                s.bornes = {**s.bornes, col: (mini, maxi)}
                st.rerun()
            st.error("Le minimum doit être inférieur au maximum.")
formats = nettoyage.incoherences_format(df)
if formats.empty:
    onglets[3].success("Aucune incohérence de format détectée.")
else:
    onglets[3].dataframe(formats, width="stretch", hide_index=True)

# ---------- 3.2 Traitements ----------
st.subheader("Traitements")
g, d = st.columns(2)
with g:
    st.markdown("**Avant le découpage** (aucun paramètre estimé)")
    st.multiselect("Colonnes à retirer", variables, key="p_a_retirer",
                   help="Identifiant, variable de fuite, colonne presque vide.")
    st.multiselect("Variables catégorielles (les autres sont converties en nombres)", variables, key="p_categorielles")
    st.checkbox("Supprimer les doublons", key="p_doublons")
    st.checkbox("Remplacer les valeurs impossibles par « manquant »", key="p_impossibles")
    st.checkbox("Mettre les modalités en minuscules", key="p_minuscules")
with d:
    st.markdown("**Dans le Pipeline** (ajusté sur l'apprentissage seulement)")
    st.radio("Imputation des variables numériques", ["médiane", "moyenne"], key="p_imputation", horizontal=True)
    st.checkbox("Normaliser les variables numériques", key="p_normaliser",
                help="Nécessaire pour le perceptron multicouche, sans effet sur les arbres.")
    st.markdown("- variables catégorielles : modalité la plus fréquente, puis encodage one-hot\n"
                "- ces traitements sont appliqués à la page Modélisation, après le découpage")

propre, journal = etat.jeu_nettoye()
for ligne in journal:
    st.markdown(f"- {ligne}")

avant, apres, transforme = st.tabs(["Avant", "Après nettoyage", "Après prétraitement (aperçu)"])
avant.caption(f"{df.shape[0]} lignes × {df.shape[1]} colonnes, {int(df.isna().sum().sum())} cellules manquantes")
avant.dataframe(df.head(50), width="stretch", hide_index=True)
apres.caption(f"{propre.shape[0]} lignes × {propre.shape[1]} colonnes, {int(propre.isna().sum().sum())} cellules manquantes, "
              "qui seront imputées dans le Pipeline")
apres.dataframe(propre.head(50), width="stretch", hide_index=True)
with transforme:
    ctx = etat.contexte_ou_message()
    pre = ctx["pretraitement"]()
    matrice = pre.fit_transform(ctx["X_app"])
    noms = [n.split("__", 1)[1] for n in pre.get_feature_names_out()]
    st.caption(f"Jeu d'apprentissage après imputation, encodage et normalisation : {matrice.shape[0]} lignes × "
               f"{matrice.shape[1]} colonnes. Les paramètres viennent de ces seules lignes.")
    st.dataframe(pd.DataFrame(matrice[:50], columns=noms).round(3), width="stretch", hide_index=True)

st.download_button("Télécharger le jeu nettoyé", propre.to_csv(index=False).encode("utf-8"),
                   "jeu_nettoye.csv", "text/csv")

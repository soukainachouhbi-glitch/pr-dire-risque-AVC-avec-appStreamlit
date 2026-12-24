"""Partie 2 : exploration et visualisation."""
import streamlit as st

from src import etat, nettoyage, visualisation

st.title("Visualisation")
etat.exiger_donnees()
s = st.session_state

# Les graphiques portent sur les données chargées, avec les types choisis, avant imputation.
types = {c: t for c, t in etat.types_choisis().items() if c != s.p_cible}
df = nettoyage.appliquer_types(s.df[s.df[s.p_cible].notna()], types)
classe = etat.classe_affichee(df)
numeriques = [c for c, t in types.items() if t == "numérique" and c not in s.p_a_retirer]
categorielles = [c for c, t in types.items() if t == "catégorielle" and c not in s.p_a_retirer]

onglets = st.tabs(["Variables numériques", "Variables catégorielles", "Relations entre variables"])

with onglets[0]:
    if numeriques:
        etat.garder_option("p_v_num", numeriques)
        colonne = st.selectbox("Variable numérique", numeriques, key="p_v_num")
        pct = st.toggle("Histogramme en % de chaque classe", value=True,
                        help="Utile quand une classe est beaucoup plus rare que l'autre.")
        g, d = st.columns(2)
        g.plotly_chart(visualisation.histogramme(df, colonne, classe, pct), width="stretch")
        d.plotly_chart(visualisation.boite(df, colonne, classe), width="stretch")
        st.dataframe(df.groupby(classe.rename("classe"))[colonne].describe().round(2), width="stretch")
    else:
        st.info("Aucune variable numérique.")

with onglets[1]:
    if categorielles:
        etat.garder_option("p_v_cat", categorielles)
        colonne = st.selectbox("Variable catégorielle", categorielles, key="p_v_cat")
        if df[colonne].nunique() > 30:
            st.warning("Cette variable a plus de 30 modalités : est-ce un identifiant ou un nombre mal lu ?")
        else:
            g, d = st.columns(2)
            g.plotly_chart(visualisation.barres_modalites(df, colonne, classe), width="stretch")
            d.plotly_chart(visualisation.barres_modalites(df, colonne, classe, True), width="stretch")
    else:
        st.info("Aucune variable catégorielle.")

with onglets[2]:
    # Les variables codées 0/1 et la cible binaire ont aussi leur place dans la matrice.
    codees = [c for c in categorielles if etat.chargement.est_numerique(s.df[c])]
    matrice = df[numeriques + codees].copy()
    if s.p_mode == "binaire":
        matrice[s.p_cible] = (classe == "positif").astype(int)
    if matrice.shape[1] >= 2:
        st.plotly_chart(visualisation.correlations(matrice, list(matrice.columns)), width="stretch")
    if len(numeriques) >= 2:
        etat.garder_option("p_nx", numeriques, 0)
        etat.garder_option("p_ny", numeriques, 1)
        c1, c2 = st.columns(2)
        x = c1.selectbox("Axe horizontal", numeriques, key="p_nx")
        y = c2.selectbox("Axe vertical", numeriques, key="p_ny")
        st.plotly_chart(visualisation.nuage(df, x, y, classe), width="stretch")

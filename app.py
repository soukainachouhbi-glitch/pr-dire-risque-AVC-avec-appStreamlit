"""Point d'entrée : streamlit run app.py"""
import streamlit as st

from src import etat

st.set_page_config(page_title="Apprentissage supervisé en santé", page_icon="🩺", layout="wide")
etat.garder_reglages()

page = st.navigation([
    st.Page("pages/1_Donnees.py", title="1. Données", icon=":material/upload_file:", default=True),
    st.Page("pages/2_Visualisation.py", title="2. Visualisation", icon=":material/bar_chart:"),
    st.Page("pages/3_Nettoyage.py", title="3. Nettoyage", icon=":material/cleaning_services:"),
    st.Page("pages/4_Modelisation.py", title="4. Modélisation", icon=":material/model_training:"),
    st.Page("pages/5_Evaluation.py", title="5. Évaluation", icon=":material/analytics:"),
    st.Page("pages/6_Prediction.py", title="6. Prédiction", icon=":material/stethoscope:"),
])

with st.sidebar:
    st.markdown("**Apprentissage supervisé en santé**")
    if "nom_jeu" in st.session_state:
        st.caption(f"Jeu : {st.session_state.nom_jeu}")
    if st.session_state.get("paquet"):
        st.caption(f"Modèle final : {st.session_state.paquet['nom_modele']}")

etat.bandeau()  # affiché sur toutes les pages
page.run()

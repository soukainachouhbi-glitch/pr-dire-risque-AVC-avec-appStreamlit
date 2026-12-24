"""Partie 6 : prédiction pour de nouveaux patients."""
import pandas as pd
import streamlit as st

from src import etat, prediction, visualisation
from src.chargement import ErreurDonnees
from src.config import FICHIER_MODELE

st.title("Prédiction")
s = st.session_state

# ---------- 6.1 Modèle ----------
sources = {}
if s.get("paquet"):
    sources["Modèle final de la session"] = "session"
if (etat.RACINE / FICHIER_MODELE).exists():
    sources["Modèle enregistré du projet"] = "disque"
sources["Charger un fichier .joblib"] = "fichier"
source = sources[st.radio("Modèle utilisé", list(sources), horizontal=True)]
try:
    if source == "session":
        paquet = s.paquet
    elif source == "disque":
        paquet = prediction.charger_paquet(etat.RACINE / FICHIER_MODELE)
    else:
        st.caption("⚠️ Un fichier .joblib peut exécuter du code : n'ouvrez que des modèles dont vous connaissez l'origine.")
        envoye = st.file_uploader("Modèle enregistré", type=["joblib"])
        if envoye is None:
            st.stop()
        paquet = prediction.charger_paquet(envoye)
except ErreurDonnees as erreur:
    st.error(str(erreur))
    st.stop()
st.caption(f"{paquet['nom_modele']} · cible : {paquet['cible']}" + (f" · seuil : {paquet['seuil']:.3f}" if paquet["binaire"] else ""))

# ---------- 6.2 Formulaire ----------
st.subheader("Prédire pour un nouveau patient")
with st.form("patient"):
    colonnes, saisie = st.columns(3), {}
    for i, (col, d) in enumerate(paquet["schema"].items()):
        zone = colonnes[i % 3]
        if d["type"] == "numérique":
            pas = 1.0 if d["entier"] else 0.1
            saisie[col] = zone.number_input(col, d["min"], d["max"], d["mediane"], step=pas, format="%.0f" if d["entier"] else "%.2f",
                                            help=f"Observé : {d['min']:g} à {d['max']:g}")
        else:
            saisie[col] = zone.selectbox(col, d["modalites"], index=d["modalites"].index(d["mode"]))
    valider = st.form_submit_button("Prédire", type="primary")

# ---------- 6.3 Résultat ----------
if valider:
    vides = [c for c, v in saisie.items() if v is None]
    if vides:
        st.error("Champ(s) vide(s) : " + ", ".join(vides))
    else:
        classe, proba = prediction.predire(pd.DataFrame([saisie]), paquet)
        if paquet["binaire"]:
            couleur, symbole = ("#c62f30", "✕") if classe[0] == "POSITIF" else ("#00780f", "✓")
            texte = f"{proba[0]:.2f}".replace(".", ",")
            st.markdown(f"""<div style="display:flex;align-items:center;gap:20px;border:2px solid {couleur};border-radius:12px;padding:16px 24px;max-width:460px">
<div style="background:{couleur};color:white;border-radius:50%;width:56px;height:56px;display:flex;align-items:center;justify-content:center;font-size:28px">{symbole}</div>
<div><div style="color:{couleur};font-weight:700;font-size:26px">{classe[0]}</div><div>probabilité de la classe positive : {texte}</div></div></div>""",
                        unsafe_allow_html=True)
            st.caption(f"POSITIF si la probabilité atteint le seuil de {paquet['seuil']:.3f}.")
        else:
            st.success(f"Classe prédite : {classe[0]}")
            st.plotly_chart(visualisation.barres_probabilites([str(c) for c in paquet["pipeline"].classes_], proba[0]), width="stretch")

# ---------- 6.4 Lot ----------
st.subheader("Prédiction par lot")
modele_csv = pd.DataFrame([{c: d["mediane"] if d["type"] == "numérique" else d["mode"] for c, d in paquet["schema"].items()}])
st.download_button("Télécharger un fichier modèle", modele_csv.to_csv(index=False).encode("utf-8"), "nouveaux_patients.csv", "text/csv")
c1, c2 = st.columns([1, 2])
separateur = c1.selectbox("Séparateur", list(etat.separateurs()))
codes = c2.multiselect("Codes de valeurs manquantes", etat.codes_proposes(), default=etat.codes_proposes(), accept_new_options=True)
lot = st.file_uploader("CSV de nouveaux patients (sans la cible)", type=["csv", "txt", "data"])
if lot is not None:
    try:
        nouveaux = etat.lire(lot.getvalue(), etat.separateurs()[separateur], tuple(codes), True)
        for message in prediction.avertissements(prediction.preparer(nouveaux, paquet), paquet):
            st.warning(message)
        resultat = prediction.predire_lot(nouveaux, paquet)
        ajoutees = ["prédiction", "probabilité"]  # affichées en premier, ajoutées à la fin du fichier
        st.dataframe(resultat[ajoutees + [c for c in resultat if c not in ajoutees]], width="stretch", hide_index=True)
        if paquet["binaire"]:
            st.caption(f"{int((resultat['prédiction'] == 'POSITIF').sum())} patient(s) positif(s) sur {len(resultat)}.")
        st.download_button("Télécharger les prédictions", resultat.to_csv(index=False).encode("utf-8"), "predictions.csv", "text/csv")
    except ErreurDonnees as erreur:
        st.error(str(erreur))

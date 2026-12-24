"""Partie 5 : évaluation, comparaison et choix du modèle final."""
import streamlit as st

from src import etat, evaluation, modeles, prediction, visualisation
from src.config import FICHIER_MODELE

st.title("Évaluation et comparaison")
etat.exiger_donnees()
s = st.session_state
ctx = etat.contexte_ou_message()
entraines = etat.modeles_entraines()
if not entraines:
    st.info("Entraînez au moins un modèle.")
    st.page_link("pages/4_Modelisation.py", label="Aller à la page Modélisation")
    st.stop()
binaire, X_test, y_test = ctx["binaire"], ctx["X_test"], ctx["y_test"]

# ---------- 5.2 Tableau comparatif ----------
st.subheader("Comparaison des modèles")
tableau = evaluation.tableau_comparatif(entraines, binaire)
for titre, marque in [("Jeu de test", " (test)"), ("Validation croisée", " (VC)")]:
    partie = tableau[["modèle"] + [c for c in tableau.columns if c.endswith(marque)]]
    partie = partie.rename(columns=lambda c: c.removesuffix(marque))
    st.markdown(f"**{titre}**")
    st.dataframe(partie.style.format(precision=3), width="stretch", hide_index=True)
st.caption("Jeu de test, au seuil de 0,5 en binaire. Validation croisée à 5 plis sur l'apprentissage"
           " : moyenne ± écart-type. AP : précision moyenne, aire sous la courbe précision-rappel.")
st.download_button("Télécharger le tableau", tableau.to_csv(index=False).encode("utf-8"), "comparaison.csv", "text/csv")

if binaire:
    probas = {n: r["pipeline"].predict_proba(X_test)[:, 1] for n, r in entraines.items()}
    g, d = st.columns(2)
    g.plotly_chart(visualisation.courbes(
        [(f"{n} ({entraines[n]['test']['AUC']:.3f})", *evaluation.points_roc(y_test, p)) for n, p in probas.items()],
        "Courbes ROC (AUC)", "1 − spécificité", "sensibilité (rappel)", diagonale=True), width="stretch")
    d.plotly_chart(visualisation.courbes(
        [(f"{n} ({entraines[n]['test']['AP']:.3f})", *evaluation.points_precision_rappel(y_test, p)) for n, p in probas.items()],
        "Courbes précision-rappel (AP)", "rappel", "précision", niveau=float(y_test.mean())), width="stretch")

# ---------- 5.1 Détail d'un modèle ----------
st.subheader("Détail d'un modèle")
noms = list(entraines)
# Le modèle proposé est le meilleur en validation croisée : le test ne sert pas à choisir.
mesure = "AUC" if binaire else "F1"
meilleur = max(noms, key=lambda n: entraines[n]["cv"][mesure][0])
etat.garder_option("p_modele", noms, noms.index(meilleur))
nom = st.selectbox("Modèle", noms, key="p_modele")
st.caption(f"Meilleur modèle en validation croisée ({mesure}) : {meilleur}.")
pipeline = entraines[nom]["pipeline"]
seuil = 0.5

if binaire:
    # ---------- 5.3 Seuil ----------
    c1, c2 = st.columns([1, 2], vertical_alignment="bottom")
    vise = c1.number_input("Rappel visé (%)", 50, 99, 80)
    if c2.button("Proposer un seuil à partir de l'apprentissage",
                 help="Calculé sur les probabilités de validation croisée ; le jeu de test n'intervient pas."):
        with st.spinner("Validation croisée…"):
            neuf = modeles.construire(entraines[nom]["algorithme"], entraines[nom]["parametres"], ctx["pretraitement"]())
            hors_pli = modeles.probabilites_hors_pli(neuf, ctx["X_app"], ctx["y_app"], ctx["groupes"])
        s[f"p_seuil_{nom}"] = max(0.001, modeles.seuil_pour_rappel(ctx["y_app"], hors_pli, vise / 100))
    s.setdefault(f"p_seuil_{nom}", 0.5)
    seuil = st.slider("Seuil de décision", 0.001, 0.999, step=0.001, format="%.3f", key=f"p_seuil_{nom}")

metriques, matrice, probabilites = evaluation.evaluer(pipeline, X_test, y_test, binaire, seuil)
affichees = [m for m in ["exactitude", "précision", "rappel", "spécificité", "F1", "AUC"] if m in metriques]
for colonne, m in zip(st.columns(len(affichees)), affichees):
    colonne.metric(m.capitalize() if m not in ("F1", "AUC") else m, f"{metriques[m]:.3f}")
g, d = st.columns(2)
g.plotly_chart(visualisation.matrice_confusion(matrice, ctx["classes"]), width="stretch")
if binaire:
    d.markdown(f"Au seuil de **{seuil:.3f}**, sur {len(y_test)} patients du jeu de test :\n"
               f"- **{metriques['VP']}** malades détectés, **{metriques['FN']}** manqués\n"
               f"- **{metriques['FP']}** fausses alertes, **{metriques['VN']}** sains reconnus\n\n"
               "Baisser le seuil augmente le rappel et diminue la précision.")
else:
    d.dataframe(evaluation.rapport_par_classe(y_test, probabilites, pipeline.classes_), width="stretch", hide_index=True)
    st.plotly_chart(visualisation.courbes(evaluation.points_roc_multiclasses(y_test, probabilites, pipeline.classes_),
                                          "Courbes ROC, une classe contre les autres", "1 − spécificité", "sensibilité",
                                          diagonale=True), width="stretch")

# ---------- 5.4 Importance ----------
st.subheader("Importance des variables")
if st.button("Calculer l'importance par permutation"):
    with st.spinner("Permutations…"):
        entraines[nom]["importance"] = evaluation.importance_permutation(pipeline, X_test, y_test, binaire)
g, d = st.columns(2)
if "importance" in entraines[nom]:
    g.plotly_chart(visualisation.barres_importance(entraines[nom]["importance"], "Par permutation (jeu de test)"), width="stretch")
impurete = evaluation.importance_impurete(pipeline)
if impurete is not None:
    d.plotly_chart(visualisation.barres_importance(impurete, "Fondée sur l'impureté"), width="stretch")
    d.caption("L'impureté favorise les variables qui ont beaucoup de valeurs distinctes ; la permutation est plus fiable.")

# ---------- 5.5 Modèle final ----------
st.subheader("Modèle final")
if st.button(f"Retenir {nom}" + (f" au seuil {seuil:.3f}" if binaire else ""), type="primary"):
    schema = prediction.decrire_colonnes(ctx["X_app"], ctx["types"])
    s.paquet = prediction.creer_paquet(pipeline, schema, s.p_cible, binaire, ctx["classes"], seuil, nom, metriques, s.p_minuscules)
    chemin = etat.RACINE / FICHIER_MODELE
    try:
        chemin.parent.mkdir(exist_ok=True)
        chemin.write_bytes(prediction.en_octets(s.paquet))
        st.success(f"{nom} enregistré avec son prétraitement dans {FICHIER_MODELE}.")
    except OSError:
        st.warning("Écriture impossible dans models/ : utilisez le téléchargement.")
if s.get("paquet"):
    st.download_button(f"Télécharger le modèle final ({s.paquet['nom_modele']})", prediction.en_octets(s.paquet),
                       "modele_final.joblib", "application/octet-stream")

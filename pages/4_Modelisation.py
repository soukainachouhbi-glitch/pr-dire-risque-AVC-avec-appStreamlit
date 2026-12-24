"""Partie 4 : découpage, entraînement et réglage des modèles."""
import pandas as pd
import streamlit as st

from src import etat, evaluation, modeles, visualisation

st.title("Modélisation")
etat.exiger_donnees()
s = st.session_state

# ---------- 4.1 Découpage ----------
st.subheader("Découpage")
c1, c2, c3 = st.columns([1, 1, 1], vertical_alignment="bottom")
c1.slider("Part du jeu de test (%)", 10, 40, step=5, key="p_test")
choix_groupe = [etat.AUCUN] + [c for c in s.df.columns if c != s.p_cible and c not in s.p_a_retirer]
etat.garder_option("p_groupe", choix_groupe)
c2.selectbox("Colonne qui identifie la personne", choix_groupe, key="p_groupe",
             help="À choisir si une personne occupe plusieurs lignes : elle ne sera jamais à la fois dans l'apprentissage et dans le test.")
c3.checkbox("Retirer le suffixe après le dernier « _ »", key="p_suffixe", disabled=s.p_groupe == etat.AUCUN,
            help="Parkinson : phon_R01_S01_1 et phon_R01_S01_2 désignent la même personne.")
ctx = etat.contexte_ou_message()
entraines = etat.modeles_entraines()
binaire = ctx["binaire"]
X_app, y_app, groupes = ctx["X_app"], ctx["y_app"], ctx["groupes"]


def part(y):
    return f"{100 * y.mean():.1f} % de positifs" if binaire else f"{y.nunique()} classes"


a, b = st.columns(2)
a.metric("Apprentissage", f"{len(X_app)} lignes", part(y_app), delta_color="off", delta_arrow="off")
b.metric("Test", f"{len(ctx['X_test'])} lignes", part(ctx["y_test"]), delta_color="off", delta_arrow="off")


def ajouter(nom, parametres, cle=None, reglage="manuel"):
    """Entraîne un modèle et range ses scores dans la session."""
    pipeline = modeles.construire(nom, parametres, ctx["pretraitement"]())
    pipeline, cv = modeles.entrainer(pipeline, X_app, y_app, binaire, groupes)
    app, _, _ = evaluation.evaluer(pipeline, X_app, y_app, binaire)
    test, _, _ = evaluation.evaluer(pipeline, ctx["X_test"], ctx["y_test"], binaire)
    entraines[cle or nom] = {"algorithme": nom, "pipeline": pipeline, "parametres": parametres, "cv": cv,
                             "app": app, "test": test, "reglage": reglage}


# ---------- 4.2 et 4.3 Hyperparamètres ----------
st.subheader("Entraîner un modèle")
nom = st.selectbox("Algorithme", modeles.NOMS, key="p_algo")
defaut = modeles.PAR_DEFAUT[nom]
p = {}
c1, c2, c3 = st.columns(3)
if nom == modeles.ARBRE:
    p["max_depth"] = c1.slider("Profondeur maximale", 1, 20, defaut["max_depth"])
    p["min_samples_leaf"] = c2.slider("Effectif minimal d'une feuille", 1, 100, defaut["min_samples_leaf"])
elif nom == modeles.FORET:
    p["n_estimators"] = c1.slider("Nombre d'arbres", 50, 500, defaut["n_estimators"], step=50)
    p["max_features"] = c2.selectbox("Variables tirées à chaque nœud", ["sqrt", "log2", 0.5, 1.0],
                                     format_func=lambda v: {"sqrt": "racine carrée", "log2": "log2", 0.5: "la moitié", 1.0: "toutes"}[v])
    p["min_samples_leaf"] = c3.slider("Effectif minimal d'une feuille", 1, 100, 1, key="feuille_foret")
elif nom in (modeles.ADA, modeles.GB):
    p["n_estimators"] = c1.slider("Nombre d'itérations", 10, 500, defaut["n_estimators"], step=10)
    p["learning_rate"] = c2.select_slider("Taux d'apprentissage", [0.01, 0.03, 0.05, 0.1, 0.2, 0.5, 1.0], defaut["learning_rate"])
    if nom == modeles.GB:
        p["max_depth"] = c3.slider("Profondeur des arbres", 1, 6, 3)
else:
    couches = c1.slider("Nombre de couches cachées", 1, 3, 1)
    neurones = c1.slider("Neurones par couche", 2, 128, 32)
    p["hidden_layer_sizes"] = (neurones,) * couches
    p["activation"] = c2.selectbox("Fonction d'activation", ["relu", "tanh", "logistic"])
    p["learning_rate_init"] = c2.select_slider("Taux d'apprentissage", [0.0001, 0.001, 0.01, 0.1], 0.001)
    p["alpha"] = c3.select_slider("Régularisation α", [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0], 0.001)
    if not s.p_normaliser:
        st.warning("Le perceptron multicouche a besoin de variables normalisées (page Nettoyage).")
if nom in modeles.PONDERABLES and st.checkbox("Pondérer les classes (class_weight=\"balanced\")"):
    p["class_weight"] = "balanced"

g, d = st.columns(2)
if g.button(f"Entraîner : {nom}", type="primary", width="stretch"):
    with st.spinner("Entraînement et validation croisée…"):
        ajouter(nom, p)
    st.success(f"{nom} entraîné.")
if d.button("Entraîner les cinq modèles avec leurs réglages par défaut", width="stretch"):
    barre = st.progress(0.0)
    for i, n in enumerate(modeles.NOMS):
        barre.progress(i / 5, text=n)
        ajouter(n, modeles.PAR_DEFAUT[n], reglage="par défaut")
    barre.empty()
    st.success("Les cinq modèles sont entraînés.")

# ---------- 4.4 Recherche sur grille ----------
st.subheader("Réglage automatique")
score = modeles.score_reglage(binaire)
st.caption(f"GridSearchCV, validation croisée stratifiée à 5 plis sur l'apprentissage, score : {score}. Le jeu de test n'est pas utilisé.")
with st.expander(f"Grille explorée pour : {nom}"):
    st.table(pd.DataFrame({"valeurs": {k: ", ".join(map(str, v)) for k, v in modeles.GRILLES[nom].items()}}))
fixes = {"class_weight": "balanced"} if p.get("class_weight") else {}


def regler(n, fixes_n):
    meilleur, moyenne, ecart, tableau = modeles.regler(n, ctx["pretraitement"](), X_app, y_app, binaire, groupes, fixes_n)
    ajouter(n, {**fixes_n, **meilleur}, reglage="grille")
    entraines[n]["grille"] = {"meilleur": meilleur, "score": moyenne, "ecart": ecart, "tableau": tableau}


g, d = st.columns(2)
if g.button(f"Régler : {nom}", width="stretch"):
    with st.spinner("Recherche sur grille…"):
        regler(nom, fixes)
if d.button("Régler les cinq modèles (une à deux minutes)", width="stretch"):
    barre = st.progress(0.0)
    for i, n in enumerate(modeles.NOMS):
        barre.progress(i / 5, text=n)
        regler(n, fixes if n in modeles.PONDERABLES else {})
    barre.empty()
grille = entraines.get(nom, {}).get("grille")
if grille:
    st.success(f"Meilleur réglage : {', '.join(f'{k} = {v}' for k, v in grille['meilleur'].items())} · "
               f"{score} = {grille['score']:.3f} ± {grille['ecart']:.3f}")
    st.dataframe(grille["tableau"], width="stretch", hide_index=True)

# ---------- 4.5 Sur-apprentissage ----------
st.subheader("Sur-apprentissage ou sous-apprentissage ?")
if entraines:
    mesure = "AUC" if binaire else "F1"
    bilan = pd.DataFrame([{"modèle": n, "réglage": r["reglage"], "paramètres": str(r["parametres"]),
                           f"{mesure} apprentissage": round(r["app"][mesure], 3), f"{mesure} test": round(r["test"][mesure], 3),
                           "écart": round(r["app"][mesure] - r["test"][mesure], 3)} for n, r in entraines.items()])
    st.dataframe(bilan.style.format(precision=3), width="stretch", hide_index=True)
    st.caption("Un grand écart signale un sur-apprentissage ; deux scores faibles, un sous-apprentissage.")
else:
    st.info("Entraînez un modèle pour comparer ses scores d'apprentissage et de test.")
if st.button(f"Faire varier {modeles.COMPLEXITE[nom][0]} : {nom}"):
    with st.spinner("Calcul de la courbe…"):
        s.diagnostic = (nom, s.signature, modeles.diagnostic_complexite(nom, p, ctx["pretraitement"](), X_app, y_app, binaire, groupes))
if s.get("diagnostic") and s.diagnostic[:2] == (nom, s.signature):
    st.plotly_chart(visualisation.courbe_validation(s.diagnostic[2], modeles.COMPLEXITE[nom][0], score), width="stretch")

# ---------- 4.6 Classes déséquilibrées ----------
st.subheader("Pondération des classes")
if not binaire:
    st.caption("En multiclasse, le rappel affiché est la moyenne macro des rappels par classe.")
if st.button("Comparer standard et pondéré (arbre et forêt)"):
    with st.spinner("Quatre entraînements…"):
        lignes = []
        for n in modeles.PONDERABLES:
            base = entraines.get(n, {}).get("parametres", modeles.PAR_DEFAUT[n])
            for libelle, poids in [("standard", None), ("pondéré", "balanced")]:
                pipe = modeles.construire(n, {**base, "class_weight": poids}, ctx["pretraitement"]())
                pipe, cv = modeles.entrainer(pipe, X_app, y_app, binaire, groupes)
                test, _, _ = evaluation.evaluer(pipe, ctx["X_test"], ctx["y_test"], binaire)
                lignes.append({"modèle": n, "entraînement": libelle, "rappel (VC)": f"{cv['rappel'][0]:.3f} ± {cv['rappel'][1]:.3f}",
                               "rappel (test)": round(test["rappel"], 3), "précision (test)": round(test["précision"], 3),
                               "exactitude (test)": round(test["exactitude"], 3), "AUC (test)": round(test["AUC"], 3)})
        s.ponderation = (s.signature, pd.DataFrame(lignes))
if s.get("ponderation") and s.ponderation[0] == s.signature:
    st.dataframe(s.ponderation[1].style.format(precision=3), width="stretch", hide_index=True)

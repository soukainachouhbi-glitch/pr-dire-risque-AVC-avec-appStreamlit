"""Découpage, pipelines, réglage et validation croisée (partie 4)."""
import warnings

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import (GridSearchCV, GroupShuffleSplit, StratifiedGroupKFold, StratifiedKFold,
                                     cross_val_predict, cross_validate, train_test_split, validation_curve)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.chargement import ErreurDonnees
from src.config import GRAINE

ARBRE, FORET, ADA, GB, MLP = ("Arbre de décision", "Forêt aléatoire", "AdaBoost", "Gradient boosting",
                              "Perceptron multicouche")
NOMS = [ARBRE, FORET, ADA, GB, MLP]
PONDERABLES = [ARBRE, FORET]  # modèles qui acceptent class_weight

CLASSES = {
    ARBRE: DecisionTreeClassifier,
    FORET: RandomForestClassifier,
    ADA: AdaBoostClassifier,
    GB: GradientBoostingClassifier,
    MLP: MLPClassifier,
}

# Hyperparamètres de départ, avant tout réglage.
PAR_DEFAUT = {
    ARBRE: {"max_depth": 5, "min_samples_leaf": 20},
    FORET: {"n_estimators": 200, "max_features": "sqrt"},
    ADA: {"n_estimators": 100, "learning_rate": 0.5},
    GB: {"n_estimators": 100, "learning_rate": 0.1},
    MLP: {"hidden_layer_sizes": (32,), "activation": "relu", "learning_rate_init": 0.001, "alpha": 0.001},
}

# Grilles explorées par GridSearchCV.
GRILLES = {
    ARBRE: {"max_depth": [3, 4, 5, 7, 10], "min_samples_leaf": [5, 20, 50, 100]},
    FORET: {"n_estimators": [100, 300], "max_features": ["sqrt", 0.5], "min_samples_leaf": [1, 10, 30]},
    ADA: {"n_estimators": [50, 100, 200], "learning_rate": [0.1, 0.5, 1.0]},
    GB: {"n_estimators": [50, 100, 200], "learning_rate": [0.03, 0.1], "max_depth": [2, 3]},
    MLP: {"hidden_layer_sizes": [(8,), (32,), (32, 16)], "alpha": [0.001, 0.1, 1.0],
          "learning_rate_init": [0.001, 0.01]},
}

# Hyperparamètre qui fait varier la complexité, pour le diagnostic du sur-apprentissage.
COMPLEXITE = {
    ARBRE: ("max_depth", [1, 2, 3, 4, 5, 7, 10, 15, 20]),
    FORET: ("min_samples_leaf", [100, 50, 30, 10, 5, 1]),
    ADA: ("n_estimators", [10, 50, 100, 200, 400]),
    GB: ("n_estimators", [10, 50, 100, 200, 400]),
    MLP: ("hidden_layer_sizes", [(2,), (8,), (32,), (64,), (128,)]),
}


def score_reglage(binaire):
    """Score optimisé : il ne dépend d'aucun seuil et supporte le déséquilibre."""
    return "roc_auc" if binaire else "f1_macro"


def scores_cv(binaire):
    moyenne = "binary" if binaire else "macro"
    # zero_division=0 : un modèle qui ne prédit aucun positif a une précision de 0, sans avertissement.
    return {"exactitude": "accuracy",
            "précision": make_scorer(precision_score, average=moyenne, zero_division=0),
            "rappel": make_scorer(recall_score, average=moyenne, zero_division=0),
            "F1": make_scorer(f1_score, average=moyenne, zero_division=0),
            "AUC": "roc_auc" if binaire else "roc_auc_ovr"}


# ---------- Découpage ----------

def verifier_effectifs(y, minimum=10):
    effectifs = y.value_counts()
    if len(effectifs) < 2:
        raise ErreurDonnees("La cible ne contient qu'une seule classe : il en faut au moins deux.")
    if effectifs.min() < minimum:
        raise ErreurDonnees(f"La classe « {effectifs.idxmin()} » n'a que {effectifs.min()} exemples ; il en faut "
                            f"au moins {minimum} pour le découpage et la validation croisée à 5 plis.")


def decouper(X, y, part_test=0.2, groupes=None):
    """Renvoie X_app, X_test, y_app, y_test, groupes_app.

    Avec des groupes (plusieurs lignes par personne), une même personne n'est
    jamais à la fois dans l'apprentissage et dans le test.
    """
    verifier_effectifs(y)
    if groupes is None:
        X_app, X_test, y_app, y_test = train_test_split(X, y, test_size=part_test, stratify=y, random_state=GRAINE)
        return X_app, X_test, y_app, y_test, None
    # Le découpage par personne n'est pas stratifié : on garde, parmi 50 tirages,
    # celui dont la répartition des classes ressemble le plus à celle du jeu complet.
    reference = y.value_counts(normalize=True)
    def ecart(indices):
        return (y.iloc[indices[1]].value_counts(normalize=True).reindex(reference.index).fillna(0) - reference).abs().sum()
    tirages = GroupShuffleSplit(n_splits=50, test_size=part_test, random_state=GRAINE).split(X, y, groupes)
    app, test = min(tirages, key=ecart)
    if y.iloc[test].nunique() < y.nunique() or y.iloc[app].nunique() < y.nunique():
        raise ErreurDonnees("Trop peu de personnes : une classe est absente de l'apprentissage ou du test.")
    return X.iloc[app], X.iloc[test], y.iloc[app], y.iloc[test], groupes.iloc[app]


def validation(groupes=None):
    """Validation croisée stratifiée à 5 plis, par personne si nécessaire."""
    classe = StratifiedKFold if groupes is None else StratifiedGroupKFold
    return classe(n_splits=5, shuffle=True, random_state=GRAINE)


# ---------- Construction ----------

def preprocesseur(numeriques, categorielles, imputation="median", normaliser=True):
    """Prétraitement ajusté sur l'apprentissage seulement, car placé dans le Pipeline."""
    etapes = [("imputation", SimpleImputer(strategy=imputation, keep_empty_features=True))]
    if normaliser:
        etapes.append(("normalisation", StandardScaler()))
    blocs = []
    if numeriques:
        blocs.append(("num", Pipeline(etapes), numeriques))
    if categorielles:
        blocs.append(("cat", Pipeline([
            ("imputation", SimpleImputer(strategy="most_frequent", missing_values=None, keep_empty_features=True)),
            # handle_unknown="ignore" : une modalité jamais vue donne une ligne de zéros.
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categorielles))
    return ColumnTransformer(blocs)


def construire(nom, parametres, pretraitement):
    """Pipeline complet : prétraitement, puis modèle."""
    parametres = dict(parametres)
    if nom == MLP:
        parametres.setdefault("max_iter", 300)
    if nom == FORET:
        parametres.setdefault("n_jobs", -1)
    modele = CLASSES[nom](random_state=GRAINE, **parametres)
    return Pipeline([("pretraitement", pretraitement), ("modele", modele)])


# ---------- Entraînement et réglage ----------

def entrainer(pipeline, X_app, y_app, binaire, groupes=None):
    """Ajuste le pipeline et calcule ses scores de validation croisée (apprentissage seulement)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        resultats = cross_validate(pipeline, X_app, y_app, cv=validation(groupes), groups=groupes,
                                   scoring=scores_cv(binaire), n_jobs=1)
        pipeline.fit(X_app, y_app)
    return pipeline, {nom: (resultats[f"test_{nom}"].mean(), resultats[f"test_{nom}"].std())
                      for nom in scores_cv(binaire)}


def regler(nom, pretraitement, X_app, y_app, binaire, groupes=None, fixes=None):
    """GridSearchCV à 5 plis sur l'apprentissage. Renvoie (meilleurs paramètres, score, écart-type, tableau)."""
    pipeline = construire(nom, fixes or {}, pretraitement)
    if nom == FORET:
        pipeline.set_params(modele__n_jobs=1)  # le parallélisme est confié à la grille
    grille = {f"modele__{p}": valeurs for p, valeurs in GRILLES[nom].items()}
    recherche = GridSearchCV(pipeline, grille, scoring=score_reglage(binaire), cv=validation(groupes),
                             n_jobs=-1, refit=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        recherche.fit(X_app, y_app, groups=groupes)
    brut = recherche.cv_results_
    tableau = pd.DataFrame([{p: str(v) for p, v in combi.items()} for combi in brut["params"]])
    tableau.columns = [c.replace("modele__", "") for c in tableau.columns]
    tableau["score moyen"] = brut["mean_test_score"].round(4)
    tableau["écart-type"] = brut["std_test_score"].round(4)
    meilleur = {p.replace("modele__", ""): v for p, v in recherche.best_params_.items()}
    i = recherche.best_index_
    return (meilleur, brut["mean_test_score"][i], brut["std_test_score"][i],
            tableau.sort_values("score moyen", ascending=False, ignore_index=True))


def diagnostic_complexite(nom, parametres, pretraitement, X_app, y_app, binaire, groupes=None):
    """Score d'apprentissage et de validation quand la complexité augmente."""
    parametre, valeurs = COMPLEXITE[nom]
    pipeline = construire(nom, parametres, pretraitement)
    if nom == FORET:
        pipeline.set_params(modele__n_jobs=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        app, val = validation_curve(pipeline, X_app, y_app, param_name=f"modele__{parametre}", param_range=valeurs,
                                    cv=validation(groupes), groups=groupes, scoring=score_reglage(binaire), n_jobs=-1)
    return pd.DataFrame({parametre: [str(v) for v in valeurs], "score apprentissage": app.mean(axis=1),
                         "score validation": val.mean(axis=1), "écart-type validation": val.std(axis=1)})


def probabilites_hors_pli(pipeline, X_app, y_app, groupes=None):
    """Probabilité de la classe positive, prédite pour chaque patient par un modèle qui ne l'a pas vu.

    Sert à choisir le seuil sans jamais regarder le jeu de test.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return cross_val_predict(pipeline, X_app, y_app, cv=validation(groupes), groups=groupes,
                                 method="predict_proba")[:, 1]


def seuil_pour_rappel(y, probabilites, rappel_vise):
    """Plus grand seuil qui détecte au moins la part demandée des positifs."""
    positifs = np.sort(np.asarray(probabilites)[np.asarray(y) == 1])[::-1]
    rang = int(np.ceil(rappel_vise * len(positifs))) - 1
    # Arrondi vers le bas pour ne pas perdre le patient situé exactement au seuil.
    return float(np.floor(positifs[max(rang, 0)] * 1000) / 1000)

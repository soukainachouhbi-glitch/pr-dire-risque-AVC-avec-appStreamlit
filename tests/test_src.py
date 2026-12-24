"""Tests des fonctions de src/ : python -m pytest tests"""
import io

import numpy as np
import pandas as pd
import pytest

from src import chargement, evaluation, modeles, nettoyage, prediction

rng = np.random.default_rng(0)


def jeu(n=300):
    age = rng.normal(55, 12, n).round()
    df = pd.DataFrame({"age": age, "chol": rng.normal(240, 40, n), "sexe": rng.choice(["H", "F"], n), "code": rng.integers(0, 3, n)})
    df.loc[::17, "chol"] = np.nan
    df.loc[::23, "sexe"] = None
    df["cible"] = (age + rng.normal(0, 8, n) > 60).astype(int)
    return df


def preparer():
    df = jeu()
    types = {"age": "numérique", "chol": "numérique", "sexe": "catégorielle", "code": "catégorielle"}
    df = nettoyage.appliquer_types(df, types)
    return df.drop(columns="cible"), df["cible"], types


def test_codes_manquants_et_separateur():
    df = chargement.lire_csv(b"a;b;c\n1;?;x\n2;N/A; y\n3;;None\n", ";", ["?", "N/A"])
    assert df["b"].isna().sum() == 3
    assert list(df["c"]) == ["x", "y", "None"]  # « None » n'est pas un code choisi


@pytest.mark.parametrize("contenu", [b"", b"a,b\n", b"PK\x03\x04\x00\x00\x00"])
def test_fichiers_illisibles(contenu):
    with pytest.raises(chargement.ErreurDonnees):
        chargement.lire_csv(contenu)


def test_cible_regroupee():
    y = chargement.coder_cible(pd.Series([0, 1, 4, 2.0]), ["1", "2", "3", "4"])
    assert list(y) == [0, 1, 1, 1]


def test_iqr_et_impossibles():
    df = pd.DataFrame({"x": [1, 2, 3, 4, 100], "bp": [120, 0, 130, 110, 125]})
    assert nettoyage.valeurs_aberrantes(df, ["x"])["aberrantes"][0] == 1
    assert nettoyage.valeurs_impossibles(df, {"bp": (30, 200)})["impossibles"][0] == 1


def test_formats():
    probleme = nettoyage.incoherences_format(pd.DataFrame({"a": ["oui", "oui\t", "Oui"], "b": ["1", "2", "3"]}))
    assert len(probleme) == 3


def test_pas_de_fuite_dans_le_pretraitement():
    X, y, _ = preparer()
    X_app, X_test, y_app, _, _ = modeles.decouper(X, y)
    pipe = modeles.construire(modeles.ARBRE, {"max_depth": 3}, modeles.preprocesseur(["age", "chol"], ["sexe", "code"]))
    pipe.fit(X_app, y_app)
    medianes = pipe["pretraitement"].named_transformers_["num"]["imputation"].statistics_
    assert medianes[1] == X_app["chol"].median()
    assert not set(X_app.index) & set(X_test.index)


def test_decoupage_par_personne():
    X, y, _ = preparer()
    groupes = pd.Series([f"p{i // 6}" for i in range(len(X))])
    X_app, X_test, *_ = modeles.decouper(X, y, 0.2, groupes)
    assert not set(groupes[X_app.index]) & set(groupes[X_test.index])


def test_seuil_atteint_le_rappel():
    y, p = np.array([0, 0, 1, 1, 1, 1, 1]), np.array([.1, .6, .2, .3, .5, .7, .9])
    seuil = modeles.seuil_pour_rappel(y, p, 0.8)
    assert evaluation.metriques_binaires(y, p, seuil)["rappel"] >= 0.8


@pytest.mark.parametrize("nom", modeles.NOMS)
def test_aller_retour_du_modele(nom):
    X, y, types = preparer()
    pipe = modeles.construire(nom, {}, modeles.preprocesseur(["age", "chol"], ["sexe", "code"])).fit(X, y)
    paquet = prediction.creer_paquet(pipe, prediction.decrire_colonnes(X, types), "cible", True, ["négatif", "positif"], 0.4, nom)
    relu = prediction.charger_paquet(io.BytesIO(prediction.en_octets(paquet)))
    # Un code lu 1.0 (colonne avec des vides) doit donner la même prédiction que « 1 ».
    neuf = pd.DataFrame({"age": [70, 70], "chol": [250, None], "sexe": ["H", None], "code": [1.0, np.nan]})
    lot = prediction.predire_lot(neuf, relu)
    direct = pipe.predict_proba(pd.DataFrame({"age": [70.0], "chol": [250.0], "sexe": ["H"], "code": ["1"]}))[0, 1]
    assert lot["probabilité"][0] == pytest.approx(direct, abs=1e-4)
    assert set(lot["prédiction"]) <= {"POSITIF", "NÉGATIF"}


def test_colonne_absente():
    X, y, types = preparer()
    pipe = modeles.construire(modeles.ARBRE, {}, modeles.preprocesseur(["age", "chol"], ["sexe", "code"])).fit(X, y)
    paquet = prediction.creer_paquet(pipe, prediction.decrire_colonnes(X, types), "cible", True, [], 0.5, "arbre")
    with pytest.raises(chargement.ErreurDonnees, match="chol"):
        prediction.predire(X.drop(columns="chol"), paquet)


def test_modele_illisible():
    with pytest.raises(chargement.ErreurDonnees):
        prediction.charger_paquet(io.BytesIO(b"pas un modele"))

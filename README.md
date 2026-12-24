# Apprentissage supervisé en santé : prédire le risque d'AVC

Application Streamlit qui couvre toute la démarche d'apprentissage supervisé, des données à la prédiction.
Projet du module Machine Learning, filière GISIBA, UIASS, 2026/2027.

> Outil pédagogique : cette application ne remplace pas un avis médical.

## Installation et lancement

Python 3.12 ou plus récent.

Sous Windows, double-cliquer sur `lancer_windows.bat` : il installe les bibliothèques, puis ouvre l'application. Sinon, dans un terminal :

```bash
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Pages

| Page | Contenu |
| --- | --- |
| 1. Données | chargement du CSV, séparateur, codes manquants, types, cible et classe positive |
| 2. Visualisation | histogrammes, boîtes à moustaches, barres, corrélations, nuage de points |
| 3. Nettoyage | diagnostic de qualité, traitements au choix, avant/après, téléchargement |
| 4. Modélisation | découpage, cinq modèles, hyperparamètres, GridSearchCV, sur-apprentissage, pondération |
| 5. Évaluation | tableau comparatif, ROC, précision-rappel, seuil, importance, modèle final |
| 6. Prédiction | formulaire pour un patient, prédiction par lot |

## Organisation

- `src/` : tous les calculs, sans duplication entre les pages
- `models/modele_final.joblib` : modèle final avec son prétraitement et son seuil
- `data/` : jeu AVC et `nouveaux_patients.csv`, exemple pour la prédiction par lot
- `scripts/experiences.py` : recalcule les tableaux du rapport (`python -m scripts.experiences`, deux minutes environ)
- `resultats/` : tableaux produits par ce script
- `tests/` : `pip install pytest`, puis `python -m pytest tests`

Le fichier `.joblib` doit être relu avec les versions de `requirements.txt`.

## Changer de jeu de données

Dans la page « Données », choisir « Charger un fichier CSV ». Aucun code n'est à modifier.

| Jeu | Réglages |
| --- | --- |
| Heart Disease (Cleveland) | pas de noms en première ligne ; positives : 1, 2, 3, 4 regroupées |
| Insuffisance rénale chronique | classe positive : `ckd` ; retirer `id` |
| Insuffisance cardiaque | retirer `time` (fuite d'information) |
| Maladies du foie (ILPD) | classe positive : 1 (malade) |
| Parkinson | page Modélisation : personne = `name`, retirer le suffixe |
| Col de l'utérus | cible `Biopsy` ; retirer `Hinselmann`, `Schiller`, `Citology` |
| Santé maternelle, santé fœtale | mode multiclasse ; doublons à supprimer |

Les valeurs proposées par défaut (noms de cible, colonnes à retirer, bornes) sont dans `src/config.py`.

## Données

fedesoriano, *Stroke Prediction Dataset*, Kaggle :
https://www.kaggle.com/datasets/fedesoriano/stroke-prediction-dataset

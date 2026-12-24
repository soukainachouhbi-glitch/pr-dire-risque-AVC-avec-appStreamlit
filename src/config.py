"""Réglages propres au jeu de données et constantes communes.

Pour changer de jeu de données, il suffit de charger un autre CSV dans la page
« Données » et d'y régler le séparateur, les codes manquants et la cible.
Les valeurs ci-dessous ne sont que des valeurs proposées par défaut.
"""

GRAINE = 42  # random_state unique : tous les résultats sont reproductibles

FICHIER_EXEMPLE = "data/healthcare-dataset-stroke-data.csv"
FICHIER_MODELE = "models/modele_final.joblib"

# Codes lus comme « valeur manquante » (une cellule vide l'est toujours).
CODES_MANQUANTS = ["?", "N/A", "NA", "nan"]

# Noms de cible reconnus : la page « Données » présélectionne la première trouvée.
CIBLES_CONNUES = ["stroke", "target", "num", "class", "classification", "DEATH_EVENT",
                  "status", "Biopsy", "RiskLevel", "fetal_health", "Dataset"]

# Colonnes à retirer par défaut si elles existent (identifiants, fuites d'information).
COLONNES_A_RETIRER = ["id", "Id", "ID", "time", "Hinselmann", "Schiller", "Citology"]

# Bornes de plausibilité (minimum, maximum) : hors de ces bornes, la valeur est impossible.
BORNES_PLAUSIBLES = {
    "age": (0, 120),
    "Age": (0, 120),
    "bmi": (10, 80),
    "avg_glucose_level": (20, 1000),
    "trestbps": (40, 300),
    "chol": (50, 700),
    "thalach": (30, 250),
    "bp": (30, 200),
    "SystolicBP": (40, 300),
    "DiastolicBP": (20, 200),
    "HeartRate": (30, 250),
}

# Une variable numérique qui a au plus ce nombre de valeurs est proposée comme catégorielle.
MAX_MODALITES = 5

AVERTISSEMENT = ("Outil pédagogique : cette application ne remplace pas un avis médical.")

# Palette lisible par les personnes daltoniennes ; une couleur fixe par classe.
COULEURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

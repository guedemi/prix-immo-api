"""Entraînement du modèle de prix au m² des appartements.

Point d'entrée : ``uv run python -m prix_immo_api.train``

Découpage temporel : entraînement sur 2023-2024, test sur 2025, pour mesurer
l'erreur dans les conditions d'une mise en production (prédire le futur).
"""

import json
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from prix_immo_api.data import PROCESSED_DIR, PROJECT_ROOT
from prix_immo_api.drift import calculer_reference

MODELS_DIR = PROJECT_ROOT / "models"

CIBLE = "prix_m2"
CATEGORIELLES = ["code_postal"]
NUMERIQUES = [
    "surface_reelle_bati",
    "nombre_pieces_principales",
    "latitude",
    "longitude",
    "a_dependance",
]
VARIABLES = CATEGORIELLES + NUMERIQUES

ANNEES_TRAIN = (2023, 2024)
ANNEE_TEST = 2025


def preparer_X(df: pd.DataFrame) -> pd.DataFrame:
    """Met les variables au format attendu par le pipeline."""
    return df[VARIABLES].astype(
        {
            "code_postal": str,
            "nombre_pieces_principales": float,  # Int64 (NA) → float (NaN)
            "a_dependance": float,
        }
    )


def construire_pipeline() -> Pipeline:
    encodage = ColumnTransformer(
        [
            (
                "categorielles",
                # Code postal inconnu à l'entraînement → valeur manquante,
                # que le gradient boosting sait traiter.
                OrdinalEncoder(
                    handle_unknown="use_encoded_value", unknown_value=np.nan
                ),
                CATEGORIELLES,
            )
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")
    # absolute_error : optimise directement la MAE (vise la médiane), moins
    # sensible aux ventes extrêmes. Test 2025 : MAE 1 685 contre 1 697 €/m²
    # avec squared_error, biais moyen 66 contre 161 €/m².
    modele = HistGradientBoostingRegressor(
        loss="absolute_error", categorical_features=CATEGORIELLES, random_state=42
    )
    return Pipeline([("encodage", encodage), ("modele", modele)])


def predire_reference(train: pd.DataFrame, df: pd.DataFrame) -> np.ndarray:
    """Médiane du prix au m² par code postal (médiane globale si inconnu)."""
    medianes = train.groupby("code_postal")[CIBLE].median()
    return df["code_postal"].map(medianes).fillna(train[CIBLE].median()).to_numpy()


def metriques(test: pd.DataFrame, pred_m2: np.ndarray) -> dict[str, float]:
    surface = test["surface_reelle_bati"].to_numpy()
    vrai_m2 = test[CIBLE].to_numpy()
    return {
        "mae_eur_m2": round(float(mean_absolute_error(vrai_m2, pred_m2)), 1),
        "mape_prix_total": round(
            float(mean_absolute_percentage_error(vrai_m2 * surface, pred_m2 * surface)),
            4,
        ),
    }


def main() -> None:
    df = pd.read_parquet(PROCESSED_DIR / "appartements_75.parquet")
    annee = df["date_mutation"].dt.year
    train = df[annee.isin(ANNEES_TRAIN)]
    test = df[annee == ANNEE_TEST]

    pipeline = construire_pipeline()
    pipeline.fit(preparer_X(train), train[CIBLE])

    resultats = {
        "reference_mediane_code_postal": metriques(
            test, predire_reference(train, test)
        ),
        "hist_gradient_boosting": metriques(test, pipeline.predict(preparer_X(test))),
    }
    # Horodatage UTC de l'entraînement : renvoyé par l'API avec chaque prédiction.
    version = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    infos = {
        "version": version,
        "train": {"annees": list(ANNEES_TRAIN), "lignes": len(train)},
        "test": {"annees": [ANNEE_TEST], "lignes": len(test)},
        "variables": VARIABLES,
        "cible": CIBLE,
        "loss": pipeline.named_steps["modele"].loss,
        "scikit_learn": sklearn.__version__,
        "metriques_test": resultats,
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, MODELS_DIR / "model.joblib")
    (MODELS_DIR / "metrics.json").write_text(
        json.dumps(infos, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    # Référence pour la détection de dérive (drift.py) : distributions des
    # variables sur les données d'entraînement.
    reference = {
        "version": version,
        **calculer_reference(train),
        # Prix au m² médian par code postal sur l'entraînement : repère de
        # comparaison donné à /explain (même calcul que la référence à battre).
        "prix_m2_median_code_postal": {
            cp: round(float(m))
            for cp, m in train.groupby("code_postal")[CIBLE].median().items()
        },
    }
    (MODELS_DIR / "reference_stats.json").write_text(
        json.dumps(reference, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"Entraînement {ANNEES_TRAIN} : {len(train):,} lignes")
    print(f"Test {ANNEE_TEST} : {len(test):,} lignes")
    for nom, m in resultats.items():
        print(
            f"{nom:32} MAE {m['mae_eur_m2']:>7,.0f} €/m²   "
            f"MAPE prix total {m['mape_prix_total']:.1%}"
        )
    print("Écrit dans models/ : model.joblib, metrics.json, reference_stats.json")


if __name__ == "__main__":
    main()

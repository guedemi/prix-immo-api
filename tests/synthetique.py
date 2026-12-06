"""Données synthétiques partagées par les tests (aucune dépendance à data/)."""

import numpy as np
import pandas as pd

from prix_immo_api.train import CIBLE


def table_synthetique(n=300, seed=0):
    rng = np.random.default_rng(seed)
    code_postal = rng.choice(["75006", "75011", "75019"], size=n)
    surface = rng.uniform(15, 120, size=n)
    base = pd.Series(code_postal).map(
        {"75006": 14_000, "75011": 10_000, "75019": 8_000}
    )
    pieces = pd.array(np.ceil(surface / 25), dtype="Int64")
    pieces[:5] = pd.NA  # valeurs manquantes, comme dans DVF
    return pd.DataFrame(
        {
            "code_postal": code_postal,
            "surface_reelle_bati": surface,
            "nombre_pieces_principales": pieces,
            "latitude": rng.uniform(48.82, 48.90, size=n),
            "longitude": rng.uniform(2.25, 2.42, size=n),
            "a_dependance": rng.random(n) < 0.6,
            CIBLE: base.to_numpy() + rng.normal(0, 500, size=n),
        }
    )


# Appel /predict valide, partagé par les tests de l'API.
APPARTEMENT = {
    "surface_reelle_bati": 45,
    "nombre_pieces_principales": 2,
    "code_postal": "75011",
    "latitude": 48.859,
    "longitude": 2.38,
    "a_dependance": True,
}

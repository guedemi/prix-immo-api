import numpy as np
import pandas as pd
import pytest

from prix_immo_api.train import CIBLE, construire_pipeline, preparer_X


def table_synthetique(n=300, seed=0):
    rng = np.random.default_rng(seed)
    code_postal = rng.choice(["75006", "75011", "75019"], size=n)
    surface = rng.uniform(15, 120, size=n)
    base = pd.Series(code_postal).map({"75006": 14_000, "75011": 10_000, "75019": 8_000})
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


@pytest.fixture(scope="module")
def pipeline():
    df = table_synthetique()
    return construire_pipeline().fit(preparer_X(df), df[CIBLE])


def test_predictions_positives_et_bonne_taille(pipeline):
    nouveaux = table_synthetique(n=20, seed=1)
    pred = pipeline.predict(preparer_X(nouveaux))
    assert pred.shape == (20,)
    assert np.all(np.isfinite(pred))
    assert np.all(pred > 0)


def test_code_postal_inconnu(pipeline):
    nouveaux = table_synthetique(n=3, seed=2).assign(code_postal="75999")
    pred = pipeline.predict(preparer_X(nouveaux))
    assert pred.shape == (3,)
    assert np.all(np.isfinite(pred))
    assert np.all(pred > 0)

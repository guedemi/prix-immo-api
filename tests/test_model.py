import numpy as np
import pytest

from prix_immo_api.train import CIBLE, construire_pipeline, preparer_X
from tests.synthetique import table_synthetique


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

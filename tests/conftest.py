import json

import joblib
import pytest
from fastapi.testclient import TestClient

from prix_immo_api.api import app
from prix_immo_api.train import CIBLE, construire_pipeline, preparer_X
from tests.synthetique import table_synthetique


@pytest.fixture
def client(tmp_path, monkeypatch):
    """API servant un petit modèle synthétique enregistré dans tmp_path."""
    df = table_synthetique()
    pipeline = construire_pipeline().fit(preparer_X(df), df[CIBLE])
    chemin = tmp_path / "model.joblib"
    joblib.dump(pipeline, chemin)
    (tmp_path / "metrics.json").write_text(json.dumps({"version": "test-v1"}))
    monkeypatch.setenv("MODEL_PATH", str(chemin))
    # Jamais d'appel réel à l'API Claude dans les tests, même si une clé est
    # définie sur la machine : sans identifiant, aucun client n'est créé.
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    # Le bloc « with » déclenche le lifespan, donc le chargement du modèle.
    with TestClient(app) as client:
        yield client

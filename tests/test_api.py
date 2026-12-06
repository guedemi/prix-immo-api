import json

import joblib
import pytest
from fastapi.testclient import TestClient

from prix_immo_api.api import app
from prix_immo_api.train import CIBLE, construire_pipeline, preparer_X
from tests.synthetique import table_synthetique

APPARTEMENT = {
    "surface_reelle_bati": 45,
    "nombre_pieces_principales": 2,
    "code_postal": "75011",
    "latitude": 48.859,
    "longitude": 2.38,
    "a_dependance": True,
}


@pytest.fixture
def client(tmp_path, monkeypatch):
    """API servant un petit modèle synthétique enregistré dans tmp_path."""
    df = table_synthetique()
    pipeline = construire_pipeline().fit(preparer_X(df), df[CIBLE])
    chemin = tmp_path / "model.joblib"
    joblib.dump(pipeline, chemin)
    (tmp_path / "metrics.json").write_text(json.dumps({"version": "test-v1"}))
    monkeypatch.setenv("MODEL_PATH", str(chemin))
    # Le bloc « with » déclenche le lifespan, donc le chargement du modèle.
    with TestClient(app) as client:
        yield client


def test_predict_valide(client):
    reponse = client.post("/predict", json=APPARTEMENT)
    assert reponse.status_code == 200
    corps = reponse.json()
    assert corps["prix_m2"] > 0
    assert corps["prix_total"] > 0
    assert corps["prix_total"] == pytest.approx(corps["prix_m2"] * 45, abs=45)
    assert corps["version_modele"] == "test-v1"


def test_surface_invalide(client):
    reponse = client.post("/predict", json=APPARTEMENT | {"surface_reelle_bati": 5})
    assert reponse.status_code == 422


def test_code_postal_hors_paris(client):
    reponse = client.post("/predict", json=APPARTEMENT | {"code_postal": "69001"})
    assert reponse.status_code == 422


def test_health(client, monkeypatch):
    monkeypatch.setenv("GIT_SHA", "abc1234")
    reponse = client.get("/health")
    assert reponse.status_code == 200
    assert reponse.json() == {
        "status": "ok",
        "modele_charge": True,
        "version_modele": "test-v1",
        "commit": "abc1234",
    }


def test_sans_modele(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_PATH", str(tmp_path / "absent.joblib"))
    with TestClient(app) as client:
        assert client.get("/health").json()["modele_charge"] is False
        assert client.post("/predict", json=APPARTEMENT).status_code == 503

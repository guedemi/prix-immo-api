import json

import joblib
import pytest
from fastapi.testclient import TestClient

from prix_immo_api.api import app
from prix_immo_api.train import CIBLE, construire_pipeline, preparer_X
from tests.synthetique import table_synthetique


@pytest.fixture(autouse=True)
def sans_identifiants_anthropic(tmp_path_factory, monkeypatch):
    """Jamais d'appel réel à l'API Claude dans les tests.

    Retire les identifiants de l'environnement et cache le profil
    d'``ant auth login`` (dossier personnel et dossier de configuration
    redirigés vers un dossier vide) : le SDK ne trouve alors aucun identifiant.
    """
    vide = tmp_path_factory.mktemp("home_vide")
    variables = (
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "ANTHROPIC_PROFILE",
        # Un dossier imposé doit exister, sinon le SDK échoue à la création.
        "ANTHROPIC_CONFIG_DIR",
    )
    for nom in variables:
        monkeypatch.delenv(nom, raising=False)
    monkeypatch.setenv("HOME", str(vide))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(vide / ".config"))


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

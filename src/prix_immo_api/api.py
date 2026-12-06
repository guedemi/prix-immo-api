"""API d'estimation du prix des appartements parisiens.

Lancement : ``uv run uvicorn prix_immo_api.api:app --reload``
Le modèle est lu dans ``MODEL_PATH`` (défaut : models/model.joblib) et sa
version dans le ``metrics.json`` du même dossier. Logs JSON sur la sortie
standard et métriques Prometheus sur /metrics (voir observabilite.py).
"""

import json
import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field, field_validator

from prix_immo_api import observabilite
from prix_immo_api.train import MODELS_DIR, preparer_X

logger = logging.getLogger(__name__)

CODES_POSTAUX_PARIS = {f"750{i:02d}" for i in range(1, 21)} | {"75116"}


def chemin_modele() -> Path:
    return Path(os.environ.get("MODEL_PATH", MODELS_DIR / "model.joblib"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modèle une seule fois, au démarrage."""
    chemin = chemin_modele()
    app.state.modele = None
    app.state.version = "inconnue"
    try:
        app.state.modele = joblib.load(chemin)
    except FileNotFoundError:
        # L'API démarre quand même : /health signale l'absence de modèle
        # et /predict répond 503.
        logger.error("Modèle introuvable : %s", chemin)
    metrics = chemin.with_name("metrics.json")
    if metrics.exists():
        app.state.version = json.loads(metrics.read_text(encoding="utf-8")).get(
            "version", "inconnue"
        )
    yield


app = FastAPI(
    title="prix-immo-api",
    description="Estimation du prix au m² des appartements à Paris (données DVF).",
    lifespan=lifespan,
)
observabilite.installer(app)


def commit() -> str:
    """Commit de l'image (variable GIT_SHA fixée au build Docker)."""
    return os.environ.get("GIT_SHA", "inconnu")


class Appartement(BaseModel):
    surface_reelle_bati: float = Field(ge=9, le=300, description="Surface en m²")
    nombre_pieces_principales: int = Field(ge=1, le=20)
    code_postal: str = Field(description="75001 à 75020, ou 75116")
    latitude: float = Field(ge=48.80, le=48.91)
    longitude: float = Field(ge=2.22, le=2.47)
    a_dependance: bool = Field(default=False, description="Vendu avec cave ou parking")

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "surface_reelle_bati": 45,
                    "nombre_pieces_principales": 2,
                    "code_postal": "75011",
                    "latitude": 48.8590,
                    "longitude": 2.3800,
                    "a_dependance": True,
                }
            ]
        }
    )

    @field_validator("code_postal")
    @classmethod
    def code_postal_parisien(cls, valeur: str) -> str:
        if valeur not in CODES_POSTAUX_PARIS:
            raise ValueError("code postal parisien attendu (75001 à 75020, ou 75116)")
        return valeur


class Estimation(BaseModel):
    prix_m2: float
    prix_total: int
    version_modele: str


@app.post("/predict")
def predict(appartement: Appartement, request: Request) -> Estimation:
    modele = request.app.state.modele
    if modele is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    X = preparer_X(pd.DataFrame([appartement.model_dump()]))
    prix_m2 = float(modele.predict(X)[0])
    observabilite.PRIX_M2.observe(prix_m2)
    # Ajouté à la ligne de log de la requête par le middleware.
    request.state.log = {
        "entrees": appartement.model_dump(),
        "prix_m2": round(prix_m2),
        "commit": commit(),
        "version_modele": request.app.state.version,
    }
    return Estimation(
        prix_m2=round(prix_m2),
        prix_total=round(prix_m2 * appartement.surface_reelle_bati),
        version_modele=request.app.state.version,
    )


@app.get("/health")
def health(request: Request) -> dict:
    return {
        "status": "ok",
        "modele_charge": request.app.state.modele is not None,
        "version_modele": request.app.state.version,
        # Permet à la CI de vérifier que le déploiement sert le nouveau commit.
        "commit": commit(),
    }


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    """Métriques au format texte Prometheus."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

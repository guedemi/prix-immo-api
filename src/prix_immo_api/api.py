"""API d'estimation du prix des appartements parisiens.

Lancement : ``uv run uvicorn prix_immo_api.api:app --reload``
Le modèle est lu dans ``MODEL_PATH`` (défaut : models/model.joblib) et sa
version dans le ``metrics.json`` du même dossier. Logs JSON sur la sortie
standard et métriques Prometheus sur /metrics (voir observabilite.py).
/explain ajoute une explication rédigée par l'API Claude (voir explication.py).
"""

import json
import logging
import os
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field, field_validator

from prix_immo_api import explication, observabilite
from prix_immo_api.train import MODELS_DIR, preparer_X

logger = logging.getLogger(__name__)

CODES_POSTAUX_PARIS = {f"750{i:02d}" for i in range(1, 21)} | {"75116"}


def chemin_modele() -> Path:
    return Path(os.environ.get("MODEL_PATH", MODELS_DIR / "model.joblib"))


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modèle, la référence et le client Claude une seule fois."""
    chemin = chemin_modele()
    app.state.modele = None
    app.state.version = "inconnue"
    app.state.medianes = {}
    # None si aucune clé : /explain renvoie alors raison « cle_absente ».
    app.state.client_llm = explication.creer_client()
    app.state.quota = explication.Quota()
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
    reference = chemin.with_name("reference_stats.json")
    if reference.exists():
        app.state.medianes = json.loads(reference.read_text(encoding="utf-8")).get(
            "prix_m2_median_code_postal", {}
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


class EstimationExpliquee(Estimation):
    prix_m2_median_code_postal: float | None = Field(
        description="Médiane des ventes 2023-2024 du code postal"
    )
    explication: str | None = Field(description="null si l'explication a échoué")
    raison: str | None = Field(
        description="Pourquoi l'explication est null : cle_absente, delai_depasse, "
        "refus, tronquee, erreur_api…"
    )


def modele_charge(request: Request):
    modele = request.app.state.modele
    if modele is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")
    return modele


def estimer(appartement: Appartement, request: Request) -> Estimation:
    """Prédiction commune à /predict et /explain."""
    X = preparer_X(pd.DataFrame([appartement.model_dump()]))
    prix_m2 = float(modele_charge(request).predict(X)[0])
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


@app.post("/predict")
def predict(appartement: Appartement, request: Request) -> Estimation:
    return estimer(appartement, request)


def secondes_avant_minuit_utc() -> int:
    maintenant = datetime.now(UTC)
    demain = (maintenant + timedelta(days=1)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    return int((demain - maintenant).total_seconds()) + 1


@app.post("/explain")
def explain(appartement: Appartement, request: Request) -> EstimationExpliquee:
    """Prédiction et explication en langage naturel (API Claude).

    Renvoie toujours la prédiction ; si l'explication échoue, elle vaut null
    et ``raison`` dit pourquoi. 429 au-delà du plafond journalier d'appels.
    """
    modele_charge(request)
    quota = request.app.state.quota
    if not quota.consommer():
        observabilite.EXPLAIN_QUOTA_RESTANT.set(0)
        raise HTTPException(
            status_code=429,
            detail=f"Plafond de {quota.limite} explications par jour atteint ; "
            "/predict reste disponible.",
            headers={"Retry-After": str(secondes_avant_minuit_utc())},
        )
    observabilite.EXPLAIN_QUOTA_RESTANT.set(quota.restant)

    estimation = estimer(appartement, request)
    # 75116 (nord du 16e) est enregistré sous 75016 dans DVF.
    code_postal = appartement.code_postal
    cle = "75016" if code_postal == "75116" else code_postal
    mediane = request.app.state.medianes.get(cle)
    resultat = explication.expliquer(
        request.app.state.client_llm,
        appartement.model_dump(),
        estimation.prix_m2,
        estimation.prix_total,
        mediane,
    )

    if resultat.statut != "cle_absente":  # pas d'appel, donc pas de métrique LLM
        observabilite.LLM_APPELS.labels(resultat.statut).inc()
        observabilite.LLM_TOKENS.labels("entree").inc(resultat.tokens_entree)
        observabilite.LLM_TOKENS.labels("sortie").inc(resultat.tokens_sortie)
        observabilite.LLM_LATENCE.observe(resultat.latence_s)
    request.state.log |= {
        "llm_statut": resultat.statut,
        "llm_modele": resultat.modele,
        "llm_repli": resultat.repli,
        "llm_tokens_entree": resultat.tokens_entree,
        "llm_tokens_sortie": resultat.tokens_sortie,
        "llm_latence_ms": round(resultat.latence_s * 1000, 1),
    }
    return EstimationExpliquee(
        **estimation.model_dump(),
        prix_m2_median_code_postal=mediane,
        explication=resultat.explication,
        raison=resultat.raison,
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

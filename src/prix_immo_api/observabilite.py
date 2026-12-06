"""Logs JSON structurés et métriques Prometheus de l'API.

Chaque requête produit une ligne JSON sur la sortie standard (lue par Render)
et alimente les métriques exposées sur /metrics.
"""

import json
import logging
import sys
import time
import uuid
from datetime import UTC, datetime

from fastapi import FastAPI, Request
from prometheus_client import Counter, Gauge, Histogram
from starlette.routing import Match

# --- Logs --------------------------------------------------------------------


class FormatJSON(logging.Formatter):
    """Une ligne JSON par enregistrement ; les champs viennent de ``extra``."""

    def format(self, record: logging.LogRecord) -> str:
        ligne = {
            "timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(
                timespec="milliseconds"
            ),
            # « level » : nom reconnu par Render pour classer les logs JSON.
            "level": record.levelname,
            "message": record.getMessage(),
            **getattr(record, "champs", {}),
        }
        return json.dumps(ligne, ensure_ascii=False, default=str)


class SortieStandard(logging.StreamHandler):
    """Écrit dans le ``sys.stdout`` courant, pas celui de l'import.

    Ainsi, la capture de sortie de pytest (capsys) voit aussi les logs.
    """

    def __init__(self):
        super().__init__(sys.stdout)

    @property
    def stream(self):
        return sys.stdout

    @stream.setter
    def stream(self, _):
        pass


logger_requetes = logging.getLogger("prix_immo_api.requetes")
if not logger_requetes.handlers:
    _handler = SortieStandard()
    _handler.setFormatter(FormatJSON())
    logger_requetes.addHandler(_handler)
    logger_requetes.setLevel(logging.INFO)
    # Pas de propagation : évite un doublon si un handler racine est configuré.
    logger_requetes.propagate = False

# --- Métriques Prometheus ---------------------------------------------------

REQUETES = Counter(
    "http_requests", "Requêtes HTTP traitées", ["methode", "route", "statut"]
)
LATENCE = Histogram(
    "http_request_duration_seconds",
    "Latence des requêtes HTTP",
    ["methode", "route"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
)
PRIX_M2 = Histogram(
    "prix_m2_predit",
    "Prix au m² prédits par /predict (€/m²)",
    buckets=(4000, 6000, 8000, 9000, 10000, 11000, 12000, 14000, 17000, 20000, 25000),
)
ERREURS_VALIDATION = Counter(
    "erreurs_validation", "Requêtes rejetées par la validation (422)", ["route"]
)

# --- Appels au LLM (/explain) ---
LLM_APPELS = Counter(
    "llm_appels", "Appels à l'API Claude par statut (succes, refus…)", ["statut"]
)
LLM_TOKENS = Counter(
    "llm_tokens", "Tokens consommés par les appels à l'API Claude", ["type"]
)
LLM_LATENCE = Histogram(
    "llm_latence_seconds",
    "Latence des appels à l'API Claude",
    buckets=(0.5, 1, 2, 3, 5, 8, 12, 15, 20, 30),
)
EXPLAIN_QUOTA_RESTANT = Gauge(
    "explain_quota_restant", "Appels /explain restants aujourd'hui (UTC)"
)


def nom_route(app: FastAPI, request: Request) -> str:
    """Modèle de route (« /predict ») et non chemin brut.

    Les chemins inconnus (robots, fautes de frappe) sont regroupés sous
    « inconnue » pour ne pas créer une série de métriques par URL.
    """
    for route in app.router.routes:
        correspondance, _ = route.matches(request.scope)
        if correspondance == Match.FULL:
            return route.path
    return "inconnue"


def installer(app: FastAPI) -> None:
    """Ajoute le middleware de logs et de métriques à l'application."""

    @app.middleware("http")
    async def journaliser(request: Request, call_next):
        debut = time.perf_counter()
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        request.state.request_id = request_id
        route = nom_route(app, request)
        statut = 500
        try:
            reponse = await call_next(request)
            statut = reponse.status_code
            reponse.headers["X-Request-ID"] = request_id
            return reponse
        finally:
            duree = time.perf_counter() - debut
            REQUETES.labels(request.method, route, str(statut)).inc()
            LATENCE.labels(request.method, route).observe(duree)
            if statut == 422:
                ERREURS_VALIDATION.labels(route).inc()
            champs = {
                "request_id": request_id,
                "methode": request.method,
                "route": route,
                "statut": statut,
                "latence_ms": round(duree * 1000, 1),
                # Champs ajoutés par l'endpoint (entrées, prédiction…).
                **getattr(request.state, "log", {}),
            }
            niveau = logging.ERROR if statut >= 500 else logging.INFO
            logger_requetes.log(niveau, "requete", extra={"champs": champs})

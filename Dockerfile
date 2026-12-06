# --- Étape 1 : construction de l'environnement avec uv -----------------------
FROM python:3.12-slim AS builder

# uv copié depuis l'image officielle (version épinglée, comme en local)
COPY --from=ghcr.io/astral-sh/uv:0.12.21 /uv /bin/

# Bytecode compilé à l'installation (démarrage plus rapide), copie des
# paquets plutôt que liens vers le cache, Python de l'image utilisé tel quel.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

# Dépendances seules : couche reconstruite uniquement si pyproject.toml ou
# uv.lock changent. --no-default-groups : ni dev, ni data (pyarrow).
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --no-install-project

# Code et modèle, puis installation du projet (éditable : PROJECT_ROOT
# calculé dans data.py pointe ainsi sur /app).
COPY README.md ./
COPY src/ src/
COPY models/ models/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups

# --- Étape 2 : image finale, sans uv ------------------------------------------
# Même image de base que le builder : le .venv référence /usr/local/bin/python3.12.
FROM python:3.12-slim

RUN useradd --system --no-create-home app

WORKDIR /app
COPY --from=builder /app /app

ENV PATH="/app/.venv/bin:$PATH" \
    MODEL_PATH=/app/models/model.joblib

# Utilisateur non root : l'application n'a besoin que de lire /app.
USER app

# Port d'écoute : variable PORT si elle est fournie (Render : 10000), sinon 8000.
EXPOSE 8000

# Pas de curl dans l'image slim : vérification en Python, sur le même port
# que l'API. Échoue aussi si l'API répond mais sans modèle chargé.
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import json, os, urllib.request; r = urllib.request.urlopen(f\"http://127.0.0.1:{os.environ.get('PORT', '8000')}/health\", timeout=3); exit(0 if json.load(r)['modele_charge'] else 1)"]

# Commit source, renvoyé par /health : permet de vérifier quelle image tourne.
# Placé en dernier : il change à chaque commit sans invalider le cache des
# couches précédentes.
ARG GIT_SHA=inconnu
ENV GIT_SHA=$GIT_SHA

# Forme shell pour substituer ${PORT} ; exec garde uvicorn en PID 1 (signaux).
# --no-access-log : l'API écrit déjà une ligne JSON par requête.
CMD ["sh", "-c", "exec uvicorn prix_immo_api.api:app --host 0.0.0.0 --port ${PORT:-8000} --no-access-log"]

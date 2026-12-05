FROM python:3.12-slim

# uv copié depuis l'image officielle (version épinglée, comme en local)
COPY --from=ghcr.io/astral-sh/uv:0.12.21 /uv /uvx /bin/

# Bytecode compilé à l'installation (démarrage plus rapide), copie des
# paquets plutôt que liens (le cache uv n'est pas dans l'image finale),
# Python de l'image utilisé tel quel (pas de téléchargement).
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0

WORKDIR /app

# 1. Dépendances seules : cette couche n'est reconstruite que si
#    pyproject.toml ou uv.lock changent, pas à chaque modification du code.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# 2. Code et modèle, puis installation du projet lui-même (rapide).
#    Installation éditable : PROJECT_ROOT (data.py) pointe ainsi sur /app.
COPY README.md ./
COPY src/ src/
COPY models/ models/
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

ENV PATH="/app/.venv/bin:$PATH" \
    MODEL_PATH=/app/models/model.joblib

# Utilisateur non root : l'application n'a besoin que de lire /app.
RUN useradd --system --no-create-home app
USER app

EXPOSE 8000

# Pas de curl dans l'image slim : vérification en Python. Échoue aussi si
# l'API répond mais sans modèle chargé.
HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD ["python", "-c", "import json, urllib.request; r = urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3); exit(0 if json.load(r)['modele_charge'] else 1)"]

CMD ["uvicorn", "prix_immo_api.api:app", "--host", "0.0.0.0", "--port", "8000"]

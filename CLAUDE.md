# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Projet

API d'estimation de prix immobiliers. Python 3.12, géré avec `uv` (backend de build `uv_build`, layout `src/`). Dépôt GitHub public : `guedemi/prix-immo-api`.

## Architecture

- `src/prix_immo_api/data.py` : pipeline de données. `download_dvf` récupère les CSV DVF géolocalisés d'Etalab dans `data/raw/` (années dans la constante `ANNEES`, à mettre à jour quand une nouvelle année complète est publiée) ; `clean_dvf` produit les ventes d'appartements ; le `main` écrit `data/processed/appartements_<dep>.parquet`.
- Règle de nettoyage non évidente : dans DVF, `valeur_fonciere` est le prix total de la mutation, répété sur chaque ligne. On exclut les mutations à plusieurs biens principaux (`TYPES_LOCAL_PRINCIPAUX`), mais on garde celles avec dépendances (caves, parkings) : elles représentent ~65 % des ventes parisiennes.
- Les bornes de `clean_dvf` (prix_m2 3 000–30 000 €) sont calibrées pour Paris.
- `src/prix_immo_api/train.py` : prédit `prix_m2` avec un `Pipeline` scikit-learn (`OrdinalEncoder` sur `code_postal` → `HistGradientBoostingRegressor` qui le traite comme catégoriel, `loss="absolute_error"` retenu car il baisse la MAE sur 2025). Toute prédiction doit passer par `preparer_X` (types attendus). Découpage **temporel** volontaire (train 2023-2024, test 2025) : ne pas le remplacer par un découpage aléatoire. Référence à battre : médiane du prix_m2 par code postal.
- `metrics.json` contient un champ `version` (horodatage UTC de l'entraînement) que l'API renvoie avec chaque prédiction.
- La MAPE sur le prix total est mathématiquement égale à la MAPE sur prix_m2 (la surface se simplifie).
- `src/prix_immo_api/api.py` : FastAPI. Le modèle est chargé une fois dans le `lifespan` (`app.state.modele`), depuis `MODEL_PATH` (défaut `models/model.joblib`) ; la version est lue dans le `metrics.json` voisin. Sans modèle, l'API démarre quand même : `/health` renvoie `modele_charge: false` et `/predict` répond 503. Le schéma `Appartement` (Pydantic) borne les entrées au périmètre d'entraînement (Paris, surface 9–300 m²) : élargir ces bornes suppose de réentraîner sur d'autres données.
- Les tests (`tests/`) utilisent des tables construites à la main ou synthétiques (`tests/synthetique.py`, partagé) : ils ne doivent dépendre ni d'internet ni de `data/` / `models/`. Les tests de l'API entraînent un petit modèle dans `tmp_path` et y pointent `MODEL_PATH` ; utiliser `with TestClient(app)` pour que le lifespan s'exécute.
- `Dockerfile` : `python:3.12-slim` + uv épinglé (même version qu'en local). Les dépendances sont installées dans une couche à part (`uv sync --no-install-project`) avant la copie du code, pour le cache. Le projet est installé en mode **éditable** : `PROJECT_ROOT` (calculé depuis `__file__` dans `data.py`) pointe ainsi sur `/app` ; une installation non éditable casserait les chemins par défaut (`MODEL_PATH` est quand même fixé explicitement dans l'image). Le HEALTHCHECK est en Python (pas de curl dans l'image slim) et échoue si `modele_charge` est faux.
- `src/prix_immo_api/__init__.py` : `main()` encore placeholder.

## Commandes

```bash
uv sync                                   # installer les dépendances (dont le groupe dev)
uv run pytest                             # tous les tests
uv run pytest tests/test_x.py::test_nom   # un seul test
uv run python -m prix_immo_api.data      # télécharge DVF Paris, nettoie, écrit le parquet
uv run python -m prix_immo_api.train     # entraîne et évalue, écrit models/model.joblib + metrics.json
uv run uvicorn prix_immo_api.api:app --reload   # API sur :8000, doc sur /docs
docker build -t prix-immo-api . && docker run --rm -p 8000:8000 prix-immo-api
uv run prix-immo-api                      # point d'entrée (prix_immo_api:main)
uv add <paquet>                           # ajouter une dépendance (ne pas éditer pyproject.toml à la main)
uv add --dev <paquet>                     # dépendance de développement
```

## Conventions

- `data/` est ignoré par git et ne doit jamais être commité. Dans `models/`, seuls `model.joblib` et `metrics.json` sont versionnés (modèle servi, < 10 Mo ; au-delà, passer à un stockage externe). Après un réentraînement, commiter les deux ensemble avec le code qui les a produits. Le `.joblib` dépend de la version de scikit-learn verrouillée dans `uv.lock` : la changer impose de réentraîner.
- Documentation, README et messages de commit en français.
- L'utilisateur souhaite qu'on lui explique chaque commande avant de l'exécuter.

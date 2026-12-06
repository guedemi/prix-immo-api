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
- Les tests (`tests/`) utilisent des tables construites à la main ou synthétiques (`tests/synthetique.py` : table synthétique et `APPARTEMENT` ; fixture `client` dans `tests/conftest.py`) : ils ne doivent dépendre ni d'internet ni de `data/` / `models/`. Les tests de l'API entraînent un petit modèle dans `tmp_path` et y pointent `MODEL_PATH` ; utiliser `with TestClient(app)` pour que le lifespan s'exécute.
- Dépendances : principales = ce que l'API importe ; groupe `data` = pyarrow (parquet, utilisé seulement par `data.py` et `train.py`) ; groupe `dev` = pytest, httpx, ruff. `[tool.uv] default-groups = ["dev", "data"]` fait tout installer en local. Rien de ce dont l'API ou les tests ont besoin ne doit aller dans `data` : l'image n'installe aucun groupe.
- `Dockerfile` en deux étapes. `builder` : `python:3.12-slim` + uv épinglé (même version qu'en local), dépendances dans une couche à part (`uv sync --frozen --no-default-groups --no-install-project`) avant la copie du code, pour le cache. Image finale : même base, ne reçoit que `/app` du builder (pas de uv). Les deux étapes doivent garder la même image de base et le chemin `/app` : le `.venv` référence `/usr/local/bin/python3.12`, et le projet est installé en mode **éditable** pour que `PROJECT_ROOT` (calculé depuis `__file__` dans `data.py`) pointe sur `/app` (`MODEL_PATH` est quand même fixé explicitement). `--no-default-groups` et non `--no-dev`, sinon le groupe `data` serait installé. HEALTHCHECK en Python (pas de curl dans l'image slim), échoue si `modele_charge` est faux. Image ~706 Mo.
- CI (`.github/workflows/ci.yml`), sur push et pull request vers `main` : job `tests` (ruff check, ruff format --check, pytest), puis job `docker` (build, `/health` avec `modele_charge` à true, `/predict`). `astral-sh/setup-uv` ne publie pas de tag majeur : l'épingler en version exacte (les autres actions sont référencées par leur tag majeur). Puis job `publish`, **uniquement sur push vers `main`** (jamais sur pull request) : Buildx + cache `type=gha`, connexion à ghcr.io avec `GITHUB_TOKEN` (permission `packages: write` limitée à ce job), image `ghcr.io/guedemi/prix-immo-api` taguée `sha-<commit court>` et `latest`. L'image est publique (visibilité héritée du dépôt). En production, déployer un tag `sha-…`, jamais `latest`. Puis job `deploy` (même condition) : appelle le secret `RENDER_DEPLOY_HOOK` avec `&imgURL=<image sha-… encodée pour URL>` (Render n'accepte qu'un changement de tag par rapport à l'image configurée dans le service), puis interroge `${{ vars.RENDER_URL }}/health` (https://prix-immo-api.onrender.com) jusqu'à ce que `commit` égale `github.sha` (10 min max ; l'instance gratuite met ~1 min à se réveiller), puis appelle `/predict`.
- Le commit est inscrit dans l'image au build (`--build-arg GIT_SHA`, variable `GIT_SHA`) et renvoyé par `/health` : c'est lui, et non `version_modele`, qui identifie un déploiement (la version du modèle ne change qu'au réentraînement). Tout build CI doit passer `GIT_SHA`.
- Port : `CMD` en forme shell (`exec uvicorn … --port ${PORT:-8000}`) ; Render fournit `PORT=10000`. Le HEALTHCHECK lit aussi `PORT`. Render ignore le HEALTHCHECK Docker : son Health Check Path est réglé sur `/health` dans le tableau de bord.
- `src/prix_immo_api/observabilite.py` : middleware unique (installé par `observabilite.installer(app)`) qui, pour chaque requête, écrit une ligne JSON sur stdout (logger `prix_immo_api.requetes`, `propagate=False`, champ `level` reconnu par Render) et alimente les métriques Prometheus (`http_requests_total`, `http_request_duration_seconds`, `prix_m2_predit`, `erreurs_validation_total`) exposées sur `/metrics`. Un endpoint ajoute des champs à sa ligne de log via `request.state.log` (c'est ainsi que `/predict` logue `entrees`, `prix_m2`, `commit`, `version_modele`). L'étiquette `route` est le modèle de route, jamais le chemin brut (sinon cardinalité illimitée) ; chemins inconnus → `inconnue`. Les métriques sont globales au processus : dans les tests, comparer avant/après (`REGISTRY.get_sample_value`), pas des valeurs absolues. uvicorn tourne avec `--no-access-log` (doublon texte).
- `src/prix_immo_api/drift.py` : PSI des entrées de `/predict` et `/explain` (lues dans des logs JSONL, lignes non JSON ou préfixées tolérées) contre `models/reference_stats.json`, écrit par `train.py` via `drift.calculer_reference` (déciles dédoublonnés des numériques, fréquences des catégorielles). Le même code découpe en intervalles à l'entraînement et à l'analyse : ne pas dupliquer cette logique. Seuil 0,2 ; sortie 1 si dérive. Le PSI ne voit que les entrées, pas une baisse de prix à caractéristiques égales. `scripts/simuler_trafic.py` lance l'API en sous-processus, rejoue des ventes 2025 du parquet et analyse `data/logs/simulation.jsonl`.
- `src/prix_immo_api/explication.py` + `POST /explain` : explication par l'API Claude (SDK `anthropic` 2.x, bâti sur `httpx2` ; vérifier tout usage du SDK dans le skill `claude-api` ou le paquet installé, ne rien supposer). `claude-opus-5-5`, `output_config={"effort": "low"}` (pas de paramètre `thinking` : toujours actif sur ce modèle), `client.beta.messages.create` avec `betas=["server-side-fallback-2026-07-01"]` et `fallbacks="default"`, client `Anthropic(timeout=15.0, max_retries=1)` créé une fois dans le lifespan (`app.state.client_llm`, None sans `ANTHROPIC_API_KEY`/`ANTHROPIC_AUTH_TOKEN`). `expliquer` ne lève jamais : statut `succes`/`cle_absente`/`delai_depasse`/`refus`/`tronquee`/`erreur_*` ; `/explain` renvoie toujours la prédiction, avec `explication: null` et `raison` en cas d'échec. Tester `stop_reason` avant `content` ; tokens = somme de `usage.iterations` (toutes les tentatives, repli compris). Plafond de 200 appels/jour UTC en mémoire (`explication.Quota`, `app.state.quota`) → 429 ; remis à zéro au redémarrage. Métriques `llm_appels_total{statut}`, `llm_tokens_total{type}`, `llm_latence_seconds`, `explain_quota_restant` ; champs `llm_*` dans le log JSON. La médiane par code postal vient de `reference_stats.json` (`prix_m2_median_code_postal`, écrit par `train.py`) ; 75116 → médiane du 75016.
- Tests de `/explain` (`tests/test_explain.py`) : client simulé injecté dans `app.state.client_llm`, réponses construites comme de vrais `BetaMessage` (`model_validate`) et vraies exceptions du SDK (requêtes `httpx2`). La fixture `client` retire les identifiants Anthropic de l'environnement : aucun test ne doit appeler l'API réelle.
- Ruff (règles E, F, I, B, UP, configurées dans `pyproject.toml`) : le code doit passer `ruff check` et `ruff format --check`, sinon la CI échoue.
- `src/prix_immo_api/__init__.py` : `main()` encore placeholder.

## Commandes

```bash
uv sync                                   # installer les dépendances (groupes dev et data inclus)
uv run ruff check --fix . && uv run ruff format .   # lint + formatage, à lancer avant de commiter
uv run pytest                             # tous les tests
uv run pytest tests/test_x.py::test_nom   # un seul test
uv run python -m prix_immo_api.data      # télécharge DVF Paris, nettoie, écrit le parquet
uv run python -m prix_immo_api.train     # entraîne et évalue, écrit models/model.joblib, metrics.json, reference_stats.json
uv run python -m prix_immo_api.drift <logs.jsonl>   # PSI des entrées par rapport à la référence
uv run python scripts/simuler_trafic.py --n 1000    # trafic simulé en local puis analyse de dérive
uv run uvicorn prix_immo_api.api:app --reload   # API sur :8000, doc sur /docs
docker build -t prix-immo-api . && docker run --rm -p 8000:8000 prix-immo-api
uv run prix-immo-api                      # point d'entrée (prix_immo_api:main)
uv add <paquet>                           # ajouter une dépendance (ne pas éditer pyproject.toml à la main)
uv add --dev <paquet>                     # dépendance de développement
uv add --group data <paquet>              # dépendance du pipeline de données uniquement
gh run watch                              # suivre la CI après un push
docker run --rm -p 8000:8000 ghcr.io/guedemi/prix-immo-api:latest   # image publiée par la CI
curl https://prix-immo-api.onrender.com/health   # production (réveil ~1 min si l'instance dort)
```

## Conventions

- `data/` est ignoré par git et ne doit jamais être commité. Dans `models/`, seuls `model.joblib`, `metrics.json` et `reference_stats.json` sont versionnés (modèle servi, < 10 Mo ; au-delà, passer à un stockage externe). Après un réentraînement, commiter les trois ensemble avec le code qui les a produits. Le `.joblib` dépend de la version de scikit-learn verrouillée dans `uv.lock` : la changer impose de réentraîner.
- Documentation, README et messages de commit en français.
- L'utilisateur souhaite qu'on lui explique chaque commande avant de l'exécuter.

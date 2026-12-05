# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Projet

API d'estimation de prix immobiliers. Python 3.12, géré avec `uv` (backend de build `uv_build`, layout `src/`). Dépôt GitHub public : `guedemi/prix-immo-api`.

## Architecture

- `src/prix_immo_api/data.py` : pipeline de données. `download_dvf` récupère les CSV DVF géolocalisés d'Etalab dans `data/raw/` (années dans la constante `ANNEES`, à mettre à jour quand une nouvelle année complète est publiée) ; `clean_dvf` produit les ventes d'appartements ; le `main` écrit `data/processed/appartements_<dep>.parquet`.
- Règle de nettoyage non évidente : dans DVF, `valeur_fonciere` est le prix total de la mutation, répété sur chaque ligne. On exclut les mutations à plusieurs biens principaux (`TYPES_LOCAL_PRINCIPAUX`), mais on garde celles avec dépendances (caves, parkings) : elles représentent ~65 % des ventes parisiennes.
- Les bornes de `clean_dvf` (prix_m2 3 000–30 000 €) sont calibrées pour Paris.
- `src/prix_immo_api/train.py` : prédit `prix_m2` avec un `Pipeline` scikit-learn (`OrdinalEncoder` sur `code_postal` → `HistGradientBoostingRegressor` qui le traite comme catégoriel, `loss="absolute_error"` retenu car il baisse la MAE sur 2025). Toute prédiction doit passer par `preparer_X` (types attendus). Découpage **temporel** volontaire (train 2023-2024, test 2025) : ne pas le remplacer par un découpage aléatoire. Référence à battre : médiane du prix_m2 par code postal.
- Les tests (`tests/`) utilisent des tables construites à la main ou synthétiques : ils ne doivent dépendre ni d'internet ni de `data/` / `models/`.
- La MAPE sur le prix total est mathématiquement égale à la MAPE sur prix_m2 (la surface se simplifie).
- `src/prix_immo_api/__init__.py` : `main()` encore placeholder. Framework d'API pas encore choisi : demander avant d'en imposer un.

## Commandes

```bash
uv sync                                   # installer les dépendances (dont le groupe dev)
uv run pytest                             # tous les tests
uv run pytest tests/test_x.py::test_nom   # un seul test
uv run python -m prix_immo_api.data      # télécharge DVF Paris, nettoie, écrit le parquet
uv run python -m prix_immo_api.train     # entraîne et évalue, écrit models/model.joblib + metrics.json
uv run prix-immo-api                      # point d'entrée (prix_immo_api:main)
uv add <paquet>                           # ajouter une dépendance (ne pas éditer pyproject.toml à la main)
uv add --dev <paquet>                     # dépendance de développement
```

## Conventions

- `data/` et `models/` sont ignorés par git : les jeux de données et modèles entraînés y vivent localement et ne doivent jamais être commités.
- Documentation, README et messages de commit en français.
- L'utilisateur souhaite qu'on lui explique chaque commande avant de l'exécuter.

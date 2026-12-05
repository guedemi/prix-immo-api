# prix-immo-api

Estimation du prix au m² des appartements à Paris à partir des ventes réelles enregistrées par l'administration fiscale.

À terme, le modèle sera exposé par une API. Pour l'instant, le projet contient le pipeline de données et l'entraînement du modèle.

## Données

[Demandes de valeurs foncières géolocalisées (DVF)](https://files.data.gouv.fr/geo-dvf/latest/csv/), publiées par Etalab sous Licence Ouverte. Elles recensent les ventes immobilières avec leur prix, la surface, le nombre de pièces et les coordonnées du bien.

Périmètre retenu : Paris (75), ventes de 2023 à 2025, appartements uniquement.

Nettoyage (`src/prix_immo_api/data.py`) :

- seules les ventes classiques (`Vente`) sont conservées : pas de VEFA, d'adjudication ni d'échange ;
- une vente qui comprend plusieurs biens principaux (deux appartements, appartement + local commercial) est exclue, car son prix est global ;
- une vente d'appartement avec cave ou parking est conservée, et marquée par la colonne `a_dependance` (deux tiers des ventes parisiennes) ;
- les lignes sans surface, sans prix ou sans coordonnées sont supprimées ;
- valeurs aberrantes retirées : surface hors de 9–300 m², prix hors de 3 000–30 000 €/m².

Résultat : environ 79 000 ventes.

## Installation

Il faut [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Utilisation

```bash
# Télécharge les fichiers DVF de Paris dans data/raw/ (une seule fois),
# nettoie et écrit data/processed/appartements_75.parquet
uv run python -m prix_immo_api.data

# Entraîne le modèle et l'évalue : écrit models/model.joblib et models/metrics.json
uv run python -m prix_immo_api.train

# Tests (sans internet ni données)
uv run pytest
```

Les dossiers `data/` et `models/` ne sont pas versionnés.

## Modèle

- Cible : prix au m².
- Variables : surface, nombre de pièces, code postal (catégoriel), latitude, longitude, présence d'une dépendance.
- Algorithme : `HistGradientBoostingRegressor` de scikit-learn (perte `absolute_error`) dans un `Pipeline`.
- Découpage **temporel** : entraînement sur 2023-2024, test sur 2025. On évalue ainsi le modèle sur des ventes postérieures à celles qu'il a vues, comme en production. Un découpage aléatoire donnerait un score trop optimiste.
- Référence à battre : le prix au m² médian du code postal, calculé sur 2023-2024.

### Résultats sur les ventes de 2025

| | MAE (€/m²) | MAPE sur le prix total |
|---|---:|---:|
| Référence : médiane du code postal | 1 859 | 20,1 % |
| Modèle | **1 685** | **18,3 %** |

Entraînement sur 51 036 ventes, test sur 28 238.

## Limites

- **Variables absentes de DVF.** Étage, ascenseur, état du bien, travaux, DPE, vue, extérieur, exposition : rien de tout cela n'est disponible. Deux appartements de même surface dans la même rue peuvent avoir des prix très différents, ce qui explique une bonne part de l'erreur restante.
- **Dérive des prix dans le temps.** Le modèle apprend les prix de 2023-2024. Le prix médian a baissé d'environ 2 % en 2025, et le modèle a tendance à surestimer. Il faut le réentraîner quand une nouvelle année est publiée.
- **Prix des dépendances inclus.** Pour les ventes avec cave ou parking, le prix total inclut la dépendance, ce qui gonfle légèrement le prix au m².
- **Paris uniquement.** Les bornes de nettoyage sont calibrées pour Paris. Les adapter avant d'utiliser un autre département.
- **Délai de publication.** DVF est publié par semestre, avec plusieurs mois de retard sur les ventes réelles.

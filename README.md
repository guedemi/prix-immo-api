# prix-immo-api

[![CI](https://github.com/guedemi/prix-immo-api/actions/workflows/ci.yml/badge.svg)](https://github.com/guedemi/prix-immo-api/actions/workflows/ci.yml)

**API en ligne : https://prix-immo-api.onrender.com** · [documentation interactive (`/docs`)](https://prix-immo-api.onrender.com/docs)

> L'API est hébergée sur une instance gratuite de Render, mise en veille après 15 minutes sans trafic. La première requête après une pause peut prendre **environ 1 minute**, le temps du réveil. Les suivantes sont immédiates.

Estimation du prix au m² des appartements à Paris à partir des ventes réelles enregistrées par l'administration fiscale.

Le projet contient le pipeline de données, l'entraînement du modèle et une API FastAPI qui sert les prédictions.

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

Les dépendances sont réparties en trois ensembles :

| Ensemble | Contenu | Installé par `uv sync` | Dans l'image Docker |
|---|---|---|---|
| principal | API et modèle (FastAPI, scikit-learn, pandas…) | oui | oui |
| groupe `data` | pyarrow, pour lire et écrire le parquet (téléchargement, entraînement) | oui | non |
| groupe `dev` | pytest, httpx, ruff | oui | non |

## Utilisation

```bash
# Télécharge les fichiers DVF de Paris dans data/raw/ (une seule fois),
# nettoie et écrit data/processed/appartements_75.parquet
uv run python -m prix_immo_api.data

# Entraîne le modèle et l'évalue : écrit model.joblib, metrics.json et
# reference_stats.json (référence pour la dérive) dans models/
uv run python -m prix_immo_api.train

# Tests (sans internet ni données)
uv run pytest

# Lint et formatage (vérifiés par la CI)
uv run ruff check .
uv run ruff format .
```

La CI GitHub Actions (`.github/workflows/ci.yml`) lance le lint, le formatage et les tests à chaque push et à chaque pull request sur `main`. Elle construit ensuite l'image Docker et vérifie `/health`, `/predict` et `/explain` dans le conteneur (sans clé Anthropic : `/explain` doit renvoyer la prédiction avec `raison: "cle_absente"`). Sur un push vers `main`, elle publie l'image sur ghcr.io, puis la déploie sur Render. Elle attend alors (10 minutes au plus) que `/health` en production renvoie le nouveau commit, puis appelle `/predict` et `/explain`. Ce dernier appel interroge réellement Claude (~0,01 $ par déploiement) : le job échoue si la clé est absente ou refusée (`cle_absente`, `erreur_authentification`) ; une panne passagère de l'API Claude ne produit qu'un avertissement.

Le dossier `data/` n'est pas versionné. Dans `models/`, seuls le modèle servi (`model.joblib`, moins de 400 Ko), ses métriques (`metrics.json`) et ses statistiques de référence (`reference_stats.json`) le sont. L'image Docker se construit ainsi sans réentraîner, et l'analyse de dérive compare toujours au modèle en service.

## API

Le modèle doit d'abord avoir été entraîné (voir ci-dessus).

```bash
uv run uvicorn prix_immo_api.api:app --reload
```

La documentation interactive est sur http://127.0.0.1:8000/docs. Le modèle est lu dans la variable d'environnement `MODEL_PATH` (par défaut `models/model.joblib`), et sa version dans le `metrics.json` du même dossier.

Exemple d'appel :

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"surface_reelle_bati": 45, "nombre_pieces_principales": 2, "code_postal": "75011",
       "latitude": 48.859, "longitude": 2.38, "a_dependance": true}'
```

```json
{"prix_m2": 10158.0, "prix_total": 457100, "version_modele": "20261205-202950"}
```

| Route | Rôle |
|---|---|
| `POST /predict` | Prix au m², prix total et version du modèle. Réponse 422 si une valeur sort des bornes (surface 9–300 m², 1–20 pièces, code postal parisien, coordonnées dans Paris) ; 503 si le modèle n'est pas chargé. |
| `POST /explain` | Même entrée et même prédiction que `/predict`, plus une explication rédigée par Claude (voir [/explain](#explain)). 429 au-delà de 200 appels par jour. |
| `GET /health` | Statut de l'API, chargement du modèle, version du modèle et commit de l'image. |
| `GET /metrics` | Métriques Prometheus (voir [Monitoring](#monitoring)). |

L'API écoute sur le port donné par la variable d'environnement `PORT` (fournie par Render), ou sur 8000 par défaut.

### /explain

`POST /explain` reçoit le même appartement que `/predict`. Il renvoie la même prédiction, le prix au m² médian du code postal (ventes 2023-2024) et une explication en 3 ou 4 phrases rédigée par Claude (`claude-opus-5-5`, effort `low`). L'explication compare l'estimation à la médiane de l'arrondissement, n'utilise que les chiffres fournis et rappelle ce que le modèle ignore (étage, état du logement, DPE).

```json
{"prix_m2": 10158.0, "prix_total": 457100, "version_modele": "20261206-222943",
 "prix_m2_median_code_postal": 10021.0,
 "explication": "…", "raison": null}
```

**La prédiction est toujours renvoyée.** Si l'explication ne peut pas être produite, `explication` vaut `null` et `raison` dit pourquoi :

| `raison` | Cause |
|---|---|
| `cle_absente` | aucun identifiant trouvé : ni `ANTHROPIC_API_KEY`, ni `ANTHROPIC_AUTH_TOKEN`, ni profil `ant auth login` (aucun appel n'est fait) |
| `delai_depasse` | pas de réponse en 15 s, après une nouvelle tentative |
| `refus` | Claude a refusé, y compris après le repli automatique sur un autre modèle |
| `tronquee` | réponse coupée par la limite de longueur |
| `erreur_authentification`, `erreur_limite_debit`, `erreur_api`, `erreur_connexion` | erreur renvoyée par l'API Claude ou réseau |

**Configuration :** sur le serveur, définir la variable d'environnement `ANTHROPIC_API_KEY` (sur Render : **Environment** du service ; c'est fait pour https://prix-immo-api.onrender.com). Le client est créé au démarrage : après avoir ajouté ou changé la clé, redémarrer le service. En local, la connexion `ant auth login` suffit : le SDK lit le profil qu'elle enregistre. Sans identifiant, `/explain` fonctionne mais renvoie toujours `raison: "cle_absente"`.

**Repli en cas de refus :** l'appel active le repli côté serveur (`fallbacks: "default"`, beta `server-side-fallback-2026-07-01`). Si Claude Opus 5.5 refuse la demande, l'API Claude la relance automatiquement sur le modèle recommandé pour ce type de refus. Le log indique alors `llm_repli: true` et le modèle qui a répondu.

#### Coût et garde-fous

Claude Opus 5.5 coûte 4 $ par million de tokens en entrée et 20 $ en sortie. Une explication consomme quelques centaines de tokens d'entrée et quelques centaines de tokens de sortie (le texte, plus la réflexion du modèle, toujours active). Cela fait **de l'ordre de 0,01 $ par appel**. Mesure en production (décembre 2026, appartement de l'exemple) : 393 tokens d'entrée, 288 de sortie, soit environ 0,007 $, en 5 s. Suivre la dépense réelle avec la métrique `llm_tokens_total`.

| Garde-fou | Valeur |
|---|---|
| Plafond d'appels | 200 `/explain` par jour (UTC) ; au-delà, réponse **429** avec un en-tête `Retry-After`. `/predict` reste disponible. |
| Longueur maximale | `max_tokens = 2048`, soit environ 0,04 $ de sortie au plus par tentative |
| Effort | `low` : moins de réflexion, donc moins de tokens et de latence |
| Délai | 15 s par tentative, une seule nouvelle tentative (30 s au pire) |

Au pire, avec un repli à chaque appel et des réponses de longueur maximale, le plafond limite la dépense à environ 20 $ par jour ; en usage normal, elle est de l'ordre de 2 $ par jour à plafond atteint.

Le compteur du plafond est **en mémoire** : il repart de zéro à chaque redémarrage (redéploiement, réveil de l'instance gratuite) et n'est pas partagé entre plusieurs processus. Pour une limite stricte, fixer aussi une limite de dépense dans la console Anthropic.

## Docker

L'image embarque le code et le modèle versionné dans `models/`. Elle tourne avec un utilisateur non root et vérifie `/health` toutes les 30 secondes.

```bash
docker build -t prix-immo-api .
docker run --rm -p 8000:8000 prix-immo-api
```

Puis, dans un autre terminal :

```bash
curl http://127.0.0.1:8000/health

curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"surface_reelle_bati": 45, "nombre_pieces_principales": 2, "code_postal": "75011",
       "latitude": 48.859, "longitude": 2.38, "a_dependance": true}'
```

Taille de l'image : environ 700 Mo. Le build se fait en deux étapes : uv n'est utilisé que pour construire l'environnement et n'est pas dans l'image finale. pyarrow n'y est pas installé, car l'API n'en a pas besoin.

## Utiliser l'image publiée

À chaque push sur `main`, une fois les tests passés, la CI publie l'image sur le GitHub Container Registry. Elle est publique : pas besoin de cloner le dépôt, ni de construire l'image, ni de se connecter.

```bash
docker pull ghcr.io/guedemi/prix-immo-api:latest
docker run --rm -p 8000:8000 ghcr.io/guedemi/prix-immo-api:latest
```

L'API est alors disponible sur http://127.0.0.1:8000 (voir l'exemple d'appel dans la section [API](#api)).

Deux tags sont publiés :

| Tag | Désigne | Usage |
|---|---|---|
| `latest` | la dernière image publiée depuis `main` ; change à chaque publication | essai rapide |
| `sha-<commit court>`, par exemple `sha-d550538` | l'image construite à partir de ce commit, à jamais | déploiement, retour arrière |

Pour savoir de quel commit vient une image `latest` :

```bash
docker image inspect ghcr.io/guedemi/prix-immo-api:latest \
  --format '{{index .Config.Labels "org.opencontainers.image.revision"}}'
```

## Monitoring

### Logs

Chaque requête écrit une ligne JSON sur la sortie standard. Les champs sont : `timestamp`, `level`, `request_id`, `methode`, `route`, `statut` et `latence_ms`. Pour `/predict`, la ligne contient aussi `entrees`, `prix_m2`, `commit` et `version_modele`. Le `request_id` est renvoyé dans l'en-tête `X-Request-ID` ; si le client envoie cet en-tête, l'API reprend sa valeur.

```json
{"timestamp": "2026-12-06T01:56:49.545+00:00", "level": "INFO", "message": "requete", "request_id": "b6af2d06944a46c7bdd0ddb4b55b5f54", "methode": "POST", "route": "/predict", "statut": 200, "latence_ms": 148.4, "entrees": {"surface_reelle_bati": 45.0, "nombre_pieces_principales": 2, "code_postal": "75011", "latitude": 48.859, "longitude": 2.38, "a_dependance": true}, "prix_m2": 10158, "commit": "test456", "version_modele": "20261206-015510"}
```

**Sur Render :** onglet **Logs** du service, avec une recherche par texte (par exemple `"route": "/predict"` ou `"statut": 422`). Les logs sont conservés 7 jours sur un espace de travail Hobby. Pour les garder plus longtemps, Render propose de les transférer vers un service externe (« log streams »). Pour une analyse ponctuelle, le raccourci Ctrl+Maj+C copie les logs affichés, qu'on colle dans un fichier `.jsonl`.

En local : `docker logs <conteneur>`, ou la sortie du terminal d'`uvicorn`.

### Métriques

`GET /metrics` expose les métriques au format Prometheus, à collecter par un serveur Prometheus ou un service compatible :

| Métrique | Type | Contenu |
|---|---|---|
| `http_requests_total{methode, route, statut}` | compteur | requêtes par route et code de réponse |
| `http_request_duration_seconds{methode, route}` | histogramme | latence par route |
| `prix_m2_predit` | histogramme | distribution des prix au m² prédits |
| `erreurs_validation_total{route}` | compteur | requêtes rejetées en 422 |
| `llm_appels_total{statut}` | compteur | appels à l'API Claude par `/explain`, par statut (`succes`, `refus`, `delai_depasse`…) |
| `llm_tokens_total{type}` | compteur | tokens consommés (`entree`, `sortie`), toutes tentatives comprises |
| `llm_latence_seconds` | histogramme | durée des appels à l'API Claude |
| `explain_quota_restant` | jauge | appels `/explain` restants aujourd'hui |

Les logs de `/explain` contiennent aussi `llm_statut`, `llm_modele`, `llm_repli`, `llm_tokens_entree`, `llm_tokens_sortie` et `llm_latence_ms`.

Les chemins qui ne correspondent à aucune route sont regroupés sous `route="inconnue"`.

### Dérive des données

À l'entraînement, `train.py` enregistre `models/reference_stats.json` : les déciles des variables numériques et la fréquence de chaque code postal. Ce fichier sert de référence pour mesurer la dérive. `drift.py` lit un fichier de logs, calcule le PSI (*Population Stability Index*) de chaque variable d'entrée par rapport à cette référence, et signale celles qui dépassent 0,2.

```bash
# Analyse d'un fichier de logs (sortie 1 si une variable dérive)
uv run python -m prix_immo_api.drift chemin/vers/logs.jsonl

# Simulation en local : lance l'API, lui envoie 1 000 ventes de 2025,
# écrit data/logs/simulation.jsonl puis l'analyse
uv run python scripts/simuler_trafic.py --n 1000
```

Lecture du PSI : en dessous de 0,1, stable ; entre 0,1 et 0,2, dérive modérée ; au-dessus de 0,2, dérive significative. En dessous de 100 prédictions, le résultat est peu fiable.

Sur les ventes de 2025, tous les PSI restent sous 0,03 : les appartements vendus ressemblent à ceux de 2023-2024. Le PSI ne surveille que les **entrées**. Il ne détecte pas une baisse des prix à caractéristiques égales : pour cela, il faut comparer les prédictions aux prix réels publiés par DVF.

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

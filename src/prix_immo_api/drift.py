"""Détection de dérive des entrées de l'API par le PSI (Population Stability Index).

La référence (``models/reference_stats.json``) est calculée par ``train.py`` sur
les données d'entraînement. Ce module compare à cette référence les entrées
reçues par ``/predict``, lues dans les logs JSON de l'API.

Usage : ``uv run python -m prix_immo_api.drift <logs.jsonl> [--seuil 0.2]``

Lecture du PSI : < 0,1 stable ; 0,1 à 0,2 dérive modérée ; > 0,2 dérive
significative.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

NUMERIQUES = [
    "surface_reelle_bati",
    "nombre_pieces_principales",
    "latitude",
    "longitude",
]
CATEGORIELLES = ["code_postal", "a_dependance"]
# Routes dont les logs contiennent les entrées d'une prédiction.
ROUTES_PREDICTION = ("/predict", "/explain")

SEUIL_PSI = 0.2
# Proportion plancher : évite ln(0) quand un intervalle ou une modalité est vide.
EPSILON = 1e-4
# En dessous, le PSI est trop bruité pour conclure.
MIN_OBSERVATIONS = 100


def proportions_par_intervalle(valeurs: pd.Series, bornes: list[float]) -> np.ndarray:
    """Part des valeurs dans chaque intervalle délimité par ``bornes``.

    Les intervalles sont ]-inf, b0], ]b0, b1], ..., ]bn, +inf[ : len(bornes) + 1.
    """
    valeurs = pd.to_numeric(valeurs, errors="coerce").dropna().to_numpy(float)
    indices = np.searchsorted(bornes, valeurs, side="left")
    comptes = np.bincount(indices, minlength=len(bornes) + 1)
    return comptes / max(len(valeurs), 1)


def frequences(valeurs: pd.Series) -> dict[str, float]:
    return valeurs.dropna().astype(str).value_counts(normalize=True).to_dict()


def calculer_reference(df: pd.DataFrame) -> dict:
    """Statistiques de référence : déciles des numériques, fréquences des catégories."""
    reference = {"lignes": len(df), "numeriques": {}, "categorielles": {}}
    for col in NUMERIQUES:
        valeurs = pd.to_numeric(df[col], errors="coerce").dropna().astype(float)
        quantiles = np.quantile(valeurs, np.linspace(0, 1, 11))
        # Bornes internes dédoublonnées : une variable discrète (nombre de
        # pièces) a des déciles égaux, qui donneraient des intervalles vides.
        bornes = sorted(set(quantiles[1:-1].round(6).tolist()))
        reference["numeriques"][col] = {
            "quantiles": quantiles.round(6).tolist(),
            "bornes": bornes,
            "proportions": proportions_par_intervalle(valeurs, bornes)
            .round(6)
            .tolist(),
        }
    for col in CATEGORIELLES:
        reference["categorielles"][col] = {
            k: round(v, 6) for k, v in frequences(df[col]).items()
        }
    return reference


def psi(attendu, observe) -> float:
    attendu = np.clip(np.asarray(attendu, dtype=float), EPSILON, None)
    observe = np.clip(np.asarray(observe, dtype=float), EPSILON, None)
    return float(np.sum((observe - attendu) * np.log(observe / attendu)))


def psi_numerique(ref: dict, valeurs: pd.Series) -> float:
    return psi(ref["proportions"], proportions_par_intervalle(valeurs, ref["bornes"]))


def psi_categoriel(ref: dict[str, float], valeurs: pd.Series) -> float:
    observees = frequences(valeurs)
    modalites = sorted(set(ref) | set(observees))  # y compris les nouvelles
    return psi(
        [ref.get(m, 0.0) for m in modalites],
        [observees.get(m, 0.0) for m in modalites],
    )


def analyser(entrees: pd.DataFrame, reference: dict, seuil: float = SEUIL_PSI):
    """PSI de chaque variable ; colonne ``derive`` vraie au-dessus du seuil."""
    lignes = []
    for col, ref in reference["numeriques"].items():
        lignes.append((col, psi_numerique(ref, entrees[col])))
    for col, ref in reference["categorielles"].items():
        lignes.append((col, psi_categoriel(ref, entrees[col])))
    resultat = pd.DataFrame(lignes, columns=["variable", "psi"])
    resultat["derive"] = resultat["psi"] > seuil
    return resultat


def lire_entrees(chemin: Path) -> pd.DataFrame:
    """Entrées des prédictions réussies (/predict, /explain), lues dans des logs JSONL.

    Les lignes non JSON (démarrage d'uvicorn, préfixes ajoutés par un
    hébergeur) sont ignorées : on lit à partir de la première accolade.
    """
    entrees = []
    with Path(chemin).open(encoding="utf-8") as f:
        for ligne in f:
            debut = ligne.find("{")
            if debut < 0:
                continue
            try:
                log = json.loads(ligne[debut:])
            except json.JSONDecodeError:
                continue
            if log.get("route") in ROUTES_PREDICTION and log.get("statut") == 200:
                entrees.append(log["entrees"])
    return pd.DataFrame(entrees, columns=NUMERIQUES + CATEGORIELLES)


def rapport(resultat: pd.DataFrame, n: int, seuil: float = SEUIL_PSI) -> str:
    lignes = [f"Prédictions analysées : {n}"]
    if n < MIN_OBSERVATIONS:
        lignes.append(
            f"Attention : moins de {MIN_OBSERVATIONS} observations, PSI peu fiable."
        )
    for r in resultat.itertuples():
        etat = "DÉRIVE" if r.derive else "ok"
        lignes.append(f"  {r.variable:28} PSI {r.psi:6.3f}  {etat}")
    derivees = resultat.loc[resultat["derive"], "variable"].tolist()
    lignes.append(
        f"Variables au-dessus de {seuil} : {', '.join(derivees)}"
        if derivees
        else f"Aucune variable au-dessus de {seuil}."
    )
    return "\n".join(lignes)


def main(argv: list[str] | None = None) -> int:
    from prix_immo_api.train import MODELS_DIR

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("logs", type=Path, help="fichier de logs JSONL de l'API")
    parser.add_argument(
        "--reference", type=Path, default=MODELS_DIR / "reference_stats.json"
    )
    parser.add_argument("--seuil", type=float, default=SEUIL_PSI)
    args = parser.parse_args(argv)

    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    entrees = lire_entrees(args.logs)
    if entrees.empty:
        print("Aucun appel /predict réussi dans ce fichier.")
        return 1
    resultat = analyser(entrees, reference, args.seuil)
    print(rapport(resultat, len(entrees), args.seuil))
    # Code de sortie 1 en cas de dérive : utilisable dans une tâche planifiée.
    return 1 if resultat["derive"].any() else 0


if __name__ == "__main__":
    sys.exit(main())

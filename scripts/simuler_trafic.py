"""Simule du trafic réaliste sur l'API locale, puis analyse la dérive.

Lance l'API (uvicorn) avec ses logs redirigés vers un fichier JSONL, lui envoie
des ventes de 2025 tirées du parquet, l'arrête, puis lance drift.py sur les logs.

Usage : uv run python scripts/simuler_trafic.py [--n 500] [--seed 0]
Prérequis : data/processed/appartements_75.parquet et models/model.joblib.
"""

import argparse
import socket
import subprocess
import sys
import time

import pandas as pd
import requests

from prix_immo_api import drift
from prix_immo_api.data import PROCESSED_DIR, PROJECT_ROOT
from prix_immo_api.train import VARIABLES

LOGS = PROJECT_ROOT / "data" / "logs" / "simulation.jsonl"


def port_libre() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def ventes_2025(n: int, seed: int) -> list[dict]:
    df = pd.read_parquet(PROCESSED_DIR / "appartements_75.parquet")
    df = df[df["date_mutation"].dt.year == 2025]
    echantillon = df.sample(n=min(n, len(df)), random_state=seed)[VARIABLES]
    # Valeurs manquantes → null en JSON (NaN n'est pas du JSON valide).
    echantillon = echantillon.astype(object).where(echantillon.notna(), None)
    return echantillon.to_dict(orient="records")


def attendre(url: str, delai: float = 30) -> None:
    fin = time.monotonic() + delai
    while time.monotonic() < fin:
        try:
            if requests.get(f"{url}/health", timeout=1).json()["modele_charge"]:
                return
        except requests.RequestException:
            pass
        time.sleep(0.3)
    raise RuntimeError(f"L'API n'a pas démarré en {delai} s (logs : {LOGS})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, default=500, help="nombre de ventes")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    ventes = ventes_2025(args.n, args.seed)
    port = port_libre()
    url = f"http://127.0.0.1:{port}"
    LOGS.parent.mkdir(parents=True, exist_ok=True)

    with LOGS.open("w", encoding="utf-8") as sortie:
        serveur = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "prix_immo_api.api:app"]
            + ["--port", str(port), "--no-access-log"],
            stdout=sortie,
            stderr=subprocess.DEVNULL,  # messages de démarrage d'uvicorn
            cwd=PROJECT_ROOT,
        )
        try:
            attendre(url)
            statuts = {}
            with requests.Session() as session:
                for vente in ventes:
                    r = session.post(f"{url}/predict", json=vente, timeout=10)
                    statuts[r.status_code] = statuts.get(r.status_code, 0) + 1
        finally:
            serveur.terminate()
            serveur.wait(timeout=10)

    print(f"{len(ventes)} ventes de 2025 envoyées, statuts : {statuts}")
    print(f"Logs : {LOGS.relative_to(PROJECT_ROOT)}\n")
    return drift.main([str(LOGS)])


if __name__ == "__main__":
    sys.exit(main())

"""Téléchargement et nettoyage des données DVF géolocalisées (Etalab).

Point d'entrée : ``uv run python -m prix_immo_api.data``
"""

from collections.abc import Iterable
from pathlib import Path

import pandas as pd
import requests

BASE_URL = "https://files.data.gouv.fr/geo-dvf/latest/csv"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

# 3 dernières années complètes disponibles (vérifié le 2026-12-05 :
# 2021 à 2025 publiées, 2025 couvre bien du 2 janvier au 31 décembre).
ANNEES = (2023, 2024, 2025)

# Biens « principaux » : une mutation qui en contient plusieurs a un prix
# global non attribuable à un seul local. Les dépendances (caves, parkings)
# ne comptent pas.
TYPES_LOCAL_PRINCIPAUX = {
    "Appartement",
    "Maison",
    "Local industriel. commercial ou assimilé",
}

COLONNES = [
    "date_mutation",
    "valeur_fonciere",
    "surface_reelle_bati",
    "nombre_pieces_principales",
    "code_postal",
    "longitude",
    "latitude",
    "a_dependance",
    "prix_m2",
]


def download_dvf(departement: str, annees: Iterable[int] = ANNEES) -> list[Path]:
    """Télécharge les CSV DVF d'un département dans data/raw/.

    Un fichier déjà présent n'est pas retéléchargé. Retourne les chemins locaux.
    """
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    chemins = []
    for annee in annees:
        chemin = RAW_DIR / f"dvf_{annee}_{departement}.csv.gz"
        if chemin.exists():
            print(f"Déjà présent : {chemin.name}")
        else:
            url = f"{BASE_URL}/{annee}/departements/{departement}.csv.gz"
            print(f"Téléchargement : {url}")
            # Écriture dans un .part puis renommage : un téléchargement
            # interrompu ne laisse pas un fichier tronqué considéré comme présent.
            partiel = chemin.with_suffix(chemin.suffix + ".part")
            with requests.get(url, stream=True, timeout=60) as reponse:
                reponse.raise_for_status()
                with partiel.open("wb") as f:
                    for bloc in reponse.iter_content(chunk_size=1 << 20):
                        f.write(bloc)
            partiel.rename(chemin)
        chemins.append(chemin)
    return chemins


def load_dvf(chemins: Iterable[Path]) -> pd.DataFrame:
    """Lit et concatène des CSV DVF bruts."""
    return pd.concat(
        (
            pd.read_csv(
                chemin,
                dtype={"code_postal": str, "code_commune": str, "id_parcelle": str},
                low_memory=False,
            )
            for chemin in chemins
        ),
        ignore_index=True,
    )


def clean_dvf(
    df: pd.DataFrame,
    surface_min: float = 9,
    surface_max: float = 300,
    prix_m2_min: float = 3_000,
    prix_m2_max: float = 30_000,
) -> pd.DataFrame:
    """Garde les ventes d'un appartement seul, avec prix au m² plausible.

    Ajoute ``a_dependance`` : la vente inclut aussi une cave ou un parking.
    """
    # Mutations à un seul bien principal, comptées avant tout filtrage pour
    # écarter aussi les ventes « appartement + local commercial ».
    nb_principaux = (
        df["type_local"].isin(TYPES_LOCAL_PRINCIPAUX).groupby(df["id_mutation"]).sum()
    )
    mutations_simples = nb_principaux.index[nb_principaux == 1]
    # Calculé avant filtrage : les lignes « Dépendance » disparaissent ensuite.
    mutations_avec_dependance = df.loc[df["type_local"] == "Dépendance", "id_mutation"]
    df = df.assign(a_dependance=df["id_mutation"].isin(mutations_avec_dependance))

    df = df[
        df["id_mutation"].isin(mutations_simples)
        & (df["nature_mutation"] == "Vente")
        & (df["type_local"] == "Appartement")
    ]
    df = df.dropna(
        subset=["surface_reelle_bati", "valeur_fonciere", "longitude", "latitude"]
    )
    df = df.assign(prix_m2=df["valeur_fonciere"] / df["surface_reelle_bati"])
    df = df[
        df["surface_reelle_bati"].between(surface_min, surface_max)
        & df["prix_m2"].between(prix_m2_min, prix_m2_max)
    ]
    return (
        df[COLONNES]
        .assign(
            date_mutation=lambda d: pd.to_datetime(d["date_mutation"]),
            nombre_pieces_principales=lambda d: d["nombre_pieces_principales"].astype(
                "Int64"
            ),
        )
        .reset_index(drop=True)
    )


def main(departement: str = "75") -> None:
    brut = load_dvf(download_dvf(departement))
    propre = clean_dvf(brut)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    sortie = PROCESSED_DIR / f"appartements_{departement}.parquet"
    propre.to_parquet(sortie, index=False)

    print(f"Lignes avant nettoyage : {len(brut):,}")
    print(f"Lignes après nettoyage : {len(propre):,}")
    print(f"Écrit : {sortie.relative_to(PROJECT_ROOT)}")
    print(propre["prix_m2"].describe().round(0))


if __name__ == "__main__":
    main()

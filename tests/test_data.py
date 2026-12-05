import pandas as pd
import pytest

from prix_immo_api.data import COLONNES, clean_dvf


def ligne(
    id_mutation, type_local="Appartement", surface=50.0, valeur=500_000.0, **autres
):
    """Une ligne DVF brute (Paris 11e par défaut)."""
    return {
        "id_mutation": id_mutation,
        "date_mutation": "2024-03-15",
        "nature_mutation": "Vente",
        "valeur_fonciere": valeur,
        "type_local": type_local,
        "surface_reelle_bati": surface,
        "nombre_pieces_principales": 2.0,
        "code_postal": "75011",
        "longitude": 2.38,
        "latitude": 48.86,
        **autres,
    }


@pytest.fixture
def propre():
    brut = pd.DataFrame(
        [
            ligne("simple"),
            ligne("maison", type_local="Maison", surface=100.0),
            ligne("deux_apparts", surface=40.0, valeur=900_000.0),
            ligne("deux_apparts", surface=50.0, valeur=900_000.0),
            ligne("avec_cave", surface=60.0, valeur=600_000.0),
            ligne("avec_cave", type_local="Dépendance", surface=None, valeur=600_000.0),
            ligne("aberrant", surface=20.0, valeur=20_000.0),  # 1 000 €/m²
            ligne("sans_surface", surface=None),
        ]
    )
    return clean_dvf(brut)


def valeurs(df):
    # id_mutation n'est pas conservé : on identifie les ventes par leur prix.
    return set(df["valeur_fonciere"])


def test_colonnes(propre):
    assert list(propre.columns) == COLONNES


def test_vente_simple_conservee(propre):
    vente = propre[propre["valeur_fonciere"] == 500_000]
    assert len(vente) == 1
    assert vente["prix_m2"].iloc[0] == 10_000
    assert not vente["a_dependance"].iloc[0]


def test_seules_les_deux_ventes_valides_restent(propre):
    # Exclues : maison, deux appartements, aberrant, sans surface.
    assert valeurs(propre) == {500_000, 600_000}


def test_vente_avec_cave_conservee_et_marquee(propre):
    vente = propre[propre["valeur_fonciere"] == 600_000]
    assert len(vente) == 1
    assert vente["a_dependance"].iloc[0]
    assert vente["surface_reelle_bati"].iloc[0] == 60


def test_types(propre):
    assert pd.api.types.is_datetime64_any_dtype(propre["date_mutation"])
    assert propre["a_dependance"].dtype == bool

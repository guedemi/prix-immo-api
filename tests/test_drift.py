import json

import pytest

from prix_immo_api.drift import (
    analyser,
    calculer_reference,
    lire_entrees,
    psi,
)
from tests.synthetique import table_synthetique


@pytest.fixture(scope="module")
def reference():
    return calculer_reference(table_synthetique(n=5000, seed=0))


def test_psi_identique_nul():
    assert psi([0.2, 0.3, 0.5], [0.2, 0.3, 0.5]) == 0


def test_reference_structure(reference):
    surface = reference["numeriques"]["surface_reelle_bati"]
    assert len(surface["quantiles"]) == 11
    assert len(surface["proportions"]) == len(surface["bornes"]) + 1
    assert sum(surface["proportions"]) == pytest.approx(1)
    assert sum(reference["categorielles"]["code_postal"].values()) == pytest.approx(1)


def test_sans_derive(reference):
    # Même distribution, autre tirage : PSI proche de 0 partout.
    resultat = analyser(table_synthetique(n=5000, seed=1), reference)
    assert (resultat["psi"] < 0.05).all()
    assert not resultat["derive"].any()


def test_decalage_numerique(reference):
    decale = table_synthetique(n=5000, seed=1)
    decale["surface_reelle_bati"] += 30
    resultat = analyser(decale, reference).set_index("variable")
    assert resultat.loc["surface_reelle_bati", "psi"] > 0.2
    # Seule la variable décalée est signalée.
    assert resultat["derive"].sum() == 1


def test_decalage_categoriel(reference):
    decale = table_synthetique(n=5000, seed=1).assign(code_postal="75006")
    resultat = analyser(decale, reference).set_index("variable")
    assert resultat.loc["code_postal", "psi"] > 0.2
    assert resultat.loc["code_postal", "derive"]


def test_lire_entrees(tmp_path):
    entrees = {
        "surface_reelle_bati": 45.0,
        "nombre_pieces_principales": 2,
        "code_postal": "75011",
        "latitude": 48.859,
        "longitude": 2.38,
        "a_dependance": True,
    }
    lignes = [
        "INFO:     Started server process [1]",  # ligne non JSON d'uvicorn
        json.dumps({"route": "/predict", "statut": 200, "entrees": entrees}),
        json.dumps({"route": "/predict", "statut": 422}),
        json.dumps({"route": "/health", "statut": 200}),
        # Préfixe ajouté par un hébergeur avant le JSON
        "2026-12-06 prix-immo-api "
        + json.dumps({"route": "/predict", "statut": 200, "entrees": entrees}),
    ]
    chemin = tmp_path / "logs.jsonl"
    chemin.write_text("\n".join(lignes) + "\n")
    df = lire_entrees(chemin)
    assert len(df) == 2
    assert df["code_postal"].tolist() == ["75011", "75011"]

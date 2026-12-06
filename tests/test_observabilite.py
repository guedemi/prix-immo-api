import json

from prometheus_client import REGISTRY

from tests.synthetique import APPARTEMENT


def lignes_json(capsys) -> list[dict]:
    return [json.loads(ligne) for ligne in capsys.readouterr().out.splitlines()]


def valeur(nom: str, **labels) -> float:
    return REGISTRY.get_sample_value(nom, labels) or 0.0


def test_log_predict(client, capsys, monkeypatch):
    monkeypatch.setenv("GIT_SHA", "abc1234")
    capsys.readouterr()  # ignore ce qui précède
    reponse = client.post("/predict", json=APPARTEMENT)

    (log,) = lignes_json(capsys)
    assert {"timestamp", "level", "request_id", "route", "statut", "latence_ms"} <= (
        log.keys()
    )
    assert log["route"] == "/predict"
    assert log["statut"] == 200
    assert log["latence_ms"] >= 0
    assert log["request_id"] == reponse.headers["X-Request-ID"]
    assert log["entrees"]["code_postal"] == APPARTEMENT["code_postal"]
    assert log["prix_m2"] == reponse.json()["prix_m2"]
    assert log["commit"] == "abc1234"
    assert log["version_modele"] == "test-v1"


def test_log_request_id_fourni(client, capsys):
    capsys.readouterr()
    reponse = client.get("/health", headers={"X-Request-ID": "mon-id"})
    (log,) = lignes_json(capsys)
    assert log["request_id"] == reponse.headers["X-Request-ID"] == "mon-id"
    assert "entrees" not in log  # champs propres à /predict


def test_log_erreur_validation(client, capsys):
    capsys.readouterr()
    client.post("/predict", json=APPARTEMENT | {"surface_reelle_bati": 5})
    (log,) = lignes_json(capsys)
    assert log["statut"] == 422
    assert "prix_m2" not in log


def test_metrics(client):
    avant = {
        "ok": valeur(
            "http_requests_total", methode="POST", route="/predict", statut="200"
        ),
        "erreurs": valeur("erreurs_validation_total", route="/predict"),
        "prix": valeur("prix_m2_predit_count"),
    }
    client.post("/predict", json=APPARTEMENT)
    client.post("/predict", json=APPARTEMENT | {"code_postal": "69001"})

    reponse = client.get("/metrics")
    assert reponse.status_code == 200
    assert reponse.headers["content-type"].startswith("text/plain")
    for nom in (
        "http_requests_total",
        "http_request_duration_seconds_bucket",
        "prix_m2_predit_bucket",
        "erreurs_validation_total",
    ):
        assert nom in reponse.text

    ok = valeur("http_requests_total", methode="POST", route="/predict", statut="200")
    assert ok == avant["ok"] + 1
    assert valeur("erreurs_validation_total", route="/predict") == avant["erreurs"] + 1
    assert valeur("prix_m2_predit_count") == avant["prix"] + 1


def test_route_inconnue_regroupee(client):
    avant = valeur("http_requests_total", methode="GET", route="inconnue", statut="404")
    client.get("/wp-admin")
    apres = valeur("http_requests_total", methode="GET", route="inconnue", statut="404")
    assert apres == avant + 1

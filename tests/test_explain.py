"""Tests de /explain avec un client Anthropic simulé : aucun appel réseau."""

import json
from types import SimpleNamespace

import anthropic
import httpx2
import pytest
from anthropic.types.beta import BetaMessage
from prometheus_client import REGISTRY

from prix_immo_api import explication
from tests.synthetique import APPARTEMENT

MEDIANE_75011 = 10_021


class ClientSimule:
    """Imite ``client.beta.messages.create`` et enregistre chaque appel."""

    def __init__(self, reponse=None, erreur=None):
        self.reponse, self.erreur, self.appels = reponse, erreur, []
        self.beta = SimpleNamespace(messages=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.appels.append(kwargs)
        if self.erreur is not None:
            raise self.erreur
        return self.reponse


def iteration(type_, entree, sortie):
    return {
        "type": type_,
        "model": "claude-opus-5-5" if type_ == "message" else "claude-opus-5",
        "input_tokens": entree,
        "output_tokens": sortie,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }


def message(texte="Explication.", stop_reason="end_turn", iterations=None):
    """Vraie réponse du SDK (BetaMessage validé), pas un simple dictionnaire."""
    return BetaMessage.model_validate(
        {
            "id": "msg_test",
            "type": "message",
            "role": "assistant",
            "model": "claude-opus-5" if iterations else "claude-opus-5-5",
            "content": [{"type": "text", "text": texte}] if texte else [],
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {
                "input_tokens": 400,
                "output_tokens": 150,
                "iterations": iterations,
            },
        }
    )


def requete_http():
    return httpx2.Request("POST", "https://api.anthropic.com/v1/messages")


@pytest.fixture
def avec_client(client):
    """Installe un client simulé dans l'application démarrée."""

    def installer(simule):
        client.app.state.client_llm = simule
        return simule

    return installer


def valeur(nom, **labels):
    return REGISTRY.get_sample_value(nom, labels) or 0.0


def explain(client):
    reponse = client.post("/explain", json=APPARTEMENT)
    assert reponse.status_code == 200
    corps = reponse.json()
    # La prédiction est toujours là, quel que soit le sort de l'explication.
    assert corps["prix_m2"] > 0 and corps["prix_total"] > 0
    assert corps["prix_m2_median_code_postal"] == MEDIANE_75011
    return corps


@pytest.fixture(autouse=True)
def medianes(client):
    client.app.state.medianes = {"75011": MEDIANE_75011, "75016": 11_111}


def test_succes(client, avec_client, capsys):
    simule = avec_client(ClientSimule(message("Le prix estimé est proche.")))
    avant = {
        "appels": valeur("llm_appels_total", statut="succes"),
        "tokens": valeur("llm_tokens_total", type="entree"),
        "latence": valeur("llm_latence_seconds_count"),
    }
    capsys.readouterr()

    corps = explain(client)
    assert corps["explication"] == "Le prix estimé est proche."
    assert corps["raison"] is None

    # Paramètres de l'appel
    (appel,) = simule.appels
    assert appel["model"] == "claude-opus-5-5"
    assert appel["output_config"] == {"effort": "low"}
    assert appel["betas"] == ["server-side-fallback-2026-07-01"]
    assert appel["fallbacks"] == "default"
    for mot in ("3 ou 4 phrases", "médian", "étage", "DPE"):
        assert mot in appel["system"]
    contenu = appel["messages"][0]["content"]
    assert "Paris 11e" in contenu and str(MEDIANE_75011) in contenu
    # Mêmes chiffres que la réponse JSON (le total n'est pas recalculé à partir
    # du prix au m² arrondi).
    assert f"Prix au m² estimé : {round(corps['prix_m2'])} €" in contenu
    assert f"Prix total estimé : {corps['prix_total']} €" in contenu

    # Log JSON et métriques
    (log,) = [json.loads(ligne) for ligne in capsys.readouterr().out.splitlines()]
    assert log["route"] == "/explain"
    assert log["llm_statut"] == "succes"
    assert log["llm_tokens_entree"] == 400 and log["llm_tokens_sortie"] == 150
    assert log["llm_latence_ms"] >= 0
    assert log["llm_repli"] is False
    assert valeur("llm_appels_total", statut="succes") == avant["appels"] + 1
    assert valeur("llm_tokens_total", type="entree") == avant["tokens"] + 400
    assert valeur("llm_latence_seconds_count") == avant["latence"] + 1


def test_delai_depasse(client, avec_client):
    avec_client(ClientSimule(erreur=anthropic.APITimeoutError(request=requete_http())))
    corps = explain(client)
    assert corps["explication"] is None
    assert corps["raison"] == "delai_depasse"


def test_erreur_api(client, avec_client):
    erreur = anthropic.InternalServerError(
        "panne",
        response=httpx2.Response(500, request=requete_http()),
        body=None,
    )
    avec_client(ClientSimule(erreur=erreur))
    corps = explain(client)
    assert corps["explication"] is None
    assert corps["raison"] == "erreur_api"


def test_cle_absente(client):
    # La fixture retire les identifiants : l'API a démarré sans client.
    assert client.app.state.client_llm is None
    avant = valeur("llm_appels_total", statut="cle_absente")
    corps = explain(client)
    assert corps["explication"] is None
    assert corps["raison"] == "cle_absente"
    assert valeur("llm_appels_total", statut="cle_absente") == avant  # aucun appel


def test_creer_client(monkeypatch):
    # Sans identifiant (fixture sans_identifiants_anthropic), pas de client.
    assert explication.creer_client() is None
    monkeypatch.setenv("ANTHROPIC_API_KEY", "cle-de-test")  # aucun appel n'est fait
    client = explication.creer_client()
    assert client.timeout == 15.0
    assert client.max_retries == 1


def test_refus(client, avec_client):
    # Le modèle demandé puis le modèle de repli ont refusé : toute la chaîne.
    refus = message(
        texte=None,
        stop_reason="refusal",
        iterations=[
            iteration("message", 400, 0),
            iteration("fallback_message", 420, 0),
        ],
    )
    avec_client(ClientSimule(refus))
    corps = explain(client)
    assert corps["explication"] is None
    assert corps["raison"] == "refus"


def test_repli_reussi(client, avec_client, capsys):
    # Refus du modèle demandé, réponse du modèle de repli : c'est un succès,
    # et les tokens des deux tentatives sont comptés.
    reponse = message(
        "Explication du modèle de repli.",
        iterations=[
            iteration("message", 400, 0),
            iteration("fallback_message", 420, 160),
        ],
    )
    avec_client(ClientSimule(reponse))
    capsys.readouterr()
    corps = explain(client)
    assert corps["explication"] == "Explication du modèle de repli."
    (log,) = [json.loads(ligne) for ligne in capsys.readouterr().out.splitlines()]
    assert log["llm_repli"] is True
    assert log["llm_modele"] == "claude-opus-5"
    assert log["llm_tokens_entree"] == 820 and log["llm_tokens_sortie"] == 160


def test_reponse_tronquee(client, avec_client):
    avec_client(ClientSimule(message("Début de phr", stop_reason="max_tokens")))
    corps = explain(client)
    assert corps["explication"] is None
    assert corps["raison"] == "tronquee"


def test_plafond_atteint(client, avec_client):
    simule = avec_client(ClientSimule(message()))
    client.app.state.quota = explication.Quota(limite=2)
    for _ in range(2):
        explain(client)
    reponse = client.post("/explain", json=APPARTEMENT)
    assert reponse.status_code == 429
    assert int(reponse.headers["Retry-After"]) > 0
    assert len(simule.appels) == 2  # pas d'appel au LLM au-delà du plafond
    assert valeur("explain_quota_restant") == 0
    # /predict reste disponible
    assert client.post("/predict", json=APPARTEMENT).status_code == 200


def test_quota_remis_a_zero_chaque_jour():
    quota = explication.Quota(limite=1)
    assert quota.consommer() and not quota.consommer()
    quota.jour = "2000-01-01"  # simule le passage à un nouveau jour
    assert quota.consommer()


def test_arrondissement():
    assert explication.arrondissement("75001") == "1er"
    assert explication.arrondissement("75011") == "11e"
    assert explication.arrondissement("75116") == "16e"


def test_explain_75116_utilise_mediane_75016(client, avec_client):
    simule = avec_client(ClientSimule(message()))
    reponse = client.post("/explain", json=APPARTEMENT | {"code_postal": "75116"})
    assert reponse.json()["prix_m2_median_code_postal"] == 11_111
    assert "Paris 16e" in simule.appels[0]["messages"][0]["content"]


def test_creer_client_configuration_invalide(monkeypatch, tmp_path):
    # Dossier de configuration imposé mais inexistant : le SDK échoue à la
    # création ; l'API doit démarrer quand même, sans client.
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", str(tmp_path / "absent"))
    assert explication.creer_client() is None

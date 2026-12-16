"""Explication en langage naturel d'une estimation, par l'API Claude.

Le client Anthropic est créé une fois au démarrage de l'API (``creer_client``)
puis passé à ``expliquer`` : les tests y substituent un client simulé.
``expliquer`` ne lève jamais d'exception : en cas d'échec, l'explication vaut
None et le statut dit pourquoi, pour que /explain renvoie toujours la prédiction.
"""

import logging
import threading
import time
from dataclasses import dataclass, field
from datetime import UTC, datetime

import anthropic

logger = logging.getLogger(__name__)

MODELE = "claude-opus-5-5"
DELAI_S = 15.0  # par tentative ; un délai dépassé est retenté → ~30 s au pire
NOUVELLES_TENTATIVES = 1
# Réflexion toujours active sur Opus 5.5 (même en effort low) : marge pour elle
# en plus des 3-4 phrases. Plafonne le coût de sortie à ~0,04 $ par appel.
MAX_TOKENS = 2048
PLAFOND_JOURNALIER = 200

SYSTEME = """\
Tu expliques à un particulier une estimation du prix d'un appartement à Paris, \
produite par un modèle statistique entraîné sur les ventes réelles de 2023-2024 \
(base DVF).

Réponds en français, en 3 ou 4 phrases, sans titre, sans liste ni mise en forme.
- N'utilise que les chiffres fournis dans la demande ; n'en invente ni n'en \
calcule aucun autre.
- Compare le prix au m² estimé au prix au m² médian de l'arrondissement fourni.
- Rappelle que le modèle ignore notamment l'étage, l'état du logement et le \
DPE, qui peuvent faire varier sensiblement le prix réel.
- Reste factuel : pas de conseil d'achat ou de vente."""


def creer_client() -> anthropic.Anthropic | None:
    """Client configuré pour /explain, ou None si aucun identifiant n'est trouvé.

    Le SDK cherche lui-même : ANTHROPIC_API_KEY (serveur), ANTHROPIC_AUTH_TOKEN
    ou le profil d'``ant auth login`` (poste de développement). Sans aucun
    identifiant, il crée quand même le client et n'échoue qu'à la requête (avec
    une TypeError) : on le détecte ici pour répondre « cle_absente » sans appel.
    """
    try:
        client = anthropic.Anthropic(timeout=DELAI_S, max_retries=NOUVELLES_TENTATIVES)
    except Exception:
        # Configuration d'identifiants invalide (profil illisible…) : l'API doit
        # démarrer quand même, /explain répondra « cle_absente ».
        logger.exception("Client Anthropic non créé")
        return None
    sources = (client.api_key, client.auth_token, client.credentials)
    return None if all(s is None for s in sources) else client


def arrondissement(code_postal: str) -> str:
    numero = 16 if code_postal == "75116" else int(code_postal[-2:])
    return "1er" if numero == 1 else f"{numero}e"


def message_utilisateur(
    appartement: dict, prix_m2: float, prix_total: int, mediane: float | None
) -> str:
    """Données de l'estimation, telles que /explain les renvoie.

    ``prix_m2`` et ``prix_total`` sont les valeurs déjà arrondies de la réponse :
    recalculer le total à partir du prix au m² arrondi donnerait un autre
    chiffre que le JSON (ex. 457 110 au lieu de 457 100).
    """
    surface = appartement["surface_reelle_bati"]
    lignes = [
        f"Arrondissement : Paris {arrondissement(appartement['code_postal'])} "
        f"(code postal {appartement['code_postal']})",
        f"Surface : {surface:g} m²",
        f"Nombre de pièces : {appartement['nombre_pieces_principales']}",
        "Vendu avec cave ou parking : "
        + ("oui" if appartement.get("a_dependance") else "non"),
        f"Prix au m² estimé : {round(prix_m2)} €",
        f"Prix total estimé : {prix_total} €",
        f"Prix au m² médian de l'arrondissement (ventes 2023-2024) : {round(mediane)} €"
        if mediane is not None
        else "Prix au m² médian de l'arrondissement : non disponible",
    ]
    return "\n".join(lignes)


@dataclass
class Resultat:
    statut: str  # succes, cle_absente, delai_depasse, refus, tronquee, erreur_*
    explication: str | None = None
    tokens_entree: int = 0
    tokens_sortie: int = 0
    latence_s: float = 0.0
    modele: str | None = None  # modèle qui a répondu (diffère si repli)
    repli: bool = False

    @property
    def raison(self) -> str | None:
        return None if self.statut == "succes" else self.statut


def compter_tokens(usage) -> tuple[int, int]:
    """Tokens de toutes les tentatives (refus + repli), sinon de l'appel seul.

    ``usage.iterations`` détaille chaque tentative quand un repli a eu lieu ;
    le ``usage`` de premier niveau ne couvre que la tentative finale.
    """
    iterations = getattr(usage, "iterations", None) or [usage]
    return (
        sum(it.input_tokens or 0 for it in iterations),
        sum(it.output_tokens or 0 for it in iterations),
    )


def expliquer(
    client,
    appartement: dict,
    prix_m2: float,
    prix_total: int,
    mediane: float | None,
) -> Resultat:
    if client is None:
        return Resultat("cle_absente")
    debut = time.perf_counter()
    try:
        reponse = client.beta.messages.create(
            model=MODELE,
            max_tokens=MAX_TOKENS,
            output_config={"effort": "low"},
            # Repli côté serveur : en cas de refus, l'API relance la même
            # requête sur le modèle recommandé pour la catégorie du refus.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            system=SYSTEME,
            messages=[
                {
                    "role": "user",
                    "content": message_utilisateur(
                        appartement, prix_m2, prix_total, mediane
                    ),
                }
            ],
        )
    # Du plus précis au plus général. APITimeoutError avant APIConnectionError,
    # dont elle est une sous-classe.
    except anthropic.APITimeoutError:
        statut = "delai_depasse"
    except anthropic.AuthenticationError:
        statut = "erreur_authentification"
    except anthropic.RateLimitError:  # encore limité après la nouvelle tentative
        statut = "erreur_limite_debit"
    except anthropic.APIStatusError:
        statut = "erreur_api"
    except anthropic.APIConnectionError:
        statut = "erreur_connexion"
    else:
        statut = None
    if statut is not None:
        return Resultat(statut, latence_s=time.perf_counter() - debut)

    tokens_entree, tokens_sortie = compter_tokens(reponse.usage)
    resultat = Resultat(
        statut="succes",
        tokens_entree=tokens_entree,
        tokens_sortie=tokens_sortie,
        latence_s=time.perf_counter() - debut,
        modele=reponse.model,
        repli=any(
            it.type == "fallback_message" for it in reponse.usage.iterations or []
        ),
    )
    # stop_reason d'abord : sur un refus, le contenu est vide ou partiel.
    if reponse.stop_reason == "refusal":  # toute la chaîne de repli a refusé
        resultat.statut = "refus"
    elif reponse.stop_reason == "max_tokens":
        resultat.statut = "tronquee"
    else:
        texte = " ".join(b.text for b in reponse.content if b.type == "text").strip()
        if texte:
            resultat.explication = texte
        else:
            resultat.statut = "reponse_vide"
    return resultat


@dataclass
class Quota:
    """Plafond d'appels par jour (UTC), compté en mémoire.

    Remis à zéro au redémarrage du processus, et propre à chaque processus.
    """

    limite: int = PLAFOND_JOURNALIER
    jour: str = ""
    appels: int = 0
    _verrou: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def consommer(self) -> bool:
        """Réserve un appel ; False si le plafond du jour est atteint."""
        aujourd_hui = datetime.now(UTC).date().isoformat()
        with self._verrou:
            if self.jour != aujourd_hui:
                self.jour, self.appels = aujourd_hui, 0
            if self.appels >= self.limite:
                return False
            self.appels += 1
            return True

    @property
    def restant(self) -> int:
        return max(self.limite - self.appels, 0)

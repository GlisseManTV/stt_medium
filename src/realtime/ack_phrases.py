"""Phrases d'attente vocales contextuelles (sélection heuristique, sans LLM).

Remplace le « je regarde » statique par une sélection basée sur le transcript
utilisateur :

- 3 pools d'ack : ``recherche`` (mots-clés question/recherche), ``rapide``
  (transcript court ou salutation) et ``generique`` (défaut neutre) ;
- 1 pool de ``fillers`` émis si l'attente du résultat dure trop longtemps.

La sélection est 100 % locale (mot-clés + longueur), testable et déterministe
(graine injectable). Une mémoire module-level évite de répéter immédiatement
la phrase du tour précédent.
"""

import random
import re
import unicodedata
from typing import Optional

# ---------------------------------------------------------------------------
# Pools de phrases françaises (accent OK : XTTS gère bien l'accent).
# ---------------------------------------------------------------------------

ACK_POOL_RECHERCHE = [
    "je regarde ça",
    "un instant, je vérifie",
    "je vais voir ça tout de suite",
    "je vérifie ça",
    "un moment, je cherche",
]

ACK_POOL_RAPIDE = [
    "un instant",
    "juste une seconde",
    "un petit instant",
    "patientez une seconde",
]

ACK_POOL_GENERIQUE = [
    "un instant",
    "je regarde",
    "patience, j'y suis presque",
    "un moment, s'il vous plaît",
    "je vous réponds juste après",
]

FILLER_POOL = [
    "encore un petit instant",
    "je continue à chercher",
    "ne quittez pas, j'arrive",
    "encore quelques secondes",
    "je finis de préparer ça",
]

# Pools accessibles par catégorie (utilisé par les tests et ``select_ack``).
ACK_POOLS = {
    "recherche": ACK_POOL_RECHERCHE,
    "rapide": ACK_POOL_RAPIDE,
    "generique": ACK_POOL_GENERIQUE,
}

# ---------------------------------------------------------------------------
# Heuristiques sur le transcript (sans LLM).
# ---------------------------------------------------------------------------

# Sous-chaînes indiquant une recherche / une question factuelle. Le texte est
# normalisé (minuscule, SANS accent, apostrophes supprimées, ponctuation →
# espace) ; les motifs sont écrits sans accent : « meteo » couvre « météo »,
# « actualite » couvre « actualité », « ou » couvre « où », « temps quil fait »
# couvre « temps qu'il fait » (apostrophe supprimée, sans espace).
_RECHERCHE_KEYWORDS = (
    "recherche", "cherche", "trouve", "meteo", "temps quil fait",
    "actualite", "news", "qui est", "quand", "ou", "prix",
    "comment ca marche",
)

# Salutations / phrases courtoises très courtes (comparées mot à mot sur la
# forme normalisée : l'apostrophe étant supprimée, « d'accord » est stocké
# sous sa forme normalisée « daccord »).
_SALUTATIONS = (
    "salut", "bonjour", "bonsoir", "coucou", "hey", "hello", "allo",
    "merci", "ok", "daccord",
)

# Transcript considéré « court » en nombre de mots.
_COURT_MAX_MOTS = 4


def _normaliser(texte: str) -> str:
    """Minuscule + suppression des accents + apostrophes supprimées.

    La normalisation aligne le texte sur la forme des mots-clés (déjà écrits
    sans accent) et SUPPRIME les apostrophes (sans insérer d'espace) pour que
    « temps qu'il fait » corresponde au mot-clé « temps quil fait » et
    « d'accord » à « daccord ». Les autres caractères de ponctuation sont
    remplacés par des espaces pour la segmentation en mots.
    """
    texte = texte.lower().strip()
    texte = unicodedata.normalize("NFD", texte)
    texte = "".join(c for c in texte if unicodedata.category(c) != "Mn")
    texte = texte.replace("'", "").replace("\u2019", "")
    return "".join(c if (c.isalnum() or c.isspace()) else " " for c in texte)


def classer_transcript(transcript: Optional[str]) -> str:
    """Classe le transcript en ``recherche`` / ``rapide`` / ``generique``.

    Heuristiques SUR LE TRANSCRIPT uniquement :
    - ``recherche`` : contient un mot-clé de recherche/question ;
    - ``rapide`` : transcript court (≤ 4 mots) ou salutation ;
    - ``generique`` : tout le reste (défaut).
    """
    if not transcript:
        return "generique"
    normalise = _normaliser(transcript)
    if not normalise:
        return "generique"
    mots = normalise.split()
    # Salutation en premier : « bonjour », « merci » sont courts et ne
    # doivent PAS être avalés par un mot-clé de recherche trop générique.
    if any(mot in _SALUTATIONS for mot in mots):
        return "rapide"
    if any(mot in normalise for mot in _RECHERCHE_KEYWORDS):
        return "recherche"
    if len(mots) <= _COURT_MAX_MOTS:
        return "rapide"
    return "generique"


# ---------------------------------------------------------------------------
# Sélection avec anti-répétition immédiate (mémoire module-level).
# ---------------------------------------------------------------------------

# Dernière phrase émise par contexte (« ack:recherche », « filler », ...).
_dernieres_phrases: dict[str, str] = {}


def _choisir(cle: str, pool: list, rng: random.Random) -> str:
    """Tire une phrase du pool en évitant la dernière émise pour ``cle``.

    Si le pool ne contient qu'une phrase ou deux, la contrainte d'anti-
    répétition peut être inapplicable : la rotation retombe alors sur le
    premier choix possible.
    """
    candidates = [p for p in pool if p != _dernieres_phrases.get(cle)]
    if not candidates:
        candidates = pool
    phrase = rng.choice(candidates)
    _dernieres_phrases[cle] = phrase
    return phrase


def select_ack(transcript: Optional[str], seed: Optional[int] = None) -> str:
    """Sélectionne un ack contextuel pour le transcript de l'utilisateur.

    Args:
        transcript: transcription Whisper du tour (peut être ``None``).
        seed: graine RNG pour un test déterministe (sinon aléatoire).

    Returns:
        Une phrase du pool correspondant à la catégorie détectée, distincte
        de celle utilisée au tour précédent pour cette catégorie.
    """
    categorie = classer_transcript(transcript)
    rng = random.Random(seed) if seed is not None else random
    return _choisir(f"ack:{categorie}", ACK_POOLS[categorie], rng)


def select_filler(last_ack: Optional[str] = None, seed: Optional[int] = None) -> str:
    """Sélectionne une phrase de remplissage pour l'attente prolongée.

    Args:
        last_ack: ack prononcé au tour courant (le filler doit en être distinct).
        seed: graine RNG pour un test déterministe.

    Returns:
        Une phrase du pool filler, distincte du filler précédent et, si
        possible, de l'ack du tour.
    """
    rng = random.Random(seed) if seed is not None else random
    candidates = [p for p in FILLER_POOL
                  if p != _dernieres_phrases.get("filler")
                  and p != last_ack]
    if not candidates:
        candidates = [p for p in FILLER_POOL
                      if p != _dernieres_phrases.get("filler")] or FILLER_POOL
    phrase = rng.choice(candidates)
    _dernieres_phrases["filler"] = phrase
    return phrase


def reset_memoire() -> None:
    """Vide la mémoire d'anti-répétition (tests)."""
    _dernieres_phrases.clear()

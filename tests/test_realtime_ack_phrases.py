"""Tests de :mod:`src.realtime.ack_phrases` — sélection heuristique d'acks/fillers.

Vérifie : classement du transcript (recherche/rapide/générique), appartenance
aux pools, anti-répétition immédiate, détermination par graine, et
``select_filler`` (distinct de l'ack du tour).
"""

import pytest

from src.realtime.ack_phrases import (
    ACK_POOL_GENERIQUE,
    ACK_POOL_RAPIDE,
    ACK_POOL_RECHERCHE,
    FILLER_POOL,
    classer_transcript,
    reset_memoire,
    select_ack,
    select_filler,
)


@pytest.fixture(autouse=True)
def _memoire_propre():
    """Mémoire d'anti-répétition vidée entre chaque test."""
    reset_memoire()


# ---------------------------------------------------------------------------
# classer_transcript : heuristiques sur le transcript uniquement
# ---------------------------------------------------------------------------

class TestClasserTranscript:
    @pytest.mark.parametrize("transcript", [
        "cherche la météo de demain",
        "quelles sont les actualités du jour ?",
        "qui est le président ?",
        "où est la tour eiffel ?",
        "combien ça coûte le prix ?",
        "comment ça marche internet ?",
        "trouve-moi une news",
        "quand a lieu le prochain meeting ?",
        "quel temps qu'il fait à Paris ?",  # « temps qu'il fait » (apostrophe)
    ])
    def test_categorie_recherche(self, transcript):
        assert classer_transcript(transcript) == "recherche"

    @pytest.mark.parametrize("transcript", [
        "salut",
        "bonjour",
        "merci beaucoup",
        "ok d'accord",
        "et toi ?",  # court mais non salutation → rapide par longueur
    ])
    def test_categorie_rapide(self, transcript):
        assert classer_transcript(transcript) == "rapide"

    @pytest.mark.parametrize("transcript", [
        "peux-tu m'expliquer en détail le fonctionnement d'un moteur "
        "à combustion interne et ses avantages ?",
        "rdfa erg blh bwn mkzd lorem ipsum",  # hallucination Whisper : ni
        # mot-clé, ≥ 5 mots → générique. NB : un mot long unique (≤ 4 mots)
        # est classé « rapide » par la règle de longueur — acceptable : un
        # filler court reste pertinent pour une hallucination.
    ])
    def test_categorie_generique(self, transcript):
        assert classer_transcript(transcript) == "generique"

    @pytest.mark.parametrize("transcript", [None, "", "   "])
    def test_transcript_vide_generique(self, transcript):
        assert classer_transcript(transcript) == "generique"

    def test_recherche_prioritaire_sur_longueur(self):
        """Un transcript long contenant un mot-clé reste « recherche »."""
        assert classer_transcript(
            "pourrais-tu chercher sur le web les dernières actualités "
            "concernant le marché du travail à distance ?") == "recherche"


# ---------------------------------------------------------------------------
# select_ack : pool correct + détermination par graine
# ---------------------------------------------------------------------------

class TestSelectAck:
    def test_recherche_pool(self):
        phrase = select_ack("cherche la météo de demain", seed=42)
        assert phrase in ACK_POOL_RECHERCHE

    def test_rapide_pool(self):
        phrase = select_ack("salut", seed=1)
        assert phrase in ACK_POOL_RAPIDE

    def test_generique_pool(self):
        phrase = select_ack(
            "explique-moi précisément le cycle de l'eau dans la nature",
            seed=7)
        assert phrase in ACK_POOL_GENERIQUE

    def test_transcript_none_pool_generique(self):
        assert select_ack(None, seed=3) in ACK_POOL_GENERIQUE

    def test_deterministe_avec_graine(self):
        a = select_ack("cherche quelque chose", seed=123)
        reset_memoire()
        b = select_ack("cherche quelque chose", seed=123)
        assert a == b

    def test_anti_repetition_immediate(self):
        """Deux tirées consécutives ne peuvent jamais être identiques :
        l'anti-répétition immédiate exclut la dernière phrase émise pour ce
        contexte du pool candidat."""
        for _ in range(20):
            a = select_ack("cherche quelque chose")
            b = select_ack("cherche quelque chose")
            assert a != b
            assert a in ACK_POOL_RECHERCHE
            assert b in ACK_POOL_RECHERCHE

    def test_deux_calls_de_suite_distincts(self):
        a = select_ack("cherche quelque chose")
        b = select_ack("cherche quelque chose")
        assert a != b


# ---------------------------------------------------------------------------
# select_filler
# ---------------------------------------------------------------------------

class TestSelectFiller:
    def test_appartient_au_pool(self):
        assert select_filler(seed=5) in FILLER_POOL

    def test_distinct_de_last_ack(self):
        for _ in range(10):
            reset_memoire()
            filler = select_filler(last_ack="je regarde ça", seed=None)
            assert filler != "je regarde ça"
            assert filler in FILLER_POOL

    def test_anti_repetition_immediate(self):
        """Deux fillers consécutifs sont toujours distincts (la dernière
        phrase émise est exclue du pool candidat)."""
        for _ in range(20):
            a = select_filler()
            b = select_filler()
            assert a != b
            assert a in FILLER_POOL
            assert b in FILLER_POOL

    def test_deterministe_avec_graine(self):
        a = select_filler(seed=99)
        reset_memoire()
        b = select_filler(seed=99)
        assert a == b

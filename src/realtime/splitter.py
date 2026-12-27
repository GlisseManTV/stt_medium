"""Splitter de phrases pour le streaming LLM → TTS (mode direct V2).

Consomme les tokens du LLM au fil de l'eau et émet des phrases complètes dès
qu'elles sont prononçables, SANS attendre la fin de la génération :

- fin de phrase sur ``. ! ? …`` suivis d'un espace ou de la fin du flux ;
- seuil ``split_min_chars`` (défaut 60) : en dessous, on continue de bufferiser
  (évite un TTS par mot sur « Oui. ») ;
- plafond ``split_max_chars`` (défaut 240) : découpage forcé au dernier espace
  si aucune ponctuation n'arrive (phrases sans fin, listes) ;
- les guillemets/fermants suivent la ponctuation (``fin ! "`` reste attaché) ;
- ``flush()`` en fin de flux : émet le reste du buffer (sans point final).

Le splitter est réutilisable par phrase (état interne reset par ``reset()``).
"""

import re
from typing import List

# Ponctuation forte suivie d'espaces/fermants optionnels = fin de phrase.
_SENTENCE_END_RE = re.compile(r"([.!?…]+[\")』»]?\s*)")
# Fraction décimal / abréviations courantes FR à NE PAS couper :
# "1.5", "M.", "Mgr", "etc.", "ex.", "Mme", "M.", "St", "Dr"...
_ABBREVIATIONS = {
    "m", "mme", "mr", "mgr", "mll", "mle", "mles", "dr", "prof", "st", "ste",
    "etc", "ex", "al", "svp", "av", "ap", "an", "apr", "j", "n", "nos", "vv",
}


class SentenceSplitter:
    """Découpage incrémental d'un flux de texte en phrases TTS-ables.

    Usage::

        splitter = SentenceSplitter(min_chars=60, max_chars=240)
        for token in llm_tokens:
            for sentence in splitter.feed(token):
                synthesize(sentence)      # dès qu'une phrase est complète
        for sentence in splitter.flush(): # reste du buffer en fin de flux
            synthesize(sentence)
    """

    def __init__(self, min_chars: int = 60, max_chars: int = 240):
        self.min_chars = max(1, min_chars)
        self.max_chars = max(self.min_chars, max_chars)
        self._buffer = ""

    def reset(self) -> None:
        """Vide le buffer (nouveau tour)."""
        self._buffer = ""

    @property
    def pending(self) -> str:
        """Texte bufferisé (non encore émis)."""
        return self._buffer

    def feed(self, text: str) -> List[str]:
        """Ajoute un fragment de texte et retourne les phrases complètes."""
        if not text:
            return []
        self._buffer += text
        return self._drain(final=False)

    def flush(self) -> List[str]:
        """Fin de flux : émet le reste du buffer (phrase finale sans point)."""
        return self._drain(final=True)

    # ------------------------------------------------------------------

    def _drain(self, final: bool) -> List[str]:
        """Extrait les phrases prêtes du buffer.

        Non-final : coupe sur ponctuation forte au-delà de ``min_chars``.
        Final : vide complètement le buffer.
        """
        sentences: List[str] = []
        while True:
            boundary = self._find_boundary(final=final)
            if boundary is None:
                break
            punct_start, match_end = boundary
            # La ponctuation est CONSERVÉE dans la phrase (meilleur rendu TTS
            # et affichage) ; les espaces suivants sont écartés.
            sentence = self._buffer[:match_end].strip()
            self._buffer = self._buffer[match_end:]
            if sentence:
                sentences.append(sentence)

        # Final : le reste du buffer part tel quel (phrase sans ponctuation).
        if final and self._buffer.strip():
            sentences.append(self._buffer.strip())
            self._buffer = ""
            return sentences

        # Plafond : pas de ponctuation et buffer trop long → coupe au dernier
        # espace (jamais en plein mot).
        if not final and len(self._buffer) >= self.max_chars:
            cut = self._buffer.rfind(" ", 0, self.max_chars)
            if cut > 0:
                sentence = self._buffer[:cut].strip()
                self._buffer = self._buffer[cut + 1:]
                if sentence:
                    sentences.append(sentence)
        return sentences

    def _find_boundary(self, final: bool):
        """Retourne ``(debut_ponctuation, fin_match)`` ou ``None``.

        ``debut_ponctuation`` : index du premier caractère de ponctuation
        (la phrase s'arrête avant). ``fin_match`` : index après la
        ponctuation + fermants + espaces (le buffer reprend ici).
        En mode non-final, la ponctuation doit se trouver au-delà de
        ``min_chars`` pour être prise en compte.
        """
        min_pos = 0 if final else self.min_chars
        for match in _SENTENCE_END_RE.finditer(self._buffer):
            if match.start(1) < min_pos:
                continue
            # Ignore les abréviations ("etc. ", "M. ") : le mot avant le point
            # est une abréviation known → on continue.
            head = self._buffer[:match.start()].rstrip()
            if not head:
                continue
            last_word = re.split(r"[\s,;:]+", head)[-1].lower().rstrip(".")
            if last_word in _ABBREVIATIONS:
                continue
            # Un chiffre avant le point = décimal ("1.5") → pas une fin.
            if head[-1].isdigit() and match.group(1).startswith("."):
                continue
            return match.start(1), match.end(1)
        return None
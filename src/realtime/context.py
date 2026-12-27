"""Historique de conversation borné pour le mode direct (V2).

Contrainte Strata (rapport opérateur) : **le modèle n'est pas rechargé si le
contexte envoyé ne correspond pas à la config**. Donc la signature du
contexte doit être STABLE :

- budget FIXE : ``REALTIME_HISTORY_MAX_TOKENS`` (défaut 2000) — l'historique
  envoyé ne dépasse JAMAIS ce budget, quel que soit le nombre de tours ;
- estimation de tokens simple et déterministe (``len // 4``, suffisant pour
  borner : pas de dépendance tiktoken sur le GPU) ;
- troncature par Fenêtre glissante : on conserve les messages les PLUS RÉCENTS
  (le system prompt est toujours préservé en tête) ;
- les résultats d'outils sont tronqués AVANT réinjection (``tools.py``) pour
  ne pas exploser le budget d'un coup ;
- le system prompt compte dans le budget : si l'historique ne rentre plus,
  ce sont les messages anciens qui sautent, jamais le system.

Le module est volontairement sans E/S : testable à froid.
"""

import logging
from typing import Any, Dict, List

logger = logging.getLogger(__name__)

# Estimation grossière : ~4 caractères par token (latin). Déterministe et
# suffisante pour BORNER le contexte (contrainte Strata), pas pour facturer.
_CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    """Estimation du nombre de tokens d'un texte (len // 4, min 1)."""
    if not text:
        return 0
    return max(1, len(text) // _CHARS_PER_TOKEN)


def message_tokens(message: Dict[str, Any]) -> int:
    """Estimation du coût en tokens d'un message (contenu + rôle)."""
    content = message.get("content") or ""
    if not isinstance(content, str):
        content = str(content)
    # +4 : overhead fixe par message (rôle, balises de template).
    return estimate_tokens(content) + 4


class BoundedHistory:
    """Buffer de conversation à budget de tokens FIXE (contrainte Strata).

    Usage::

        history = BoundedHistory(max_tokens=2000)
        history.add_system("Tu es un assistant vocal...")
        history.add_user("Quelle est la météo ?")
        history.add_assistant("Je regarde.")
        messages = history.build()  # [system, ..., user, assistant] borné
    """

    def __init__(self, max_tokens: int = 2000):
        self.max_tokens = max(64, max_tokens)
        self._system: List[Dict[str, Any]] = []
        self._messages: List[Dict[str, Any]] = []

    def add_system(self, content: str) -> None:
        """(Remplace le) system prompt — toujours conservé en tête."""
        self._system = [{"role": "system", "content": content}]

    def add_user(self, content: str) -> None:
        self._messages.append({"role": "user", "content": content})
        self._enforce_budget()

    def add_assistant(self, content: str,
                      tool_calls: List[Dict[str, Any]] = None) -> None:
        """Ajoute une réponse assistant (avec tool_calls éventuels)."""
        message: Dict[str, Any] = {"role": "assistant", "content": content or ""}
        if tool_calls:
            message["tool_calls"] = tool_calls
        self._messages.append(message)
        self._enforce_budget()

    def add_tool_result(self, tool_call_id: str, content: str) -> None:
        """Ajoute le résultat d'un outil (rôle ``tool``)."""
        self._messages.append({
            "role": "tool",
            "tool_call_id": tool_call_id,
            "content": content,
        })
        self._enforce_budget()

    def build(self) -> List[Dict[str, Any]]:
        """Liste complète (system + historique borné), prête pour Strata.

        La taille totale est garantie ``<= max_tokens`` (budget respecté à
        la construction, pas seulement au stockage).
        """
        budget = self.max_tokens - sum(message_tokens(m) for m in self._system)
        selected: List[Dict[str, Any]] = []
        used = 0
        # Du plus récent au plus ancien, on garde ce qui rentre.
        for message in reversed(self._messages):
            cost = message_tokens(message)
            if used + cost > budget and selected:
                break
            selected.append(message)
            used += cost
        selected.reverse()
        return list(self._system) + selected

    # ------------------------------------------------------------------

    def _enforce_budget(self) -> None:
        """Évince les messages anciens dès que le budget est dépassé.

        Appelé à chaque ajout : le stockage ne dépasse jamais le budget, donc
        ``build()`` est déterministe et la signature de contexte reste stable
        d'un tour à l'autre (seule l'ajout de messages la fait varier, ce qui
        est normal — c'est le BUDGET qui est figé).
        """
        budget = self.max_tokens - sum(message_tokens(m) for m in self._system)
        total = sum(message_tokens(m) for m in self._messages)
        if total <= budget:
            return
        while self._messages and total > budget:
            evicted = self._messages.pop(0)
            total -= message_tokens(evicted)
            logger.debug("[REALTIME] Contexte: message ancien évicté (%s)",
                         evicted.get("role"))

    @property
    def used_tokens(self) -> int:
        """Tokens estimés de l'historique (hors system)."""
        return sum(message_tokens(m) for m in self._messages)
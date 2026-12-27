"""Registre d'outils côté serveur (mode direct V2) — remplacement des outils OWUI.

En mode ``pipeline`` (V1), c'est OWUI qui exécute les outils (recherche web,
RAG...) via ``generate_chat_completion``. En mode ``direct`` (V2), OWUI est
hors de la boucle LLM : les outils sont exécutés ICI.

V1 d'outils : ``web_search`` (même provider que celui d'OWUI : Tavily,
SearxNG ou Brave, configurable). V2 prévue : registre MCP.

Garde-fous (contrainte Strata + robustesse vocale) :

- définitions d'outils FIGÉES au démarrage (``get_tool_definitions()``) : le
  champ ``tools`` de la requête ne varie jamais en cours de session ;
- timeout dur ``REALTIME_TOOL_TIMEOUT_S`` (défaut 5 s) par exécution ;
- résultat tronqué à ``REALTIME_TOOL_MAX_RESULT_CHARS`` avant réinjection au
  LLM (protège le budget de contexte).
"""

import asyncio
import json
import logging
from typing import Any, Dict, List, Optional

from .config import realtime_config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Définitions (format OpenAI function calling) — FIGÉES au démarrage
# ---------------------------------------------------------------------------

WEB_SEARCH_DEFINITION: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": (
            "Recherche sur le web. Retourne les titres, extraits et URLs des "
            "meilleurs résultats. À utiliser pour toute question d'actualité, "
            "de faits récents ou dont la réponse peut avoir changé."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Requête de recherche (mots-clés, langue naturelle).",
                },
            },
            "required": ["query"],
        },
    },
}


def get_tool_definitions() -> List[Dict[str, Any]]:
    """Définitions des outils déclarés à Strata (figées pour la session)."""
    if not realtime_config.tools_enabled:
        return []
    return [WEB_SEARCH_DEFINITION]


# ---------------------------------------------------------------------------
# Exécution
# ---------------------------------------------------------------------------


class ToolError(RuntimeError):
    """Échec d'exécution d'un outil (timeout, provider, réponse invalide)."""


async def execute_tool(name: str, arguments: str) -> str:
    """Exécute un outil et retourne son résultat (texte, tronqué).

    Args:
        name: nom de l'outil (``web_search``).
        arguments: JSON string des arguments (tels que reçus du LLM).

    Returns:
        Le résultat formaté pour le LLM (jamais d'exception propagée : les
        erreurs sont retournées comme texte pour que le LLM puisse en informer
        l'utilisateur oralement).

    Raises:
        ToolError: outil inconnu (bug de registre, ne devrait pas arriver).
    """
    try:
        args = json.loads(arguments) if arguments else {}
    except json.JSONDecodeError:
        args = {}
        logger.warning("[REALTIME] Tool %s: arguments JSON invalides: %.100s",
                       name, arguments)

    if name == "web_search":
        query = str(args.get("query", "")).strip()
        if not query:
            return "Erreur: argument 'query' manquant."
        try:
            result = await asyncio.wait_for(
                _web_search(query), timeout=realtime_config.tool_timeout_s
            )
        except asyncio.TimeoutError:
            logger.warning("[REALTIME] web_search timeout (%.1fs): '%.60s'",
                           realtime_config.tool_timeout_s, query)
            return f"Erreur: la recherche a expiré ({realtime_config.tool_timeout_s:.0f}s)."
        except Exception as e:
            logger.error("[REALTIME] web_search échoué: %s", e)
            return f"Erreur: la recherche web a échoué ({e})."
        return _truncate(result)

    raise ToolError(f"Outil inconnu: {name}")


def _truncate(text: str) -> str:
    """Tronque un résultat d'outil au budget ``REALTIME_TOOL_MAX_RESULT_CHARS``."""
    limit = realtime_config.tool_max_result_chars
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + " [...tronqué]"


# ---------------------------------------------------------------------------
# Provider de recherche web
# ---------------------------------------------------------------------------


async def _web_search(query: str) -> str:
    """Recherche web via le provider configuré (Tavily, SearxNG ou Brave)."""
    provider = realtime_config.web_search_api.strip().lower()
    if provider == "tavily":
        return await _search_tavily(query)
    if provider == "searxng":
        return await _search_searxng(query)
    if provider == "brave":
        return await _search_brave(query)
    raise ToolError(f"Provider de recherche inconnu: {provider!r}")


def _format_results(items: List[Dict[str, str]]) -> str:
    """Formate des résultats {title, url, content} en texte pour le LLM."""
    if not items:
        return "Aucun résultat."
    lines = []
    for i, item in enumerate(items, start=1):
        title = item.get("title", "?")
        url = item.get("url", "")
        content = (item.get("content") or "").strip()
        lines.append(f"{i}. {title}\n   {url}\n   {content}")
    return "\n".join(lines)


async def _search_tavily(query: str) -> str:
    """API Tavily (POST https://api.tavily.com/search)."""
    import httpx

    payload = {
        "api_key": realtime_config.web_search_api_key,
        "query": query,
        "max_results": realtime_config.web_search_max_results,
    }
    async with httpx.AsyncClient(timeout=realtime_config.tool_timeout_s) as client:
        response = await client.post("https://api.tavily.com/search", json=payload)
        response.raise_for_status()
        data = response.json()
    items = [
        {"title": r.get("title", ""), "url": r.get("url", ""),
         "content": r.get("content", "")}
        for r in data.get("results", [])
    ]
    return _format_results(items)


async def _search_searxng(query: str) -> str:
    """SearxNG auto-hébergé (GET {url}/search?format=json)."""
    import httpx

    base = realtime_config.web_search_url or "http://localhost:8080"
    params = {
        "q": query,
        "format": "json",
        "categories": "general",
    }
    async with httpx.AsyncClient(timeout=realtime_config.tool_timeout_s) as client:
        response = await client.get(f"{base.rstrip('/')}/search", params=params)
        response.raise_for_status()
        data = response.json()
    items = [
        {"title": r.get("title", ""), "url": r.get("url", ""),
         "content": r.get("content", "")}
        for r in data.get("results", [])[: realtime_config.web_search_max_results]
    ]
    return _format_results(items)


async def _search_brave(query: str) -> str:
    """API Brave Search (GET https://api.search.brave.com/res/v1/web/search)."""
    import httpx

    headers = {
        "Accept": "application/json",
        "X-Subscription-Token": realtime_config.web_search_api_key,
    }
    params = {"q": query, "count": realtime_config.web_search_max_results}
    async with httpx.AsyncClient(timeout=realtime_config.tool_timeout_s) as client:
        response = await client.get(
            "https://api.search.brave.com/res/v1/web/search",
            headers=headers, params=params,
        )
        response.raise_for_status()
        data = response.json()
    items = [
        {"title": r.get("title", ""), "url": r.get("url", ""),
         "content": r.get("description", "")}
        for r in (data.get("web", {}) or {}).get("results", [])
    ]
    return _format_results(items)
"""Client LLM Strata — endpoint OpenAI-compatible, streaming SSE (mode direct V2).

Appelle ``{REALTIME_LLM_URL}/chat/completions`` en ``stream: true`` et consomme
le flux Server-Sent Events token par token. Conçu pour la contrainte Strata :
**la signature de la requête est constante d'un appel à l'autre** —

- ``max_tokens`` et ``temperature`` : valeurs figées (config), jamais variables ;
- champ ``tools`` : présent ou absent selon ``REALTIME_TOOLS_ENABLED``, figé au
  démarrage (sa présence change le template de inférence → reload Strata) ;
- historique : borné par :mod:`src.realtime.context` (jamais de dépassement de
  ``REALTIME_HISTORY_MAX_TOKENS``) ;
- ``REALTIME_LLM_EXTRA_BODY`` : fusionné dans CHAQUE requête (ex.
  ``{"chat_template_kwargs": {"enable_thinking": false}}`` pour éteindre le
  raisonnement de Qwen4).

Les tokens de raisonnement (``reasoning`` / ``reasoning_content``) sont
**filtrés** : même si Strata les renvoie malgré le extra_body, ils ne partent
jamais vers le splitter vocal.

Utilisation::

    client = StrataLLMClient(realtime_config)
    async for chunk in client.stream_chat(messages):
        if chunk.kind == "content":   ...  # texte vocal
        elif chunk.kind == "tool_calls": ...  # function calling
"""

import json
import logging
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Optional

logger = logging.getLogger(__name__)

# Clés de delta possiblement utilisées pour des tokens de raisonnement.
_REASONING_KEYS = ("reasoning", "reasoning_content", "thinking", "thought")


@dataclass
class ToolCallDelta:
    """Accumulateur d'un tool call streaming (fragments d'arguments)."""

    id: str = ""
    name: str = ""
    arguments: str = ""

    def as_openai_tool_call(self) -> Dict[str, Any]:
        """Forme OpenAI d'un tool call complet (pour messages assistant)."""
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": self.arguments or "{}",
            },
        }


@dataclass
class LLMChunk:
    """Fragment émis par le flux SSE.

    ``kind`` :
    - ``"content"`` : token de texte (à alimenter le splitter vocal) ;
    - ``"tool_calls"`` : accumulation courante des tool calls du tour ;
    - ``"done"`` : fin de flux (``finish_reason`` renseigné).
    """

    kind: str
    text: str = ""
    tool_calls: Dict[int, ToolCallDelta] = field(default_factory=dict)
    finish_reason: Optional[str] = None


class StrataLLMError(RuntimeError):
    """Erreur d'appel LLM (HTTP, timeout, flux SSE invalide)."""


class StrataLLMClient:
    """Client streaming OpenAI-compatible pour Strata (httpx async).

    Args:
        config: instance :class:`RealtimeConfig` (lecture des REALTIME_LLM_*).
        http_client: client ``httpx.AsyncClient`` optionnel (injection pour
            tests — mock du transport). Défaut : client créé à la demande.
    """

    def __init__(self, config: Any, http_client: Any = None):
        self._config = config
        self._http = http_client

    # ------------------------------------------------------------------
    # Construction de la requête (signature CONSTANTE)
    # ------------------------------------------------------------------

    def build_request_body(self, messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Construit le corps JSON de la requête chat completions.

        Signature volontairement rigide (contrainte Strata) : mêmes clés et
        mêmes valeurs de configuration à CHAQUE appel. Le champ ``tools``
        n'est présent que si ``tools_enabled`` (figé au démarrage).
        """
        body: Dict[str, Any] = {
            "model": self._config.llm_model,
            "messages": messages,
            "stream": True,
            "max_tokens": self._config.llm_max_tokens,
            "temperature": self._config.llm_temperature,
        }
        if self._config.tools_enabled:
            from .tools import get_tool_definitions

            body["tools"] = get_tool_definitions()
            body["tool_choice"] = "auto"
        # Fusion du extra_body (raisonnement off, etc.) — en DERNIER : il peut
        # surcharger max_tokens/temperature si l'opérateur l'exige, mais par
        # défaut il est vide et la signature reste constante.
        extra = self._config.llm_extra_body
        if isinstance(extra, dict) and extra:
            body.update(extra)
        return body

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self._config.llm_api_key:
            headers["Authorization"] = f"Bearer {self._config.llm_api_key}"
        return headers

    def _client(self) -> Any:
        if self._http is None:
            import httpx

            self._http = httpx.AsyncClient(
                timeout=httpx.Timeout(self._config.llm_timeout_s),
            )
        return self._http

    # ------------------------------------------------------------------
    # Streaming
    # ------------------------------------------------------------------

    async def stream_chat(
        self, messages: List[Dict[str, Any]]
    ) -> AsyncIterator[LLMChunk]:
        """Appel chat completions en streaming — yield des :class:`LLMChunk`.

        Raises:
            StrataLLMError: URL non configurée, erreur HTTP, flux SSE invalide.
        """
        if not self._config.llm_url:
            raise StrataLLMError(
                "REALTIME_LLM_URL non configurée (mode direct sans infra LLM)"
            )

        url = f"{self._config.llm_url}/chat/completions"
        body = self.build_request_body(messages)

        logger.info(
            "[REALTIME] LLM stream: model=%s messages=%d tools=%s",
            body.get("model"), len(messages), self._config.tools_enabled,
        )

        try:
            async with self._client().stream(
                "POST", url, json=body, headers=self._headers()
            ) as response:
                if response.status_code != 200:
                    detail = (await response.aread()).decode("utf-8", "replace")[:300]
                    raise StrataLLMError(
                        f"Strata HTTP {response.status_code}: {detail}"
                    )
                async for chunk in self._parse_sse(response):
                    yield chunk
        except StrataLLMError:
            raise
        except Exception as e:
            raise StrataLLMError(f"Appel Strata échoué: {e}") from e

    async def _parse_sse(self, response: Any) -> AsyncIterator[LLMChunk]:
        """Parse le flux SSE OpenAI (lignes ``data: {...}``, fin ``[DONE]``).

        Filtre les tokens de raisonnement : quels que soient la clé utilisée
        par Strata (``reasoning``, ``reasoning_content``, ...) et le format
        (string ou objet), ils ne sont jamais émis comme ``content``.
        """
        tool_calls: Dict[int, ToolCallDelta] = {}

        async for line in response.aiter_lines():
            line = line.strip()
            if not line or not line.startswith("data:"):
                continue
            payload = line[len("data:"):].strip()
            if payload == "[DONE]":
                yield LLMChunk(kind="done", finish_reason="stop")
                return
            try:
                event = json.loads(payload)
            except json.JSONDecodeError:
                logger.warning("[REALTIME] LLM SSE: ligne JSON invalide ignorée")
                continue

            choices = event.get("choices") or []
            if not choices:
                continue
            choice = choices[0]
            delta = choice.get("delta") or {}
            finish_reason = choice.get("finish_reason")

            # Tokens de raisonnement : filtrés systématiquement.
            content = delta.get("content")
            if content:
                yield LLMChunk(kind="content", text=content)

            reasoning = next(
                (delta[k] for k in _REASONING_KEYS if delta.get(k)), None
            )
            if reasoning:
                logger.debug("[REALTIME] LLM: token reasoning filtré (%d car.)",
                             len(str(reasoning)))

            # Tool calls streaming : accumulation par index.
            for tc_delta in delta.get("tool_calls") or []:
                index = tc_delta.get("index", 0)
                acc = tool_calls.setdefault(index, ToolCallDelta())
                if tc_delta.get("id"):
                    acc.id = tc_delta["id"]
                function = tc_delta.get("function") or {}
                if function.get("name"):
                    acc.name = function["name"]
                if function.get("arguments"):
                    acc.arguments += function["arguments"]
                if acc.id or acc.name or acc.arguments:
                    yield LLMChunk(kind="tool_calls", tool_calls=dict(tool_calls))

            if finish_reason:
                # Si des tool calls sont en cours, le finish vaut "tool_calls".
                final = "tool_calls" if tool_calls else finish_reason
                yield LLMChunk(kind="done", finish_reason=final,
                               tool_calls=dict(tool_calls))
                return
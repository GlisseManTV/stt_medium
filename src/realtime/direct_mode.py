"""Orchestration d'un tour en mode ``direct`` (V2) — LLM Strata hors OWUI.

Remplace le relais V1 (``tools_relay``) quand ``REALTIME_MODE=direct`` :
OWUI n'est plus dans la boucle LLM, le serveur appelle Strata directement
et streame la réponse phrase par phrase.

Flux d'un tour::

    transcript (Whisper)
      → history.add_user + build() (budget FIGÉ, contrainte Strata)
      → StrataLLMClient.stream_chat(messages)  [SSE, reasoning filtré]
      → tokens "content" → SentenceSplitter
          → phrase complète → ack éventuel → XTTS → response.output_audio.delta
          → tool_calls → tools.execute_tool → history.add_tool_result
                        → relance du LLM (max REALTIME_LLM_MAX_TOOL_ROUNDS)
      → flush() → dernières phrases → response.done

Garde-fous :

- boucle d'outils bornée (``REALTIME_LLM_MAX_TOOL_ROUNDS``, défaut 3) ;
- timeout global du tour (``REALTIME_LLM_TIMEOUT_S`` par appel LLM) ;
- erreurs LLM/outils : événement ``error`` + retour à l'écoute (la session
  continue) ;
- télémétrie : ``t_transcript → t_tool_call (1er token) → t_tool_result
  (1re phrase) → t_first_audio`` via la machine à états existante.

Note V2.0 : l'interuption (barge-in) pendant la génération n'est pas gérée
(Phase 3 du plan) — le tour se termine proprement avant le suivant.
"""

import base64
import logging
import os
from typing import Any, Dict, List, Optional

from . import protocol, tools
from .audio_bridge import synthesize_text_pcm16, iter_pcm_chunks
from .config import realtime_config
from .context import BoundedHistory
from .llm_client import StrataLLMClient, StrataLLMError, ToolCallDelta
from .splitter import SentenceSplitter

logger = logging.getLogger(__name__)

# Nombre maximum de relances LLM après un tool call (anti-boucle infinie).
# Figé au démarrage (signature de session constante côté Strata).
_MAX_TOOL_ROUNDS = int(os.getenv("REALTIME_LLM_MAX_TOOL_ROUNDS", "3"))


class _TurnCancelled(Exception):
    """Tour interrompu par un ``response.cancel`` du client (barge-in OWUI).

    Lever dès qu'un chunk/phrase est sur le point d'être émis pour une
    réponse annulée : le client OWUI jette silencieusement les deltas audio
    d'une réponse marquée « interrupted » (src/lib/utils/realtime.ts:417-418),
    continuer à émettre ne ferait que polluer le flux sans être joué.
    """


def get_history(session_state: dict) -> BoundedHistory:
    """Retourne (ou crée) l'historique borné de la session."""
    history = session_state.get("llm_history")
    if history is None:
        history = BoundedHistory(max_tokens=realtime_config.history_max_tokens)
        history.add_system(realtime_config.llm_system_prompt)
        session_state["llm_history"] = history
    return history


async def run_direct_turn(websocket: Any, session_state: dict,
                          transcript: str) -> None:
    """Tour complet en mode direct : LLM streamé → phrases → TTS → WS.

    Args:
        websocket: WebSocket OWUI (envoi des événements Realtime).
        session_state: état de session (history, ids, rt_session).
        transcript: texte whisper du tour utilisateur.
    """
    rt = session_state.get("rt_session")
    model_manager = getattr(websocket.app.state, "model_manager", None)
    if model_manager is None:
        logger.error("[REALTIME] ModelManager absent — tour direct impossible")
        await _send(websocket, protocol.error_event(
            "Model manager unavailable", error_type="server_error"))
        return

    history = get_history(session_state)
    history.add_user(transcript)

    item_id = protocol.new_id("item")
    response_id = protocol.new_id("resp")
    cancelled = session_state.setdefault("cancelled_response_ids", set())
    completed = session_state.setdefault("completed_response_ids", set())

    def _raise_if_cancelled() -> None:
        """Interrompt le tour si le client a annulé cette réponse."""
        if response_id in cancelled:
            raise _TurnCancelled(response_id)

    def _mark_completed() -> None:
        """Marque la réponse close côté serveur (pour ignorer les
        ``response.cancel`` du client qui arrivent APRÈS notre
        ``response.done`` — symptom d'un état client désynchronisé)."""
        completed.add(response_id)

    await _send(websocket, protocol.response_created_event(response_id))
    # Cycle de vie complet requis par OWUI Bridge >= 0.12 : sans ces événements,
    # le client n'alloue pas de buffer audio pour les tours suivants (bug prod).
    await _send(websocket, protocol.response_output_item_added_event(response_id, item_id))
    await _send(websocket, protocol.response_content_part_added_event(response_id, item_id))

    splitter = SentenceSplitter(
        min_chars=realtime_config.split_min_chars,
        max_chars=realtime_config.split_max_chars,
    )
    spoken_text: List[str] = []
    first_audio_marked = {"done": False}

    async def emit_sentence(sentence: str) -> None:
        """Prononce une phrase (transcript delta + audio chunks 24 kHz)."""
        _raise_if_cancelled()
        await _send(websocket, protocol.audio_transcript_delta_event(
            sentence, item_id=item_id, response_id=response_id))
        pcm = await synthesize_text_pcm16(
            sentence, model_manager,
            voice=realtime_config.tts_voice,
            language=realtime_config.tts_language,
        )
        for chunk in iter_pcm_chunks(pcm):
            _raise_if_cancelled()
            await _send(websocket, protocol.audio_delta_event(
                base64.b64encode(chunk).decode("ascii"),
                item_id=item_id, response_id=response_id))
        if not first_audio_marked["done"]:
            first_audio_marked["done"] = True
            if rt is not None:
                # GENERATING → SPEAKING + horodatage t_tool_result/t_first_audio.
                rt.on_tool_result()
                rt.on_first_audio()
        spoken_text.append(sentence)

    try:
        final_text = await _stream_and_speak(
            websocket, session_state, history, emit_sentence, splitter,
        )
        # Fin de flux : dernières phrases (dans le try : un response.cancel
        # reçu pendant ce flush doit interrompre le tour proprement).
        for sentence in splitter.flush():
            await emit_sentence(sentence)
    except _TurnCancelled:
        # Barge-in OWUI : response.cancel reçu pour cette réponse. On cesse
        # d'émettre et on clôt proprement le cycle de vie (response.done avec
        # status "cancelled" — le client n'affiche alors aucune erreur).
        cancelled.discard(response_id)
        _mark_completed()
        logger.info(
            "[REALTIME] Tour annulé par le client (response.cancel) — "
            "réponse %s interrompue après %d phrase(s)",
            response_id, len(spoken_text),
        )
        await _send(websocket, protocol.response_done_event(
            response_id, status="cancelled"))
        if rt is not None:
            rt.on_turn_complete()
        return
    except StrataLLMError as e:
        logger.error("[REALTIME] LLM direct échoué: %s", e)
        await _send(websocket, protocol.error_event(
            f"LLM unavailable: {e}", error_type="server_error"))
        # Cycle de vie OBLIGATOIREMENT clos : response.created a déjà été émis,
        # et le Bridge OWUI ne relaie PAS les événements ``error`` au client.
        # Sans response.done terminal, le client OWUI reste bloqué avec
        # ``activeResponse``/``responseRequested`` posés → son file
        # ``flush()`` est gelé et AUCUNE réponse ne sera plus demandée aux
        # tours suivants (bug prod « session sourde après un incident LLM »).
        # Le statut "failed" affiche un toast d'erreur côté client puis
        # débloque sa machine à états (src/lib/utils/realtime.ts response.done).
        _mark_completed()
        await _send(websocket, protocol.response_done_event(
            response_id, status="failed"))
        if rt is not None:
            rt.on_turn_complete()
        return
    except Exception as e:
        logger.error("[REALTIME] Tour direct échoué: %s", e)
        await _send(websocket, protocol.error_event(
            f"Turn failed: {e}", error_type="server_error"))
        # Même exigence que StrataLLMError : clore le cycle de vie ouvert.
        _mark_completed()
        await _send(websocket, protocol.response_done_event(
            response_id, status="failed"))
        if rt is not None:
            rt.on_turn_complete()
        return

    full_text = " ".join(spoken_text).strip()
    if final_text:
        history.add_assistant(final_text)
    elif full_text:
        history.add_assistant(full_text)

    if spoken_text:
        await _send(websocket, protocol.audio_transcript_done_event(
            full_text, item_id=item_id, response_id=response_id))
        await _send(websocket, protocol.audio_done_event(
            item_id=item_id, response_id=response_id))
        # Fermeture du cycle de vie de l'item (spec OpenAI Realtime API) :
        # content_part.done → output_item.done → response.done avec output.
        await _send(websocket, protocol.response_content_part_done_event(
            response_id, item_id, full_text))
        await _send(websocket, protocol.response_output_item_done_event(
            response_id, item_id, full_text))
    await _send(websocket, protocol.response_done_event(
        response_id, item_id=item_id,
        transcript=full_text if spoken_text else None))
    _mark_completed()

    # Journal de vérification prod : le client OWUI Bridge ne traite que les
    # noms canoniques response.output_audio.* (cf. constantes protocol.py).
    logger.info(
        "[REALTIME] Tour direct terminé — %d phrase(s) prononcée(s), "
        "flux audio émis via %s",
        len(spoken_text), protocol.EV_AUDIO_DELTA,
    )

    if rt is not None:
        rt.on_turn_complete()


async def _stream_and_speak(websocket: Any, session_state: dict,
                            history: BoundedHistory,
                            emit_sentence,
                            splitter: SentenceSplitter) -> Optional[str]:
    """Boucle LLM : streame, splitte, prononce, exécute les outils.

    Returns:
        Le texte final de la dernière réponse LLM (ou None si tool calls).
    """
    client = StrataLLMClient(realtime_config)
    tool_round = 0

    while True:
        messages = history.build()
        text_parts: List[str] = []
        pending_tools: Dict[int, ToolCallDelta] = {}
        saw_content = False

        async for chunk in client.stream_chat(messages):
            if chunk.kind == "content":
                text_parts.append(chunk.text)
                if not saw_content:
                    saw_content = True
                    rt = session_state.get("rt_session")
                    if rt is not None:
                        # 1er token reçu : horodatage t_tool_call (début LLM).
                        rt.on_tool_call_emitted()
                for sentence in splitter.feed(chunk.text):
                    await emit_sentence(sentence)

            elif chunk.kind == "tool_calls":
                pending_tools = chunk.tool_calls

            elif chunk.kind == "done":
                if chunk.finish_reason == "tool_calls" and pending_tools:
                    break  # sortie de boucle : exécution des outils ci-dessous
                # Réponse texte complète.
                return "".join(text_parts).strip() or None

        # --- Tool calls : exécution + réinjection + relance du LLM ---
        if not pending_tools:
            return "".join(text_parts).strip() or None

        tool_round += 1
        if tool_round > _MAX_TOOL_ROUNDS:
            logger.warning("[REALTIME] Boucle d'outils bornée (%d rounds) — "
                           "on arrête la génération", _MAX_TOOL_ROUNDS)
            return "".join(text_parts).strip() or None

        # Le texte pré-tool (« je regarde ») est souvent plus court que
        # split_min_chars : on le flushe et le prononce AVANT l'exécution.
        await _flush_before_tools(splitter, emit_sentence)

        # Message assistant avec les tool calls (forme OpenAI).
        assistant_message: Dict[str, Any] = {
            "role": "assistant",
            "content": "".join(text_parts).strip() or None,
            "tool_calls": [tc.as_openai_tool_call() for tc in pending_tools.values()],
        }
        history.add_assistant(assistant_message["content"] or "",
                                 tool_calls=assistant_message["tool_calls"])

        for tc in pending_tools.values():
            logger.info("[REALTIME] Tool call LLM: %s(%s)", tc.name, tc.arguments[:100])
            result = await tools.execute_tool(tc.name, tc.arguments)
            history.add_tool_result(tc.id or protocol.new_id("call"), result)

        # Relance : le splitter repart proprement (plus de phrase en cours).
        splitter.reset()


async def _flush_before_tools(splitter: SentenceSplitter, emit_sentence) -> None:
    """Prononce le reste du buffer avant d'exécuter un tool call.

    Le texte généré avant un tool call (ex. « je regarde ») est souvent plus
    court que ``split_min_chars`` : sans flush, il serait perdu au reset.
    """
    for sentence in splitter.flush():
        await emit_sentence(sentence)


async def _send(websocket: Any, event: protocol.RealtimeEvent) -> None:
    """Sérialise et envoie un événement (best-effort, comme routes._send_event).

    En mode ``REALTIME_PROTOCOL_DEBUG``, journalise chaque événement émis
    (type, ids, taille du payload, prévisualisation tronquée — jamais le
    base64 complet) pour les tests terrain.
    """
    if realtime_config.protocol_debug:
        logger.info("[REALTIME][PROTOCOL] → %s", protocol.protocol_debug_line(event))
    try:
        await websocket.send_text(event.to_json())
    except Exception as e:
        logger.debug("[REALTIME] Envoi impossible (%s): %s", event.type, e)
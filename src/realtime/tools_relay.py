"""Relais tool call ``generate_chat_completion`` vers Open WebUI.

Règle V1 (pipeline OWUI-native) : À CHAQUE transcript, le serveur :

1. prononce immédiatement un court ack TTS — par défaut choisi selon le
   contexte du transcript (:mod:`src.realtime.ack_phrases`, sélection
   heuristique sans LLM), ou phrase statique via ``REALTIME_TOOL_ACK`` —
   couvre l'attente du chat ; si l'attente dure plus que
   ``REALTIME_FILLER_DELAY_S``, un filler TTS unique est émis ;
2. émet un tool call ``generate_chat_completion`` au FORMAT EXACT attendu par
   le Bridge OWUI (vérifié dans ``backend/open_webui/routers/audio/realtime.py``
   ``CallProtocol.observe`` et ``src/lib/utils/realtime.ts``) :
   - cycle de vie complet ``response.created`` (avec
     ``metadata.input_item_id`` = item du transcript) →
     ``response.output_item.added`` → ``response.function_call_arguments.done``
     → ``response.output_item.done`` (item ``function_call``,
     ``status="completed"``, arguments ``{"request": <transcript>}``) →
     ``response.done`` ;
   - LE SEUL événement qui déclenche la délégation du chat côté OWUI est
     ``response.output_item.done`` sur un item ``function_call`` complet —
     ``response.function_call_arguments.done`` seul est IGNORÉ par le Bridge
     (bug prod : aucun tool result jamais reçu) ;
   - les arguments doivent être un objet JSON dont les clés sont EXACTEMENT
     ``{"request"}`` (sinon ``Invalid voice function arguments`` ferme la
     connexion Bridge) ;
3. attend le résultat d'OWUI : ``conversation.item.create`` avec un item
   ``type="function_call_output"`` et ``call_id`` CORRESPONDANT au tool call
   en attente (``output`` = JSON ``{"status": ..., "answer": ...}``). Les
   snapshots de contexte OWUI (``item.id = chat_context_N``) ne doivent JAMAIS
   être consommés comme résultat (bug prod : snapshot anglais synthétisé) ;
4. timeout ``REALTIME_TOOL_RESULT_TIMEOUT_S`` : si aucun résultat ne revient,
   l'attente est abandonnée (session débloquée, retour à l'écoute).
"""

import asyncio
import base64
import json
import logging
from typing import Any, List, Optional, Tuple

from . import protocol
from .ack_phrases import select_ack, select_filler
from .audio_bridge import iter_pcm_chunks, synthesize_text_pcm16
from .config import realtime_config

logger = logging.getLogger(__name__)

# Nom de l'outil déclaré côté OWUI pour déléguer la vraie question au chat.
TOOL_NAME = "generate_chat_completion"

# Longueur maximale de la requête acceptée par le Bridge OWUI pour un tool call
# (``CallProtocol.observe`` : ``0 < len(request.strip()) <= 32000``).
_MAX_REQUEST_CHARS = 32000


async def _send(websocket: Any, event: protocol.RealtimeEvent) -> None:
    """Sérialise et envoie un événement (best-effort, loggé en mode PROTOCOL).

    Même comportement que ``routes._send_event`` / ``direct_mode._send`` : en
    mode ``REALTIME_PROTOCOL_DEBUG``, chaque événement émis est journalisé
    (type, ids, taille, prévisualisation tronquée — jamais le base64 complet).
    """
    if realtime_config.protocol_debug:
        logger.info("[REALTIME][PROTOCOL] → %s", protocol.protocol_debug_line(event))
    try:
        await websocket.send_text(event.to_json())
    except Exception as e:
        logger.debug("[REALTIME] Envoi impossible (%s): %s", event.type, e)


async def send_audio_pcm(
    send_text,
    pcm24: bytes,
    item_id: str,
    response_id: str,
) -> None:
    """Émet du PCM 24 kHz en chunks ``response.output_audio.delta`` + ``audio.done``.

    Args:
        send_text: coroutine ``async (str) -> None`` d'envoi d'un événement
            sérialisé (injectée pour testabilité).
        pcm24: PCM 16 bits / 24 kHz / mono à streamer.
        item_id / response_id: identifiants du tour courant.
    """
    for chunk in iter_pcm_chunks(pcm24):
        await send_text(protocol.audio_delta_event(
            base64.b64encode(chunk).decode("ascii"),
            item_id=item_id,
            response_id=response_id,
        ).to_json())
    await send_text(protocol.audio_done_event(
        item_id=item_id, response_id=response_id,
    ).to_json())


async def _safe_send(websocket: Any, payload: str) -> None:
    """Envoi best-effort d'un événement sérialisé (DEBUG si connexion morte).

    Le client (OWUI) peut fermer sa WebSocket à tout moment : un ``send_text``
    direct lèverait une RuntimeError/ConnectionError qui remonterait jusqu'à
    la boucle principale et serait journalisée comme une erreur de session.
    """
    try:
        await websocket.send_text(payload)
    except Exception as e:
        logger.debug("[REALTIME] Envoi impossible (connexion fermée): %s", e)


async def _emit_spoken_text(websocket: Any, text: str, label: str = "Phrase") -> bool:
    """Synthétise ``text`` via le XTTS partagé et l'émet au client OWUI.

    Cycle exigé par le client (OWUI) : ``response.output_audio_transcript.
    delta`` (texte affiché) puis chunks ``response.output_audio.delta`` →
    ``response.output_audio.done`` avec un couple item_id/response_id propre.

    Retourne ``True`` si un audio a été émis. Les erreurs de synthèse sont
    journalisées mais ne bloquent JAMAIS l'appelant (best-effort de latence
    perçue : ack, filler d'attente).
    """
    model_manager = getattr(websocket.app.state, "model_manager", None)
    if model_manager is None:
        logger.warning("[REALTIME] ModelManager absent — %s TTS ignoré", label)
        return False

    item_id = protocol.new_id("item")
    response_id = protocol.new_id("resp")
    try:
        pcm = await synthesize_text_pcm16(
            text,
            model_manager,
            voice=realtime_config.tts_voice,
            language=realtime_config.tts_language,
        )
    except Exception as e:
        logger.warning("[REALTIME] Échec de synthèse (%s): %s", label, e)
        return False

    if not pcm:
        return False

    # Texte prononcé (OWUI l'affiche) puis audio en chunks.
    await _safe_send(websocket, protocol.audio_transcript_delta_event(
        text, item_id=item_id, response_id=response_id,
    ).to_json())
    await send_audio_pcm(
        lambda payload: _safe_send(websocket, payload), pcm, item_id, response_id
    )
    logger.info("[REALTIME] %s prononcé: '%s'", label, text)
    return True


async def speak_ack(websocket: Any, session_state: dict) -> bool:
    """Prononce un ack TTS d'attente avant la délégation du chat.

    Sélection de la phrase :
    - ``REALTIME_TOOL_ACK`` défini non vide → phrase statique (rétrocompat) ;
    - ``REALTIME_TOOL_ACK`` défini vide → ack désactivé (``False``) ;
    - ``REALTIME_TOOL_ACK`` NON défini → mode contextuel : phrase choisie
      heuristiquement selon ``session_state["last_transcript"]``
      (:func:`src.realtime.ack_phrases.select_ack`, sans appel LLM).

    Retourne ``True`` si un audio a été émis. Les erreurs de synthèse sont
    journalisées mais ne bloquent PAS le relais tool call (l'ack est un
    best-effort de latence perçue). La phrase émise est mémorisée dans
    ``session_state["last_ack_text"]`` (distinction ack/filler).
    """
    configured = realtime_config.tool_ack
    if configured is None:
        ack_text = select_ack(session_state.get("last_transcript"))
    else:
        ack_text = configured.strip()
        if not ack_text:
            return False

    emitted = await _emit_spoken_text(websocket, ack_text, label="Ack")
    if emitted:
        session_state["last_ack_text"] = ack_text
    return emitted


async def emit_tool_call(websocket: Any, session_state: dict, transcript: str) -> None:
    """Émet le tool call ``generate_chat_completion`` au format Bridge OWUI.

    Cycle de vie complet (seul ``response.output_item.done`` avec un item
    ``function_call`` ``status="completed"`` déclenche la délégation du chat
    côté OWUI — voir ``CallProtocol.observe`` backend + frontend
    ``src/lib/utils/realtime.ts``) :

    1. ``response.created`` avec ``metadata.input_item_id`` — le frontend relie
       l'appel d'outil à l'input transcrit (``this.inputs``) ; sans cette
       métadonnée il lève ``Function has no transcribed input`` ;
    2. ``response.output_item.added`` (item ``function_call``) ;
    3. ``response.function_call_arguments.done`` (arguments ``{"request": ...}``) ;
    4. ``response.output_item.done`` (même item, ``status="completed"``) —
       déclencheur de la délégation ;
    5. ``response.done`` — libère ``responseRequested`` côté client (sa file
       ``flush()`` est gelée tant qu'il est posé).

    Le tool call est ensuite marqué EN ATTENTE (``pending_tool_call``) : seul
    un ``conversation.item.create`` avec ``item.type="function_call_output"``
    et le ``call_id`` correspondant sera consommé comme résultat. Un watchdog
    (``REALTIME_TOOL_RESULT_TIMEOUT_S``) abandonne l'attente si OWUI ne répond
    jamais (bug prod : snapshot de contexte consommé à la place, aucun résultat).
    """
    call_id = protocol.new_id("call")
    item_id = protocol.new_id("item")
    response_id = protocol.new_id("resp")
    # Input transcrit auquel le Bridge relie l'appel d'outil (frontend :
    # ``this.inputs.get(response.metadata.input_item_id)``).
    input_item_id = (session_state.get("last_transcript_item_id")
                     or session_state.get("current_item_id"))
    # Le Bridge valide : clés EXACTEMENT {"request"}, non vide, <= 32000 car.
    request_text = (transcript or "").strip()[:_MAX_REQUEST_CHARS]
    arguments = json.dumps({"request": request_text}, ensure_ascii=False)

    metadata = {"input_item_id": input_item_id} if input_item_id else None
    await _send(websocket, protocol.response_created_event(response_id, metadata))
    await _send(websocket, protocol.function_call_item_added_event(
        response_id, item_id, call_id, TOOL_NAME))
    await _send(websocket, protocol.function_call_args_done_event(
        call_id=call_id,
        name=TOOL_NAME,
        arguments=arguments,
        item_id=item_id,
        response_id=response_id,
    ))
    await _send(websocket, protocol.function_call_item_done_event(
        response_id, item_id, call_id, TOOL_NAME, arguments))
    await _send(websocket, protocol.response_done_event(response_id))
    logger.info("[REALTIME] Tool call %s émis (call_id=%s, %d caractères)",
                TOOL_NAME, call_id, len(request_text))

    # Attente du résultat OWUI : matching strict par call_id + watchdog.
    cancel_pending_tool_call(session_state)
    pending = {
        "call_id": call_id,
        "response_id": response_id,
        "input_item_id": input_item_id,
        "watchdog": None,
        "filler_timer": None,
    }
    session_state["pending_tool_call"] = pending
    timeout_s = realtime_config.tool_result_timeout_s
    if timeout_s and timeout_s > 0:
        try:
            pending["watchdog"] = asyncio.get_event_loop().create_task(
                _tool_result_watchdog(websocket, session_state, call_id, timeout_s)
            )
        except RuntimeError as e:  # pas de boucle (tests synchrones) : pas de watchdog
            logger.debug("[REALTIME] Watchdog résultat OWUI non armé: %s", e)
    # Filler d'attente prolongée : si le résultat n'est pas arrivé à
    # REALTIME_FILLER_DELAY_S, UNE SEULE phrase de remplissage TTS est émise
    # (indépendante de l'ack — même sans ack initial). Annulé dès que le
    # résultat arrive ou que le tool call est abandonné.
    delay_s = realtime_config.realtime_filler_delay_s
    if realtime_config.realtime_filler_enabled and delay_s and delay_s > 0:
        try:
            pending["filler_timer"] = asyncio.get_event_loop().create_task(
                _tool_result_filler(websocket, session_state, call_id, delay_s)
            )
        except RuntimeError as e:  # pas de boucle (tests synchrones) : pas de filler
            logger.debug("[REALTIME] Filler d'attente non armé: %s", e)


def cancel_pending_tool_call(session_state: dict) -> None:
    """Annule le tool call OWUI en attente (watchdog + filler + état).

    Appelé : avant d'émettre un nouveau tool call, à la réception du résultat,
    sur ``input_audio_buffer.clear`` et à la fermeture de session.
    """
    pending = session_state.get("pending_tool_call")
    if not pending:
        return
    for key in ("watchdog", "filler_timer"):
        task = pending.get(key)
        if task is not None and not task.done():
            task.cancel()
    session_state["pending_tool_call"] = None


async def _tool_result_filler(websocket: Any, session_state: dict,
                              call_id: str, delay_s: float) -> None:
    """Émet UNE phrase de remplissage TTS si le résultat OWUI tarde.

    Déclenchée ``delay_s`` (``REALTIME_FILLER_DELAY_S``) après l'émission du
    tool call : si le ``function_call_output`` correspondant n'est pas encore
    arrivé, un filler (pool :mod:`src.realtime.ack_phrases`, sélection sans
    LLM, distinct de l'ack du tour) est synthétisé et émis avec la même
    mécanique que l'ack (item/response id propres, delta → done). Best-effort
    silencieux : session fermée, websocket mort ou échec de synthèse sont
    ignorés.
    """
    try:
        await asyncio.sleep(delay_s)
    except asyncio.CancelledError:
        return
    pending = session_state.get("pending_tool_call")
    if not pending or pending.get("call_id") != call_id:
        return  # Résultat reçu entre-temps (ou tool call annulé) : rien à faire.
    if not realtime_config.realtime_filler_enabled:
        return
    filler_text = select_filler(last_ack=session_state.get("last_ack_text"))
    logger.info("[REALTIME] Attente > %.1fs sans résultat OWUI — filler émis",
                delay_s)
    await _emit_spoken_text(websocket, filler_text, label="Filler d'attente")


async def _tool_result_watchdog(websocket: Any, session_state: dict,
                                call_id: str, timeout_s: float) -> None:
    """Abandonne l'attente du résultat OWUI si aucun ``function_call_output``
    correspondant n'arrive dans ``timeout_s``.

    Sans ce garde-fou, un tool call sans réponse jamais (délégation OWUI
    échouée, bridge muet) laisse la session en GENERATING indéfiniment et
    n'importe quel ``conversation.item.create`` ultérieur (snapshot) pouvait
    être consommé à tort.
    """
    try:
        await asyncio.sleep(timeout_s)
    except asyncio.CancelledError:
        return
    pending = session_state.get("pending_tool_call")
    if not pending or pending.get("call_id") != call_id:
        return  # Résultat reçu entre-temps (ou nouveau tool call) : rien à faire.
    logger.warning(
        "[REALTIME] Timeout %ds sans résultat OWUI pour %s (call_id=%s) — "
        "attente abandonnée, session débloquée",
        timeout_s, TOOL_NAME, call_id,
    )
    cancel_pending_tool_call(session_state)
    rt = session_state.get("rt_session")
    if rt is not None:
        rt.on_tool_result_timeout()
    # Terminal OBLIGATOIRE : le Bridge ne relaie pas les événements ``error``
    # (il ferme la connexion !) — seul ``response.done status=failed`` est
    # transmis au client et débloque sa machine à états.
    await _send(websocket, protocol.response_done_event(
        protocol.new_id("resp"), status="failed"))


def extract_tool_result_answer(event: protocol.RealtimeEvent) -> Optional[Tuple[str, str, str]]:
    """Extrait ``(call_id, status, answer)`` d'un item ``function_call_output``.

    Format envoyé par le Bridge OWUI (``CallProtocol.command``, cas
    ``bridge.result``) ::

        {"type": "conversation.item.create",
         "item": {"type": "function_call_output", "call_id": "...",
                  "output": "{\"status\": \"completed\", \"answer\": \"...\"}"}}

    Retourne ``None`` si l'item n'est pas un ``function_call_output``. Le
    champ ``output`` est du JSON ``{"status", "answer"}`` ; à défaut (version
    d'OWUI differente), il est traité comme du texte brut (status ``completed``).
    """
    item = event.payload.get("item", {})
    if not isinstance(item, dict) or item.get("type") != "function_call_output":
        return None
    call_id = item.get("call_id") or ""
    output = item.get("output")
    if isinstance(output, str):
        text = output.strip()
        try:
            parsed = json.loads(output)
        except (json.JSONDecodeError, TypeError):
            parsed = None
        if isinstance(parsed, dict):
            status = str(parsed.get("status") or "completed")
            answer = parsed.get("answer")
            answer = answer.strip() if isinstance(answer, str) else ""
            return call_id, status, answer
        return call_id, "completed", text
    return call_id, "completed", ""


async def relay_transcript_to_owui(websocket: Any, session_state: dict,
                                   transcript: str) -> None:
    """Tour complet V1 : ack TTS « je regarde » puis tool call vers OWUI.

    L'état d'attente du résultat est porté par ``session_state["pending_
    tool_call"]`` (posé par :func:`emit_tool_call`) : seul un item
    ``function_call_output`` avec le ``call_id`` correspondant sera consommé —
    les snapshots de contexte OWUI (``chat_context_N``) sont stockés/ignorés
    côté :mod:`src.realtime.routes` sans jamais être synthétisés.
    """
    await speak_ack(websocket, session_state)
    await emit_tool_call(websocket, session_state, transcript)


def extract_tool_result_text(event: protocol.RealtimeEvent) -> Optional[str]:
    """Extrait le texte d'un ``conversation.item.create`` (résultat OWUI).

    Formes rencontrées selon les versions d'OWUI :
    - ``item.content[]`` avec ``text`` (ou ``transcript``) — message texte ;
    - ``item.output`` — sortie brute d'un ``function_call_output``.

    Retourne ``None`` si aucun texte exploitable (l'appelant ignore alors).
    """
    item = event.payload.get("item", {})
    if not isinstance(item, dict):
        return None

    texts: List[str] = []
    for content in item.get("content", []) or []:
        if isinstance(content, dict):
            for key in ("text", "transcript"):
                value = content.get(key)
                if isinstance(value, str) and value.strip():
                    texts.append(value.strip())

    if texts:
        return "\n".join(texts)

    output = item.get("output")
    if isinstance(output, str) and output.strip():
        return output.strip()
    return None

"""Relais tool call ``generate_chat_completion`` vers Open WebUI.

Règle V1 (pipeline OWUI-native) : À CHAQUE transcript, le serveur :

1. prononce immédiatement un court ack TTS configurable (défaut « je regarde »,
   ``REALTIME_TOOL_ACK``) via le XTTS partagé — couvre l'attente du chat ;
2. émet ``response.function_call_arguments.done`` avec l'outil
   ``generate_chat_completion`` (arguments = ``{"prompt": <transcript>}``) —
   OWUI exécute alors le chat avec système, connaissances, outils (recherche
   web...), filtres et historique ;
3. attend le résultat d'OWUI via ``conversation.item.create`` et le prononce
   (découpage en phrases + file XTTS à l'étape 6).
"""

import base64
import json
import logging
from typing import Any, List, Optional

from . import protocol
from .audio_bridge import iter_pcm_chunks, synthesize_text_pcm16
from .config import realtime_config

logger = logging.getLogger(__name__)

# Nom de l'outil déclaré côté OWUI pour déléguer la vraie question au chat.
TOOL_NAME = "generate_chat_completion"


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


async def speak_ack(websocket: Any, session_state: dict) -> bool:
    """Prononce l'ack TTS (« je regarde ») avant l'attente du chat.

    Retourne ``True`` si un audio a été émis. Les erreurs de synthèse sont
    journalisées mais ne bloquent PAS le relais tool call (l'ack est un
    best-effort de latence perçue).
    """
    ack_text = (realtime_config.tool_ack or "").strip()
    if not ack_text:
        return False

    model_manager = getattr(websocket.app.state, "model_manager", None)
    if model_manager is None:
        logger.warning("[REALTIME] ModelManager absent — ack TTS ignoré")
        return False

    item_id = protocol.new_id("item")
    response_id = protocol.new_id("resp")
    try:
        pcm = await synthesize_text_pcm16(
            ack_text,
            model_manager,
            voice=realtime_config.tts_voice,
            language=realtime_config.tts_language,
        )
    except Exception as e:
        logger.warning("[REALTIME] Échec de synthèse de l'ack: %s", e)
        return False

    if not pcm:
        return False

    # Texte prononcé (OWUI l'affiche) puis audio en chunks.
    await _safe_send(websocket, protocol.audio_transcript_delta_event(
        ack_text, item_id=item_id, response_id=response_id,
    ).to_json())
    await send_audio_pcm(
        lambda payload: _safe_send(websocket, payload), pcm, item_id, response_id
    )
    logger.info("[REALTIME] Ack prononcé: '%s'", ack_text)
    return True


async def emit_tool_call(websocket: Any, session_state: dict, transcript: str) -> None:
    """Émet ``response.function_call_arguments.done`` (tool ``generate_chat_completion``).

    Les arguments portent le transcript complet sous ``{"prompt": ...}`` —
    OWUI exécute l'outil avec le modèle de chat sélectionné.
    """
    call_id = protocol.new_id("call")
    item_id = session_state.get("current_item_id") or protocol.new_id("item")
    response_id = protocol.new_id("resp")
    arguments = json.dumps({"prompt": transcript}, ensure_ascii=False)

    await _safe_send(websocket, protocol.function_call_args_done_event(
        call_id=call_id,
        name=TOOL_NAME,
        arguments=arguments,
        item_id=item_id,
        response_id=response_id,
    ).to_json())
    logger.info("[REALTIME] Tool call %s émis (call_id=%s, %d caractères)",
                TOOL_NAME, call_id, len(transcript))


async def relay_transcript_to_owui(websocket: Any, session_state: dict,
                                   transcript: str) -> None:
    """Tour complet V1 : ack TTS « je regarde » puis tool call vers OWUI."""
    await speak_ack(websocket, session_state)
    await emit_tool_call(websocket, session_state, transcript)
    # Marque le résultat OWUI comme ATTENDU : seul un ``conversation.item.
    # create`` reçu avec ce drapeau est prononcé — les snapshots de contexte
    # (envoyés avant tout tour, ou sans tool call en attente) sont ignorés.
    session_state["pending_tool_result"] = True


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

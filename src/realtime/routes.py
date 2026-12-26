"""Endpoint WebSocket Realtime — ``/v1/realtime`` (compatible OpenAI Realtime).

Open WebUI se connecte en WebSocket avec ``Authorization: Bearer <API_KEY>``
(même logique que ``verify_api_key`` de :mod:`src.stt.api.routes`, avec
``hmac.compare_digest``). Le router n'est monté que si
``REALTIME_ENABLED=true`` (voir :mod:`src.realtime.config`) — aucune
régression possible sur l'app existante.

Pipeline V1 (orchestration complète branchée dans les étapes suivantes) :
VAD Silero → Whisper partagé (resample 24k→16k) → tool call
``generate_chat_completion`` (OWUI exécute le chat) → résultat reçu via
``conversation.item.create`` → phrases → XTTS partagé → ``response.audio.delta``
PCM 24 kHz mono base64. Les modèles sont TOUJOURS partagés via le
``ModelManager`` (``app.state.model_manager``).
"""

import hmac
import json
import logging

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from src.stt.config import config as stt_config

from .config import realtime_config
from . import protocol

logger = logging.getLogger(__name__)

realtime_router = APIRouter()

# Code de fermeture WebSocket utilisé pour les rejets (équivalent 401 HTTP).
_WS_CLOSE_AUTH = 1008
# Code de fermeture pour erreur interne serveur.
_WS_CLOSE_SERVER_ERROR = 1011


def _extract_bearer_token(websocket: WebSocket):
    """Extrait le token depuis ``Authorization: Bearer`` ou ``X-API-Key``.

    Retourne le token brut ou ``None`` si aucun en-tête d'authentification
    n'est présent. Logique alignée sur ``verify_api_key`` (routes STT).
    """
    api_key = websocket.headers.get("x-api-key")
    if api_key:
        return api_key

    auth_header = websocket.headers.get("authorization")
    if auth_header and auth_header.startswith("Bearer "):
        return auth_header[7:]  # Retire le préfixe "Bearer "
    return None


def _is_authorized(websocket: WebSocket) -> bool:
    """Vérifie la clé API fournie par le client (comparaison constante).

    Comme ``verify_api_key`` : une clé serveur vide désactive la vérification
    (serveur local sans clé) — un n'importe quel placeholder est accepté,
    conformément à la doc OWUI Realtime.
    """
    token = _extract_bearer_token(websocket)
    if not stt_config.api_key:
        # Pas de clé configurée côté serveur : aucun check (OWUI enverra un
        # placeholder). Journalisé une fois par connexion pour rester visible.
        logger.warning(
            "[REALTIME] API_KEY non configurée — connexion Realtime acceptée sans vérification"
        )
        return True
    if token is None:
        return False
    return hmac.compare_digest(token, stt_config.api_key)


async def _reject(websocket: WebSocket, message: str, code: int) -> None:
    """Refuse une connexion : événement ``error`` puis fermeture WS.

    L'acceptation préalable est nécessaire pour pouvoir envoyer l'événement
    d'erreur (le protocole WebSocket l'exige) — OWUI affiche alors le message.
    """
    try:
        await websocket.accept()
        await websocket.send_text(protocol.error_event(message).to_json())
        await websocket.close(code=code)
    except Exception:
        # Client déjà parti / fermeture en cours : on ne fait pas planter la route.
        pass


async def _send_event(websocket: WebSocket, event: protocol.RealtimeEvent) -> None:
    """Sérialise et envoie un événement serveur au client (best-effort)."""
    try:
        await websocket.send_text(event.to_json())
    except Exception as e:
        logger.debug("[REALTIME] Envoi impossible (%s): %s", event.type, e)


@realtime_router.websocket("/v1/realtime")
async def realtime_endpoint(websocket: WebSocket, model: str = None):
    """Endpoint Realtime — handshake, auth bearer et cycle de vie de session.

    Query param ``model`` : Voice Model déclaré côté OWUI (ex.
    ``stt-realtime``). Réponse ``session.created`` à l'ouverture, puis
    ``session.updated`` après chaque ``session.update``.
    """
    # --- Auth bearer (même logique que verify_api_key, hmac.compare_digest) ---
    if not _is_authorized(websocket):
        logger.warning("[REALTIME] Rejet : API key invalide ou absente (%s)",
                       websocket.client)
        await _reject(websocket, "Invalid API key", _WS_CLOSE_AUTH)
        return

    # Modèle demandé : acceptons les identifiants publiés par /v1/models.
    model_id = model or realtime_config.realtime_model_id

    await websocket.accept()
    logger.info(
        "[REALTIME] Connexion établie — client=%s model=%s mode=%s",
        websocket.client, model_id, realtime_config.mode,
    )

    # État de session (stocké sur la connexion WebSocket).
    session_id = protocol.new_id("sess")
    session_state = {
        "id": session_id,
        "model": model_id,
        "config": {},          # fusion des session.update reçus
        "turn_count": 0,
    }
    websocket.state.realtime = session_state

    # Handshake : le client attend session.created avant tout.
    await _send_event(websocket, protocol.session_created_event(session_id, model_id))

    try:
        while True:
            raw = await websocket.receive_text()
            event = protocol.parse_event(raw)
            if event is None:
                logger.warning("[REALTIME] Trame ignorée (JSON invalide): %.100s", raw)
                continue

            await _handle_client_event(websocket, session_state, event)
    except WebSocketDisconnect:
        logger.info("[REALTIME] Déconnexion client — session %s (%d tours)",
                    session_id, session_state["turn_count"])
    except Exception as e:
        logger.error("[REALTIME] Erreur session %s: %s", session_id, e)
        await _send_event(
            websocket,
            protocol.error_event(str(e), error_type="server_error"),
        )
        try:
            await websocket.close(code=_WS_CLOSE_SERVER_ERROR)
        except Exception:
            pass


async def _handle_client_event(websocket: WebSocket, session_state: dict,
                               event: protocol.RealtimeEvent) -> None:
    """Aiguille un événement client vers le handler dédié.

    Étape 2 : seuls ``session.update`` (cycle de vie) et les événements de
    buffer sont reconnus. Les handlers VAD / transcription / tool relay sont
    branchés aux étapes suivantes (les événements non traités sont journalisés).
    """
    event_type = event.type

    if event_type == protocol.EV_SESSION_UPDATE:
        # OWUI pose lui-même format / transcription / turn_detection : on
        # stocke la config et on accuse réception (session.updated).
        new_config = event.payload.get("session", {})
        if isinstance(new_config, dict):
            session_state["config"].update(new_config)
        logger.info(
            "[REALTIME] session.update — audio=%s turn_detection=%s tools=%d",
            json.dumps(session_state["config"].get("audio", {}))[:200],
            json.dumps(session_state["config"].get("turn_detection"))[:120],
            len(session_state["config"].get("tools", []) or []),
        )
        await _send_event(websocket, protocol.session_updated_event(dict(session_state["config"])))

    elif event_type in (
        protocol.EV_INPUT_AUDIO_APPEND,
        protocol.EV_INPUT_AUDIO_COMMIT,
        protocol.EV_INPUT_AUDIO_CLEAR,
        protocol.EV_CONVERSATION_ITEM_CREATE,
        protocol.EV_RESPONSE_CREATE,
        protocol.EV_RESPONSE_CANCEL,
    ):
        # Handlers branchés aux étapes 3 à 7 (VAD, transcription, tool relay,
        # synthèse). Journalisés au niveau debug pour ne pas noyer les logs.
        logger.debug("[REALTIME] Événement en attente de handler: %s", event_type)

    else:
        logger.debug("[REALTIME] Événement inconnu ignoré: %s", event_type)

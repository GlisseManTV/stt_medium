"""Endpoint WebSocket Realtime — ``/v1/realtime`` (compatible OpenAI Realtime).

Open WebUI se connecte en WebSocket avec ``Authorization: Bearer <API_KEY>``
(même logique que ``verify_api_key`` de :mod:`src.stt.api.routes`, avec
``hmac.compare_digest``). Le router n'est monté que si
``REALTIME_ENABLED=true`` (voir :mod:`src.realtime.config`) — aucune
régression possible sur l'app existante.

Deux modes d'orchestration (``REALTIME_MODE``, FIGÉ au démarrage) :

- ``pipeline`` (V1) : VAD Silero → Whisper partagé (resample 24k→16k) → tool
  call ``generate_chat_completion`` (OWUI exécute le chat avec ses outils)
  → résultat reçu via ``conversation.item.create`` → phrases → XTTS partagé
  → ``response.output_audio.delta`` PCM 24 kHz mono base64.
- ``direct`` (V2) : le serveur appelle l'infra LLM Strata directement
  (streaming SSE, voir :mod:`src.realtime.direct_mode`) : phrases prononcées
  au fil de l'eau, outils (web_search) exécutés côté serveur. OWUI redevient
  un simple micro/haut-parleur.

Les modèles sont TOUJOURS partagés via le ``ModelManager``
(``app.state.model_manager``).
"""

import base64
import hmac
import json
import logging
import time

from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from starlette.websockets import WebSocketState

from src.stt.config import config as stt_config

import asyncio

from . import protocol
from . import tools_relay
from .audio_bridge import speak_text_over_ws, transcribe_pcm16_24k_with_confidence
from .config import realtime_config
from .session import RealtimeSession, RealtimeState
from .vad import SileroRealtimeVAD, VAD_SPEECH_STARTED, VAD_SPEECH_STOPPED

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
    """Sérialise et envoie un événement serveur au client (best-effort).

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


def _is_disconnect_error(e: Exception) -> bool:
    """True si l'exception signale une connexion déjà fermée (fin normale).

    Starlette lève ``RuntimeError('WebSocket is not connected. Need to call
    "accept" first.')`` sur ``receive_text``/``send`` quand l'état ASGI n'est
    plus CONNECTED (close déjà émis, client parti) — ce n'est PAS une erreur
    serveur : elle doit être journalisée en INFO/DEBUG, jamais en ERROR.
    """
    msg = str(e).lower()
    return (
        "not connected" in msg
        or "close message" in msg
        or "disconnect" in msg
        or isinstance(e, (ConnectionError, WebSocketDisconnect))
    )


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
        # VAD serveur (turn_detection) — initialisé à la demande (lazy) car le
        # chargement Silero peut échouer (paquet absent) sans casser le WS.
        "vad": None,
        "current_item_id": None,
        "pending_audio": b"",  # utérance en attente de transcription (étape 4)
        # Ids de réponses déjà closes côté serveur (response.done émis) : un
        # response.cancel du client qui les cible est un symptôme d'état
        # client désynchronisé — journalisé puis ignoré (jamais "interrompu").
        "completed_response_ids": set(),
        # Items d'input dont un tour a déjà été lancé : un response.create du
        # Bridge OWUI pour le même item ne doit jamais relancer un 2e tour.
        "answered_input_item_ids": set(),
    }
    websocket.state.realtime = session_state

    # Machine à états + verrou ModelManager (suspend swap timer / éviction OOM
    # pendant la session) + watchdog d'inactivité REALTIME_SESSION_TIMEOUT_S.
    model_manager = getattr(websocket.app.state, "model_manager", None)
    rt_session = RealtimeSession(
        session_id=session_id,
        model_manager=model_manager,
        on_timeout=lambda: asyncio.ensure_future(_close_on_timeout(websocket)),
    )
    session_state["rt_session"] = rt_session
    await rt_session.start()

    # Handshake : le client attend session.created avant tout.
    await _send_event(websocket, protocol.session_created_event(session_id, model_id))

    try:
        while True:
            # Fermeture déjà amorcée (timeout d'inactivité, erreur, client
            # parti) : l'état ASGI n'est plus CONNECTED et ``receive_text``
            # lève un RuntimeError au lieu d'un WebSocketDisconnect — on sort
            # proprement de la boucle (le finally relâche le verrou manager).
            if websocket.application_state is not WebSocketState.CONNECTED:
                logger.info(
                    "[REALTIME] Connexion déjà fermée — sortie de la boucle "
                    "(session %s)", session_id,
                )
                break
            raw = await websocket.receive_text()
            event = protocol.parse_event(raw)
            if event is None:
                logger.warning("[REALTIME] Trame ignorée (JSON invalide): %.100s", raw)
                continue
            if realtime_config.protocol_debug:
                logger.info("[REALTIME][PROTOCOL] ← %s", protocol.protocol_debug_line(event))

            await _handle_client_event(websocket, session_state, event)
    except WebSocketDisconnect:
        logger.info("[REALTIME] Déconnexion client — session %s (%d tours)",
                    session_id, session_state["turn_count"])
    except Exception as e:
        if _is_disconnect_error(e):
            # Client déjà parti (send/receive après close) : fin normale de
            # session — pas d'événement error à émettre, pas de close forcé.
            logger.info("[REALTIME] Client déconnecté (session %s): %s",
                        session_id, e)
        else:
            logger.error("[REALTIME] Erreur session %s: %s", session_id, e)
            await _send_event(
                websocket,
                protocol.error_event(str(e), error_type="server_error"),
            )
            try:
                await websocket.close(code=_WS_CLOSE_SERVER_ERROR)
            except Exception:
                pass
    finally:
        # Tool call OWUI en attente (mode pipeline) : annule son watchdog
        # (sinon tâche pendante à la fermeture de boucle).
        tools_relay.cancel_pending_tool_call(session_state)
        # Relâchement du verrou ModelManager + annulation du watchdog.
        await rt_session.close()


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

    elif event_type == protocol.EV_INPUT_AUDIO_APPEND:
        await _handle_audio_append(websocket, session_state, event)

    elif event_type == protocol.EV_INPUT_AUDIO_COMMIT:
        await _handle_audio_commit(websocket, session_state)

    elif event_type == protocol.EV_INPUT_AUDIO_CLEAR:
        await _handle_audio_clear(websocket, session_state)

    elif event_type == protocol.EV_CONVERSATION_ITEM_CREATE:
        await _handle_conversation_item_create(websocket, session_state, event)

    elif event_type == protocol.EV_RESPONSE_CANCEL:
        # Le client OWUI annule la réponse en cours (barge-in / interruption).
        # Le tour correspondant doit cesser d'émettre de l'audio : sinon les
        # deltas d'une réponse annulée polluent le lecteur du client et son
        # jeu d'identifiants « interrupted » (src/lib/utils/realtime.ts:431-432
        # côté client : les deltas d'une réponse annulée sont jetés silencieusement).
        response_id = event.payload.get("response_id")
        if not response_id:
            logger.debug("[REALTIME] response.cancel sans response_id — ignoré")
        elif response_id in session_state.get("completed_response_ids", set()):
            # Cancel reçu APRÈS notre response.done : le client était désynchronisé
            # (état interne figé sur une réponse déjà terminée — typiquement après
            # un événement d'écho qui a déclenché son stopSpeaking()). On ne marque
            # RIEN dans cancelled_response_ids : cet id est clos, aucun tour
            # suivant ne peut être impacté (ids uniques par tour).
            logger.info(
                "[REALTIME] response.cancel pour %s — réponse déjà terminée "
                "(response.done émis), ignoré", response_id,
            )
        else:
            session_state.setdefault("cancelled_response_ids", set()).add(response_id)
            logger.info(
                "[REALTIME] response.cancel reçu (%s) — audio du tour interrompu",
                response_id,
            )

    elif event_type == protocol.EV_RESPONSE_CREATE:
        # Le Bridge OWUI configure turn_detection.create_response=False et
        # demande chaque réponse via bridge.respond → response.create
        # (metadata.input_item_id). Handler dédié : voir _handle_response_create.
        await _handle_response_create(websocket, session_state, event)

    elif event_type == protocol.EV_CONVERSATION_ITEM_DELETE:
        # Snapshot de contexte remplacé par le Bridge OWUI (bridge.context) :
        # les snapshots ne sont pas indexés par id côté serveur, rien à nettoyer.
        logger.debug("[REALTIME] conversation.item.delete (%s) — ignoré (cycle de vie client)",
                     event.payload.get("item_id"))

    elif event_type == protocol.EV_CONVERSATION_ITEM_TRUNCATE:
        # Le client signale la position d'audio réellement jouée (barge-in) :
        # aucune action — le tour est déjà clos, l'interruption éventuelle est
        # portée par response.cancel.
        logger.debug("[REALTIME] conversation.item.truncate (%s) — ignoré",
                     event.payload.get("item_id"))

    else:
        logger.debug("[REALTIME] Événement inconnu ignoré: %s", event_type)


def _rt(session_state: dict):
    """Retourne la machine à états Realtime de la session (ou None)."""
    return session_state.get("rt_session")


async def _close_on_timeout(websocket: WebSocket) -> None:
    """Ferme la connexion après expiration du watchdog d'inactivité."""
    logger.info("[REALTIME] Fermeture pour inactivité")
    try:
        await websocket.close(code=1000)
    except Exception:
        pass


def _get_vad(session_state: dict):
    """Retourne (ou crée) le VAD Silero de la session — chargement paresseux.

    Le paquet ``silero-vad`` peut être absent : l'erreur est propagée à
    l'appelant qui la remonte au client via un événement ``error``.
    """
    if session_state.get("vad") is None:
        session_state["vad"] = SileroRealtimeVAD(
            sample_rate=realtime_config.sample_rate,
            threshold=realtime_config.vad_threshold,
            silence_ms=realtime_config.vad_silence_ms,
        )
    return session_state["vad"]


def _drop_echo_frame(session_state: dict, reason: str) -> None:
    """Ignore une trame micro OWUI (écho) et purge VAD + utérance en attente.

    Half-duplex anti-auto-écho : la fenêtre ``echo_mute_until`` n'est armée
    que si elle est EXPIRÉE (deadline fixe — jamais repoussée trame par
    trame : le client OWUI streame une trame toutes les 40 ms, un report à
    chaque jet garderait le micro muet indéfiniment — bug prod « mute
    permanente »). L'armement de référence se fait en fin de tour via
    :func:`_arm_echo_guard`.
    """
    now = time.monotonic()
    if now >= session_state.get("echo_mute_until", 0.0):
        session_state["echo_mute_until"] = (
            now + realtime_config.echo_guard_ms / 1000.0
        )
    vad = session_state.get("vad")
    if vad is not None:
        vad.reset()
    session_state["pending_audio"] = b""
    logger.debug("[REALTIME] Trame micro ignorée (%s) — half-duplex anti-écho", reason)


def _arm_echo_guard(session_state: dict, reason: str) -> None:
    """Arme une fenêtre de vidage d'écho FIXE (fin de tour).

    Pendant un tour direct, la boucle de lecture WebSocket est bloquée sur
    LLM/TTS : les trames micro du client (qui streame en continu) s'accumulent
    dans le buffer. À leur lecture, l'état est déjà LISTENING et la garde
    half-duplex par état est inopérante — ce sont pourtant des échos du TTS
    joué chez l'utilisateur. On pose ici une deadline fixe (``echo_guard_ms``)
    qui jette l'intégralité du backlog (drainé en quelques millisecondes car
    les trames jetées ne passent jamais au VAD) sans jamais rendre le micro
    muet au-delà.
    """
    session_state["echo_mute_until"] = (
        time.monotonic() + realtime_config.echo_guard_ms / 1000.0
    )
    vad = session_state.get("vad")
    if vad is not None:
        vad.reset()
    session_state["pending_audio"] = b""
    logger.info(
        "[REALTIME] Garde anti-écho armée (%s) — backlog micro en vidage "
        "pendant %d ms", reason, realtime_config.echo_guard_ms,
    )


async def _dispatch_turn(websocket: WebSocket, session_state: dict,
                         transcript: str, source: str) -> None:
    """Lance le tour selon le mode configuré, puis arme la garde anti-écho.

    En mode direct, :func:`~src.realtime.direct_mode.run_direct_turn` bloque
    la boucle de lecture WebSocket pendant toute la durée LLM+TTS : la garde
    anti-écho est armée dans un ``finally`` pour que TOUT le backlog de trames
    accumulé pendant ce blocage soit jeté à sa reprise (bug prod « tour 2+
    muet » : sans ce jet, l'écho du TTS relançait des tours fantômes et
    désynchronisait la machine à états du client OWUI — ``stopSpeaking()`` /
    ``response.cancel`` / lecteur en pause).

    En mode pipeline, ``relay_transcript_to_owui`` retourne immédiatement
    (le résultat OWUI arrive plus tard via ``conversation.item.create``).
    La garde anti-écho est ARMÉE ici : la synthèse du résultat OWUI
    (``speak_text_over_ws`` dans ``_handle_conversation_item_create``) peut
    bloquer la boucle de lecture pendant plusieurs secondes ; les trames
    micro accumulées pendant ce blocage sont l'écho du TTS joué chez
    l'utilisateur et doivent être jetées (fenêtre fixe ``echo_guard_ms``).
    """
    if realtime_config.mode == "direct":
        from . import direct_mode

        try:
            await direct_mode.run_direct_turn(websocket, session_state, transcript)
        finally:
            _arm_echo_guard(session_state, f"fin de tour ({source})")
    else:
        rt = _rt(session_state)
        await tools_relay.relay_transcript_to_owui(websocket, session_state, transcript)
        _arm_echo_guard(session_state, f"fin de relais ({source})")
        if rt is not None:
            rt.on_tool_call_emitted()


async def _handle_response_create(websocket: WebSocket, session_state: dict,
                                  event: protocol.RealtimeEvent) -> None:
    """``response.create`` — demande explicite de réponse du client OWUI.

    Contexte protocole (vérifié dans le code Open WebUI) : le Bridge configure
    ``turn_detection: {type: server_vad, create_response: False}`` et le
    frontend envoie un ``bridge.respond`` → ``response.create`` (avec
    ``metadata.input_item_id``) après CHAQUE transcription utilisateur
    (backend ``open_webui/routers/audio/realtime.py`` ``CallProtocol.command``
    + frontend ``src/lib/utils/realtime.ts`` ``flush()``).

    Notre VAD serveur lance déjà le tour dès la transcription acceptée ; ce
    handler couvre donc les cas limites où le tour n'a PAS été lancé pour
    cet input (sinon le client OWUI reste bloqué : son drapeau
    ``responseRequested`` n'est libéré que par ``response.created`` /
    ``response.done``, et son ``flush()`` est gelé tant qu'il est posé —
    plus aucune réponse ne serait demandée).
    """
    rt = _rt(session_state)

    if realtime_config.mode != "direct":
        # Mode pipeline : le tour est piloté par la VAD serveur + le relais
        # tool call ; le résultat OWUI est prononcé à la réception du
        # ``function_call_output``. Ce ``response.create`` (émis par le Bridge
        # après ``bridge.respond`` — transcription ou résultat d'outil) n'a
        # rien à déclencher. MAIS il faut débloquer la file de commandes du
        # client : ses drapeaux ``responseRequested``/``activeResponse`` ne
        # sont libérés que par ``response.created``/``response.done`` et son
        # ``flush()`` est gelé tant qu'ils sont posés (sinon plus aucune
        # commande ``bridge.*`` n'est émise par le frontend). On absorbe donc
        # avec un cycle de vie minimal (created → done, ids neufs).
        absorb_id = protocol.new_id("resp")
        logger.info("[REALTIME] response.create reçu — mode pipeline : absorbé "
                    "(cycle de vie minimal), le tour VAD/relais est en charge "
                    "(metadata=%s)",
                    json.dumps((event.payload.get("response") or {}).get("metadata") or {})[:200])
        await _send_event(websocket, protocol.response_created_event(absorb_id))
        await _send_event(websocket, protocol.response_done_event(absorb_id))
        return

    if rt is not None and rt.state in (RealtimeState.TRANSCRIBING,
                                       RealtimeState.GENERATING,
                                       RealtimeState.SPEAKING):
        # Tour VAD déjà en cours (ou transcription en vol) : sa lifecycle
        # (response.created → ... → response.done) libérera le client.
        logger.info("[REALTIME] response.create reçu — tour déjà en cours "
                    "(état=%s), ignoré", rt.state.value)
        return

    response_cfg = event.payload.get("response") or {}
    metadata = response_cfg.get("metadata") or {}
    input_item_id = metadata.get("input_item_id")
    last_item = session_state.get("last_transcript_item_id")
    answered = session_state.get("answered_input_item_ids", set())
    transcript = session_state.get("last_transcript")

    if not transcript or not last_item or last_item in answered:
        # Cas nominal : notre VAD a déjà traité cet input (tour lancé ou en
        # cours). Le response.create du Bridge est redondant — on ne relance
        # JAMAIS un second tour pour le même item.
        logger.info(
            "[REALTIME] response.create reçu (input_item_id=%s, dernier_item=%s, "
            "déjà_répondu=%s) — aucune transcription en attente, ignoré",
            input_item_id, last_item,
            bool(last_item and last_item in answered),
        )
        return

    # Cas limite : le client a la transcription (notre événement terminal
    # l'induisait) mais aucun tour n'a été lancé — on honore la demande.
    logger.info("[REALTIME] response.create reçu — génération pour l'input "
                "en attente (%s)", last_item)
    answered.add(last_item)
    if rt is not None:
        rt.on_response_requested()
    await _dispatch_turn(websocket, session_state, transcript, "response.create")


def _is_echo_frame_muted(session_state: dict, rt) -> bool:
    """True si la trame micro courante doit être jetée (half-duplex strict).

    Deux cas (``REALTIME_HALF_DUPLEX=true``, défaut) :

    1. L'assistant génère ou parle (GENERATING/SPEAKING) : le micro capte sa
       propre voix via TTS → la trame est un écho, on la jette ;
    2. Fenêtre de vidage post-tour (``echo_mute_until``) : le serveur était
       bloqué pendant la synthèse, les trames d'écho se sont accumulées dans
       le buffer WebSocket — à leur lecture (retour LISTENING), ce sont
       toujours des échos : on les jette aussi.
    """
    if not realtime_config.half_duplex:
        return False
    if rt is not None and rt.state in (RealtimeState.GENERATING, RealtimeState.SPEAKING):
        _drop_echo_frame(session_state, "assistant occupe (GENERATING/SPEAKING)")
        return True
    mute_until = session_state.get("echo_mute_until")
    if mute_until is not None and time.monotonic() < mute_until:
        _drop_echo_frame(session_state, "backlog d'écho post-TTS")
        return True
    return False


async def _handle_audio_append(websocket: WebSocket, session_state: dict,
                               event: protocol.RealtimeEvent) -> None:
    """``input_audio_buffer.append`` — trame PCM 24 kHz → VAD Silero.

    Émet ``input_audio_buffer.speech_started`` / ``speech_stopped`` selon la
    machine à états VAD. L'utérance clôturée est stockée pour la transcription
    (étape 4).

    Half-duplex anti-écho : pendant que l'assistant génère ou parle (et la
    fenêtre de vidage qui suit), les trames sont jetées sans passer au VAD —
    voir :func:`_is_echo_frame_muted`.
    """
    audio_b64 = event.payload.get("audio", "")
    if not audio_b64:
        return
    try:
        pcm24 = base64.b64decode(audio_b64)
    except Exception:
        logger.warning("[REALTIME] append : base64 invalide ignoré")
        return

    # Garde-fou half-duplex : jet des trames d'écho (assistant qui parle).
    if _is_echo_frame_muted(session_state, _rt(session_state)):
        return

    vad = _get_vad(session_state)
    vad.push(pcm24)

    try:
        vad_events = vad.process()
    except Exception as e:
        logger.error("[REALTIME] VAD indisponible: %s", e)
        await _send_event(
            websocket,
            protocol.error_event(f"VAD unavailable: {e}", error_type="server_error"),
        )
        return

    for vad_event in vad_events:
        if vad_event.kind == VAD_SPEECH_STARTED:
            # Garde-fou REALTIME_MAX_TURNS : refus d'un nouveau tour.
            rt = _rt(session_state)
            if rt is not None and not rt.turn_allowed():
                logger.warning("[REALTIME] MAX_TURNS atteint (%d) — nouveau tour refusé",
                               rt.turn_count)
                await _send_event(
                    websocket,
                    protocol.error_event(
                        "Maximum number of turns reached for this session",
                        error_type="rate_limit_exceeded",
                    ),
                )
                try:
                    await websocket.close(code=_WS_CLOSE_AUTH)
                except Exception:
                    pass
                return

            if rt is not None:
                rt.on_speech_started()
            session_state["current_item_id"] = protocol.new_id("item")
            logger.info("[REALTIME] speech_started (item=%s)", session_state["current_item_id"])
            await _send_event(
                websocket,
                protocol.speech_started_event(session_state["current_item_id"]),
            )
        elif vad_event.kind == VAD_SPEECH_STOPPED:
            rt = _rt(session_state)
            if rt is not None:
                rt.on_speech_stopped()
            item_id = session_state["current_item_id"] or protocol.new_id("item")
            session_state["current_item_id"] = item_id
            session_state["pending_audio"] = vad_event.audio_pcm24
            logger.info(
                "[REALTIME] speech_stopped — utérance de %d octets PCM 24k",
                len(vad_event.audio_pcm24),
            )
            await _send_event(websocket, protocol.speech_stopped_event(item_id))
            # Fin de tour : transcription Whisper (modèle partagé), puis
            # relais tool call vers OWUI (étape 5).
            await _transcribe_pending_audio(websocket, session_state)


async def _handle_audio_commit(websocket: WebSocket, session_state: dict) -> None:
    """``input_audio_buffer.commit`` — fin de tour forcée par le client.

    Si une parole est en cours, elle est clôturée immédiatement (équivalent
    d'un silence VAD) puis le buffer est accusé réception.
    """
    vad = _get_vad(session_state)
    if vad is not None:
        forced = vad.force_stop()
        if forced is not None:
            item_id = session_state["current_item_id"] or protocol.new_id("item")
            session_state["current_item_id"] = item_id
            session_state["pending_audio"] = forced.audio_pcm24
            await _send_event(websocket, protocol.speech_stopped_event(item_id))
    await _send_event(websocket, protocol.input_audio_committed_event(
        session_state.get("current_item_id") or "unknown"
    ))
    # Commit forcé = fin de tour : transcrire l'utérance en attente.
    await _transcribe_pending_audio(websocket, session_state)


async def _handle_audio_clear(websocket: WebSocket, session_state: dict) -> None:
    """``input_audio_buffer.clear`` — annulation : on vide buffers et VAD."""
    rt = _rt(session_state)
    if rt is not None:
        rt.on_turn_canceled()
    vad = _get_vad(session_state)
    if vad is not None:
        vad.reset()
    session_state["pending_audio"] = b""
    session_state["current_item_id"] = None
    # Annulation : le résultat OWUI en attente (V1) n'est plus prononçable
    # (watchdog du tool call annulé, attente vidée).
    tools_relay.cancel_pending_tool_call(session_state)
    logger.info("[REALTIME] Buffer audio annulé par le client")
    await _send_event(websocket, protocol.input_audio_cleared_event())


async def _transcribe_pending_audio(websocket: WebSocket, session_state: dict) -> None:
    """Transcrit l'utérance en attente via le Whisper PARTAGÉ (ModelManager).

    Émet ``conversation.item.input_audio_transcription.completed`` (OWUI ajoute
    le message au chat) puis stocke le transcript pour le relais tool call
    ``generate_chat_completion`` (étape 5).
    """
    pcm24 = session_state.get("pending_audio")
    if not pcm24:
        return
    session_state["pending_audio"] = b""

    item_id = session_state.get("current_item_id") or protocol.new_id("item")
    session_state["current_item_id"] = item_id

    model_manager = getattr(websocket.app.state, "model_manager", None)
    if model_manager is None:
        logger.error("[REALTIME] ModelManager absent — transcription impossible")
        await _send_event(
            websocket,
            protocol.error_event("Model manager unavailable", error_type="server_error"),
        )
        return

    try:
        transcript, language_probability = await transcribe_pcm16_24k_with_confidence(
            pcm24, model_manager
        )
    except Exception as e:
        logger.error("[REALTIME] Échec de transcription: %s", e)
        rt_fail = _rt(session_state)
        if rt_fail is not None:
            rt_fail.on_transcript_failed()
        # Événement terminal OBLIGATOIRE : le Bridge OWUI ne relaie PAS les
        # événements ``error`` au client (il ne transmet que response.*,
        # conversation.item.* et input_audio_buffer.* — backend
        # open_webui/routers/audio/realtime.py ``provider_events``). Sans
        # événement terminal de transcription, un segment VAD ouvert par
        # ``speech_started`` laisse le client OWUI bloqué : ``receivingSpeech``
        # jamais libéré + lecteur audio en pause → AUCUN audio aux tours
        # suivants (le texte circule encore via les transcript deltas).
        await _send_event(
            websocket, protocol.transcription_completed_event(item_id, "")
        )
        await _send_event(
            websocket,
            protocol.error_event(f"Transcription failed: {e}", error_type="server_error"),
        )
        return

    if not transcript:
        logger.info("[REALTIME] Transcript vide — tour ignoré")
        rt = _rt(session_state)
        if rt is not None:
            rt.on_transcript_empty()
        # Événement terminal OBLIGATOIRE après un speech_started : le client
        # OWUI ne dépause son lecteur audio et ne relâche pas receivingSpeech
        # que dans le handler conversation.item.input_audio_transcription.*
        # (src/lib/utils/realtime.ts:360-373 + src/lib/utils/realtime-audio.js:74).
        # Sans événement terminal, un segment VAD sans parole (silence, écho pur)
        # laisse le lecteur muet sur les tours suivants (bug prod « un seul
        # flux audio par ouverture de call »).
        await _send_event(
            websocket, protocol.transcription_completed_event(item_id, "")
        )
        return

    # Filet de sécurité anti-écho : rejet des hallucinations Whisper. Un audio
    # déformé (écho du TTS + latence) produit des probabilités de langue
    # faibles
    # (0,17-0,38 observés en prod) alors que la vraie parole dépasse 0,95.
    min_prob = realtime_config.min_language_probability
    if (
        min_prob > 0
        and language_probability is not None
        and language_probability < min_prob
    ):
        logger.warning(
            "[REALTIME] Transcript rejeté (probabilité langue=%.2f < %.2f — "
            "écho probable) : '%.40s'",
            language_probability, min_prob, transcript,
        )
        rt = _rt(session_state)
        if rt is not None:
            # TRANSCRIBING → LISTENING sans compter le tour fantôme.
            rt.on_transcript_rejected()
        # Même exigence que pour le transcript vide : un événement terminal de
        # transcription doit clôturer le segment VAD ouvert (speech_started) —
        # sinon le lecteur audio du client OWUI reste dépassé/muet (bug prod).
        await _send_event(
            websocket, protocol.transcription_completed_event(item_id, "")
        )
        return

    session_state["last_transcript"] = transcript
    session_state["last_transcript_item_id"] = item_id
    session_state["turn_count"] = session_state.get("turn_count", 0) + 1
    logger.info("[REALTIME] Transcript (tour %d): '%.80s'",
                session_state["turn_count"], transcript)
    await _send_event(
        websocket,
        protocol.transcription_completed_event(item_id, transcript),
    )

    # Machine à états : TRANSCRIBING → GENERATING (télémétrie t_transcript).
    rt = _rt(session_state)
    if rt is not None:
        rt.on_transcript(transcript)

    # Cet input est pris en charge par un tour : un ``response.create`` du
    # Bridge OWUI pour le même item (metadata.input_item_id) ne devra PAS
    # relancer un second tour (déjà_répondu).
    session_state.setdefault("answered_input_item_ids", set()).add(item_id)

    # Orchestration selon le mode (FIGÉ au démarrage) :
    # - "direct" (V2) : appel LLM Strata direct, streaming phrase par phrase,
    #   outils exécutés côté serveur (OWUI hors de la boucle LLM) ;
    # - "pipeline" (V1) : ack TTS « je regarde » puis tool call
    #   generate_chat_completion vers OWUI (chat + outils + RAG délégués).
    # En mode direct, _dispatch_turn arme la garde anti-écho en finally :
    # le backlog de trames micro accumulé pendant le blocage LLM/TTS est
    # l'écho du TTS joué chez l'utilisateur et doit être jeté (bug prod
    # « tour 2+ muet »).
    await _dispatch_turn(websocket, session_state, transcript, "VAD")


async def _handle_conversation_item_create(websocket: WebSocket, session_state: dict,
                                           event: protocol.RealtimeEvent) -> None:
    """``conversation.item.create`` — résultat du tool call ou snapshot de contexte.

    Deux formes selon le mode et le contexte :

    - **Mode direct (V2)** : OWUI est hors de la boucle LLM — aucun tool call
      n'attend de résultat. Les ``conversation.item.create`` reçus sont des
      snapshots de contexte (historique de chat, envoyés juste après
      ``session.update``) : ils sont stockés en silence dans le
      :class:`~src.realtime.context.BoundedHistory` (leur seul but) et
      JAMAIS synthétisés en TTS.
    - **Mode pipeline (V1)** : seul un item ``type="function_call_output"``
      dont le ``call_id`` correspond au tool call EN ATTENTE
      (``session_state["pending_tool_call"]`` posé par
      :func:`src.realtime.tools_relay.emit_tool_call`) est consommé comme
      résultat du chat OWUI. Tout autre item (snapshot de contexte
      ``chat_context_N`` du Bridge, résultat périmé d'un call_id inconnu) est
      stocké/ignoré silencieusement — bug prod : le snapshot anglais d'OWUI
      consommé comme résultat via l'ancien drapeau ``pending_tool_result``
      et synthétisé phrase par phrase à l'utilisateur.
    """
    item = event.payload.get("item")
    item = item if isinstance(item, dict) else {}

    if realtime_config.mode == "direct":
        text = tools_relay.extract_tool_result_text(event)
        if not text:
            logger.debug("[REALTIME] conversation.item.create sans texte exploitable — ignoré")
            return
        # Snapshot de contexte : stocké dans l'historique LLM, jamais prononcé.
        from . import direct_mode

        history = direct_mode.get_history(session_state)
        history.add_user(text)
        logger.info(
            "[REALTIME] Snapshot de contexte reçu (%d caractères) — stocké "
            "dans l'historique LLM, synthèse TTS ignorée", len(text),
        )
        return

    # Mode pipeline (V1) : matching STRICT par call_id — seul le résultat du
    # tool call en attente est prononcé (voir _handle_pipeline_tool_result).
    if item.get("type") == "function_call_output":
        await _handle_pipeline_tool_result(websocket, session_state, event)
        return

    # Snapshot de contexte OWUI (Bridge ``bridge.context`` : item
    # ``chat_context_N``, type message) ou tout autre item non-exploitable :
    # stocké silencieusement comme contexte local de session, JAMAIS synthétisé.
    text = tools_relay.extract_tool_result_text(event)
    if not text:
        logger.debug("[REALTIME] conversation.item.create sans texte exploitable — ignoré")
        return
    session_state["chat_context_snapshot"] = text[:65536]
    logger.info(
        "[REALTIME] Snapshot de contexte OWUI reçu (%d caractères, item.id=%s) "
        "— stocké silencieusement, aucune synthèse TTS",
        len(text), item.get("id"),
    )


async def _handle_pipeline_tool_result(websocket: WebSocket, session_state: dict,
                                       event: protocol.RealtimeEvent) -> None:
    """Résultat du tool call ``generate_chat_completion`` (mode pipeline).

    Matching strict : seul un item ``function_call_output`` dont le
    ``call_id`` correspond au tool call en attente
    (``session_state["pending_tool_call"]``) est consommé — les snapshots de
    contexte et les résultats périmés (call_id inconnu/déjà resolved) sont
    ignorés sans synthèse.

    La réponse est ensuite prononcée avec le CYCLE DE VIE COMPLET
    (``response.created`` → ``output_item.added`` → ``content_part.added`` →
    transcript/audio deltas → ``audio.done`` → ``transcript.done`` →
    ``content_part.done`` → ``output_item.done`` → ``response.done``),
    identique au chemin direct (``run_direct_turn``) et journalisée en mode
    ``REALTIME_PROTOCOL_DEBUG`` — bug prod : aucun événement de tour visible
    dans les logs et pas de cycle de vie pour le client OWUI Bridge >= 0.12.
    """
    parsed = tools_relay.extract_tool_result_answer(event)
    if parsed is None:  # pragma: no cover — déjà filtré par l'appelant
        logger.debug("[REALTIME] function_call_output sans payload — ignoré")
        return
    call_id, status, answer = parsed

    pending = session_state.get("pending_tool_call")
    if not pending or pending.get("call_id") != call_id:
        logger.info(
            "[REALTIME] Tool result OWUI (call_id=%s) sans tool call en attente "
            "correspondant — ignoré, pas de synthèse TTS", call_id,
        )
        return

    # Résultat reçu : watchdog annulé, attente consommée (un doublon du même
    # call_id sera ignoré au tour suivant).
    tools_relay.cancel_pending_tool_call(session_state)

    rt = _rt(session_state)

    if status != "completed" or not answer:
        # Résultat non exploitable vocalement (chat en échec/annulé/différé,
        # ou answer vide) : rien à prononcer — le détail est affiché dans le
        # chat OWUI. Le tour se termine proprement (retour à l'écoute).
        logger.info(
            "[REALTIME] Tool result OWUI status=%s sans answer prononçable — "
            "tour clos sans synthèse", status,
        )
        if rt is not None:
            rt.on_generation_abandoned("résultat OWUI sans answer")
        return

    model_manager = getattr(websocket.app.state, "model_manager", None)
    if model_manager is None:
        logger.error("[REALTIME] ModelManager absent — résultat OWUI non prononçable")
        if rt is not None:
            rt.on_generation_abandoned("ModelManager absent")
        return

    logger.info("[REALTIME] Résultat OWUI reçu (call_id=%s, %d caractères) — "
                "file TTS phrase par phrase...", call_id, len(answer))
    item_id = protocol.new_id("item")
    response_id = protocol.new_id("resp")
    full_text = answer.strip()

    # Machine à états : GENERATING → SPEAKING (télémétrie t_tool_result).
    if rt is not None:
        rt.on_tool_result()

    # Cycle de vie complet OBLIGATOIRE (parity chemin direct, 3104f52) :
    # sans response.created/output_item.added/content_part.added, le client
    # OWUI Bridge >= 0.12 n'alloue pas de buffer audio proprement ; sans les
    # événements terminaux il ne réinitialise pas son player.
    await _send_event(websocket, protocol.response_created_event(
        response_id, metadata={"call_id": call_id}))
    await _send_event(websocket, protocol.response_output_item_added_event(
        response_id, item_id))
    await _send_event(websocket, protocol.response_content_part_added_event(
        response_id, item_id))

    # Envoi enveloppé : le premier chunk audio horodate t_first_audio ; chaque
    # payload est journalisé en mode PROTOCOL_DEBUG (la file TTS envoie du
    # JSON brut via send_text, pas via _send_event).
    first_audio_marked = {"done": False}

    async def send_text_tracked(payload: str) -> None:
        if realtime_config.protocol_debug:
            _log_protocol_payload(payload)
        if not first_audio_marked["done"] and '"response.output_audio.delta"' in payload:
            first_audio_marked["done"] = True
            if rt is not None:
                rt.on_first_audio()
        try:
            await websocket.send_text(payload)
        except Exception as e:
            logger.debug("[REALTIME] Envoi impossible pendant la synthèse: %s", e)

    try:
        # File XTTS partagée : split en phrases → synthèse unitaire →
        # response.output_audio.delta PCM 24 kHz base64 (chunks 100 ms) +
        # response.output_audio_transcript.delta par phrase.
        spoken = await speak_text_over_ws(
            send_text_tracked,
            full_text,
            model_manager,
            item_id=item_id,
            response_id=response_id,
            voice=realtime_config.tts_voice,
            language=realtime_config.tts_language,
        )
    except Exception as e:
        # Marquer la réponse comme terminée côté serveur (même en cas d'échec).
        completed = session_state.setdefault("completed_response_ids", set())
        completed.add(response_id)
        if _is_disconnect_error(e):
            # Client parti pendant la synthèse : fin normale, pas une erreur.
            logger.debug("[REALTIME] Client déconnecté pendant la synthèse: %s", e)
        else:
            logger.error("[REALTIME] Échec de synthèse du résultat OWUI: %s", e)
            await _send_event(
                websocket,
                protocol.error_event(f"TTS failed: {e}", error_type="server_error"),
            )
            # Cycle de vie OBLIGATOIREMENT clos (le Bridge ne relaie pas error) :
            # response.done status=failed débloque la machine à états du client.
            await _send_event(websocket, protocol.response_done_event(
                response_id, status="failed"))
        if rt is not None:
            # Échec de synthèse : retour à l'écoute (la session continue).
            rt.on_turn_complete()
        return

    # Marquer la réponse comme terminée côté serveur : un response.cancel du
    # client qui arrive APRÈS notre response.done est un symptôme d'état client
    # désynchronisé — journalisé puis ignoré (jamais « interrompu »).
    completed = session_state.setdefault("completed_response_ids", set())
    completed.add(response_id)

    if spoken:
        # Fermeture du cycle de vie de l'item (spec OpenAI Realtime API) :
        # content_part.done → output_item.done → response.done avec output.
        await _send_event(websocket, protocol.response_content_part_done_event(
            response_id, item_id, full_text))
        await _send_event(websocket, protocol.response_output_item_done_event(
            response_id, item_id, full_text))
        await _send_event(websocket, protocol.response_done_event(
            response_id, item_id=item_id, transcript=full_text))
    else:
        # Synthèse vide (texte sans phrase exploitable) : clore quand même le
        # cycle de vie — sans response.done terminal le client OWUI peut rester
        # bloqué (responseRequested jamais libéré → session sourde).
        await _send_event(websocket, protocol.response_done_event(response_id))

    # File TTS vidée : SPEAKING → LISTENING + journalisation télémétrie du tour.
    if rt is not None:
        rt.on_turn_complete()

    # Garde anti-écho : la synthèse du résultat OWUI a pu bloquer la boucle de
    # lecture — les trames micro accumulées sont l'écho du TTS joué chez
    # l'utilisateur et doivent être jetées (fenêtre fixe, jamais repoussée).
    _arm_echo_guard(session_state, "fin de synthèse résultat OWUI")


def _log_protocol_payload(payload: str) -> None:
    """Journalise un événement déjà sérialisé (mode ``REALTIME_PROTOCOL_DEBUG``).

    Utilisé par les émetteurs bas niveau (file TTS ``speak_text_over_ws``)
    qui envoient du JSON brut : même format que ``_send_event`` pour recoller
    les logs serveur avec l'état du client OWUI (jamais de base64 complet).
    """
    try:
        data = json.loads(payload)
        event = protocol.RealtimeEvent(
            type=data.get("type", "?"),
            payload={k: v for k, v in data.items() if k != "type"},
        )
        logger.info("[REALTIME][PROTOCOL] → %s", protocol.protocol_debug_line(event))
    except Exception:
        pass

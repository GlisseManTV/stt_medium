"""Schémas des événements du sous-ensemble Realtime API (OpenAI-compatible).

Couvre les événements échangés entre Open WebUI (client) et notre serveur :

Client → serveur :
    session.update, input_audio_buffer.append/commit/clear,
    conversation.item.create/delete/truncate, response.create, response.cancel

Serveur → client :
    session.created, session.updated,
    input_audio_buffer.speech_started/speech_stopped/committed/cleared,
    conversation.item.input_audio_transcription.completed,
    response.created, response.output_item.added,
    response.function_call_arguments.done,
    response.output_audio_transcript.delta/done,
    response.output_audio.delta/done, response.done, error

Les payloads audio sont du PCM 16 bits / 24 kHz / mono encodé en base64
(exigence OWUI). La sérialisation est du JSON brut (``str``), conformement
au protocole WebSocket Realtime d'OpenAI.
"""

import base64
import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# ---------------------------------------------------------------------------
# Noms d'événements (constantes centralisées pour éviter les typos)
# ---------------------------------------------------------------------------

# Client → serveur
EV_SESSION_UPDATE = "session.update"
EV_INPUT_AUDIO_APPEND = "input_audio_buffer.append"
EV_INPUT_AUDIO_COMMIT = "input_audio_buffer.commit"
EV_INPUT_AUDIO_CLEAR = "input_audio_buffer.clear"
EV_CONVERSATION_ITEM_CREATE = "conversation.item.create"
# Événements client émis par le Bridge OWUI ( snapshots de contexte remplacés
# et signal de lecture réelle après barge-in) : reconnus et journalisés, sans
# action côté serveur.
EV_CONVERSATION_ITEM_DELETE = "conversation.item.delete"
EV_CONVERSATION_ITEM_TRUNCATE = "conversation.item.truncate"
EV_RESPONSE_CREATE = "response.create"
EV_RESPONSE_CANCEL = "response.cancel"

# Serveur → client
EV_SESSION_CREATED = "session.created"
EV_SESSION_UPDATED = "session.updated"
EV_SPEECH_STARTED = "input_audio_buffer.speech_started"
EV_SPEECH_STOPPED = "input_audio_buffer.speech_stopped"
EV_INPUT_AUDIO_COMMITTED = "input_audio_buffer.committed"
EV_INPUT_AUDIO_CLEARED = "input_audio_buffer.cleared"
EV_TRANSCRIPTION_COMPLETED = "conversation.item.input_audio_transcription.completed"
EV_RESPONSE_CREATED = "response.created"
EV_RESPONSE_OUTPUT_ITEM_ADDED = "response.output_item.added"
EV_RESPONSE_CONTENT_PART_ADDED = "response.content_part.added"
EV_RESPONSE_CONTENT_PART_DONE = "response.content_part.done"
EV_RESPONSE_OUTPUT_ITEM_DONE = "response.output_item.done"
EV_FUNCTION_CALL_ARGS_DONE = "response.function_call_arguments.done"
# Noms CANONIQUES de l'API Realtime OpenAI (révision 2025) pour le flux audio
# de sortie. OWUI (architecture « Bridge » >= 0.12, voir
# backend/open_webui/routers/audio/realtime.py et src/lib/utils/realtime.ts)
# ne traite QUE ces noms : les anciens noms beta ``response.audio.delta`` /
# ``response.audio_transcript.*`` étaient silencieusement ignorés par le
# client (bug prod : aucun audio ni texte de l'assistant affiché).
EV_AUDIO_TRANSCRIPT_DELTA = "response.output_audio_transcript.delta"
EV_AUDIO_TRANSCRIPT_DONE = "response.output_audio_transcript.done"
EV_AUDIO_DELTA = "response.output_audio.delta"
EV_AUDIO_DONE = "response.output_audio.done"
EV_RESPONSE_DONE = "response.done"
EV_ERROR = "error"

# Anciens noms beta (pré-révision) — conservés en lecture seule pour la
# tolérance de parsing (KNOWN_EVENT_TYPES) et la documentation. Ne PLUS
# émettre : les clients OWUI récents les ignorent.
EV_AUDIO_TRANSCRIPT_DELTA_LEGACY = "response.audio_transcript.delta"
EV_AUDIO_TRANSCRIPT_DONE_LEGACY = "response.audio_transcript.done"
EV_AUDIO_DELTA_LEGACY = "response.audio.delta"
EV_AUDIO_DONE_LEGACY = "response.audio.done"

# Tous les événements connus (utile au serveur de capture et aux tests).
# Les anciens noms beta sont inclus pour tolérer du trafic legacy (parse).
KNOWN_EVENT_TYPES = frozenset({
    EV_SESSION_UPDATE, EV_INPUT_AUDIO_APPEND, EV_INPUT_AUDIO_COMMIT,
    EV_INPUT_AUDIO_CLEAR, EV_CONVERSATION_ITEM_CREATE, EV_RESPONSE_CREATE,
    EV_RESPONSE_CANCEL, EV_CONVERSATION_ITEM_DELETE, EV_CONVERSATION_ITEM_TRUNCATE,
    EV_SESSION_CREATED, EV_SESSION_UPDATED,
    EV_SPEECH_STARTED, EV_SPEECH_STOPPED, EV_INPUT_AUDIO_COMMITTED,
    EV_INPUT_AUDIO_CLEARED, EV_TRANSCRIPTION_COMPLETED, EV_RESPONSE_CREATED,
    EV_RESPONSE_OUTPUT_ITEM_ADDED, EV_RESPONSE_CONTENT_PART_ADDED,
    EV_RESPONSE_CONTENT_PART_DONE, EV_RESPONSE_OUTPUT_ITEM_DONE,
    EV_FUNCTION_CALL_ARGS_DONE,
    EV_AUDIO_TRANSCRIPT_DELTA, EV_AUDIO_TRANSCRIPT_DONE, EV_AUDIO_DELTA,
    EV_AUDIO_DONE, EV_RESPONSE_DONE, EV_ERROR,
    EV_AUDIO_TRANSCRIPT_DELTA_LEGACY, EV_AUDIO_TRANSCRIPT_DONE_LEGACY,
    EV_AUDIO_DELTA_LEGACY, EV_AUDIO_DONE_LEGACY,
})


def new_id(prefix: str) -> str:
    """Génère un identifiant d'objet Realtime (ex. ``resp_abc123``)."""
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


@dataclass
class RealtimeEvent:
    """Événement Realtime générique : ``{"type": ..., ...champs}``.

    Sérialisation : fusion de ``type`` et du dictionnaire ``payload`` — le
    résultat est directement le format JSON attendu par OWUI.
    """

    type: str
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Dictionnaire complet prêt pour ``json.dumps``."""
        event = {"type": self.type}
        event.update(self.payload)
        return event

    def to_json(self) -> str:
        """Sérialisation JSON du événement (UTF-8, ensure_ascii=False)."""
        return json.dumps(self.to_dict(), ensure_ascii=False)


def parse_event(raw: Any) -> Optional[RealtimeEvent]:
    """Parse une trame WS en événement, ou ``None`` si invalide.

    Accepte ``str`` ou ``bytes``. Retourne ``None`` pour du JSON non-objet
    ou sans champ ``type`` — l'appelant journalise et ignore.
    """
    if raw is None:
        return None
    if isinstance(raw, bytes):
        try:
            raw = raw.decode("utf-8")
        except UnicodeDecodeError:
            return None
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return None
    if not isinstance(data, dict) or "type" not in data:
        return None
    payload = {k: v for k, v in data.items() if k != "type"}
    return RealtimeEvent(type=data["type"], payload=payload)


# ---------------------------------------------------------------------------
# Constructeurs d'événements serveur (fabrication typée)
# ---------------------------------------------------------------------------

def session_created_event(session_id: str, model: str,
                          session_config: Optional[Dict[str, Any]] = None) -> RealtimeEvent:
    """``session.created`` — envoyé à l'ouverture de la connexion."""
    session: Dict[str, Any] = {
        "id": session_id,
        "object": "realtime.session",
        "model": model,
        "modalities": ["text", "audio"],
    }
    if session_config:
        session.update(session_config)
    return RealtimeEvent(EV_SESSION_CREATED, {"session": session})


def session_updated_event(session_config: Dict[str, Any]) -> RealtimeEvent:
    """``session.updated`` — accusé de réception d'un ``session.update``."""
    return RealtimeEvent(EV_SESSION_UPDATED, {"session": session_config})


def speech_started_event(item_id: str, audio_start_ms: int = 0) -> RealtimeEvent:
    """``input_audio_buffer.speech_started`` — VAD : début de parole."""
    return RealtimeEvent(EV_SPEECH_STARTED, {
        "item_id": item_id,
        "audio_start_ms": audio_start_ms,
    })


def speech_stopped_event(item_id: str, audio_end_ms: int = 0) -> RealtimeEvent:
    """``input_audio_buffer.speech_stopped`` — VAD : fin de parole."""
    return RealtimeEvent(EV_SPEECH_STOPPED, {
        "item_id": item_id,
        "audio_end_ms": audio_end_ms,
    })


def input_audio_committed_event(item_id: str) -> RealtimeEvent:
    """``input_audio_buffer.committed`` — buffer audio figé."""
    return RealtimeEvent(EV_INPUT_AUDIO_COMMITTED, {"item_id": item_id})


def input_audio_cleared_event() -> RealtimeEvent:
    """``input_audio_buffer.cleared`` — buffer audio annulé."""
    return RealtimeEvent(EV_INPUT_AUDIO_CLEARED, {})


def transcription_completed_event(item_id: str, transcript: str) -> RealtimeEvent:
    """``conversation.item.input_audio_transcription.completed``.

    Le transcript Whisper est ajouté au chat par OWUI.
    """
    return RealtimeEvent(EV_TRANSCRIPTION_COMPLETED, {
        "item_id": item_id,
        "content_index": 0,
        "transcript": transcript,
    })


def response_created_event(response_id: str,
                           metadata: Optional[Dict[str, Any]] = None) -> RealtimeEvent:
    """``response.created`` — début d'un tour de réponse.

    ``metadata`` : métadonnées du tour (ex. ``{"input_item_id": ...}`` pour un
    tool call — le Bridge OWUI l'exige pour relier l'appel d'outil à l'input
    transcrit, ou ``{"call_id": ...}`` pour la réponse prononcée). Rejouées
    telles quelles par le client (``this.responses.set(id, {...event.response})``
    côté ``src/lib/utils/realtime.ts``).
    """
    response: Dict[str, Any] = {
        "id": response_id,
        "object": "realtime.response",
        "status": "in_progress",
    }
    if metadata:
        response["metadata"] = metadata
    return RealtimeEvent(EV_RESPONSE_CREATED, {"response": response})


def response_output_item_added_event(response_id: str, item_id: str) -> RealtimeEvent:
    """``response.output_item.added`` — signale le début d'un nouvel item de sortie.

    OWUI (Bridge >= 0.12) utilise cet événement pour allouer un buffer audio
    dédié à chaque réponse. Son absence provoque la perte silencieuse de l'audio
    à partir du 2e tour dans une même session (bug prod).
    """
    return RealtimeEvent(EV_RESPONSE_OUTPUT_ITEM_ADDED, {
        "response_id": response_id,
        "item_id": item_id,
        "output_index": 0,
        "item": {
            "id": item_id,
            "type": "message",
            "role": "assistant",
            "content": [],
        },
    })


def response_content_part_added_event(response_id: str, item_id: str,
                                      content_index: int = 0) -> RealtimeEvent:
    """``response.content_part.added`` — signale le début d'une part de contenu audio.

    Prépare le player audio côté OWUI pour recevoir les deltas de cette réponse.
    """
    return RealtimeEvent(EV_RESPONSE_CONTENT_PART_ADDED, {
        "response_id": response_id,
        "item_id": item_id,
        "output_index": 0,
        "content_index": content_index,
        "part": {
            "type": "audio",
        },
    })


def response_content_part_done_event(response_id: str, item_id: str,
                                     transcript: str,
                                     content_index: int = 0) -> RealtimeEvent:
    """``response.content_part.done`` — fin d'une part de contenu audio.

    Informe OWUI que le flux audio de cette part est complet.
    """
    return RealtimeEvent(EV_RESPONSE_CONTENT_PART_DONE, {
        "response_id": response_id,
        "item_id": item_id,
        "output_index": 0,
        "content_index": content_index,
        "part": {
            "type": "audio",
            "transcript": transcript,
        },
    })


def response_output_item_done_event(response_id: str, item_id: str,
                                    transcript: str) -> RealtimeEvent:
    """``response.output_item.done`` — finalise un item de sortie complet.

    Dernier événement du cycle de vie d'un item : OWUI peut alors réinitialiser
    son état interne et être prêt pour le tour suivant.
    """
    return RealtimeEvent(EV_RESPONSE_OUTPUT_ITEM_DONE, {
        "response_id": response_id,
        "item_id": item_id,
        "output_index": 0,
        "item": {
            "id": item_id,
            "type": "message",
            "role": "assistant",
            "content": [
                {
                    "type": "audio",
                    "transcript": transcript,
                },
            ],
        },
    })


def function_call_args_done_event(call_id: str, name: str, arguments: str,
                                  item_id: Optional[str] = None,
                                  response_id: Optional[str] = None) -> RealtimeEvent:
    """``response.function_call_arguments.done`` — tool call complet.

    Utilisé pour déléguer la vraie question à OWUI via l'outil
    ``generate_chat_completion`` (``arguments`` = JSON string, ex.
    ``{"prompt": "<transcript>"}``).
    """
    return RealtimeEvent(EV_FUNCTION_CALL_ARGS_DONE, {
        "call_id": call_id,
        "item_id": item_id or new_id("item"),
        "response_id": response_id or new_id("resp"),
        "output_index": 0,
        "name": name,
        "arguments": arguments,
    })


def function_call_item_added_event(response_id: str, item_id: str,
                                   call_id: str, name: str) -> RealtimeEvent:
    """``response.output_item.added`` — début d'un item ``function_call``.

    Le Bridge OWUI (``CallProtocol.observe``) et le frontend ne déclenchent la
    délégation du chat QUE via ``response.output_item.done`` sur un item
    ``function_call`` complet — cet événement ouvre le cycle de vie de l'item
    (spec OpenAI Realtime API).
    """
    return RealtimeEvent(EV_RESPONSE_OUTPUT_ITEM_ADDED, {
        "response_id": response_id,
        "item_id": item_id,
        "output_index": 0,
        "item": {
            "id": item_id,
            "type": "function_call",
            "role": "assistant",
            "call_id": call_id,
            "name": name,
            "arguments": "",
            "status": "in_progress",
        },
    })


def function_call_item_done_event(response_id: str, item_id: str,
                                  call_id: str, name: str,
                                  arguments: str) -> RealtimeEvent:
    """``response.output_item.done`` — item ``function_call`` COMPLET (status=completed).

    Événement déclencheur de la délégation OWUI : le frontend
    (``src/lib/utils/realtime.ts``) n'execute le chat que sur cet événement
    (``item.type === 'function_call' && item.status === 'completed'``), et le
    backend (``CallProtocol.observe``) valide que ``arguments`` est un objet
    JSON dont les clés sont EXACTEMENT ``{"request"}`` — sinon la connexion
    Bridge est fermée (``Invalid voice function arguments``).
    """
    return RealtimeEvent(EV_RESPONSE_OUTPUT_ITEM_DONE, {
        "response_id": response_id,
        "item_id": item_id,
        "output_index": 0,
        "item": {
            "id": item_id,
            "type": "function_call",
            "role": "assistant",
            "call_id": call_id,
            "name": name,
            "arguments": arguments,
            "status": "completed",
        },
    })


def audio_transcript_delta_event(delta: str, item_id: Optional[str] = None,
                                 response_id: Optional[str] = None) -> RealtimeEvent:
    """``response.output_audio_transcript.delta`` — texte prononcé (affiché par OWUI)."""
    return RealtimeEvent(EV_AUDIO_TRANSCRIPT_DELTA, {
        "item_id": item_id or new_id("item"),
        "response_id": response_id or new_id("resp"),
        "content_index": 0,
        "output_index": 0,
        "delta": delta,
    })


def audio_transcript_done_event(transcript: str, item_id: Optional[str] = None,
                                response_id: Optional[str] = None) -> RealtimeEvent:
    """``response.output_audio_transcript.done`` — transcript complet de la réponse."""
    return RealtimeEvent(EV_AUDIO_TRANSCRIPT_DONE, {
        "item_id": item_id or new_id("item"),
        "response_id": response_id or new_id("resp"),
        "content_index": 0,
        "output_index": 0,
        "transcript": transcript,
    })


def audio_delta_event(audio_b64: str, item_id: Optional[str] = None,
                      response_id: Optional[str] = None) -> RealtimeEvent:
    """``response.output_audio.delta`` — chunk PCM 24 kHz mono en base64."""
    return RealtimeEvent(EV_AUDIO_DELTA, {
        "item_id": item_id or new_id("item"),
        "response_id": response_id or new_id("resp"),
        "content_index": 0,
        "output_index": 0,
        "delta": audio_b64,
    })


def audio_done_event(item_id: Optional[str] = None,
                     response_id: Optional[str] = None) -> RealtimeEvent:
    """``response.output_audio.done`` — fin du flux audio d'une réponse."""
    return RealtimeEvent(EV_AUDIO_DONE, {
        "item_id": item_id or new_id("item"),
        "response_id": response_id or new_id("resp"),
        "content_index": 0,
        "output_index": 0,
    })


def response_done_event(response_id: Optional[str] = None,
                        item_id: Optional[str] = None,
                        transcript: Optional[str] = None,
                        status: str = "completed") -> RealtimeEvent:
    """``response.done`` — fin d'un tour de réponse complet.

    Inclut le tableau ``output`` avec l'item et le transcript complet, comme
    l'exige la spec OpenAI Realtime API. OWUI l'utilise pour valider que la
    réponse est bien terminée et réinitialiser son player audio.

    ``status`` : ``"completed"`` (défaut) ou ``"cancelled"`` (tour interrompu
    par un ``response.cancel`` du client — le client OWUI n'affiche alors
    aucune erreur, contrairement aux statuts ``failed``/``incomplete``).
    """
    resp_id = response_id or new_id("resp")
    response_obj: Dict[str, Any] = {
        "id": resp_id,
        "object": "realtime.response",
        "status": status,
    }
    # Inclure l'output si un item_id/transcript est fourni (spec OpenAI).
    if item_id is not None and transcript is not None:
        response_obj["output"] = [
            {
                "id": item_id,
                "type": "message",
                "role": "assistant",
                "content": [
                    {"type": "audio", "transcript": transcript},
                ],
            },
        ]
    return RealtimeEvent(EV_RESPONSE_DONE, {"response": response_obj})


# Nombre de caractères de prévisualisation des payloads dans les logs du mode
# REALTIME_PROTOCOL_DEBUG (le base64 complet n'est jamais journalisé).
PROTOCOL_DEBUG_PREVIEW_CHARS = 32

# Champs d'identification reproduits tels quels dans les logs de diagnostic.
_PROTOCOL_DEBUG_ID_FIELDS = ("item_id", "response_id", "output_index",
                             "content_index", "call_id")

# Champs « payload » dont on journalise la taille + une prévisualisation.
_PROTOCOL_DEBUG_PAYLOAD_FIELDS = ("delta", "audio", "transcript")


def protocol_debug_line(event: "RealtimeEvent") -> str:
    """Ligne compacte pour ``REALTIME_PROTOCOL_DEBUG`` (jamais de base64 complet).

    Format : ``<type> item_id=… response_id=… output_index=… content_index=…
    delta_bytes=<n> preview='<32 car. max>' …``. Utilisée pour les événements
    émis (→) et reçus (←) afin de recoller les logs serveur avec l'état du
    client OWUI lors des tests terrain.
    """
    payload = event.payload
    parts = [event.type]
    for key in _PROTOCOL_DEBUG_ID_FIELDS:
        if key in payload:
            parts.append(f"{key}={payload[key]}")
    response = payload.get("response")
    if isinstance(response, dict) and "id" in response:
        parts.append(f"response.id={response['id']}")
        parts.append(f"response.status={response.get('status')}")
    item = payload.get("item")
    if isinstance(item, dict) and "id" in item:
        parts.append(f"item.id={item['id']}")
    for key in _PROTOCOL_DEBUG_PAYLOAD_FIELDS:
        value = payload.get(key)
        if not isinstance(value, str):
            continue
        preview = value[:PROTOCOL_DEBUG_PREVIEW_CHARS]
        parts.append(f"{key}_chars={len(value)} preview={preview!r}")
        if key in ("delta", "audio"):
            try:
                pcm = base64.b64decode(value, validate=False)
            except Exception:  # pragma: no cover — base64 invalide : taille inconnue
                pcm = None
            if pcm is not None:
                parts.append(f"pcm_bytes={len(pcm)}")
    return " ".join(parts)


def error_event(message: str, error_type: str = "server_error",
                code: Optional[str] = None, param: Optional[str] = None) -> RealtimeEvent:
    """``error`` — format OpenAI : ``{"error": {"type", "message", ...}}``."""
    error: Dict[str, Any] = {"type": error_type, "message": message}
    if code is not None:
        error["code"] = code
    if param is not None:
        error["param"] = param
    return RealtimeEvent(EV_ERROR, {"error": error})

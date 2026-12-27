"""Machine à états d'une session Realtime + verrou ModelManager + télémétrie.

Cycle de vie V1 :

    IDLE ─(session.update)─► LISTENING ─(VAD speech)─► CAPTURING
    CAPTURING ─(silence 600ms)─► TRANSCRIBING (whisper partagé)
    TRANSCRIBING ─► GENERATING (tool call generate_chat_completion → OWUI)
    GENERATING ─(résultat OWUI reçu)─► SPEAKING (file TTS XTTS partagé)
    SPEAKING ─(file vide)─► LISTENING

Garde-fous :
- ``REALTIME_SESSION_TIMEOUT_S`` : timeout d'inactivité — la session est
  fermée si aucune activité n'est constatée (le timer est reprogrammé à
  chaque événement client).
- ``REALTIME_MAX_TURNS`` : nombre maximum de tours par session (0 = illimité).
- Verrou ModelManager : ``acquire_realtime_session()`` à l'ouverture /
  ``release_realtime_session()`` à la fermeture — pendant une session active,
  le timer de swap et l'éviction OOM sont suspendus côté manager.

Télémétrie par tour : ``t_speech_end → t_transcript → t_tool_result →
t_first_audio`` (journalisée en millisecondes en fin de tour).
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional

from .config import RealtimeConfig, realtime_config

logger = logging.getLogger(__name__)


class RealtimeState(str, Enum):
    """États de la machine à états d'un tour Realtime."""

    IDLE = "idle"
    LISTENING = "listening"
    CAPTURING = "capturing"
    TRANSCRIBING = "transcribing"
    GENERATING = "generating"
    SPEAKING = "speaking"


# Transitions autorisées (les autres sont refusées et journalisées).
_ALLOWED_TRANSITIONS: Dict[RealtimeState, List[RealtimeState]] = {
    RealtimeState.IDLE: [RealtimeState.LISTENING],
    # GENERATING aussi depuis LISTENING : un response.create explicite du
    # client OWUI peut lancer un tour sans utérance VAD venant d'être clôturée
    # (voir RealtimeSession.on_response_requested).
    RealtimeState.LISTENING: [RealtimeState.CAPTURING, RealtimeState.GENERATING,
                              RealtimeState.IDLE],
    RealtimeState.CAPTURING: [
        RealtimeState.TRANSCRIBING,
        RealtimeState.LISTENING,  # clear / annulation
        RealtimeState.IDLE,
    ],
    RealtimeState.TRANSCRIBING: [
        RealtimeState.GENERATING,
        RealtimeState.LISTENING,  # transcript vide / erreur
        RealtimeState.IDLE,
    ],
    RealtimeState.GENERATING: [
        RealtimeState.SPEAKING,
        RealtimeState.LISTENING,  # erreur / résultat vide
        RealtimeState.IDLE,
    ],
    RealtimeState.SPEAKING: [RealtimeState.LISTENING, RealtimeState.IDLE],
}


@dataclass
class TurnTelemetry:
    """Horodatages d'un tour (``time.monotonic``, en secondes).

    Jalons suivis : ``t_speech_end → t_transcript → t_tool_result →
    t_first_audio`` (plus début de parole et tool call pour diagnostic).
    """

    t_speech_start: Optional[float] = None
    t_speech_end: Optional[float] = None
    t_transcript: Optional[float] = None
    t_tool_call: Optional[float] = None
    t_tool_result: Optional[float] = None
    t_first_audio: Optional[float] = None

    def mark(self, milestone: str) -> None:
        """Horodate un jalon (ignoré si déjà posé — première occurrence)."""
        now = time.monotonic()
        if getattr(self, milestone, None) is None:
            setattr(self, milestone, now)

    def _delta_ms(self, start: Optional[float], end: Optional[float]) -> Optional[float]:
        if start is None or end is None:
            return None
        return round((end - start) * 1000.0, 1)

    def summary(self) -> Dict[str, Optional[float]]:
        """Latences inter-jalons en millisecondes (None si jalon manquant)."""
        return {
            "speech_to_transcript_ms": self._delta_ms(self.t_speech_end, self.t_transcript),
            "transcript_to_tool_result_ms": self._delta_ms(self.t_transcript, self.t_tool_result),
            "tool_result_to_first_audio_ms": self._delta_ms(self.t_tool_result, self.t_first_audio),
            "speech_to_first_audio_ms": self._delta_ms(self.t_speech_end, self.t_first_audio),
        }


@dataclass
class RealtimeSession:
    """Session Realtime : états, tours, timeouts durs, télémétrie, verrou.

    Args:
        session_id: identifiant de session (``sess_...``).
        model_manager: ModelManager optionnel — si fourni, le verrou realtime
            y est pris à :meth:`start` et relâché à :meth:`close`.
        config: configuration REALTIME_* (défaut : singleton global).
        on_timeout: callback appelé quand le timeout d'inactivité expire
            (typiquement : fermer la connexion WebSocket).
    """

    session_id: str
    model_manager: Any = None
    config: RealtimeConfig = field(default_factory=lambda: realtime_config)
    on_timeout: Optional[Callable[[], None]] = None

    def __post_init__(self):
        self.state = RealtimeState.IDLE
        self.turn_count = 0
        self.telemetry: List[TurnTelemetry] = []
        self._current_turn = TurnTelemetry()
        self._timeout_handle: Optional[asyncio.TimerHandle] = None
        self._manager_locked = False
        self._closed = False

    # ------------------------------------------------------------------
    # Cycle de vie
    # ------------------------------------------------------------------

    async def start(self) -> None:
        """Ouvre la session : état LISTENING, verrou manager, watchdog."""
        self._transition(RealtimeState.LISTENING)
        self._acquire_manager_lock()
        self._schedule_timeout()
        logger.info("[REALTIME] Session %s démarrée (état=%s)", self.session_id, self.state.value)

    async def close(self) -> None:
        """Ferme la session : annule le watchdog et relâche le verrou."""
        if self._closed:
            return
        self._closed = True
        self._cancel_timeout()
        self._release_manager_lock()
        self._transition(RealtimeState.IDLE)
        logger.info(
            "[REALTIME] Session %s fermée — %d tour(s) traité(s)",
            self.session_id, self.turn_count,
        )

    # ------------------------------------------------------------------
    # Machine à états
    # ------------------------------------------------------------------

    def _transition(self, new_state: RealtimeState) -> bool:
        """Applique une transition si autorisée (sinon journalise et refuse)."""
        if new_state in _ALLOWED_TRANSITIONS.get(self.state, []):
            logger.debug("[REALTIME] Session %s: %s → %s",
                         self.session_id, self.state.value, new_state.value)
            self.state = new_state
            return True
        logger.warning("[REALTIME] Transition invalide ignorée: %s → %s",
                       self.state.value, new_state.value)
        return False

    def on_speech_started(self) -> None:
        """VAD : début de parole — LISTENING → CAPTURING."""
        if self.state == RealtimeState.LISTENING:
            self._current_turn = TurnTelemetry()
            self._current_turn.mark("t_speech_start")
            self.telemetry.append(self._current_turn)
            self._transition(RealtimeState.CAPTURING)
        self._schedule_timeout()

    def on_speech_stopped(self) -> None:
        """VAD : fin de parole — horodate ``t_speech_end``."""
        self._current_turn.mark("t_speech_end")
        self._transition(RealtimeState.TRANSCRIBING)
        self._schedule_timeout()

    def on_turn_canceled(self) -> None:
        """Annulation (``input_audio_buffer.clear``) : CAPTURING → LISTENING."""
        if self.state == RealtimeState.CAPTURING:
            self._transition(RealtimeState.LISTENING)
        self._schedule_timeout()

    def on_transcript(self, transcript: str) -> None:
        """Whisper : transcript reçu — horodate ``t_transcript``, incrémente les tours."""
        self._current_turn.mark("t_transcript")
        self.turn_count += 1
        self._transition(RealtimeState.GENERATING)
        logger.info("[REALTIME] Tour %d — transcript: '%.60s'", self.turn_count, transcript)

    def on_response_requested(self) -> None:
        """``response.create`` explicite du client sans tour VAD en cours.

        Cas limite couvert par :func:`src.realtime.routes._handle_response_create`
        — le client OWUI a la transcription (notre événement terminal la lui
        donnait) mais aucun tour n'a été lancé. LISTENING → GENERATING sans
        incrémentation de compteur (le tour VAD, lui, a déjà été compté ou
        n'a pas eu lieu — on ne compte que les transcripts acceptés).
        """
        self._current_turn = TurnTelemetry()
        self._current_turn.mark("t_speech_end")
        self.telemetry.append(self._current_turn)
        self._transition(RealtimeState.GENERATING)
        self._schedule_timeout()
        logger.info("[REALTIME] Tour lancé par response.create explicite du client")

    def on_transcript_rejected(self) -> None:
        """Whisper : transcript rejeté (probabilité de langue faible — écho).

        TRANSCRIBING → LISTENING : le tour fantôme est abandonné SANS
        incrémenter le compteur de tours ni horodater ``t_transcript``.
        """
        logger.info("[REALTIME] Transcript rejeté (anti-écho) — retour à l'écoute")
        self._transition(RealtimeState.LISTENING)
        self._schedule_timeout()

    def on_transcript_empty(self) -> None:
        """Utérance transcrite vide (silence, écho pur) — TRANSCRIBING → LISTENING.

        Aucun tour n'est créé. Côté routes, un événement terminal
        ``conversation.item.input_audio_transcription.completed`` (transcript
        vide) est émis pour clôturer le segment VAD ouvert auprès du client
        OWUI — sans lui, le lecteur audio du client reste bloqué (bug prod).
        """
        logger.info("[REALTIME] Transcript vide — retour à l'écoute")
        self._transition(RealtimeState.LISTENING)
        self._schedule_timeout()

    def on_transcript_failed(self) -> None:
        """Échec de la transcription (Whisper indisponible/erreur) — TRANSCRIBING → LISTENING.

        Comme pour le transcript vide, les routes émettent un événement
        terminal de transcript VIDE : le Bridge OWUI ne relaie PAS les
        événements ``error`` au client (il ne transmet que ``response.*``,
        ``conversation.item.*`` et ``input_audio_buffer.*`` — backend
        ``open_webui/routers/audio/realtime.py`` ``provider_events``). Sans
        événement terminal, un ``speech_started`` ouvert laisse le client
        OWUI bloqué (``receivingSpeech`` non libéré + lecteur en pause →
        plus jamais d'audio aux tours suivants).
        """
        logger.info("[REALTIME] Échec de transcription — retour à l'écoute")
        self._transition(RealtimeState.LISTENING)
        self._schedule_timeout()

    def on_tool_call_emitted(self) -> None:
        """Tool call ``generate_chat_completion`` émis vers OWUI."""
        self._current_turn.mark("t_tool_call")

    def on_tool_result(self) -> None:
        """Résultat OWUI reçu via ``conversation.item.create`` — GENERATING → SPEAKING."""
        self._current_turn.mark("t_tool_result")
        self._transition(RealtimeState.SPEAKING)

    def on_tool_result_timeout(self) -> None:
        """Timeout d'attente du résultat OWUI (mode pipeline) — GENERATING → LISTENING.

        Le tool call ``generate_chat_completion`` n'a jamais reçu de
        ``function_call_output`` correspondant (OWUI muet, délégation échouée) :
        l'attente est abandonnée et la session retourne à l'écoute — sans cette
        transition, la machine resterait bloquée en GENERATING et les tours
        suivants (``on_speech_started`` attend LISTENING) seraient refusés.
        """
        logger.warning("[REALTIME] Timeout du résultat OWUI — retour à l'écoute")
        if self.state == RealtimeState.GENERATING:
            self._transition(RealtimeState.LISTENING)
        self._schedule_timeout()

    def on_generation_abandoned(self, reason: str) -> None:
        """Fin de tour SANS audio (résultat OWUI vide/échouvé, manager absent) —
        GENERATING → LISTENING.

        Le tool call a bien été émis mais rien ne sera prononcé : sans cette
        transition la machine resterait bloquée en GENERATING et les tours
        suivants (``on_speech_started`` attend LISTENING) seraient refusés.
        """
        logger.info("[REALTIME] Génération abandonnée (%s) — retour à l'écoute", reason)
        if self.state == RealtimeState.GENERATING:
            self._transition(RealtimeState.LISTENING)
        self._schedule_timeout()

    def on_first_audio(self) -> None:
        """Premier chunk ``response.output_audio.delta`` envoyé — horodate."""
        self._current_turn.mark("t_first_audio")

    def on_turn_complete(self) -> None:
        """Fin de tour (file TTS vidée) — SPEAKING → LISTENING + télémétrie."""
        if self.telemetry:
            summary = self.telemetry[-1].summary()
            logger.info(
                "[REALTIME] Tour %d — télémétrie: speech→transcript=%sms, "
                "transcript→tool_result=%sms, tool_result→first_audio=%sms "
                "(total speech→audio=%sms)",
                self.turn_count,
                summary["speech_to_transcript_ms"],
                summary["transcript_to_tool_result_ms"],
                summary["tool_result_to_first_audio_ms"],
                summary["speech_to_first_audio_ms"],
            )
        if self.state == RealtimeState.SPEAKING:
            self._transition(RealtimeState.LISTENING)

    def turn_allowed(self) -> bool:
        """Garde-fou ``REALTIME_MAX_TURNS`` (0 = illimité)."""
        if self.config.max_turns <= 0:
            return True
        return self.turn_count < self.config.max_turns

    # ------------------------------------------------------------------
    # Timeouts durs
    # ------------------------------------------------------------------

    def _schedule_timeout(self) -> None:
        """Reprogramme le watchdog d'inactivité (appelé à chaque activité)."""
        self._cancel_timeout()
        timeout_s = self.config.session_timeout_s
        if timeout_s <= 0 or self._closed or self.on_timeout is None:
            return
        try:
            loop = asyncio.get_event_loop()
            self._timeout_handle = loop.call_later(timeout_s, self._fire_timeout)
        except RuntimeError:
            # Pas de boucle en cours (tests unitaires synchrones) : pas de watchdog.
            pass

    def _cancel_timeout(self) -> None:
        if self._timeout_handle is not None:
            self._timeout_handle.cancel()
            self._timeout_handle = None

    def _fire_timeout(self) -> None:
        """Timeout d'inactivité atteint : notifie l'appelant (fermeture WS)."""
        self._timeout_handle = None
        if self._closed:
            return
        logger.warning("[REALTIME] Session %s — timeout d'inactivité (%ds), fermeture",
                       self.session_id, self.config.session_timeout_s)
        if self.on_timeout is not None:
            try:
                self.on_timeout()
            except Exception as e:
                logger.error("[REALTIME] Erreur du callback de timeout: %s", e)

    # ------------------------------------------------------------------
    # Verrou ModelManager (swap timer + éviction OOM suspendus)
    # ------------------------------------------------------------------

    def _acquire_manager_lock(self) -> None:
        """Préprend le verrou realtime du ModelManager (si disponible)."""
        acquire = getattr(self.model_manager, "acquire_realtime_session", None)
        if acquire is None:
            return
        try:
            acquire()
            self._manager_locked = True
        except Exception as e:
            logger.warning("[REALTIME] Échec du verrou Manager: %s", e)

    def _release_manager_lock(self) -> None:
        """Relâche le verrou realtime du ModelManager."""
        if not self._manager_locked:
            return
        release = getattr(self.model_manager, "release_realtime_session", None)
        if release is not None:
            try:
                release()
            except Exception as e:
                logger.warning("[REALTIME] Échec du relâchement du verrou: %s", e)
        self._manager_locked = False

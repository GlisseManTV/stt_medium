"""Tests de la machine à états Realtime (src/realtime/session.py) et du
verrou realtime du ModelManager (``acquire_realtime_session`` /
``release_realtime_session``).
"""

import asyncio
import sys
from unittest.mock import MagicMock

import pytest

# Mock torch avant d'importer le ModelManager (pas de GPU dans les tests).
mock_torch = sys.modules.get("torch")
if not isinstance(mock_torch, MagicMock):
    mock_torch = MagicMock()
mock_torch.cuda.is_available.return_value = False
mock_torch.cuda.memory_allocated.return_value = 0
mock_torch.cuda.get_device_properties.return_value.total_memory = 0
sys.modules["torch"] = mock_torch

from src.core.model_manager import ModelManager, ModelType
from src.realtime.config import RealtimeConfig
from src.realtime.session import RealtimeSession, RealtimeState, TurnTelemetry


class FakeManager:
    """Faux ModelManager comptant les prises/libérations du verrou realtime."""

    def __init__(self):
        self.acquire_count = 0
        self.release_count = 0
        self.realtime_active = False

    def acquire_realtime_session(self):
        self.acquire_count += 1
        self.realtime_active = True

    def release_realtime_session(self):
        self.release_count += 1
        if self.release_count >= self.acquire_count:
            self.realtime_active = False


def _config(**overrides):
    defaults = dict(
        enabled=True,
        vad_silence_ms=600,
        vad_threshold=0.5,
        tts_voice="fr_fr_denise",
        tts_language="fr",
        tool_ack="je regarde",
        max_turns=0,
        session_timeout_s=300,
        mode="pipeline",
        sample_rate=24000,
        stt_sample_rate=16000,
        realtime_model_id="stt-realtime",
    )
    defaults.update(overrides)
    return RealtimeConfig(**defaults)


class TestStateMachine:
    """Machine à états IDLE → LISTENING → ... → LISTENING."""

    @pytest.mark.asyncio
    async def test_start_goes_to_listening(self):
        session = RealtimeSession("sess_1", config=_config())
        assert session.state == RealtimeState.IDLE
        await session.start()
        assert session.state == RealtimeState.LISTENING
        await session.close()

    @pytest.mark.asyncio
    async def test_full_turn_sequence(self):
        """Tour complet : CAPTURING → TRANSCRIBING → GENERATING → SPEAKING → LISTENING."""
        session = RealtimeSession("sess_1", config=_config())
        await session.start()

        session.on_speech_started()
        assert session.state == RealtimeState.CAPTURING

        session.on_speech_stopped()
        assert session.state == RealtimeState.TRANSCRIBING

        session.on_transcript("bonjour ?")
        assert session.state == RealtimeState.GENERATING
        assert session.turn_count == 1

        session.on_tool_call_emitted()
        session.on_tool_result()
        assert session.state == RealtimeState.SPEAKING

        session.on_first_audio()
        session.on_turn_complete()
        assert session.state == RealtimeState.LISTENING
        await session.close()

    @pytest.mark.asyncio
    async def test_invalid_transition_refused(self):
        session = RealtimeSession("sess_1", config=_config())
        # IDLE : on_tool_result (→ SPEAKING) n'est pas autorisé depuis IDLE.
        assert session._transition(RealtimeState.SPEAKING) is False
        assert session.state == RealtimeState.IDLE
        await session.close()

    @pytest.mark.asyncio
    async def test_cancel_return_to_listening(self):
        """``input_audio_buffer.clear`` : CAPTURING → LISTENING."""
        session = RealtimeSession("sess_1", config=_config())
        await session.start()
        session.on_speech_started()
        assert session.state == RealtimeState.CAPTURING
        session.on_turn_canceled()
        assert session.state == RealtimeState.LISTENING
        await session.close()

    @pytest.mark.asyncio
    async def test_close_goes_to_idle(self):
        session = RealtimeSession("sess_1", config=_config())
        await session.start()
        await session.close()
        assert session.state == RealtimeState.IDLE
        # close() est idempotent.
        await session.close()


class TestMaxTurns:
    def test_unlimited_by_default(self):
        session = RealtimeSession("sess_1", config=_config(max_turns=0))
        for _ in range(100):
            assert session.turn_allowed() is True
            session.turn_count += 1

    def test_max_turns_guard(self):
        session = RealtimeSession("sess_1", config=_config(max_turns=2))
        assert session.turn_allowed() is True
        session.turn_count = 2
        assert session.turn_allowed() is False


class TestTelemetry:
    def test_milestones_recorded_once(self):
        turn = TurnTelemetry()
        turn.mark("t_speech_end")
        first = turn.t_speech_end
        turn.mark("t_speech_end")  # seconde occurrence ignorée
        assert turn.t_speech_end == first

    def test_summary_deltas(self):
        turn = TurnTelemetry(
            t_speech_end=100.0,
            t_transcript=100.5,
            t_tool_result=103.0,
            t_first_audio=103.2,
        )
        summary = turn.summary()
        assert summary["speech_to_transcript_ms"] == pytest.approx(500.0)
        assert summary["transcript_to_tool_result_ms"] == pytest.approx(2500.0)
        assert summary["tool_result_to_first_audio_ms"] == pytest.approx(200.0)
        assert summary["speech_to_first_audio_ms"] == pytest.approx(3200.0)

    def test_summary_none_when_missing(self):
        summary = TurnTelemetry().summary()
        assert all(v is None for v in summary.values())

    @pytest.mark.asyncio
    async def test_session_telemetry_per_turn(self):
        session = RealtimeSession("sess_1", config=_config())
        await session.start()
        for _ in range(3):
            session.on_speech_started()
            session.on_speech_stopped()
            session.on_transcript("x")
            session.on_tool_result()
            session.on_first_audio()
            session.on_turn_complete()
        assert len(session.telemetry) == 3
        assert session.telemetry[0].t_speech_end is not None
        await session.close()


class TestManagerLock:
    @pytest.mark.asyncio
    async def test_acquire_on_start_release_on_close(self):
        manager = FakeManager()
        session = RealtimeSession("sess_1", model_manager=manager, config=_config())
        await session.start()
        assert manager.acquire_count == 1
        assert manager.realtime_active is True
        await session.close()
        assert manager.release_count == 1
        assert manager.realtime_active is False

    @pytest.mark.asyncio
    async def test_without_manager_no_error(self):
        session = RealtimeSession("sess_1", model_manager=None, config=_config())
        await session.start()
        await session.close()  # aucune exception


class TestSessionTimeout:
    @pytest.mark.asyncio
    async def test_inactivity_timeout_fires(self):
        fired = asyncio.Event()
        session = RealtimeSession(
            "sess_1",
            config=_config(session_timeout_s=0.05),
            on_timeout=fired.set,
        )
        await session.start()
        await asyncio.wait_for(fired.wait(), timeout=2.0)
        await session.close()

    @pytest.mark.asyncio
    async def test_activity_reschedules_timeout(self):
        """Une activité reprogramme le watchdog : pas de timeout prématuré."""
        fired = asyncio.Event()
        session = RealtimeSession(
            "sess_1",
            config=_config(session_timeout_s=0.15),
            on_timeout=fired.set,
        )
        await session.start()
        # Activité avant l'expiration → le timer est reprogrammé.
        await asyncio.sleep(0.1)
        session.on_speech_started()
        session.on_speech_stopped()
        await asyncio.sleep(0.1)
        assert not fired.is_set()  # pas tiré : l'activité a repoussé l'échéance
        await session.close()

    @pytest.mark.asyncio
    async def test_close_cancels_timeout(self):
        fired = asyncio.Event()
        session = RealtimeSession(
            "sess_1",
            config=_config(session_timeout_s=0.05),
            on_timeout=fired.set,
        )
        await session.start()
        await session.close()
        await asyncio.sleep(0.15)
        assert not fired.is_set()

    @pytest.mark.asyncio
    async def test_zero_timeout_disables_watchdog(self):
        fired = asyncio.Event()
        session = RealtimeSession(
            "sess_1",
            config=_config(session_timeout_s=0),
            on_timeout=fired.set,
        )
        await session.start()
        await asyncio.sleep(0.05)
        assert not fired.is_set()
        await session.close()


# ---------------------------------------------------------------------------
# Verrou realtime du ModelManager
# ---------------------------------------------------------------------------

def _make_manager(keep_both=True, oom_eviction=True):
    return ModelManager(
        default_model=ModelType.STT,
        swap_timeout_minutes=30,
        keep_both=keep_both,
        oom_eviction=oom_eviction,
    )


class TestModelManagerRealtimeLock:
    def test_acquire_release_counter(self):
        manager = _make_manager()
        assert manager.realtime_active is False

        manager.acquire_realtime_session()
        assert manager.realtime_active is True

        # Deuxième session concurrente : toujours actif.
        manager.acquire_realtime_session()
        manager.release_realtime_session()
        assert manager.realtime_active is True

        # Dernière libération : réactivation du swap/éviction.
        manager.release_realtime_session()
        assert manager.realtime_active is False

    def test_release_below_zero_is_safe(self):
        manager = _make_manager()
        manager.release_realtime_session()  # pas de prise préalable
        assert manager.realtime_active is False
        assert manager._realtime_session_count == 0

    def test_timeout_timer_noop_while_realtime(self):
        manager = _make_manager(keep_both=False)
        manager.acquire_realtime_session()
        manager._start_timeout_timer()
        # Aucun timer planifié pendant la session realtime.
        assert manager.timeout_task is None

    def test_eviction_blocked_while_realtime(self):
        manager = _make_manager(keep_both=True, oom_eviction=True)
        manager.loaded_models = {ModelType.STT, ModelType.TTS}
        # Normalement l'éviction s'appliquerait ...
        assert manager._eviction_enabled(True) is True
        # ... mais pas pendant une session realtime.
        manager.acquire_realtime_session()
        assert manager._eviction_enabled(True) is False
        manager.release_realtime_session()
        assert manager._eviction_enabled(True) is True

    def test_get_status_exposes_realtime_active(self):
        manager = _make_manager()
        assert manager.get_status()["realtime_active"] is False
        manager.acquire_realtime_session()
        assert manager.get_status()["realtime_active"] is True

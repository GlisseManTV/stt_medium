"""Tests du VAD Silero serveur (src/realtime/vad.py) et de son intégration WS.

Le modèle Silero réel (paquet ``silero-vad`` + torch) n'est PAS chargé : un
faux modèle scripté est injecté via ``model_loader``. L'intégration WebSocket
utilise un faux VAD injecté dans ``src.realtime.routes``.
"""

import base64
import json

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.realtime import vad as vad_module
from src.realtime.vad import (
    MS_PER_WINDOW_16K,
    VAD_SPEECH_STARTED,
    VAD_SPEECH_STOPPED,
    SileroRealtimeVAD,
)

# 24 kHz, PCM 16 bits mono : 48 000 octets par seconde.
BYTES_PER_MS_24K = 48


def _pcm_ms(duration_ms: int, value: int = 1000) -> bytes:
    """Génère ``duration_ms`` ms de PCM 24 kHz constant (valeur arbitraire)."""
    n_samples = 24 * duration_ms  # échantillons
    return np.full(n_samples, value, dtype="<i2").tobytes()


class ScriptedModel:
    """Faux modèle Silero : probabilités scriptées, une par fenêtre de 32 ms."""

    def __init__(self, probabilities):
        self.probabilities = list(probabilities)
        self.calls = 0

    def __call__(self, frame: np.ndarray, sample_rate: int) -> float:
        self.calls += 1
        assert frame.shape == (vad_module.WINDOW_SAMPLES_16K,)
        assert sample_rate == 16000
        index = min(self.calls - 1, len(self.probabilities) - 1)
        return self.probabilities[index]


def _make_vad(probabilities, silence_ms=600.0, threshold=0.5):
    model = ScriptedModel(probabilities)
    vad = SileroRealtimeVAD(
        threshold=threshold,
        silence_ms=silence_ms,
        model_loader=lambda: model,
    )
    return vad, model


def _windows_for(ms):
    """Nombre de fenêtres 16 kHz (32 ms) couvrant ``ms`` millisecondes."""
    return int(np.ceil(ms / MS_PER_WINDOW_16K))


class TestSilenceOnly:
    def test_no_events_on_silence(self):
        vad, _ = _make_vad([0.01] * 50)
        vad.push(_pcm_ms(50 * 32))
        events = vad.process()
        assert events == []
        assert vad.speech_active is False


class TestTurnDetection:
    def test_speech_then_silence_produces_started_and_stopped(self):
        # 100 ms silence + 200 ms parole + 700 ms silence (> 600 ms requis).
        probs = [0.01] * _windows_for(100) + [0.9] * _windows_for(200) + [0.01] * _windows_for(700)
        vad, model = _make_vad(probs)
        vad.push(_pcm_ms(100 + 200 + 700))
        events = vad.process()

        kinds = [e.kind for e in events]
        assert kinds == [VAD_SPEECH_STARTED, VAD_SPEECH_STOPPED]
        stopped = events[-1]
        # L'utérance contient la parole + la queue de silence accumulée.
        assert len(stopped.audio_pcm24) > 0
        assert vad.speech_active is False
        # 1000 ms à 16 kHz = 16000 échantillons → 31 fenêtres de 512.
        assert model.calls == (1000 * 16) // 512

    def test_short_silence_does_not_stop(self):
        # 200 ms de parole puis 400 ms de silence (< 600 ms) : pas de fin de tour.
        probs = [0.9] * _windows_for(200) + [0.01] * _windows_for(400)
        vad, _ = _make_vad(probs, silence_ms=600.0)
        vad.push(_pcm_ms(600))
        events = vad.process()
        assert [e.kind for e in events] == [VAD_SPEECH_STARTED]
        assert vad.speech_active is True

    def test_silence_threshold_is_configurable(self):
        # Même signal, mais silence_ms=300 → la fin de tour se déclenche avant.
        probs = [0.9] * _windows_for(100) + [0.01] * _windows_for(400)
        vad, _ = _make_vad(probs, silence_ms=300.0)
        vad.push(_pcm_ms(500))
        events = vad.process()
        assert [e.kind for e in events] == [VAD_SPEECH_STARTED, VAD_SPEECH_STOPPED]

    def test_stop_timing_matches_silence_ms(self):
        # Le nombre de fenêtres de silence consommées avant speech_stopped
        # doit correspondre exactement à silence_ms / 32 ms.
        silence_ms = 640.0  # exactement 20 fenêtres de 32 ms
        n_silence_windows = int(silence_ms / MS_PER_WINDOW_16K)  # 20
        probs = [0.9] + [0.01] * n_silence_windows
        vad, model = _make_vad(probs, silence_ms=silence_ms)
        vad.push(_pcm_ms((1 + n_silence_windows) * 32))
        events = vad.process()
        assert [e.kind for e in events] == [VAD_SPEECH_STARTED, VAD_SPEECH_STOPPED]
        # 1 fenêtre parole + 20 fenêtres silence, aucune de plus.
        assert model.calls == 1 + n_silence_windows

    def test_multiple_turns(self):
        # Deux tours successifs : started/stopped × 2.
        probs = (
            [0.9] * _windows_for(100) + [0.01] * _windows_for(700)
            + [0.9] * _windows_for(100) + [0.01] * _windows_for(700)
        )
        vad, _ = _make_vad(probs)
        vad.push(_pcm_ms(32 * len(probs)))
        events = vad.process()
        kinds = [e.kind for e in events]
        assert kinds == [
            VAD_SPEECH_STARTED, VAD_SPEECH_STOPPED,
            VAD_SPEECH_STARTED, VAD_SPEECH_STOPPED,
        ]


class TestForceStopAndReset:
    def test_force_stop_without_speech_returns_none(self):
        vad, _ = _make_vad([0.01] * 10)
        vad.push(_pcm_ms(320))
        vad.process()
        assert vad.force_stop() is None

    def test_force_stop_during_speech(self):
        vad, _ = _make_vad([0.9] * 50)
        vad.push(_pcm_ms(32 * 10))
        vad.process()
        assert vad.speech_active is True
        event = vad.force_stop()
        assert event is not None
        assert event.kind == VAD_SPEECH_STOPPED
        assert len(event.audio_pcm24) > 0
        assert vad.speech_active is False

    def test_reset_clears_state(self):
        vad, _ = _make_vad([0.9] * 50)
        vad.push(_pcm_ms(32 * 10))
        vad.process()
        vad.reset()
        assert vad.speech_active is False
        # Après reset, plus d'événement ni de buffer en attente.
        assert vad.process() == []


class TestResampleIntegration:
    def test_push_accepts_24k_and_feeds_16k_windows(self):
        # 960 ms à 24 kHz → resample 16 kHz → 30 fenêtres complètes (960/32).
        vad, model = _make_vad([0.01] * 100)
        vad.push(_pcm_ms(960))
        vad.process()
        assert model.calls == 30


# ---------------------------------------------------------------------------
# Intégration WebSocket : append → speech_started/stopped, commit, clear
# ---------------------------------------------------------------------------

class FakeVAD:
    """Faux VAD piloté par script pour les tests WS."""

    def __init__(self, **kwargs):
        self.script = []       # événements à émettre à chaque process()
        self.pushed = bytearray()
        self.reset_called = False
        self.forced = False

    def push(self, pcm):
        self.pushed.extend(pcm)

    def process(self):
        if self.script:
            return [self.script.pop(0)]
        return []

    def force_stop(self):
        self.forced = True
        return None

    def reset(self):
        self.reset_called = True


@pytest.fixture()
def fake_vad(monkeypatch):
    import src.realtime.routes as routes_module

    instance = FakeVAD()
    monkeypatch.setattr(routes_module, "SileroRealtimeVAD", lambda **kwargs: instance)
    return instance


@pytest.fixture()
def ws_app():
    from src.realtime.routes import realtime_router

    fastapi_app = FastAPI()
    fastapi_app.include_router(realtime_router)
    return fastapi_app


@pytest.fixture()
def ws_api_key(monkeypatch):
    from src.stt.config import config as stt_config

    monkeypatch.setattr(stt_config, "api_key", "ws-vad-key")
    return "ws-vad-key"


class TestVadWsIntegration:
    def _connect(self, ws_app, key):
        client = TestClient(ws_app)
        return client, client.websocket_connect(
            "/v1/realtime", headers={"Authorization": f"Bearer {key}"}
        )

    def test_append_emits_speech_events(self, ws_app, fake_vad, ws_api_key):
        fake_vad.script = [
            vad_module.VadTurnEvent(VAD_SPEECH_STARTED),
            vad_module.VadTurnEvent(VAD_SPEECH_STOPPED, b"\x00\x01" * 480),
        ]
        with TestClient(ws_app) as client:
            with client.websocket_connect(
                "/v1/realtime", headers={"Authorization": f"Bearer {ws_api_key}"}
            ) as ws:
                json.loads(ws.receive_text())  # session.created

                audio = base64.b64encode(_pcm_ms(100)).decode()
                ws.send_text(json.dumps({
                    "type": "input_audio_buffer.append", "audio": audio,
                }))
                started = json.loads(ws.receive_text())
                assert started["type"] == "input_audio_buffer.speech_started"

                ws.send_text(json.dumps({
                    "type": "input_audio_buffer.append", "audio": audio,
                }))
                stopped = json.loads(ws.receive_text())
                assert stopped["type"] == "input_audio_buffer.speech_stopped"

    def test_audio_is_received_by_vad(self, ws_app, fake_vad, ws_api_key):
        pcm = _pcm_ms(50)
        with TestClient(ws_app) as client:
            with client.websocket_connect(
                "/v1/realtime", headers={"Authorization": f"Bearer {ws_api_key}"}
            ) as ws:
                json.loads(ws.receive_text())
                ws.send_text(json.dumps({
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(pcm).decode(),
                }))
        assert bytes(fake_vad.pushed) == pcm

    def test_commit_emits_committed(self, ws_app, fake_vad, ws_api_key):
        with TestClient(ws_app) as client:
            with client.websocket_connect(
                "/v1/realtime", headers={"Authorization": f"Bearer {ws_api_key}"}
            ) as ws:
                json.loads(ws.receive_text())
                ws.send_text(json.dumps({"type": "input_audio_buffer.commit"}))
                committed = json.loads(ws.receive_text())
                assert committed["type"] == "input_audio_buffer.committed"
        assert fake_vad.forced is True

    def test_clear_emits_cleared_and_resets_vad(self, ws_app, fake_vad, ws_api_key):
        with TestClient(ws_app) as client:
            with client.websocket_connect(
                "/v1/realtime", headers={"Authorization": f"Bearer {ws_api_key}"}
            ) as ws:
                json.loads(ws.receive_text())
                ws.send_text(json.dumps({"type": "input_audio_buffer.clear"}))
                cleared = json.loads(ws.receive_text())
                assert cleared["type"] == "input_audio_buffer.cleared"
        assert fake_vad.reset_called is True

    def test_invalid_base64_ignored(self, ws_app, fake_vad, ws_api_key):
        with TestClient(ws_app) as client:
            with client.websocket_connect(
                "/v1/realtime", headers={"Authorization": f"Bearer {ws_api_key}"}
            ) as ws:
                json.loads(ws.receive_text())
                ws.send_text(json.dumps({"type": "input_audio_buffer.append", "audio": "###pas-du-base64###"}))
                # La connexion survit : un commit est toujours traité.
                ws.send_text(json.dumps({"type": "input_audio_buffer.commit"}))
                committed = json.loads(ws.receive_text())
                assert committed["type"] == "input_audio_buffer.committed"

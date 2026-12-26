"""Tests de l'endpoint WebSocket Realtime (auth bearer + cycle de session).

Utilise le ``TestClient`` de Starlette (transport in-process, aucune dépendance
``websockets`` requise) monté sur un Mini-App FastAPI isolée — l'app complète
n'est pas importée (elle charge faster_whisper/torch).
"""

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from src.realtime.config import realtime_config
from src.realtime.routes import realtime_router
from src.stt.config import config as stt_config


@pytest.fixture()
def app():
    """Mini-app FastAPI montant uniquement le router Realtime."""
    fastapi_app = FastAPI()
    fastapi_app.include_router(realtime_router)
    return fastapi_app


@pytest.fixture()
def api_key(monkeypatch):
    """Fixe une clé API de test et restaure la valeur d'origine."""
    original = stt_config.api_key
    stt_config.api_key = "secret-test-key"
    yield "secret-test-key"
    stt_config.api_key = original


def _auth_headers(key):
    return {"Authorization": f"Bearer {key}"}


def _assert_connection_closed(ws):
    """Vérifie qu'un receive suivant échoue (connexion fermée côté serveur).

    Le transport TestClient peut signaler la fermeture par
    ``WebSocketDisconnect`` ou ``anyio.ClosedResourceError`` selon le timing —
    les deux formes comptent comme "fermée".
    """
    from anyio import ClosedResourceError

    try:
        ws.receive_text()
    except (WebSocketDisconnect, ClosedResourceError):
        return
    pytest.fail("La connexion aurait dû être fermée après le refus")


class TestRealtimeConfig:
    """La config REALTIME_* a les défauts garantis (zéro régression)."""

    def test_disabled_by_default(self, monkeypatch):
        monkeypatch.delenv("REALTIME_ENABLED", raising=False)
        # Rechargement propre de la dataclass avec l'env nettoyé.
        from src.realtime.config import RealtimeConfig

        fresh = RealtimeConfig()
        assert fresh.enabled is False
        assert fresh.vad_silence_ms == 600
        assert fresh.vad_threshold == 0.5
        assert fresh.tts_voice == "fr_fr_denise"
        assert fresh.tool_ack == "je regarde"
        assert fresh.max_turns == 0
        assert fresh.session_timeout_s == 300
        assert fresh.mode == "pipeline"
        assert fresh.sample_rate == 24000


class TestRealtimeWsAuth:
    """Authentification bearer au handshake (hmac.compare_digest)."""

    def test_valid_bearer_gets_session_created(self, app, api_key):
        with TestClient(app) as client:
            with client.websocket_connect(
                "/v1/realtime?model=stt-realtime", headers=_auth_headers(api_key)
            ) as ws:
                first = json.loads(ws.receive_text())
                assert first["type"] == "session.created"
                assert first["session"]["model"] == "stt-realtime"
                assert first["session"]["id"].startswith("sess_")

    def test_x_api_key_header_accepted(self, app, api_key):
        with TestClient(app) as client:
            with client.websocket_connect(
                "/v1/realtime", headers={"X-API-Key": api_key}
            ) as ws:
                first = json.loads(ws.receive_text())
                assert first["type"] == "session.created"

    def test_invalid_bearer_rejected_with_error_event(self, app, api_key):
        with TestClient(app) as client:
            # Clé volontairement fausse (ASCII — les en-têtes HTTP sont limités).
            with client.websocket_connect(
                "/v1/realtime", headers=_auth_headers("cle-invalide-123")
            ) as ws:
                message = json.loads(ws.receive_text())
                assert message["type"] == "error"
                assert "Invalid API key" in message["error"]["message"]
                _assert_connection_closed(ws)

    def test_missing_auth_rejected(self, app, api_key):
        with TestClient(app) as client:
            with client.websocket_connect("/v1/realtime") as ws:
                message = json.loads(ws.receive_text())
                assert message["type"] == "error"
                _assert_connection_closed(ws)

    def test_no_server_key_accepts_any_placeholder(self, app, monkeypatch):
        """Serveur local sans clé : n'importe quel placeholder est accepté
        (comportement documenté OWUI / aligné sur verify_api_key)."""
        original = stt_config.api_key
        stt_config.api_key = ""
        try:
            with TestClient(app) as client:
                with client.websocket_connect(
                    "/v1/realtime", headers=_auth_headers("placeholder")
                ) as ws:
                    first = json.loads(ws.receive_text())
                    assert first["type"] == "session.created"
        finally:
            stt_config.api_key = original


class TestRealtimeWsEndToEnd:
    """Test bout-en-bout mocké : verrou ModelManager + tour complet + fermeture."""

    def test_full_turn_with_manager_lock(self, monkeypatch):
        from types import SimpleNamespace

        import numpy as np
        from fastapi.testclient import TestClient

        import src.realtime.routes as routes_module
        from src.realtime import vad as vad_module

        # --- Faux VAD : speech_started puis speech_stopped avec de l'audio.
        class ScriptedVAD:
            def __init__(self, **kwargs):
                self.script = [
                    vad_module.VadTurnEvent(vad_module.VAD_SPEECH_STARTED),
                    vad_module.VadTurnEvent(
                        vad_module.VAD_SPEECH_STOPPED,
                        np.zeros(4800, dtype="<i2").tobytes(),
                    ),
                ]

            def push(self, pcm):
                pass

            def process(self):
                return [self.script.pop(0)] if self.script else []

            def force_stop(self):
                return None

            def reset(self):
                pass

        monkeypatch.setattr(routes_module, "SileroRealtimeVAD", lambda **kwargs: ScriptedVAD())

        # --- Transcription et synthèse mockées.
        async def fake_transcribe(pcm24, model_manager, language=None):
            return "quel est la capitale de la France ?"

        async def fake_synthesize(text, model_manager, voice=None, language="fr", speed=1.0):
            return b"\x00" * 4800  # 1 chunk de 100 ms

        monkeypatch.setattr("src.realtime.routes.transcribe_pcm16_24k", fake_transcribe)
        monkeypatch.setattr("src.realtime.audio_bridge.synthesize_text_pcm16", fake_synthesize)
        monkeypatch.setattr("src.realtime.tools_relay.synthesize_text_pcm16", fake_synthesize)

        # --- Faux ModelManager comptant le verrou realtime.
        class FakeManager:
            def __init__(self):
                self.acquire_count = 0
                self.release_count = 0
                self.realtime_active = False

            def acquire_realtime_session(self):
                self.acquire_count += 1
                self.realtime_active = True

            def release_realtime_session(self):
                self.release_count = max(0, self.release_count - 1) if self.release_count else 0
                if self.acquire_count > 0:
                    self.acquire_count -= 1
                if self.acquire_count == 0:
                    self.realtime_active = False

        manager = FakeManager()

        from src.realtime.routes import realtime_router

        fastapi_app = FastAPI()
        fastapi_app.include_router(realtime_router)
        fastapi_app.state.model_manager = manager

        original_key = stt_config.api_key
        stt_config.api_key = "e2e-key"
        try:
            with TestClient(fastapi_app) as client:
                with client.websocket_connect(
                    "/v1/realtime?model=stt-realtime",
                    headers={"Authorization": "Bearer e2e-key"},
                ) as ws:
                    # Verrou pris à l'ouverture de session.
                    assert manager.realtime_active is True

                    json.loads(ws.receive_text())  # session.created

                    # Déclenche speech_started + speech_stopped (2 appends).
                    ws.send_text(json.dumps({
                        "type": "input_audio_buffer.append", "audio": "AAA=",
                    }))
                    started = json.loads(ws.receive_text())
                    assert started["type"] == "input_audio_buffer.speech_started"

                    ws.send_text(json.dumps({
                        "type": "input_audio_buffer.append", "audio": "AAA=",
                    }))
                    stopped = json.loads(ws.receive_text())
                    assert stopped["type"] == "input_audio_buffer.speech_stopped"

                    # Transcript whisper (modèle partagé mocké).
                    completed = json.loads(ws.receive_text())
                    assert completed["type"] == "conversation.item.input_audio_transcription.completed"

                    # Ack « je regarde » puis tool call vers OWUI.
                    ack = json.loads(ws.receive_text())
                    assert ack["type"] == "response.audio_transcript.delta"
                    assert ack["delta"] == "je regarde"
                    while True:
                        event = json.loads(ws.receive_text())
                        if event["type"] == "response.function_call_arguments.done":
                            break
                    assert event["name"] == "generate_chat_completion"

                    # Résultat OWUI → synthèse phrase par phrase → audio.
                    ws.send_text(json.dumps({
                        "type": "conversation.item.create",
                        "item": {"content": [{"text": "Paris."}]},
                    }))
                    saw_audio = False
                    for _ in range(10):
                        event = json.loads(ws.receive_text())
                        if event["type"] == "response.audio.delta":
                            saw_audio = True
                        elif event["type"] == "response.done":
                            break
                    assert saw_audio
        finally:
            stt_config.api_key = original_key

        # Verrou relâché à la fermeture de la connexion.
        assert manager.realtime_active is False


class TestRealtimeSessionLifecycle:
    """Cycle de vie : session.update → session.updated, trames invalides."""

    def test_session_update_acked(self, app, api_key):
        with TestClient(app) as client:
            with client.websocket_connect(
                "/v1/realtime?model=stt-realtime", headers=_auth_headers(api_key)
            ) as ws:
                json.loads(ws.receive_text())  # session.created

                ws.send_text(json.dumps({
                    "type": "session.update",
                    "session": {
                        "modalities": ["text", "audio"],
                        "audio": {
                            "input": {"format": {"type": "audio/pcm", "rate": 24000}},
                            "output": {"format": {"type": "audio/pcm", "rate": 24000}},
                        },
                        "turn_detection": {"type": "server_vad", "threshold": 0.5},
                        "tools": [{"type": "function", "name": "generate_chat_completion"}],
                    },
                }))
                updated = json.loads(ws.receive_text())
                assert updated["type"] == "session.updated"
                # La config envoyée par OWUI est rejouée dans session.updated.
                assert updated["session"]["turn_detection"]["type"] == "server_vad"
                assert updated["session"]["audio"]["input"]["format"]["rate"] == 24000

    def test_invalid_frame_ignored_connection_survives(self, app, api_key):
        with TestClient(app) as client:
            with client.websocket_connect(
                "/v1/realtime", headers=_auth_headers(api_key)
            ) as ws:
                json.loads(ws.receive_text())  # session.created

                ws.send_text("ceci n'est pas du json{{")
                # Un second session.update doit toujours être traité.
                ws.send_text(json.dumps({"type": "session.update", "session": {"x": 1}}))
                updated = json.loads(ws.receive_text())
                assert updated["type"] == "session.updated"

    def test_unknown_event_ignored(self, app, api_key):
        with TestClient(app) as client:
            with client.websocket_connect(
                "/v1/realtime", headers=_auth_headers(api_key)
            ) as ws:
                json.loads(ws.receive_text())  # session.created
                ws.send_text(json.dumps({"type": "evenement.inconnu", "foo": 1}))
                ws.send_text(json.dumps({"type": "session.update", "session": {}}))
                updated = json.loads(ws.receive_text())
                assert updated["type"] == "session.updated"

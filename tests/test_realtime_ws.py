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

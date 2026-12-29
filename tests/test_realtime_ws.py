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
        # REALTIME_TOOL_ACK non défini → mode contextuel (override statique None).
        assert fresh.tool_ack is None
        assert fresh.realtime_filler_enabled is True
        assert fresh.realtime_filler_delay_s == 10.0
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
            # (transcript, probabilité de langue) — confiance élevée : acceptée.
            return "quel est la capitale de la France ?", 0.99

        async def fake_synthesize(text, model_manager, voice=None, language="fr", speed=1.0):
            # Filler différé désactivé : seul l'ack est synthétisé dans ce test.
            monkeypatch.setattr("src.realtime.config.realtime_config.realtime_filler_enabled", False)
            return b"\x00" * 4800  # 1 chunk de 100 ms

        monkeypatch.setattr(
            "src.realtime.routes.transcribe_pcm16_24k_with_confidence", fake_transcribe
        )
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

                    # Ack « je regarde » puis tool call vers OWUI (cycle de
                    # vie complet : created → added → args.done → item.done →
                    # response.done — format exigé par le Bridge OWUI).
                    ack = json.loads(ws.receive_text())
                    assert ack["type"] == "response.output_audio_transcript.delta"
                    # Mode contextuel : phrase choisie heuristiquement selon le
                    # transcript (appartenance à un des pools, plus de « je
                    # regarde » garanti).
                    from src.realtime.ack_phrases import (
                        ACK_POOL_GENERIQUE,
                        ACK_POOL_RAPIDE,
                        ACK_POOL_RECHERCHE,
                    )
                    assert ack["delta"] in (
                        set(ACK_POOL_GENERIQUE) | set(ACK_POOL_RAPIDE)
                        | set(ACK_POOL_RECHERCHE))
                    while True:
                        event = json.loads(ws.receive_text())
                        if event["type"] == "response.output_item.done":
                            break
                    assert event["item"]["type"] == "function_call"
                    assert event["item"]["status"] == "completed"
                    assert event["item"]["name"] == "generate_chat_completion"
                    call_id = event["item"]["call_id"]
                    assert json.loads(ws.receive_text())["type"] == "response.done"

                    # Résultat OWUI (function_call_output + call_id) → cycle
                    # de vie complet → synthèse phrase par phrase → audio.
                    ws.send_text(json.dumps({
                        "type": "conversation.item.create",
                        "item": {
                            "type": "function_call_output",
                            "call_id": call_id,
                            "output": json.dumps({
                                "status": "completed", "answer": "Paris."}),
                        },
                    }))
                    saw_created = False
                    saw_audio = False
                    for _ in range(12):
                        event = json.loads(ws.receive_text())
                        if event["type"] == "response.created":
                            saw_created = True
                        elif event["type"] == "response.output_audio.delta":
                            saw_audio = True
                        elif event["type"] == "response.done":
                            break
                    assert saw_created and saw_audio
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


class TestDisconnectHandling:
    """Fin de session après fermeture client : ni ERROR ni close forcé.

    Reproduit le bug prod : ``[ERROR] Erreur session sess_xxx: WebSocket is
    not connected. Need to call "accept" first.`` — Starlette lève un
    ``RuntimeError`` sur ``receive_text`` quand l'état ASGI n'est plus
    CONNECTED (au lieu de ``WebSocketDisconnect``). Cela doit être traité
    comme une déconnexion normale (INFO), sans événement ``error`` ni
    close 1011, et le verrou ModelManager doit être relâché.
    """

    class _FakeWS:
        """Faux WebSocket ASGI minimal pour ``realtime_endpoint``."""

        def __init__(self):
            from types import SimpleNamespace
            from starlette.websockets import WebSocketState

            self.headers = {}
            self.client = ("127.0.0.1", 5555)
            self.sent = []
            self.close_calls = []
            self.app = SimpleNamespace(state=SimpleNamespace(model_manager=None))
            self.state = SimpleNamespace()
            self.application_state = WebSocketState.CONNECTED
            self._pending = [json.dumps({"type": "session.update", "session": {}})]

        async def accept(self):
            pass

        async def send_text(self, text):
            self.sent.append(json.loads(text))

        async def receive_text(self):
            if self._pending:
                return self._pending.pop(0)
            raise RuntimeError(
                'WebSocket is not connected. Need to call "accept" first.')

        async def close(self, code=1000, **kwargs):
            self.close_calls.append(code)

    @pytest.mark.asyncio
    async def test_runtime_error_après_fermeture_journalisé_en_info(
            self, caplog, monkeypatch):
        import logging

        import src.realtime.routes as routes_module
        from src.stt.config import config as stt_config

        original_key = stt_config.api_key
        stt_config.api_key = ""  # Pas de vérification (serveur local).
        try:
            ws = self._FakeWS()
            caplog.set_level(logging.INFO, logger="src.realtime.routes")
            await routes_module.realtime_endpoint(ws)

            types = [event["type"] for event in ws.sent]
            # Handshake + accusé de session.update uniquement : aucun
            # événement error émis sur la connexion morte.
            assert types == ["session.created", "session.updated"]
            assert ws.close_calls == []  # Pas de close forcé (1011).
            assert not any(record.levelno >= logging.ERROR
                           for record in caplog.records)
        finally:
            stt_config.api_key = original_key

    @pytest.mark.asyncio
    async def test_boucle_interrompue_quand_etat_deconnecté(self, caplog):
        import logging

        import src.realtime.routes as routes_module
        from starlette.websockets import WebSocketState
        from src.stt.config import config as stt_config

        original_key = stt_config.api_key
        stt_config.api_key = ""
        try:
            ws = self._FakeWS()

            original_send = ws.send_text

            async def send_and_close(text):
                await original_send(text)
                if json.loads(text)["type"] == "session.updated":
                    # Simulation : la connexion a été fermée pendant le
                    # traitement (timeout d'inactivité, client parti) —
                    # l'état ASGI n'est plus CONNECTED.
                    ws.application_state = WebSocketState.DISCONNECTED

            ws.send_text = send_and_close
            caplog.set_level(logging.INFO, logger="src.realtime.routes")
            await routes_module.realtime_endpoint(ws)

            types = [event["type"] for event in ws.sent]
            assert "error" not in types
            assert ws.close_calls == []
            assert not any(record.levelno >= logging.ERROR
                           for record in caplog.records)
        finally:
            stt_config.api_key = original_key


class TestRealtimeMultiTurnDirectMode:
    """Régression multi-tours du bug prod « un seul flux audio par call ».

    En mode direct sur WebSocket, chaque tour utilisateur doit émettre le
    cycle de vie complet avec ses deltas audio (ids uniques par tour), et
    chaque utérance jetée (transcript vide ou rejeté anti-écho) doit émettre
    un événement terminal ``conversation.item.input_audio_transcription.completed``
    — sinon le client OWUI laisse son lecteur audio bloqué (dépause impossible :
    src/lib/utils/realtime.ts:360-373, src/lib/utils/realtime-audio.js:74).
    """

    @staticmethod
    def _content(text):
        from src.realtime.llm_client import LLMChunk
        return LLMChunk(kind="content", text=text)

    @staticmethod
    def _done():
        from src.realtime.llm_client import LLMChunk
        return LLMChunk(kind="done", finish_reason="stop")

    @staticmethod
    def _install(monkeypatch, transcripts, scenarios):
        """Monte l'app WS en mode direct avec VAD/Whisper/LLM/TTS scriptés."""
        from unittest.mock import MagicMock

        import numpy as np

        import src.realtime.routes as routes_module
        from src.realtime import direct_mode, vad as vad_module
        from src.realtime.config import RealtimeConfig

        class ScriptedVAD:
            def __init__(self, **kwargs):
                pcm = np.zeros(4800, dtype="<i2").tobytes()
                self.script = []
                # +1 segment : le dernier append vérifie la survie de session.
                for _ in range(len(transcripts) + 1):
                    self.script.append(
                        vad_module.VadTurnEvent(vad_module.VAD_SPEECH_STARTED))
                    self.script.append(
                        vad_module.VadTurnEvent(vad_module.VAD_SPEECH_STOPPED, pcm))

            def push(self, pcm):
                pass

            def process(self):
                return [self.script.pop(0)] if self.script else []

            def force_stop(self):
                return None

            def reset(self):
                pass

        calls = []

        async def fake_transcribe(pcm24, model_manager, language=None):
            text, prob = transcripts.pop(0)
            calls.append(text)
            return text, prob

        async def fake_synth(text, model_manager, voice=None, language="fr",
                             speed=1.0):
            return b"\x00" * 4800  # 1 chunk de 100 ms

        remaining = list(scenarios)

        class _FakeLLM:
            def __init__(self, config):
                pass

            async def stream_chat(self, messages):
                scenario = remaining.pop(0) if remaining else []
                for chunk in scenario:
                    yield chunk

        # echo_guard_ms=0 : ce test vise le CYCLE DE VIE multi-tours (ids
        # uniques, événements terminaux), pas le gating anti-écho — les
        # appends scriptés partent à la suite dans la même milliseconde, là
        # où la fenêtre de vidage post-tour (1 s en prod) les jetterait tous.
        # Le garde anti-écho est testé séparément (test_realtime_echo_guard).
        cfg = RealtimeConfig(mode="direct", split_min_chars=5,
                             protocol_debug=True, echo_guard_ms=0)
        monkeypatch.setattr(routes_module, "realtime_config", cfg)
        monkeypatch.setattr(direct_mode, "realtime_config", cfg)
        monkeypatch.setattr(routes_module, "SileroRealtimeVAD",
                            lambda **kwargs: ScriptedVAD())
        monkeypatch.setattr(routes_module, "transcribe_pcm16_24k_with_confidence",
                            fake_transcribe)
        monkeypatch.setattr(direct_mode, "StrataLLMClient", _FakeLLM)
        monkeypatch.setattr(direct_mode, "synthesize_text_pcm16", fake_synth)

        fastapi_app = FastAPI()
        fastapi_app.include_router(realtime_router)
        fastapi_app.state.model_manager = MagicMock()

        original_key = stt_config.api_key
        stt_config.api_key = "multi-turn-key"
        return fastapi_app, cfg, original_key

    @staticmethod
    def _read_until(ws, stop_type, limit=60):
        events = []
        for _ in range(limit):
            event = json.loads(ws.receive_text())
            events.append(event)
            if event["type"] == stop_type:
                break
        return events

    def test_multi_tours_audio_et_evenements_terminaux(self, monkeypatch, caplog):
        import logging

        transcripts = [
            ("question un", 0.99),      # tour 1 : réponse parlée
            ("", 0.99),                 # utérance vide : terminal requis
            ("question deux", 0.99),    # tour 2 : réponse parlée (ids neufs)
            ("bruit d echo", 0.10),     # rejet anti-écho : terminal requis
        ]
        scenarios = [
            [self._content("Première réponse."), self._done()],
            [self._content("Deuxième réponse."), self._done()],
        ]
        fastapi_app, cfg, original_key = self._install(monkeypatch, transcripts,
                                                       scenarios)
        caplog.set_level(logging.INFO, logger="src.realtime.routes")
        caplog.set_level(logging.INFO, logger="src.realtime.direct_mode")
        try:
            with TestClient(fastapi_app) as client:
                with client.websocket_connect(
                    "/v1/realtime?model=stt-realtime",
                    headers={"Authorization": "Bearer multi-turn-key"},
                ) as ws:
                    json.loads(ws.receive_text())  # session.created

                    # --- Tour 1 : cycle de vie complet avec audio.
                    ws.send_text(json.dumps(
                        {"type": "input_audio_buffer.append", "audio": "AAA="}))
                    started = json.loads(ws.receive_text())
                    assert started["type"] == "input_audio_buffer.speech_started"
                    ws.send_text(json.dumps(
                        {"type": "input_audio_buffer.append", "audio": "AAA="}))
                    turn1 = self._read_until(ws, "response.done")
                    turn1_types = [e["type"] for e in turn1]
                    assert turn1_types[0] == "input_audio_buffer.speech_stopped"
                    assert turn1_types[1] == \
                        "conversation.item.input_audio_transcription.completed"
                    assert turn1_types[2] == "response.created"
                    assert "response.output_item.added" in turn1_types
                    assert "response.content_part.added" in turn1_types
                    assert "response.output_audio.delta" in turn1_types
                    assert turn1[-1]["response"]["status"] == "completed"
                    turn1_resp_id = next(
                        e["response"]["id"] for e in turn1
                        if e["type"] == "response.created")

                    # --- Utérance vide : terminal émis, aucun tour lancé.
                    ws.send_text(json.dumps(
                        {"type": "input_audio_buffer.append", "audio": "AAA="}))
                    json.loads(ws.receive_text())  # speech_started
                    ws.send_text(json.dumps(
                        {"type": "input_audio_buffer.append", "audio": "AAA="}))
                    empty_events = self._read_until(
                        ws, "conversation.item.input_audio_transcription.completed")
                    assert [e["type"] for e in empty_events] == [
                        "input_audio_buffer.speech_stopped",
                        "conversation.item.input_audio_transcription.completed",
                    ]
                    assert empty_events[-1]["transcript"] == ""

                    # --- Tour 2 : même séquence complète, ids neufs.
                    ws.send_text(json.dumps(
                        {"type": "input_audio_buffer.append", "audio": "AAA="}))
                    json.loads(ws.receive_text())  # speech_started
                    ws.send_text(json.dumps(
                        {"type": "input_audio_buffer.append", "audio": "AAA="}))
                    turn2 = self._read_until(ws, "response.done")
                    turn2_types = [e["type"] for e in turn2]
                    assert "response.output_audio.delta" in turn2_types
                    assert turn2[-1]["response"]["status"] == "completed"
                    turn2_resp_id = next(
                        e["response"]["id"] for e in turn2
                        if e["type"] == "response.created")
                    assert turn1_resp_id != turn2_resp_id

                    # --- Rejet anti-écho : terminal émis, session vivante.
                    ws.send_text(json.dumps(
                        {"type": "input_audio_buffer.append", "audio": "AAA="}))
                    json.loads(ws.receive_text())  # speech_started
                    ws.send_text(json.dumps(
                        {"type": "input_audio_buffer.append", "audio": "AAA="}))
                    rejected = self._read_until(
                        ws, "conversation.item.input_audio_transcription.completed")
                    assert rejected[-1]["type"] == \
                        "conversation.item.input_audio_transcription.completed"
                    assert rejected[-1]["transcript"] == ""

                    # La session survit : un response.cancel est accepté sans
                    # tuer la connexion.
                    ws.send_text(json.dumps({
                        "type": "response.cancel", "response_id": turn2_resp_id,
                    }))
                    ws.send_text(json.dumps(
                        {"type": "input_audio_buffer.append", "audio": "AAA="}))
                    started3 = json.loads(ws.receive_text())
                    assert started3["type"] == "input_audio_buffer.speech_started"
        finally:
            stt_config.api_key = original_key

        # Mode debug protocole : événements reçus (←) ET émis (→) journalisés.
        debug_lines = [r.message for r in caplog.records if "[PROTOCOL]" in r.message]
        assert any(m.startswith("[REALTIME][PROTOCOL] ←") for m in debug_lines)
        assert any(m.startswith("[REALTIME][PROTOCOL] →") for m in debug_lines)
        assert any("input_audio_buffer.append" in m for m in debug_lines
                   if "[PROTOCOL] ←" in m)
        assert any("response.output_audio.delta" in m for m in debug_lines
                   if "[REALTIME][PROTOCOL] →" in m)

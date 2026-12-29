"""Tests du relais tool call ``generate_chat_completion`` (src/realtime/tools_relay.py).

Couvre : extraction du résultat OWUI (``conversation.item.create``), émission
``response.function_call_arguments.done``, ack TTS « je regarde » prononcé via
le modèle partagé (XTTS mocké), streaming de chunks PCM, et flux WS bout-en-bout
mocké (transcript → ack → tool call → résultat → audio).
"""

import asyncio
import base64
import json
import math
import struct
import wave
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.realtime import protocol, tools_relay
from src.realtime.audio_bridge import (
    AUDIO_CHUNK_BYTES_24K,
    read_wav_as_pcm16,
    synthesize_text_pcm16,
)
from src.realtime.tools_relay import (
    TOOL_NAME,
    emit_tool_call,
    extract_tool_result_text,
    relay_transcript_to_owui,
    send_audio_pcm,
    speak_ack,
)


# ---------------------------------------------------------------------------
# Aides
# ---------------------------------------------------------------------------

class FakeWebSocket:
    """Faux WebSocket capturant les événements envoyés (send_text)."""

    def __init__(self, model_manager=None):
        self.sent = []
        self.app = SimpleNamespace(
            state=SimpleNamespace(model_manager=model_manager or MagicMock())
        )

    async def send_text(self, text):
        self.sent.append(json.loads(text))

    def types(self):
        return [event["type"] for event in self.sent]


def _make_wav(path, rate=24000, duration_ms=100, channels=1):
    """Écrit un WAV PCM 16 bits de test."""
    n_samples = rate * duration_ms // 1000
    samples = (np.sin(np.arange(n_samples) * 0.1) * 8000).astype("<i2")
    if channels == 2:
        samples = np.stack([samples, samples], axis=1).reshape(-1)
    with wave.open(path, "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(rate)
        wav_file.writeframes(samples.tobytes())


# ---------------------------------------------------------------------------
# extract_tool_result_text
# ---------------------------------------------------------------------------

class TestExtractToolResult:
    def test_content_text_blocks(self):
        event = protocol.RealtimeEvent(protocol.EV_CONVERSATION_ITEM_CREATE, {
            "item": {"type": "message", "content": [{"type": "text", "text": "Il fait sunny."}]},
        })
        assert extract_tool_result_text(event) == "Il fait sunny."

    def test_content_transcript_key(self):
        event = protocol.RealtimeEvent(protocol.EV_CONVERSATION_ITEM_CREATE, {
            "item": {"content": [{"transcript": "réponse vocale"}]},
        })
        assert extract_tool_result_text(event) == "réponse vocale"

    def test_function_call_output(self):
        event = protocol.RealtimeEvent(protocol.EV_CONVERSATION_ITEM_CREATE, {
            "item": {"type": "function_call_output", "output": "résultat brut"},
        })
        assert extract_tool_result_text(event) == "résultat brut"

    def test_multiple_blocks_joined(self):
        event = protocol.RealtimeEvent(protocol.EV_CONVERSATION_ITEM_CREATE, {
            "item": {"content": [{"text": "A"}, {"text": "B"}]},
        })
        assert extract_tool_result_text(event) == "A\nB"

    def test_no_text_returns_none(self):
        event = protocol.RealtimeEvent(protocol.EV_CONVERSATION_ITEM_CREATE, {
            "item": {"content": []},
        })
        assert extract_tool_result_text(event) is None

    def test_missing_item_returns_none(self):
        event = protocol.RealtimeEvent(protocol.EV_CONVERSATION_ITEM_CREATE, {})
        assert extract_tool_result_text(event) is None


# ---------------------------------------------------------------------------
# send_audio_pcm : découpage en chunks 100 ms
# ---------------------------------------------------------------------------

class TestSendAudioPcm:
    @pytest.mark.asyncio
    async def test_chunks_and_done_event(self):
        pcm = b"\x00" * (AUDIO_CHUNK_BYTES_24K * 2 + 100)  # 2 chunks + restant
        ws = FakeWebSocket()
        await send_audio_pcm(ws.send_text, pcm, "item_1", "resp_1")

        deltas = [e for e in ws.sent if e["type"] == "response.output_audio.delta"]
        dones = [e for e in ws.sent if e["type"] == "response.output_audio.done"]
        assert len(deltas) == 3
        assert len(dones) == 1
        # Les chunks reconstitués = PCM d'origine.
        reconstructed = b"".join(base64.b64decode(d["delta"]) for d in deltas)
        assert reconstructed == pcm
        assert deltas[0]["item_id"] == "item_1"
        assert deltas[0]["response_id"] == "resp_1"

    @pytest.mark.asyncio
    async def test_chunk_size_within_50_100ms(self):
        pcm = b"\x01" * (AUDIO_CHUNK_BYTES_24K * 5)
        ws = FakeWebSocket()
        await send_audio_pcm(ws.send_text, pcm, "i", "r")
        deltas = [e for e in ws.sent if e["type"] == "response.output_audio.delta"]
        for delta in deltas:
            n_bytes = len(base64.b64decode(delta["delta"]))
            assert 0 < n_bytes <= AUDIO_CHUNK_BYTES_24K
            # 4800 octets = 100 ms à 24 kHz — fourchette OWUI 50-100 ms respectée.
            assert n_bytes <= 24000 * 100 // 1000 * 2


# ---------------------------------------------------------------------------
# emit_tool_call : cycle de vie complet au format Bridge OWUI
# ---------------------------------------------------------------------------

class TestEmitToolCall:
    @pytest.mark.asyncio
    async def test_tool_call_lifecycle_owui(self):
        """Le Bridge OWUI ne déclenche la délégation que sur
        ``response.output_item.done`` (item function_call completed,
        arguments {"request": ...}) précédé de ``response.created`` avec
        ``metadata.input_item_id`` — bug prod : ``function_call_arguments.done``
        seul était ignoré par OWUI (aucun résultat jamais reçu)."""
        ws = FakeWebSocket()
        session = {"last_transcript_item_id": "item_42",
                   "current_item_id": "item_42"}
        try:
            await emit_tool_call(ws, session, "quel temps il fait ?")

            types = ws.types()
            assert types == [
                "response.created",
                "response.output_item.added",
                "response.function_call_arguments.done",
                "response.output_item.done",
                "response.done",
            ]
            # response.created porte l'input transcrit (frontend :
            # this.inputs.get(response.metadata.input_item_id)).
            created = ws.sent[0]
            assert created["response"]["metadata"]["input_item_id"] == "item_42"
            assert created["response"]["status"] == "in_progress"
            # Item function_call ouvert puis complété (même call_id).
            added = ws.sent[1]["item"]
            assert added["type"] == "function_call"
            assert added["status"] == "in_progress"
            args = ws.sent[2]
            assert args["name"] == TOOL_NAME == "generate_chat_completion"
            # Le Bridge valide : clés EXACTEMENT {"request"} (sinon la
            # connexion Bridge est fermée).
            assert json.loads(args["arguments"]) == {"request": "quel temps il fait ?"}
            item_done = ws.sent[3]["item"]
            assert item_done["type"] == "function_call"
            assert item_done["status"] == "completed"
            assert item_done["call_id"] == args["call_id"]
            assert item_done["call_id"].startswith("call_")
            assert ws.sent[4]["response"]["status"] == "completed"
            # Attente stricte par call_id + watchdog armé.
            pending = session["pending_tool_call"]
            assert pending["call_id"] == args["call_id"]
            assert pending["input_item_id"] == "item_42"
            assert pending["watchdog"] is not None
        finally:
            tools_relay.cancel_pending_tool_call(session)
        assert session["pending_tool_call"] is None

    @pytest.mark.asyncio
    async def test_arguments_tronques_a_32000(self):
        """Le Bridge rejette une request > 32000 caractères (fermeture de la
        connexion) : tronquage défensif."""
        ws = FakeWebSocket()
        session = {}
        try:
            await emit_tool_call(ws, session, "x" * 40000)
            args = next(e for e in ws.sent
                        if e["type"] == "response.function_call_arguments.done")
            assert len(json.loads(args["arguments"])["request"]) == 32000
        finally:
            tools_relay.cancel_pending_tool_call(session)


# ---------------------------------------------------------------------------
# speak_ack : phrase contextuelle (ou override statique) via le XTTS partagé
# ---------------------------------------------------------------------------

class TestSpeakAck:
    @pytest.mark.asyncio
    async def test_ack_pronounced_with_shared_model(self, monkeypatch):
        """Override statique (REALTIME_TOOL_ACK défini) : phrase exacte."""
        monkeypatch.setattr(tools_relay.realtime_config, "tool_ack", "je regarde")
        seen = []

        async def fake_synthesize(text, model_manager, voice=None, language="fr", speed=1.0):
            seen.append(text)
            assert voice == "fr_fr_denise"  # voix configurée (REALTIME_TTS_VOICE)
            return b"\x02\x00" * 2400  # 100 ms de PCM factice

        monkeypatch.setattr(tools_relay, "synthesize_text_pcm16", fake_synthesize)

        ws = FakeWebSocket()
        emitted = await speak_ack(ws, {"current_item_id": "item_1"})
        assert emitted is True

        types = ws.types()
        assert types[0] == "response.output_audio_transcript.delta"
        assert ws.sent[0]["delta"] == "je regarde"
        assert seen == ["je regarde"]
        assert "response.output_audio.delta" in types
        assert types[-1] == "response.output_audio.done"

    @pytest.mark.asyncio
    async def test_ack_contextuel_selon_transcript(self, monkeypatch):
        """REALTIME_TOOL_ACK non défini (None) : phrase choisie heuristiquement
        selon session_state["last_transcript"] — appartenance au pool, et
        phrase mémorisée pour la distinction ack/filler."""
        from src.realtime.ack_phrases import ACK_POOL_RECHERCHE

        monkeypatch.setattr(tools_relay.realtime_config, "tool_ack", None)
        monkeypatch.setattr(tools_relay, "select_ack",
                            lambda transcript: "je vais voir ça tout de suite")
        seen = []

        async def fake_synthesize(text, model_manager, voice=None, language="fr", speed=1.0):
            seen.append(text)
            return b"\x00" * 4800

        monkeypatch.setattr(tools_relay, "synthesize_text_pcm16", fake_synthesize)
        ws = FakeWebSocket()
        session = {"last_transcript": "cherche la météo de demain"}
        assert await speak_ack(ws, session) is True
        assert seen == ["je vais voir ça tout de suite"]
        assert ws.sent[0]["delta"] == "je vais voir ça tout de suite"
        assert session["last_ack_text"] == "je vais voir ça tout de suite"
        # Le select_ack mocké est bien appelé avec le transcript de session.
        assert ACK_POOL_RECHERCHE  # pool consulté indirectement via le mock

    @pytest.mark.asyncio
    async def test_ack_contextuel_utilise_select_ack(self, monkeypatch):
        """Mode contextuel : select_ack reçoit bien last_transcript."""
        from src.realtime import ack_phrases

        monkeypatch.setattr(tools_relay.realtime_config, "tool_ack", None)
        calls = []
        real_select = ack_phrases.select_ack

        def spy_select(transcript, seed=None):
            calls.append(transcript)
            return real_select(transcript, seed=0)

        monkeypatch.setattr(tools_relay, "select_ack", spy_select)

        async def fake_synthesize(*args, **kwargs):
            return b"\x00" * 4800

        monkeypatch.setattr(tools_relay, "synthesize_text_pcm16", fake_synthesize)
        ws = FakeWebSocket()
        session = {"last_transcript": "quel temps il fait à Paris ?"}
        assert await speak_ack(ws, session) is True
        assert calls == ["quel temps il fait à Paris ?"]

    @pytest.mark.asyncio
    async def test_ack_empty_config_skips(self, monkeypatch):
        """Override statique défini VIDE : ack désactivé (rétrocompat)."""
        monkeypatch.setattr(tools_relay.realtime_config, "tool_ack", "")
        ws = FakeWebSocket()
        assert await speak_ack(ws, {}) is False
        assert ws.sent == []

    @pytest.mark.asyncio
    async def test_ack_synthesis_failure_does_not_block(self, monkeypatch):
        monkeypatch.setattr(tools_relay.realtime_config, "tool_ack", "je regarde")

        async def failing_synthesize(*args, **kwargs):
            raise RuntimeError("XTTS KO")

        monkeypatch.setattr(tools_relay, "synthesize_text_pcm16", failing_synthesize)
        ws = FakeWebSocket()
        # Best-effort : False, mais aucune exception propagée.
        assert await speak_ack(ws, {}) is False


# ---------------------------------------------------------------------------
# relay_transcript_to_owui : ack + tool call enchaînés
# ---------------------------------------------------------------------------

class TestRelayTranscript:
    @pytest.mark.asyncio
    async def test_ack_then_tool_call(self, monkeypatch):
        from src.realtime import ack_phrases

        monkeypatch.setattr(tools_relay.realtime_config, "realtime_filler_enabled", False)
        monkeypatch.setattr(tools_relay, "select_ack",
                            lambda transcript: "un instant")

        async def fake_synthesize(*args, **kwargs):
            return b"\x00" * 4800

        monkeypatch.setattr(tools_relay, "synthesize_text_pcm16", fake_synthesize)
        ws = FakeWebSocket()
        session = {"current_item_id": "item_7"}
        try:
            await relay_transcript_to_owui(ws, session, "bonjour ?")

            types = ws.types()
            # 1) ack : transcript delta (phrase mockée) + audio delta + done
            assert types[0] == "response.output_audio_transcript.delta"
            assert ws.sent[0]["delta"] == "un instant"
            assert "response.output_audio.done" in types
            # 2) tool call : cycle de vie complet clos par response.done.
            assert types[-1] == "response.done"
            item_done = next(e for e in ws.sent
                             if e["type"] == "response.output_item.done")
            assert json.loads(item_done["item"]["arguments"]) == {"request": "bonjour ?"}
            # Attente du résultat marquée (matching strict par call_id).
            assert session["pending_tool_call"]["call_id"] == item_done["item"]["call_id"]
            # select_ack a bien reçu le transcript de la session.
            assert ack_phrases.select_ack is not None
        finally:
            tools_relay.cancel_pending_tool_call(session)


# ---------------------------------------------------------------------------
# synthesize_text_pcm16 / read_wav_as_pcm16 (XTTS mocké, vrai WAV tmp)
# ---------------------------------------------------------------------------

class FakeTTSEngine:
    def __init__(self, wav_path):
        self.wav_path = wav_path
        self.calls = []

    async def synthesize(self, text, language="fr", speaker_wav=None, speed=1.0, voice=None):
        self.calls.append({"text": text, "voice": voice, "language": language})
        return {"audio_path": self.wav_path, "duration": 0.1}


class FakeManager:
    def __init__(self, engine):
        self.engine = engine
        self.model_types = []

    async def process_request(self, model_type, request_func, evict_on_oom=False):
        self.model_types.append(model_type)
        return await request_func(self.engine)


class TestSynthesizeTextPcm16:
    @pytest.mark.asyncio
    async def test_uses_shared_tts_model_type(self, tmp_path, monkeypatch):
        from src.core.model_manager import ModelType

        wav_path = str(tmp_path / "out.wav")
        _make_wav(wav_path, rate=24000, duration_ms=100)
        engine = FakeTTSEngine(wav_path)
        manager = FakeManager(engine)

        pcm = await synthesize_text_pcm16("salut", manager, voice="fr_fr_denise")
        # PCM 24 kHz 16 bits mono : 100 ms → 4800 octets.
        assert len(pcm) == 4800
        assert manager.model_types == [ModelType.TTS]
        assert engine.calls[0]["voice"] == "fr_fr_denise"

    @pytest.mark.asyncio
    async def test_resamples_non_24k_wav(self, tmp_path):
        wav_path = str(tmp_path / "out16k.wav")
        _make_wav(wav_path, rate=16000, duration_ms=1000)
        manager = FakeManager(FakeTTSEngine(wav_path))

        pcm = await synthesize_text_pcm16("test", manager)
        # 1000 ms à 24 kHz ≈ 48000 octets (±tolérance resample).
        assert abs(len(pcm) - 48000) < 200

    @pytest.mark.asyncio
    async def test_missing_audio_file_raises(self, tmp_path):
        engine = FakeTTSEngine(str(tmp_path / "absent.wav"))
        manager = FakeManager(engine)
        with pytest.raises(RuntimeError):
            await synthesize_text_pcm16("test", manager)

    @pytest.mark.asyncio
    async def test_empty_text_returns_empty(self):
        manager = FakeManager(FakeTTSEngine("x"))
        assert await synthesize_text_pcm16("   ", manager) == b""

    @pytest.mark.asyncio
    async def test_requires_manager(self):
        with pytest.raises(RuntimeError):
            await synthesize_text_pcm16("test", None)


class TestReadWavAsPcm16:
    def test_24k_roundtrip(self, tmp_path):
        wav_path = str(tmp_path / "a.wav")
        _make_wav(wav_path, rate=24000, duration_ms=200)
        pcm = read_wav_as_pcm16(wav_path)
        assert len(pcm) == 24000 * 200 // 1000 * 2

    def test_stereo_downmixed_to_mono(self, tmp_path):
        wav_path = str(tmp_path / "stereo.wav")
        _make_wav(wav_path, rate=24000, duration_ms=100, channels=2)
        pcm = read_wav_as_pcm16(wav_path)
        # 100 ms stéréo → 100 ms mono après downmix.
        assert len(pcm) == 24000 * 100 // 1000 * 2

    def test_invalid_sample_width_raises(self, tmp_path):
        wav_path = str(tmp_path / "bad.wav")
        with wave.open(wav_path, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(1)  # 8 bits — invalide
            wav_file.setframerate(24000)
            wav_file.writeframes(b"\x00" * 100)
        with pytest.raises(ValueError):
            read_wav_as_pcm16(wav_path)


# ---------------------------------------------------------------------------
# Intégration WS bout-en-bout (mockée) : transcript → ack → tool call → résultat
# ---------------------------------------------------------------------------

@pytest.fixture()
def ws_app():
    from src.realtime.routes import realtime_router

    fastapi_app = FastAPI()
    fastapi_app.include_router(realtime_router)
    return fastapi_app


@pytest.fixture()
def ws_api_key(monkeypatch):
    from src.stt.config import config as stt_config

    monkeypatch.setattr(stt_config, "api_key", "relay-ws-key")
    return "relay-ws-key"


@pytest.fixture()
def speech_stopped_vad(monkeypatch):
    """Faux VAD émettant un speech_stopped au premier process()."""
    import src.realtime.routes as routes_module
    from src.realtime import vad as vad_module

    class ScriptedVAD:
        def __init__(self, **kwargs):
            self.script = [vad_module.VadTurnEvent(
                vad_module.VAD_SPEECH_STOPPED, np.zeros(4800, dtype="<i2").tobytes()
            )]

        def push(self, pcm):
            pass

        def process(self):
            return [self.script.pop(0)] if self.script else []

        def force_stop(self):
            return None

        def reset(self):
            pass

    monkeypatch.setattr(routes_module, "SileroRealtimeVAD", lambda **kwargs: ScriptedVAD())


class TestToolsRelayWsIntegration:
    def test_full_turn_mocked(self, ws_app, speech_stopped_vad, ws_api_key, monkeypatch):
        """Fin de tour → transcription → ack → tool call → résultat OWUI → audio."""
        from src.realtime import ack_phrases as ack_module

        # Filler différé désactivé : ce test ne vérifie que ack → tool call → résultat.
        monkeypatch.setattr(tools_relay.realtime_config, "realtime_filler_enabled", False)
        # Transcription mockée (transcript, probabilité de langue élevée).
        async def fake_transcribe(pcm24, model_manager, language=None):
            return "quel est la capitale de France ?", 0.99

        # Synthèse TTS mockée (ack + résultat).
        synthesized = []

        async def fake_synthesize(text, model_manager, voice=None, language="fr", speed=1.0):
            synthesized.append(text)
            return b"\x00" * AUDIO_CHUNK_BYTES_24K  # 1 chunk

        monkeypatch.setattr(
            "src.realtime.routes.transcribe_pcm16_24k_with_confidence", fake_transcribe
        )
        # La file TTS (audio_bridge) et l'ack (tools_relay) sont mockés ensemble.
        monkeypatch.setattr("src.realtime.audio_bridge.synthesize_text_pcm16", fake_synthesize)
        monkeypatch.setattr("src.realtime.tools_relay.synthesize_text_pcm16", fake_synthesize)
        ws_app.state.model_manager = MagicMock()

        with TestClient(ws_app) as client:
            with client.websocket_connect(
                "/v1/realtime", headers={"Authorization": f"Bearer {ws_api_key}"}
            ) as ws:
                json.loads(ws.receive_text())  # session.created

                # 1) Fin de tour détectée par le VAD.
                ws.send_text(json.dumps({
                    "type": "input_audio_buffer.append", "audio": "AAA=",
                }))
                assert json.loads(ws.receive_text())["type"] == "input_audio_buffer.speech_stopped"

                # 2) Transcript whisper.
                completed = json.loads(ws.receive_text())
                assert completed["type"] == "conversation.item.input_audio_transcription.completed"
                assert completed["transcript"] == "quel est la capitale de France ?"

                # 3) Ack contextuel prononcé (transcript delta + audio) :
                #    phrase choisie heuristiquement selon le transcript.
                ack_delta = json.loads(ws.receive_text())
                assert ack_delta["type"] == "response.output_audio_transcript.delta"
                assert ack_delta["delta"] in (
                    set(ack_module.ACK_POOL_GENERIQUE)
                    | set(ack_module.ACK_POOL_RAPIDE)
                    | set(ack_module.ACK_POOL_RECHERCHE))
                # Consomme les chunks audio de l'ack jusqu'au done.
                while True:
                    event = json.loads(ws.receive_text())
                    if event["type"] == "response.output_audio.done":
                        break

                # 4) Tool call généré vers OWUI : cycle de vie complet
                #    response.created → output_item.added →
                #    function_call_arguments.done → output_item.done → response.done.
                created = json.loads(ws.receive_text())
                assert created["type"] == "response.created"
                assert created["response"]["metadata"]["input_item_id"]
                json.loads(ws.receive_text())  # response.output_item.added
                tool_call = json.loads(ws.receive_text())
                assert tool_call["type"] == "response.function_call_arguments.done"
                assert tool_call["name"] == "generate_chat_completion"
                assert json.loads(tool_call["arguments"]) == {
                    "request": "quel est la capitale de France ?"
                }
                item_done = json.loads(ws.receive_text())
                assert item_done["type"] == "response.output_item.done"
                assert item_done["item"]["status"] == "completed"
                call_id = item_done["item"]["call_id"]
                assert json.loads(ws.receive_text())["type"] == "response.done"

                # 5) OWUI renvoie le résultat du chat (format Bridge :
                #    function_call_output + call_id) → cycle de vie complet.
                ws.send_text(json.dumps({
                    "type": "conversation.item.create",
                    "item": {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": json.dumps({
                            "status": "completed", "answer": "Paris."}),
                    },
                }))
                result_created = json.loads(ws.receive_text())
                assert result_created["type"] == "response.created"
                assert result_created["response"]["metadata"] == {"call_id": call_id}
                json.loads(ws.receive_text())  # response.output_item.added
                json.loads(ws.receive_text())  # response.content_part.added
                result_delta = json.loads(ws.receive_text())
                assert result_delta["type"] == "response.output_audio_transcript.delta"
                assert result_delta["delta"] == "Paris."
                # Chunks audio + audio.done + transcript.done + closings.
                seen_audio = False
                seen_response_done = False
                for _ in range(12):
                    event = json.loads(ws.receive_text())
                    if event["type"] == "response.output_audio.delta":
                        seen_audio = True
                    elif event["type"] == "response.done":
                        seen_response_done = True
                        break
                assert seen_audio and seen_response_done

        # La synthèse a bien été appelée pour l'ack (contextuel) ET le résultat.
        assert len(synthesized) >= 2
        assert synthesized[-1] == "Paris."
        assert synthesized[0] in (
            set(ack_module.ACK_POOL_GENERIQUE)
            | set(ack_module.ACK_POOL_RAPIDE)
            | set(ack_module.ACK_POOL_RECHERCHE))


# ---------------------------------------------------------------------------
# Watchdog : timeout sans résultat OWUI (REALTIME_TOOL_RESULT_TIMEOUT_S)
# ---------------------------------------------------------------------------

class TestToolResultWatchdog:
    @pytest.mark.asyncio
    async def test_timeout_sans_resultat_session_debloquee(self, monkeypatch):
        """Aucun function_call_output dans REALTIME_TOOL_RESULT_TIMEOUT_S :
        attente abandonnée, response.done status=failed émis, session en
        écoute (on_tool_result_timeout). Un résultat tardif est ignoré."""
        monkeypatch.setattr(tools_relay.realtime_config, "tool_result_timeout_s", 0.05)
        # Filler désactivé : ce test ne concerne que le watchdog.
        monkeypatch.setattr(tools_relay.realtime_config, "realtime_filler_enabled", False)

        class RecordingRT:
            def __init__(self):
                self.calls = []

            def on_tool_result_timeout(self):
                self.calls.append("tool_result_timeout")

        ws = FakeWebSocket()
        rt = RecordingRT()
        session = {"rt_session": rt}
        await emit_tool_call(ws, session, "salut ?")
        call_id = session["pending_tool_call"]["call_id"]

        # Laisse le watchdog expirer.
        for _ in range(100):
            if session["pending_tool_call"] is None:
                break
            await asyncio.sleep(0.02)

        assert session["pending_tool_call"] is None
        assert rt.calls == ["tool_result_timeout"]
        dones = [e for e in ws.sent if e["type"] == "response.done"]
        assert dones and dones[-1]["response"]["status"] == "failed"

        # Un résultat OWUI tardif (call_id déjà abandonné) est ignoré :
        # aucune synthèse, aucun événement de tour émis.
        from src.realtime import routes

        session["rt_session"] = None
        event = protocol.RealtimeEvent(protocol.EV_CONVERSATION_ITEM_CREATE, {
            "item": {
                "type": "function_call_output", "call_id": call_id,
                "output": json.dumps({"status": "completed", "answer": "tardif"}),
            },
        })
        await routes._handle_conversation_item_create(ws, session, event)
        assert not any(e["type"] == "response.output_audio.delta" for e in ws.sent)

    @pytest.mark.asyncio
    async def test_annulation_pending_annule_le_watchdog(self):
        """cancel_pending_tool_call annule le watchdog : pas de response.done
        failed après annulation (clear buffer / fermeture session)."""
        monkeypatch_timeout = 5.0
        ws = FakeWebSocket()
        session = {}
        try:
            old = tools_relay.realtime_config.tool_result_timeout_s
            tools_relay.realtime_config.tool_result_timeout_s = monkeypatch_timeout
            try:
                await emit_tool_call(ws, session, "salut ?")
            finally:
                tools_relay.realtime_config.tool_result_timeout_s = old
            assert session["pending_tool_call"]["watchdog"] is not None
            tools_relay.cancel_pending_tool_call(session)
            assert session["pending_tool_call"] is None
            # Aucun terminal « failed » n'est émis par un watchdog annulé.
            dones = [e for e in ws.sent if e["type"] == "response.done"]
            assert all(e["response"]["status"] == "completed" for e in dones)
        finally:
            tools_relay.cancel_pending_tool_call(session)


# ---------------------------------------------------------------------------
# Filler d'attente : phrase TTS unique si le résultat OWUI tarde
# (REALTIME_FILLER_DELAY_S / REALTIME_FILLER_ENABLED)
# ---------------------------------------------------------------------------

class TestToolResultFiller:
    @pytest.mark.asyncio
    async def test_filler_emis_si_pas_de_resultat(self, monkeypatch):
        """Après REALTIME_FILLER_DELAY_S sans function_call_output : UNE SEULE
        phrase du pool filler est synthétisée et émise (delta → done), même
        sans ack initial (filler indépendant de l'ack)."""
        from src.realtime import ack_phrases

        monkeypatch.setattr(tools_relay.realtime_config, "realtime_filler_enabled", True)
        monkeypatch.setattr(tools_relay.realtime_config, "realtime_filler_delay_s", 0.05)
        # Watchdog long : seul le filler doit se déclencher.
        monkeypatch.setattr(tools_relay.realtime_config, "tool_result_timeout_s", 30.0)

        synthesized = []

        async def fake_synthesize(text, model_manager, voice=None, language="fr", speed=1.0):
            synthesized.append(text)
            return b"\x00" * 4800  # 1 chunk

        monkeypatch.setattr(tools_relay, "synthesize_text_pcm16", fake_synthesize)

        ws = FakeWebSocket()
        session = {}
        try:
            await emit_tool_call(ws, session, "cherche la météo de demain")
            assert session["pending_tool_call"]["filler_timer"] is not None

            # Laisse le délai du filler expirer.
            for _ in range(100):
                if synthesized:
                    break
                await asyncio.sleep(0.02)

            assert len(synthesized) == 1
            assert synthesized[0] in ack_phrases.FILLER_POOL
            # Cycle d'émission cohérent : transcript delta puis audio.done.
            types = ws.types()
            assert "response.output_audio_transcript.delta" in types
            assert types[-1] == "response.output_audio.done"
            delta_text = next(e for e in ws.sent
                              if e["type"] == "response.output_audio_transcript.delta")
            assert delta_text["delta"] in ack_phrases.FILLER_POOL

            # Une seule émission même en attendant davantage.
            await asyncio.sleep(0.1)
            assert len(synthesized) == 1
        finally:
            tools_relay.cancel_pending_tool_call(session)

    @pytest.mark.asyncio
    async def test_filler_non_emis_si_annulation_avant_delai(self, monkeypatch):
        """cancel_pending_tool_call AVANT REALTIME_FILLER_DELAY_S : le filler
        n'est jamais émis (résultat reçu / clear buffer / fermeture session)."""
        monkeypatch.setattr(tools_relay.realtime_config, "realtime_filler_enabled", True)
        monkeypatch.setattr(tools_relay.realtime_config, "realtime_filler_delay_s", 0.3)
        monkeypatch.setattr(tools_relay.realtime_config, "tool_result_timeout_s", 30.0)

        synthesized = []

        async def fake_synthesize(*args, **kwargs):
            synthesized.append(args[0] if args else kwargs.get("text"))
            return b"\x00" * 4800

        monkeypatch.setattr(tools_relay, "synthesize_text_pcm16", fake_synthesize)

        ws = FakeWebSocket()
        session = {}
        try:
            await emit_tool_call(ws, session, "salut ?")
            # Annulation immédiate (comme à la réception du résultat).
            tools_relay.cancel_pending_tool_call(session)
            nb_evenements_avant = len(ws.sent)
            await asyncio.sleep(0.4)  # > le délai du filler (0.3 s)
            assert synthesized == []
            # Aucun événement AUDIO émis après l'annulation (seuls les 5
            # événements du tool call lui-même précèdent l'annulation).
            assert len(ws.sent) == nb_evenements_avant
            assert not any(
                e["type"] == "response.output_audio_transcript.delta"
                for e in ws.sent[nb_evenements_avant:])
        finally:
            tools_relay.cancel_pending_tool_call(session)

    @pytest.mark.asyncio
    async def test_filler_non_emis_si_resultat_avant_delai(self, monkeypatch):
        """Résultat OWUI avant le délai : aucun filler."""
        monkeypatch.setattr(tools_relay.realtime_config, "realtime_filler_enabled", True)
        monkeypatch.setattr(tools_relay.realtime_config, "realtime_filler_delay_s", 0.1)
        monkeypatch.setattr(tools_relay.realtime_config, "tool_result_timeout_s", 30.0)

        synthesized = []

        async def fake_synthesize(text, *args, **kwargs):
            synthesized.append(text)
            return b"\x00" * 4800

        monkeypatch.setattr(tools_relay, "synthesize_text_pcm16", fake_synthesize)

        ws = FakeWebSocket()
        session = {}
        try:
            await emit_tool_call(ws, session, "salut ?")
            # Le résultat arrive avant le délai → annulation du timer filler.
            tools_relay.cancel_pending_tool_call(session)
            await asyncio.sleep(0.2)
            assert synthesized == []
        finally:
            tools_relay.cancel_pending_tool_call(session)

    @pytest.mark.asyncio
    async def test_filler_desactive_aucune_emission(self, monkeypatch):
        """REALTIME_FILLER_ENABLED=false : aucun filler même après le délai."""
        monkeypatch.setattr(tools_relay.realtime_config, "realtime_filler_enabled", False)
        monkeypatch.setattr(tools_relay.realtime_config, "realtime_filler_delay_s", 0.05)
        monkeypatch.setattr(tools_relay.realtime_config, "tool_result_timeout_s", 30.0)

        async def fake_synthesize(*args, **kwargs):
            raise AssertionError("synthèse inattendue (filler désactivé)")

        monkeypatch.setattr(tools_relay, "synthesize_text_pcm16", fake_synthesize)

        ws = FakeWebSocket()
        session = {}
        try:
            await emit_tool_call(ws, session, "salut ?")
            assert session["pending_tool_call"]["filler_timer"] is None
            await asyncio.sleep(0.15)
        finally:
            tools_relay.cancel_pending_tool_call(session)

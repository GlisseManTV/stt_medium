"""Tests du pont audio Realtime (src/realtime/audio_bridge.py).

Couvre : resample 24k↔16k (soxr + fallback numpy linéaire), transcription
Whisper avec modèle mocké (le ``ModelManager`` et le ``WhisperModel`` sont
fictifs — aucun modèle réel n'est chargé), et intégration WS de
``transcription.completed``.
"""

import base64
import json
import sys
import wave
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.realtime import audio_bridge
from src.realtime.audio_bridge import (
    resample_24k_to_16k,
    resample_pcm16,
    transcribe_pcm16_24k,
)


def _pcm_ms(duration_ms: int, rate: int = 24000, value: int = 4000) -> bytes:
    """PCM 16 bits mono constant (valeur arbitraire) à ``rate`` Hz."""
    n_samples = rate * duration_ms // 1000
    return np.full(n_samples, value, dtype="<i2").tobytes()


class TestResample:
    """Resample 24k→16k : longueur, fidélité du signal, fallbacks."""

    def test_length_ratio_24k_to_16k(self):
        pcm = _pcm_ms(1000, rate=24000)  # 24000 échantillons
        out = resample_24k_to_16k(pcm)
        # 16000 échantillons attendus (±1 sur l'arrondi de l'interpolation).
        n_out = len(out) // 2
        assert abs(n_out - 16000) <= 2

    def test_constant_signal_preserved(self):
        pcm = _pcm_ms(500, rate=24000, value=8000)
        out = resample_24k_to_16k(pcm)
        samples = np.frombuffer(out, dtype="<i2")
        # Un signal constant doit rester constant après resample (±1 quantification).
        assert np.all(np.abs(samples.astype(int) - 8000) <= 1)

    def test_same_rate_is_passthrough(self):
        pcm = _pcm_ms(100)
        assert resample_pcm16(pcm, 24000, 24000) == pcm

    def test_empty_input(self):
        assert resample_24k_to_16k(b"") == b""

    def test_linear_fallback_when_soxr_missing(self, monkeypatch):
        """Sans ``soxr``, l'interpolation linéaire numpy prend le relais."""
        monkeypatch.setattr(audio_bridge, "_has_soxr", lambda: False)
        pcm = _pcm_ms(200, rate=24000, value=12000)
        out = resample_24k_to_16k(pcm)
        n_out = len(out) // 2
        assert abs(n_out - 3200) <= 2  # 200 ms à 16 kHz

    def test_soxr_quality_valide(self):
        """La quality passée à soxr doit être une valeur acceptée par soxr.

        soxr-python n'accepte QUE "QQ", "LQ", "MQ", "HQ", "VHQ" (ou leurs
        constantes entières) — toute autre chaîne (ex. "very_high") lève une
        exception à CHAQUE appel (bug prod : hundreds de warnings).
        """
        assert audio_bridge._SOXR_QUALITY in ("QQ", "LQ", "MQ", "HQ", "VHQ")

    def test_soxr_path_used_when_available(self, monkeypatch):
        """Avec ``soxr`` installé, sa fonction ``resample`` est appelée."""
        called = {}

        fake_soxr = SimpleNamespace(
            resample=lambda floats, src, dst, quality=None: called.update(
                src=src, dst=dst, quality=quality
            ) or floats[: len(floats) * 2 // 3]
        )
        # Injecte un faux module soxr importable.
        monkeypatch.setitem(sys.modules, "soxr", fake_soxr)
        monkeypatch.setattr(audio_bridge, "_has_soxr", lambda: True)

        pcm = _pcm_ms(300, rate=24000)
        resample_24k_to_16k(pcm)
        assert called.get("src") == 24000
        assert called.get("dst") == 16000
        # La qualité transmise est celle du module (valide pour soxr).
        assert called.get("quality") == audio_bridge._SOXR_QUALITY

    def test_soxr_failure_falls_back_to_numpy(self, monkeypatch):
        """``soxr`` présent mais en échec : fallback numpy sans erreur."""
        fake_soxr = SimpleNamespace(
            resample=lambda *a, **k: (_ for _ in ()).throw(RuntimeError("soxr boom"))
        )
        monkeypatch.setitem(sys.modules, "soxr", fake_soxr)
        monkeypatch.setattr(audio_bridge, "_has_soxr", lambda: True)

        pcm = _pcm_ms(100, rate=24000)
        out = resample_24k_to_16k(pcm)
        assert len(out) > 0

    def test_soxr_failure_warning_logged_once(self, monkeypatch, caplog):
        """Échec soxr : UN SEUL warning (pas un par chunk), puis DEBUG."""
        import logging

        fake_soxr = SimpleNamespace(
            resample=lambda *a, **k: (_ for _ in ()).throw(
                RuntimeError("Quality must be one of [QQ, LQ, MQ, HQ, VHQ]")
            )
        )
        monkeypatch.setitem(sys.modules, "soxr", fake_soxr)
        monkeypatch.setattr(audio_bridge, "_has_soxr", lambda: True)
        # Repart d'un état "non journalisé" pour ce test.
        monkeypatch.setattr(audio_bridge, "_soxr_failure_logged", False)

        caplog.set_level(logging.DEBUG, logger="src.realtime.audio_bridge")
        pcm = _pcm_ms(50, rate=24000)
        for _ in range(5):
            # Le fallback numpy produit du PCM à chaque appel...
            assert resample_24k_to_16k(pcm)
        # ...mais le warning n'est journalisé qu'une seule fois.
        warnings = [
            record for record in caplog.records
            if record.levelno >= logging.WARNING
            and "soxr en échec" in record.getMessage()
        ]
        assert len(warnings) == 1


# ---------------------------------------------------------------------------
# Transcription (Whisper mocké)
# ---------------------------------------------------------------------------

class FakeSegment:
    def __init__(self, text):
        self.text = text


class FakeWhisper:
    """Faux WhisperModel : capture le chemin WAV et renvoie des segments."""

    def __init__(self, texts=("bonjour", "le", "monde")):
        self.texts = list(texts)
        self.last_wav_path = None
        self.last_language = None

    def transcribe(self, path, language=None):
        self.last_wav_path = path
        self.last_language = language
        return [FakeSegment(t) for t in self.texts], SimpleNamespace(language=language)


class FakeModelManager:
    """Faux ModelManager : applique la logique process_request(STT, func)."""

    def __init__(self, engine):
        self.engine = engine
        self.calls = []

    async def process_request(self, model_type, request_func, evict_on_oom=False):
        self.calls.append(model_type)
        return await request_func(self.engine)


@pytest.mark.asyncio
class TestTranscribePcm1624k:
    async def test_transcribe_uses_shared_model_and_joins_segments(self):
        whisper = FakeWhisper(("salut", "comment", "ça", "va"))
        # STTEngineWrapper : attribut .model pointant vers le Whisper singleton.
        engine = SimpleNamespace(model=whisper)
        manager = FakeModelManager(engine)

        transcript = await transcribe_pcm16_24k(_pcm_ms(500), manager)
        assert transcript == "salut comment ça va"
        # Le modèle demandé est bien STT (partagé via le manager).
        from src.core.model_manager import ModelType

        assert manager.calls == [ModelType.STT]

    async def test_transcribe_writes_16k_wav(self):
        """Le WAV temporaire écrit pour Whisper est bien 16 kHz / 16 bits / mono."""
        whisper = FakeWhisper(("test",))

        captured = {}
        original_transcribe = whisper.transcribe

        def spy_transcribe(path, language=None):
            captured["path"] = path
            with wave.open(path, "rb") as wav_file:
                captured["rate"] = wav_file.getframerate()
                captured["channels"] = wav_file.getnchannels()
                captured["sampwidth"] = wav_file.getsampwidth()
                captured["frames"] = wav_file.getnframes()
            return original_transcribe(path, language)

        whisper.transcribe = spy_transcribe
        manager = FakeModelManager(SimpleNamespace(model=whisper))

        await transcribe_pcm16_24k(_pcm_ms(1000, rate=24000), manager)
        assert captured["rate"] == 16000
        assert captured["channels"] == 1
        assert captured["sampwidth"] == 2
        # 1000 ms à 16 kHz ≈ 16000 frames (±2 sur l'arrondi).
        assert abs(captured["frames"] - 16000) <= 2

    async def test_transcribe_empty_audio_returns_empty(self):
        manager = FakeModelManager(SimpleNamespace(model=FakeWhisper()))
        assert await transcribe_pcm16_24k(b"", manager) == ""
        assert manager.calls == []  # aucun appel modèle pour du silence vide

    async def test_transcribe_requires_manager(self):
        with pytest.raises(RuntimeError):
            await transcribe_pcm16_24k(_pcm_ms(100), None)

    async def test_resolve_whisper_unwrapped_engine(self):
        # Engine sans attribut .model (Whisper direct) : retourné tel quel.
        whisper = FakeWhisper()
        assert audio_bridge._resolve_whisper(whisper) is whisper
        # Engine wrapper : .model extrait.
        assert audio_bridge._resolve_whisper(SimpleNamespace(model=whisper)) is whisper


# ---------------------------------------------------------------------------
# Découpage en phrases + file TTS streaming (étape 6)
# ---------------------------------------------------------------------------

from src.realtime.audio_bridge import speak_text_over_ws, split_sentences


class TestSplitSentences:
    def test_basic_punctuation(self):
        result = split_sentences("Bonjour. Comment ça va ? Ça marche !")
        assert result == ["Bonjour.", "Comment ça va ?", "Ça marche !"]

    def test_newlines_split(self):
        result = split_sentences("ligne un\nligne deux")
        assert result == ["ligne un", "ligne deux"]

    def test_ellipsis_and_mixed(self):
        result = split_sentences("Attendons… continuons. Fin.")
        assert result == ["Attendons…", "continuons.", "Fin."]

    def test_empty_text(self):
        assert split_sentences("") == []
        assert split_sentences("   ") == []

    def test_long_block_split_on_spaces(self):
        # Un bloc sans ponctuation > 400 caractères est découpé aux espaces.
        long_text = " ".join(["mot"] * 200)  # ~800 caractères
        result = split_sentences(long_text)
        assert len(result) > 1
        for sentence in result:
            assert len(sentence) <= 400

    def test_single_word(self):
        assert split_sentences("Salut") == ["Salut"]


class FakeSendText:
    """Collecteur d'événements JSON sérialisés (send_text factice)."""

    def __init__(self):
        self.events = []

    async def __call__(self, text):
        import json as _json

        self.events.append(_json.loads(text))

    def types(self):
        return [e["type"] for e in self.events]


class TestSpeakTextOverWs:
    @pytest.mark.asyncio
    async def test_sentence_by_sentence_streaming(self, monkeypatch):
        """Une synthèse par phrase, transcript delta par phrase, chunks audio."""
        synthesized = []

        async def fake_synthesize(text, model_manager, voice=None, language="fr", speed=1.0):
            synthesized.append(text)
            # 9700 octets → 3 chunks par phrase (4800 + 4800 + 100).
            return b"\x01" * (4800 * 2 + 100)

        monkeypatch.setattr(audio_bridge, "synthesize_text_pcm16", fake_synthesize)

        sender = FakeSendText()
        spoken = await speak_text_over_ws(
            sender, "Première phrase. Deuxième phrase !", MagicMock(),
            item_id="item_1", response_id="resp_1", voice="fr_fr_denise",
        )

        assert spoken == 2
        # Une synthèse par phrase, avec la voix configurée.
        assert synthesized == ["Première phrase.", "Deuxième phrase !"]

        types = sender.types()
        # 2 transcript deltas (un par phrase) ...
        assert types.count("response.output_audio_transcript.delta") == 2
        # ... 6 chunks audio (3 par phrase : 4800 + 4800 + 100 octets) ...
        assert types.count("response.output_audio.delta") == 6
        # ... puis audio.done et transcript.done en fin de file.
        assert types[-2] == "response.output_audio.done"
        assert types[-1] == "response.output_audio_transcript.done"
        assert sender.events[-1]["transcript"] == "Première phrase. Deuxième phrase !"
        # Chunks ≤ 100 ms (4800 octets à 24 kHz).
        for event in sender.events:
            if event["type"] == "response.output_audio.delta":
                assert len(event["delta"]) > 0

    @pytest.mark.asyncio
    async def test_empty_text_speaks_nothing(self, monkeypatch):
        async def fail(*args, **kwargs):
            raise AssertionError("ne doit pas être appelé")

        monkeypatch.setattr(audio_bridge, "synthesize_text_pcm16", fail)
        sender = FakeSendText()
        spoken = await speak_text_over_ws(sender, "  ", MagicMock(), "i", "r")
        assert spoken == 0
        assert sender.events == []

    @pytest.mark.asyncio
    async def test_synthesis_error_propagates(self, monkeypatch):
        """Une erreur XTTS est propagée (l'appelant émet un événement error)."""
        async def failing(*args, **kwargs):
            raise RuntimeError("XTTS KO")

        monkeypatch.setattr(audio_bridge, "synthesize_text_pcm16", failing)
        sender = FakeSendText()
        with pytest.raises(RuntimeError):
            await speak_text_over_ws(sender, "Phrase.", MagicMock(), "i", "r")


# ---------------------------------------------------------------------------
# Intégration WS : fin de tour → transcription.completed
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

    monkeypatch.setattr(stt_config, "api_key", "audio-ws-key")
    return "audio-ws-key"


@pytest.fixture()
def fake_vad(monkeypatch):
    """Faux VAD émettant un speech_stopped avec de l'audio au premier append."""
    import src.realtime.routes as routes_module
    from src.realtime import vad as vad_module

    class ScriptedVAD:
        def __init__(self, **kwargs):
            self.script = [vad_module.VadTurnEvent(
                vad_module.VAD_SPEECH_STOPPED, _pcm_ms(300)
            )]

        def push(self, pcm):
            pass

        def process(self):
            return [self.script.pop(0)] if self.script else []

        def force_stop(self):
            return None

        def reset(self):
            pass

    instance_holder = {}
    original_init = ScriptedVAD.__init__

    def factory(**kwargs):
        instance = ScriptedVAD(**kwargs)
        instance_holder["vad"] = instance
        return instance

    monkeypatch.setattr(routes_module, "SileroRealtimeVAD", factory)
    return instance_holder


class TestTranscriptionWsIntegration:
    def test_speech_stopped_triggers_transcription_event(self, ws_app, fake_vad, ws_api_key, monkeypatch):
        """Un speech_stopped émet transcription.completed avec le transcript mocké."""
        # Mock de la transcription au niveau du module routes.
        async def fake_transcribe(pcm24, model_manager, language=None):
            # (transcript, probabilité de langue) — confiance élevée : acceptée.
            return "bonjour ça va", 0.99

        monkeypatch.setattr(
            "src.realtime.routes.transcribe_pcm16_24k_with_confidence", fake_transcribe
        )

        # ModelManager factice sur l'app (non appelé grâce au mock ci-dessus,
        # mais requis par la route).
        ws_app.state.model_manager = MagicMock()

        with TestClient(ws_app) as client:
            with client.websocket_connect(
                "/v1/realtime", headers={"Authorization": f"Bearer {ws_api_key}"}
            ) as ws:
                json.loads(ws.receive_text())  # session.created

                ws.send_text(json.dumps({
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(_pcm_ms(100)).decode(),
                }))
                # speech_stopped puis transcription.completed.
                stopped = json.loads(ws.receive_text())
                assert stopped["type"] == "input_audio_buffer.speech_stopped"

                completed = json.loads(ws.receive_text())
                assert completed["type"] == "conversation.item.input_audio_transcription.completed"
                assert completed["transcript"] == "bonjour ça va"

    def test_transcription_error_emits_error_event(self, ws_app, fake_vad, ws_api_key, monkeypatch):
        """Une erreur de transcription émet un terminal VIDE puis ``error``.

        Le Bridge OWUI ne relaie PAS les événements ``error`` au client
        (il ne transmet que response.*, conversation.item.* et
        input_audio_buffer.*). L'événement terminal
        ``conversation.item.input_audio_transcription.completed`` (transcript
        vide) est donc OBLIGATOIRE après un speech_started : sans lui, le
        client OWUI reste bloqué (receivingSpeech non libéré + lecteur en
        pause) et plus jamais d'audio aux tours suivants (bug prod).
        """
        async def failing_transcribe(pcm24, model_manager, language=None):
            raise RuntimeError("whisper KO")

        monkeypatch.setattr(
            "src.realtime.routes.transcribe_pcm16_24k_with_confidence", failing_transcribe
        )
        ws_app.state.model_manager = MagicMock()

        with TestClient(ws_app) as client:
            with client.websocket_connect(
                "/v1/realtime", headers={"Authorization": f"Bearer {ws_api_key}"}
            ) as ws:
                json.loads(ws.receive_text())
                ws.send_text(json.dumps({
                    "type": "input_audio_buffer.append",
                    "audio": base64.b64encode(_pcm_ms(100)).decode(),
                }))
                stopped = json.loads(ws.receive_text())
                assert stopped["type"] == "input_audio_buffer.speech_stopped"

                # Terminal de transcription vide (débloque le client OWUI)...
                terminal = json.loads(ws.receive_text())
                assert terminal["type"] == \
                    "conversation.item.input_audio_transcription.completed"
                assert terminal["transcript"] == ""

                # ...puis l'événement error (journal serveur uniquement).
                error = json.loads(ws.receive_text())
                assert error["type"] == "error"
                assert "Transcription failed" in error["error"]["message"]

                # La connexion survit : un clear est toujours traité.
                ws.send_text(json.dumps({"type": "input_audio_buffer.clear"}))
                cleared = json.loads(ws.receive_text())
                assert cleared["type"] == "input_audio_buffer.cleared"

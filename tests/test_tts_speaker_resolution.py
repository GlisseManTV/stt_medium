"""Tests de la résolution de voix TTS.

Couvre :
- resolve_speaker() : voix par défaut (si aucune voix fournie), voix
  nommée, chemin explicite, erreur explicite pour voix inconnue / voix
  OpenAI standard non déposées sur disque ;
- engine.synthesize() : le speaker_wav résolu est bien passé au modèle ;
- POST /v1/audio/speech : voix nommée, erreur 400 pour voix inconnue ;
- POST /tts/synthesize : clonage vocal inchangé (speaker_wav prioritaire).
"""

import sys
from unittest.mock import AsyncMock, MagicMock

import pytest

# Mock torch avant d'importer les modules (pas de GPU dans les tests).
mock_torch = sys.modules.get('torch')
if not isinstance(mock_torch, MagicMock):
    mock_torch = MagicMock()
mock_torch.cuda.is_available.return_value = False
mock_torch.cuda.memory_allocated.return_value = 0
mock_torch.cuda.get_device_properties.return_value.total_memory = 0
sys.modules['torch'] = mock_torch

# Mock faster_whisper (dépendance GPU absente en CI).
mock_faster_whisper = MagicMock()
mock_faster_whisper.WhisperModel = MagicMock()
sys.modules.setdefault('faster_whisper', mock_faster_whisper)

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.stt.config import config as stt_config
from src.tts.config import config as tts_config
from src.tts.engine import SpeakerResolutionError, resolve_speaker

API_KEY = "test-secret-key"


@pytest.fixture
def auth_headers():
    return {"X-API-Key": API_KEY}


@pytest.fixture
def speakers_dir(tmp_path):
    """Répertoire speakers isolé avec une voix par défaut et une voix nommée.

    Isole aussi TTS_OUTPUT_DIR pour que engine.synthesize() n'écrive pas
    dans /output (en lecture seule hors container), et TTS_CUSTOM_SPEAKERS_DIR
    vers un répertoire custom vide (voix personnalisées, cf. compose).
    """
    speaker_dir = tmp_path / "speakers"
    speaker_dir.mkdir()

    custom_dir = tmp_path / "voices_custom"
    custom_dir.mkdir()

    output_dir = tmp_path / "output"
    output_dir.mkdir()

    default_wav = speaker_dir / "default_fr.wav"
    default_wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

    named_wav = speaker_dir / "alice.wav"
    named_wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

    # NB : on patche l'objet config IMPORTÉ PAR src.tts.engine (et non
    # src.tts.config) — un reload du module config (cf. test_tts_engine)
    # crée un objet module distinct de celui capturé par engine.py.
    import src.tts.engine as tts_engine

    original_dir = tts_engine.config.speaker_dir
    original_custom = tts_engine.config.custom_speaker_dir
    original_default = tts_engine.config.default_speaker
    original_output = tts_engine.config.output_dir
    tts_engine.config.speaker_dir = str(speaker_dir)
    tts_engine.config.custom_speaker_dir = str(custom_dir)
    tts_engine.config.default_speaker = str(default_wav)
    tts_engine.config.output_dir = str(output_dir)

    yield speaker_dir

    tts_engine.config.speaker_dir = original_dir
    tts_engine.config.custom_speaker_dir = original_custom
    tts_engine.config.default_speaker = original_default
    tts_engine.config.output_dir = original_output


@pytest.fixture
def custom_dir(speakers_dir, tmp_path):
    """Répertoire des voix personnalisées (TTS_CUSTOM_SPEAKERS_DIR)."""
    import src.tts.engine as tts_engine
    return tmp_path / "voices_custom"


# ---------------------------------------------------------------------------
# resolve_speaker() — logique pure
# ---------------------------------------------------------------------------
class TestResolveSpeaker:
    def test_no_voice_uses_default(self, speakers_dir):
        """Sans voice, la voix par défaut est retournée."""
        result = resolve_speaker()
        assert result == str(speakers_dir / "default_fr.wav")

    def test_named_voice_resolves_to_wav(self, speakers_dir):
        """Un nom de voix est résolu vers <speaker_dir>/<name>.wav."""
        result = resolve_speaker("alice")
        assert result == str(speakers_dir / "alice.wav")

    def test_explicit_wav_path_used_as_is(self, speakers_dir):
        """Un chemin WAV existant est utilisé tel quel (clonage vocal)."""
        custom = speakers_dir / "custom.wav"
        custom.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
        result = resolve_speaker(str(custom))
        assert result == str(custom)

    def test_unknown_named_voice_raises_with_available_list(self, speakers_dir):
        """Un nom inconnu (ex. 'bob') lève SpeakerResolutionError avec un
        message listant les voix disponibles (plus de fallback silencieux)."""
        with pytest.raises(SpeakerResolutionError) as exc_info:
            resolve_speaker("bob")
        message = str(exc_info.value)
        assert "Unknown voice: 'bob'" in message
        # Les voix disponibles sur disque sont listées dans le message
        assert "alice" in message
        assert "default_fr" in message
        assert "GET /tts/voices" in message

    def test_unknown_voice_lists_both_dirs(self, speakers_dir, custom_dir):
        """Le message d'erreur mentionne les voix des DEUX répertoires
        (custom + espeak), pour orienter l'utilisateur."""
        (custom_dir / "zoe.wav").write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
        with pytest.raises(SpeakerResolutionError) as exc_info:
            resolve_speaker("bob")
        message = str(exc_info.value)
        assert "zoe" in message   # voix custom
        assert "alice" in message  # voix espeak

    def test_empty_voice_falls_back_to_default(self, speakers_dir):
        """voice=None ou vide → voix par défaut (comportement conservé :
        l'absence de voix fournie n'est pas une erreur)."""
        assert resolve_speaker(None) == str(speakers_dir / "default_fr.wav")
        assert resolve_speaker("") == str(speakers_dir / "default_fr.wav")

    def test_openai_voice_not_on_disk_raises_with_available_list(self, speakers_dir):
        """Les voix OpenAI standard non déposées sur disque (alloy, echo,
        ...) lèvent SpeakerResolutionError listant les voix disponibles."""
        with pytest.raises(SpeakerResolutionError) as exc_info:
            resolve_speaker("alloy")
        message = str(exc_info.value)
        assert "Unknown voice: 'alloy'" in message
        assert "alice" in message
        assert "GET /tts/voices" in message

    def test_openai_voice_deposited_on_disk_resolves(self, speakers_dir):
        """Une voix OpenAI standard réellement déposée sur disque (alloy.wav)
        est résolue normalement — seule l'absence sur disque provoque l'erreur."""
        (speakers_dir / "alloy.wav").write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
        result = resolve_speaker("alloy")
        assert result == str(speakers_dir / "alloy.wav")

    def test_missing_default_voice_raises_actionable_error(self, speakers_dir):
        """Voix par défaut absente du disque → erreur 400 actionnable."""
        import src.tts.engine as tts_engine
        tts_engine.config.default_speaker = str(speakers_dir / "does_not_exist.wav")
        try:
            with pytest.raises(SpeakerResolutionError, match="Default voice not found"):
                resolve_speaker()
        finally:
            tts_engine.config.default_speaker = str(speakers_dir / "default_fr.wav")


# ---------------------------------------------------------------------------
# resolve_speaker() — répertoire custom (TTS_CUSTOM_SPEAKERS_DIR)
# ---------------------------------------------------------------------------
class TestResolveSpeakerCustomDir:
    def test_custom_voice_resolves(self, speakers_dir, custom_dir):
        """Une voix présente dans le répertoire custom est résolue."""
        (custom_dir / "bob.wav").write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
        result = resolve_speaker("bob")
        assert result == str(custom_dir / "bob.wav")

    def test_custom_takes_priority_over_espeak(self, speakers_dir, custom_dir):
        """Même nom dans les deux répertoires → la voix custom gagne."""
        (custom_dir / "alice.wav").write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
        result = resolve_speaker("alice")
        assert result == str(custom_dir / "alice.wav")
        # la voix espeak (speakers_dir/alice.wav) existe toujours mais n'est
        # plus utilisée quand le custom contains le même nom
        assert (speakers_dir / "alice.wav").is_file()

    def test_falls_back_to_espeak_dir_when_not_in_custom(self, speakers_dir, custom_dir):
        """Voix absente du custom mais présente dans espeak → résolue."""
        result = resolve_speaker("alice")
        assert result == str(speakers_dir / "alice.wav")
        # alice n'a pas été créée dans le custom
        assert not (custom_dir / "alice.wav").exists()


# ---------------------------------------------------------------------------
# _get_tts_voices() — scan des deux répertoires
# ---------------------------------------------------------------------------
class TestGetTtsVoices:
    def test_scan_combines_both_dirs(self, speakers_dir, custom_dir):
        """Le scan combine custom + espeak, en dédupliquant par nom."""
        from src.stt.api.routes import _get_tts_voices

        (custom_dir / "bob.wav").write_bytes(b"RIFF")
        result = _get_tts_voices()
        ids = [v["id"] for v in result["voices"]]
        assert "bob" in ids          # voix custom
        assert "alice" in ids        # voix espeak
        assert "default_fr" in ids   # voix par défaut espeak
        assert result["count"] == len(result["voices"])

    def test_scan_dedup_custom_wins(self, speakers_dir, custom_dir):
        """Même nom dans les deux dossiers → une seule entrée, celle du custom."""
        from src.stt.api.routes import _get_tts_voices

        (custom_dir / "alice.wav").write_bytes(b"RIFF")
        result = _get_tts_voices()
        alice_entries = [v for v in result["voices"] if v["id"] == "alice"]
        assert len(alice_entries) == 1
        assert alice_entries[0]["file"] == str(custom_dir / "alice.wav")

    def test_missing_custom_dir_no_crash(self, speakers_dir, custom_dir):
        """Répertoire custom inexistant → seules les voix espeak."""
        from src.stt.api.routes import _get_tts_voices
        import shutil
        shutil.rmtree(custom_dir)
        result = _get_tts_voices()
        ids = [v["id"] for v in result["voices"]]
        assert "alice" in ids
        assert result["count"] >= 2


# ---------------------------------------------------------------------------
# TTSEngine.synthesize — le speaker résolu est bien passé au modèle
# ---------------------------------------------------------------------------
class TestEngineSpeakerResolution:
    @pytest.mark.asyncio
    async def test_synthesize_passes_default_speaker(self, speakers_dir):
        """Requête sans speaker → tts_to_file reçoit la voix par défaut."""
        from src.tts.engine import TTSEngine

        engine = TTSEngine()
        engine._loaded = True
        engine.model = MagicMock()
        engine.model.tts_to_file.return_value = None
        engine._get_audio_duration = MagicMock(return_value=1.0)
        engine._get_gpu_peak_memory = MagicMock(return_value=0.0)

        import tempfile
        fd, audio_path = tempfile.mkstemp(suffix=".wav")
        import os
        os.close(fd)
        # tts_to_file crée le fichier de sortie (simulé)
        engine.model.tts_to_file.side_effect = lambda **kwargs: open(
            kwargs["file_path"], "wb"
        ).write(b"RIFF\x24\x00\x00\x00WAVEfmt ")

        await engine.synthesize(text="Bonjour", language="fr")

        kwargs = engine.model.tts_to_file.call_args.kwargs
        assert kwargs["speaker_wav"] == str(speakers_dir / "default_fr.wav")

    @pytest.mark.asyncio
    async def test_synthesize_explicit_speaker_wav_has_priority(self, speakers_dir):
        """speaker_wav explicite est prioritaire sur la voix par défaut."""
        from src.tts.engine import TTSEngine

        custom = str(speakers_dir / "custom.wav")
        (speakers_dir / "custom.wav").write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

        engine = TTSEngine()
        engine._loaded = True
        engine.model = MagicMock()
        engine.model.tts_to_file.side_effect = lambda **kwargs: open(
            kwargs["file_path"], "wb"
        ).write(b"RIFF\x24\x00\x00\x00WAVEfmt ")
        engine._get_audio_duration = MagicMock(return_value=1.0)
        engine._get_gpu_peak_memory = MagicMock(return_value=0.0)

        await engine.synthesize(text="Bonjour", speaker_wav=custom)

        kwargs = engine.model.tts_to_file.call_args.kwargs
        assert kwargs["speaker_wav"] == custom

    @pytest.mark.asyncio
    async def test_synthesize_unknown_voice_raises(self, speakers_dir):
        """Voix inconnue → SpeakerResolutionError (plus de fallback)."""
        from src.tts.engine import TTSEngine, SpeakerResolutionError

        engine = TTSEngine()
        engine._loaded = True
        engine.model = MagicMock()
        engine.model.tts_to_file.side_effect = lambda **kwargs: open(
            kwargs["file_path"], "wb"
        ).write(b"RIFF\x24\x00\x00\x00WAVEfmt ")
        engine._get_audio_duration = MagicMock(return_value=1.0)
        engine._get_gpu_peak_memory = MagicMock(return_value=0.0)

        with pytest.raises(SpeakerResolutionError):
            await engine.synthesize(text="Bonjour", voice="inconnue")

        engine.model.tts_to_file.assert_not_called()


# ---------------------------------------------------------------------------
# Endpoints — résolution de voix via l'API
# ---------------------------------------------------------------------------
def _make_client(captured_kwargs: dict):
    """Client FastAPI mockant le ModelManager et capturant les kwargs de
    l'appel synthétiseur."""
    manager = MagicMock()

    async def fake_process_request(model_type, request_func, **kwargs):
        fake_model = MagicMock()

        async def fake_synthesize(text=None, language=None, speaker_wav=None,
                                  speed=None, **kwargs):
            captured_kwargs.update(
                {"text": text, "language": language,
                 "speaker_wav": speaker_wav, "speed": speed}
            )
            import tempfile
            fd, path = tempfile.mkstemp(suffix=".wav")
            with open(fd, "wb") as f:
                f.write(b"RIFF\x24\x00\x00\x00WAVEfmt ")
            return {
                "audio_path": path,
                "duration": 1.0,
                "processing_time": 0.5,
                "gpu_peak_memory_mb": 100.0,
            }

        fake_model.synthesize = fake_synthesize
        return await request_func(fake_model)

    manager.process_request = AsyncMock(side_effect=fake_process_request)

    original_key = stt_config.api_key
    stt_config.api_key = API_KEY

    app = FastAPI()
    app.include_router(stt_config_router())
    app.state.model_manager = manager

    client = TestClient(app)
    client._original_key = original_key
    return client


def stt_config_router():
    from src.stt.api.routes import router
    return router


class TestEndpointSpeakerResolution:
    def test_openai_speech_without_voice_uses_default(self, speakers_dir):
        """Requête OpenAI sans voice → le schéma fournit voice='default' ;
        la voix 'default.wav' doit exister sur disque, sinon erreur 400
        actionnable (plus de fallback silencieux)."""
        captured = {}
        client = _make_client(captured)
        try:
            # Voix par défaut également disponible sous le nom 'default'
            # (cas où le client envoie voice='default', la valeur du schéma).
            (speakers_dir / "default.wav").write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
            response = client.post(
                "/v1/audio/speech",
                headers={"X-API-Key": API_KEY},
                json={"input": "Bonjour", "response_format": "wav"},
            )
            assert response.status_code == 200
            assert captured["speaker_wav"] == str(
                speakers_dir / "default.wav"
            )
        finally:
            stt_config.api_key = client._original_key

    def test_openai_speech_named_voice_used(self, speakers_dir):
        """voice='alice' → /app/speakers/alice.wav utilisé."""
        captured = {}
        client = _make_client(captured)
        try:
            response = client.post(
                "/v1/audio/speech",
                headers={"X-API-Key": API_KEY},
                json={"input": "Bonjour", "voice": "alice",
                      "response_format": "wav"},
            )
            assert response.status_code == 200
            assert captured["speaker_wav"] == str(speakers_dir / "alice.wav")
        finally:
            stt_config.api_key = client._original_key

    def test_openai_speech_unknown_voice_returns_400(self, speakers_dir):
        """Voix nommée inexistante ('bob') → erreur 400 OpenAI-style
        listant les voix disponibles (plus de fallback silencieux)."""
        captured = {}
        client = _make_client(captured)
        try:
            response = client.post(
                "/v1/audio/speech",
                headers={"X-API-Key": API_KEY},
                json={"input": "Bonjour", "voice": "bob",
                      "response_format": "wav"},
            )
            assert response.status_code == 400
            body = response.json()
            message = body["error"]["message"]
            assert "Unknown voice: 'bob'" in message
            assert "alice" in message
            assert "GET /tts/voices" in message
            assert "speaker_wav" not in captured
        finally:
            stt_config.api_key = client._original_key

    def test_openai_speech_openai_voice_returns_400(self, speakers_dir):
        """Voix OpenAI standard ('alloy') non déposée sur disque → erreur
        400 OpenAI-style listant les voix disponibles."""
        captured = {}
        client = _make_client(captured)
        try:
            response = client.post(
                "/v1/audio/speech",
                headers={"X-API-Key": API_KEY},
                json={"input": "Bonjour", "voice": "alloy",
                      "response_format": "wav"},
            )
            assert response.status_code == 400
            body = response.json()
            message = body["error"]["message"]
            assert "Unknown voice: 'alloy'" in message
            assert "alice" in message
            assert "GET /tts/voices" in message
            assert "speaker_wav" not in captured
        finally:
            stt_config.api_key = client._original_key

    def test_openai_speech_missing_default_voice_returns_400(self, speakers_dir):
        """Voix par défaut absente du disque (voice vide) → erreur 400
        actionnable."""
        import src.tts.engine as tts_engine
        tts_engine.config.default_speaker = str(speakers_dir / "gone.wav")
        client = _make_client({})
        try:
            # voice="" → cas 3 (voix par défaut), absente du disque
            response = client.post(
                "/v1/audio/speech",
                headers={"X-API-Key": API_KEY},
                json={"input": "Bonjour", "voice": "",
                      "response_format": "wav"},
            )
            assert response.status_code == 400
            body = response.json()
            assert "Default voice not found" in body["error"]["message"]
        finally:
            tts_engine.config.default_speaker = str(speakers_dir / "default_fr.wav")
            stt_config.api_key = client._original_key

    def test_tts_synthesize_explicit_speaker_wav_priority(self, speakers_dir):
        """/tts/synthesize avec speaker_wav explicite → utilisé en priorité."""
        captured = {}
        client = _make_client(captured)
        try:
            response = client.post(
                "/tts/synthesize",
                headers={"X-API-Key": API_KEY},
                json={"text": "Bonjour", "language": "fr",
                      "speaker_wav": str(speakers_dir / "alice.wav")},
            )
            assert response.status_code == 200
            assert captured["speaker_wav"] == str(speakers_dir / "alice.wav")
        finally:
            stt_config.api_key = client._original_key

    def test_tts_synthesize_without_speaker_uses_default(self, speakers_dir):
        """/tts/synthesize sans speaker → voix par défaut transmise."""
        captured = {}
        client = _make_client(captured)
        try:
            response = client.post(
                "/tts/synthesize",
                headers={"X-API-Key": API_KEY},
                json={"text": "Bonjour"},
            )
            assert response.status_code == 200
            assert captured["speaker_wav"] == str(
                speakers_dir / "default_fr.wav"
            )
        finally:
            stt_config.api_key = client._original_key

    def test_tts_synthesize_missing_default_voice_returns_400(self, speakers_dir):
        """/tts/synthesize sans voix par défaut sur disque → 400 (pas 500)."""
        import src.tts.engine as tts_engine
        tts_engine.config.default_speaker = str(speakers_dir / "gone.wav")
        client = _make_client({})
        try:
            response = client.post(
                "/tts/synthesize",
                headers={"X-API-Key": API_KEY},
                json={"text": "Bonjour"},
            )
            assert response.status_code == 400
            assert "Default voice not found" in response.json()["detail"]
        finally:
            tts_engine.config.default_speaker = str(speakers_dir / "default_fr.wav")
            stt_config.api_key = client._original_key

"""Tests des endpoints OpenAI (/v1/models, /v1/audio/*, erreurs OpenAI-style)."""

import sys
import tempfile
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Mock torch avant d'importer les modules (pas de GPU dans les tests)
mock_torch = sys.modules.get('torch')
if not isinstance(mock_torch, MagicMock):
    mock_torch = MagicMock()
mock_torch.cuda.is_available.return_value = False
mock_torch.cuda.memory_allocated.return_value = 0
mock_torch.cuda.get_device_properties.return_value.total_memory = 0
sys.modules['torch'] = mock_torch

# Mock faster_whisper
mock_faster_whisper = MagicMock()
mock_faster_whisper.WhisperModel = MagicMock()
sys.modules.setdefault('faster_whisper', mock_faster_whisper)

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.stt.api import routes as stt_routes
from src.stt.config import config as stt_config


API_KEY = "test-secret-key"


@pytest.fixture(autouse=True)
def isolated_tts_config(tmp_path, monkeypatch):
    """Isolation de la config TTS : voix par défaut disponible (simule le
    WAV espeak-ng généré pendant le build Docker) et répertoires temporaires
    en écriture (resolve_speaker échouerait sinon hors container).

    NB : on patche l'objet config IMPORTÉ PAR src.tts.engine — le reload de
    src.tts.config dans test_tts_engine (test_config_sets_coqui_tos_agreed)
    crée un objet module distinct de celui capturé par engine.py.
    """
    import src.tts.engine as tts_engine

    speaker_dir = tmp_path / "speakers"
    speaker_dir.mkdir()
    (speaker_dir / "default.wav").write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
    (speaker_dir / "default_fr.wav").write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

    output_dir = tmp_path / "output"
    output_dir.mkdir()

    monkeypatch.setattr(tts_engine.config, "speaker_dir", str(speaker_dir))
    monkeypatch.setattr(tts_engine.config, "default_speaker", str(speaker_dir / "default_fr.wav"))
    monkeypatch.setattr(tts_engine.config, "output_dir", str(output_dir))


@pytest.fixture
def auth_headers():
    return {"X-API-Key": API_KEY}


@pytest.fixture
def mock_model_manager():
    """ModelManager mock avec un synthesize qui retourne un WAV factice."""
    manager = MagicMock()

    async def fake_process_request(model_type, request_func, **kwargs):
        fake_model = MagicMock()

        async def fake_synthesize(text=None, language=None, speaker_wav=None, speed=None, **kwargs):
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
    return manager


@pytest.fixture
def client(mock_model_manager):
    original_key = stt_config.api_key
    stt_config.api_key = API_KEY

    app = FastAPI()
    app.include_router(stt_routes.router)
    app.state.model_manager = mock_model_manager

    with TestClient(app) as test_client:
        yield test_client

    stt_config.api_key = original_key


# ---------------------------------------------------------------------------
# GET /v1/models — format OpenAI
# ---------------------------------------------------------------------------
class TestOpenAIModelsEndpoint:
    def test_models_format_openai(self, client, auth_headers):
        """La réponse suit le format OpenAI {object: "list", data: [...]}."""
        response = client.get("/v1/models", headers=auth_headers)

        assert response.status_code == 200
        body = response.json()
        assert body["object"] == "list"
        assert isinstance(body["data"], list)
        assert len(body["data"]) >= 1

    def test_models_entries_have_required_fields(self, client, auth_headers):
        """Chaque entrée possède id/object/created/owned_by."""
        response = client.get("/v1/models", headers=auth_headers)
        body = response.json()

        for model in body["data"]:
            assert "id" in model
            assert model["object"] == "model"
            assert "created" in model
            assert "owned_by" in model

    def test_models_includes_whisper_and_tts(self, client, auth_headers):
        """Les identifiants reflètent les modèles réellement supportés."""
        response = client.get("/v1/models", headers=auth_headers)
        ids = [m["id"] for m in response.json()["data"]]

        # Whisper selon MODEL_SIZE (config par défaut large-v3-turbo)
        assert any(m.startswith("whisper-") for m in ids)
        # TTS compatible OpenAI
        assert "tts-1" in ids

    def test_models_public_without_auth(self, client):
        """Endpoint de découverte public (compatibilité Open WebUI) : 200 sans clé."""
        response = client.get("/v1/models")
        assert response.status_code == 200
        assert response.json()["object"] == "list"

    def test_legacy_models_still_works(self, client, auth_headers):
        """L'endpoint legacy /models garde son format {"models": [...]}."""
        response = client.get("/models", headers=auth_headers)

        assert response.status_code == 200
        body = response.json()
        assert "models" in body
        assert len(body["models"]) == 2


# ---------------------------------------------------------------------------
# POST /v1/audio/speech — erreurs OpenAI-style
# ---------------------------------------------------------------------------
class TestOpenAISpeechErrors:
    def test_invalid_format_returns_openai_error(self, client, auth_headers):
        """Un response_format invalide renvoie une erreur OpenAI-style."""
        response = client.post(
            "/v1/audio/speech",
            headers=auth_headers,
            json={"input": "Bonjour", "response_format": "xyz"},
        )

        assert response.status_code == 400
        body = response.json()
        assert "error" in body
        assert body["error"]["type"] == "invalid_request_error"
        assert body["error"]["code"] == 400
        assert "Unsupported response_format" in body["error"]["message"]

    def test_missing_input_returns_422(self, client, auth_headers):
        """Un input manquant renvoie 422."""
        response = client.post(
            "/v1/audio/speech",
            headers=auth_headers,
            json={},
        )
        assert response.status_code == 422

    def test_valid_request_returns_audio(self, client, auth_headers):
        """Une requête valide renvoie de l'audio binaire."""
        response = client.post(
            "/v1/audio/speech",
            headers=auth_headers,
            json={"input": "Bonjour", "response_format": "wav"},
        )

        assert response.status_code == 200
        assert response.headers["content-type"] == "audio/wav"


# ---------------------------------------------------------------------------
# POST /v1/audio/transcriptions — champs multipart OpenAI
# ---------------------------------------------------------------------------
class _FakeSegment:
    def __init__(self, start=0.0, end=1.0, text="bonjour"):
        self.start = start
        self.end = end
        self.text = text


class _FakeInfo:
    language = "fr"
    duration = 5.0


class _FakeService:
    def transcribe(self, *args, **kwargs):
        return ([_FakeSegment()], _FakeInfo())


class _FakeGPUMonitor:
    def start(self):
        return None

    def stop(self):
        return (123.4, "2024-01-01T00:00:00")


class TestOpenAITranscriptionsEndpoint:
    def _post(self, client, tmp_path, auth_headers, data=None, url="/v1/audio/transcriptions"):
        wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt "
        with patch.object(stt_routes, "_is_supported_audio_format", return_value=True), \
             patch.object(stt_routes, "get_audio_duration", return_value=0.0), \
             patch.object(stt_routes, "GPUMemoryMonitor", _FakeGPUMonitor), \
             patch.object(stt_routes, "clear_gpu_memory", return_value=None), \
             patch.object(stt_routes, "get_transcription_service", return_value=_FakeService()), \
             patch.object(stt_config, "chunk_duration", 10000), \
             patch.object(stt_config, "output_dir", str(tmp_path)):
            return client.post(
                url,
                headers=auth_headers,
                files={"file": ("test.wav", wav_bytes, "audio/wav")},
                data=data or {},
            )

    def test_v1_alias_available(self, client, tmp_path, auth_headers):
        """L'alias /v1/audio/transcriptions fonctionne."""
        response = self._post(client, tmp_path, auth_headers)
        assert response.status_code == 200

    def test_legacy_route_still_works(self, client, tmp_path, auth_headers):
        """La route legacy /audio/transcriptions fonctionne toujours."""
        response = self._post(client, tmp_path, auth_headers, url="/audio/transcriptions")
        assert response.status_code == 200

    def test_default_json_response_format(self, client, tmp_path, auth_headers):
        """Par défaut, la réponse est un JSON avec text/language/duration."""
        response = self._post(client, tmp_path, auth_headers)
        body = response.json()

        assert response.status_code == 200
        assert body["task"] == "transcribe"
        assert body["language"] == "fr"
        assert "text" in body
        assert "duration" in body

    def test_verbose_json_includes_segments(self, client, tmp_path, auth_headers):
        """verbose_json inclut les segments avec timestamps."""
        response = self._post(
            client, tmp_path, auth_headers, data={"response_format": "verbose_json"}
        )
        body = response.json()

        assert response.status_code == 200
        assert "segments" in body
        assert body["segments"][0]["start"] == 0.0

    def test_text_response_format(self, client, tmp_path, auth_headers):
        """response_format=text renvoie du texte brut."""
        response = self._post(client, tmp_path, auth_headers, data={"response_format": "text"})

        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/plain")
        assert response.text == "bonjour"

    def test_srt_response_format(self, client, tmp_path, auth_headers):
        """response_format=srt renvoie un SRT valide."""
        response = self._post(client, tmp_path, auth_headers, data={"response_format": "srt"})

        assert response.status_code == 200
        assert "1\n00:00:00,000 --> 00:00:01,000\nbonjour" in response.text

    def test_vtt_response_format(self, client, tmp_path, auth_headers):
        """response_format=vtt renvoie un WebVTT valide."""
        response = self._post(client, tmp_path, auth_headers, data={"response_format": "vtt"})

        assert response.status_code == 200
        assert response.text.startswith("WEBVTT")

    def test_invalid_response_format_openai_error(self, client, tmp_path, auth_headers):
        """Un response_format invalide renvoie une erreur OpenAI-style (400)."""
        response = self._post(
            client, tmp_path, auth_headers, data={"response_format": "xml"}
        )

        assert response.status_code == 400
        body = response.json()
        assert body["error"]["type"] == "invalid_request_error"
        assert body["error"]["code"] == 400

    def test_unsupported_file_type_openai_error(self, client, tmp_path, auth_headers):
        """Un fichier avec extension non supportée renvoie une erreur OpenAI-style."""
        with patch.object(stt_config, "output_dir", str(tmp_path)):
            response = client.post(
                "/v1/audio/transcriptions",
                headers=auth_headers,
                files={"file": ("test.xyz", b"not audio", "application/octet-stream")},
            )

        assert response.status_code == 400
        body = response.json()
        assert body["error"]["type"] == "invalid_request_error"

    def test_multipart_fields_accepted(self, client, tmp_path, auth_headers):
        """Tous les champs multipart OpenAI sont acceptés sans erreur."""
        response = self._post(
            client,
            tmp_path,
            auth_headers,
            data={
                "model": "whisper-1",
                "language": "fr",
                "prompt": "bonjour",
                "temperature": "0.5",
            },
        )
        assert response.status_code == 200

    def test_legacy_model_name_field_accepted(self, client, tmp_path, auth_headers):
        """Le champ legacy model_name est toujours accepté."""
        response = self._post(
            client, tmp_path, auth_headers, data={"model_name": "whisper-1"}
        )
        assert response.status_code == 200


# ---------------------------------------------------------------------------
# POST /v1/audio/translations — traduction OpenAI
# ---------------------------------------------------------------------------
class TestOpenAITranslationsEndpoint:
    def _post(self, client, tmp_path, auth_headers, data=None):
        wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt "
        with patch.object(stt_routes, "_is_supported_audio_format", return_value=True), \
             patch.object(stt_routes, "get_audio_duration", return_value=0.0), \
             patch.object(stt_routes, "GPUMemoryMonitor", _FakeGPUMonitor), \
             patch.object(stt_routes, "clear_gpu_memory", return_value=None), \
             patch.object(stt_routes, "get_transcription_service", return_value=_FakeService()), \
             patch.object(stt_config, "chunk_duration", 10000), \
             patch.object(stt_config, "output_dir", str(tmp_path)):
            return client.post(
                "/v1/audio/translations",
                headers=auth_headers,
                files={"file": ("test.wav", wav_bytes, "audio/wav")},
                data=data or {},
            )

    def test_translation_json_response(self, client, tmp_path, auth_headers):
        """La réponse JSON indique task=translate et language=en."""
        response = self._post(client, tmp_path, auth_headers)
        body = response.json()

        assert response.status_code == 200
        assert body["task"] == "translate"
        assert body["language"] == "en"

    def test_translation_uses_translate_task(self, client, tmp_path, auth_headers):
        """Le service est appelé avec task='translate'."""
        captured = {}

        class _CapturingService:
            def transcribe(self, *args, **kwargs):
                captured.update(kwargs)
                return ([_FakeSegment()], _FakeInfo())

        with patch.object(stt_routes, "_is_supported_audio_format", return_value=True), \
             patch.object(stt_routes, "get_audio_duration", return_value=0.0), \
             patch.object(stt_routes, "GPUMemoryMonitor", _FakeGPUMonitor), \
             patch.object(stt_routes, "clear_gpu_memory", return_value=None), \
             patch.object(stt_routes, "get_transcription_service", return_value=_CapturingService()), \
             patch.object(stt_config, "chunk_duration", 10000), \
             patch.object(stt_config, "output_dir", str(tmp_path)):
            client.post(
                "/v1/audio/translations",
                headers=auth_headers,
                files={"file": ("test.wav", b"RIFF\x24\x00\x00\x00WAVEfmt ", "audio/wav")},
            )

        assert captured.get("task") == "translate"

    def test_translation_invalid_format_openai_error(self, client, tmp_path, auth_headers):
        """Un response_format invalide renvoie une erreur OpenAI-style."""
        response = self._post(client, tmp_path, auth_headers, data={"response_format": "xml"})

        assert response.status_code == 400
        body = response.json()
        assert body["error"]["type"] == "invalid_request_error"

    def test_translation_requires_auth(self, client):
        """Sans clé API, la requête est rejetée (401)."""
        response = client.post(
            "/v1/audio/translations",
            files={"file": ("test.wav", b"RIFF", "audio/wav")},
        )
        assert response.status_code == 401


# ---------------------------------------------------------------------------
# Helper openai_error
# ---------------------------------------------------------------------------
class TestOpenAIErrorHelper:
    def test_default_values(self):
        """Le helper produit le format OpenAI standard."""
        response = stt_routes.openai_error("boom")

        assert response.status_code == 400
        body = response.body.decode()
        import json
        data = json.loads(body)
        assert data["error"]["message"] == "boom"
        assert data["error"]["type"] == "invalid_request_error"
        assert data["error"]["code"] == 400

    def test_custom_values(self):
        """Le helper accepte type et code personnalisés."""
        response = stt_routes.openai_error(
            "not found", error_type="not_found_error", code=404
        )

        assert response.status_code == 404
        import json
        data = json.loads(response.body.decode())
        assert data["error"]["type"] == "not_found_error"
        assert data["error"]["code"] == 404


# ---------------------------------------------------------------------------
# GET /v1/audio/voices et /v1/audio/models — aliases Open WebUI
# ---------------------------------------------------------------------------
class TestOpenAAudioDiscoveryEndpoints:
    def test_audio_voices_same_as_tts_voices(self, client, auth_headers):
        """GET /v1/audio/voices renvoie la même réponse que /tts/voices."""
        resp_alias = client.get("/v1/audio/voices", headers=auth_headers)
        resp_legacy = client.get("/tts/voices", headers=auth_headers)

        assert resp_alias.status_code == 200
        assert resp_legacy.status_code == 200
        assert resp_alias.json() == resp_legacy.json()

    def test_audio_voices_public_without_auth(self, client):
        """Endpoint de découverte public (compatibilité Open WebUI) : 200 sans clé."""
        response = client.get("/v1/audio/voices")
        assert response.status_code == 200
        assert "voices" in response.json()

    def test_audio_models_same_as_v1_models(self, client, auth_headers):
        """GET /v1/audio/models renvoie la même réponse que /v1/models."""
        resp_alias = client.get("/v1/audio/models", headers=auth_headers)
        resp_v1 = client.get("/v1/models", headers=auth_headers)

        assert resp_alias.status_code == 200
        assert resp_v1.status_code == 200
        assert resp_alias.json() == resp_v1.json()

    def test_audio_models_public_without_auth(self, client):
        """Endpoint de découverte public (compatibilité Open WebUI) : 200 sans clé."""
        response = client.get("/v1/audio/models")
        assert response.status_code == 200
        assert response.json()["object"] == "list"
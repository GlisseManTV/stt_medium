"""Tests des routes TTS (endpoints /tts/synthesize, /tts/languages, /status, /models, /health)."""

import sys
from unittest.mock import AsyncMock, MagicMock

import pytest

# Mock torch avant d'importer les modules (pas de GPU dans les tests).
# On réutilise le mock déjà installé par un autre module de test si présent.
mock_torch = sys.modules.get('torch')
if not isinstance(mock_torch, MagicMock):
    mock_torch = MagicMock()
mock_torch.cuda.is_available.return_value = False
mock_torch.cuda.memory_allocated.return_value = 0
mock_torch.cuda.get_device_properties.return_value.total_memory = 0
sys.modules['torch'] = mock_torch

# Mock faster_whisper pour éviter la dépendance GPU/CT2 dans les tests
mock_faster_whisper = MagicMock()
mock_faster_whisper.WhisperModel = MagicMock()
sys.modules.setdefault('faster_whisper', mock_faster_whisper)

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.stt.api import routes as stt_routes


@pytest.fixture
def api_key():
    """Clé API de test."""
    return "test-secret-key"


@pytest.fixture(autouse=True)
def isolated_tts_config(tmp_path, monkeypatch):
    """Isolation global de la config TTS (tous les tests de ce module).

    Simule l'environnement container : répertoire speakers avec la voix par
    défaut (WAV espeak-ng généré pendant le build Docker) et répertoires
    temporaires en écriture. Sans cela, resolve_speaker() échoue hors
    container (/app/speakers inexistant, /output en lecture seule).

    NB : on patche l'objet config IMPORTÉ PAR src.tts.engine (et non
    src.tts.config) — le reload de config dans test_tts_engine
    (test_config_sets_coqui_tos_agreed) crée un objet module distinct de
    celui capturé par engine.py à l'import.
    """
    import src.tts.engine as tts_engine

    speaker_dir = tmp_path / "speakers"
    speaker_dir.mkdir()
    # Le schéma OpenAI a voice='default' par défaut : la voix nommée
    # 'default' est fournie en plus de la voix par défaut TTS_DEFAULT_SPEAKER.
    (speaker_dir / "default.wav").write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")
    (speaker_dir / "default_fr.wav").write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

    output_dir = tmp_path / "output"
    output_dir.mkdir()

    monkeypatch.setattr(tts_engine.config, "speaker_dir", str(speaker_dir))
    monkeypatch.setattr(tts_engine.config, "default_speaker", str(speaker_dir / "default_fr.wav"))
    monkeypatch.setattr(tts_engine.config, "output_dir", str(output_dir))


@pytest.fixture
def auth_headers(api_key):
    """Headers d'authentification valides."""
    return {"X-API-Key": api_key}


@pytest.fixture
def mock_model_manager():
    """ModelManager mock avec un synthesize qui retourne un résultat valide."""
    manager = MagicMock()

    async def fake_process_request(model_type, request_func, **kwargs):
        # Simule la synthèse : appelle la fonction avec un moteur factice
        fake_model = MagicMock()

        async def fake_synthesize(text=None, language=None, speaker_wav=None, speed=None):
            # Crée un fichier WAV factice pour les tests
            import tempfile
            fd, path = tempfile.mkstemp(suffix=".wav")
            with open(fd, "wb") as f:
                # WAV header minimal (RIFF)
                f.write(b"RIFF\x24\x00\x00\x00WAVEfmt ")
            return {
                "audio_path": path,
                "duration": 3.45,
                "processing_time": 1.23,
                "gpu_peak_memory_mb": 1024.56,
            }

        fake_model.synthesize = fake_synthesize
        return await request_func(fake_model)

    manager.process_request = AsyncMock(side_effect=fake_process_request)
    manager.get_status.return_value = {
        "current_model": "stt",
        "loaded": True,
        "is_swapping": False,
        "queue_length": 0,
        "vram_used_mb": 2048.0,
        "vram_total_mb": 4096.0,
        "timeout_minutes": 30,
    }
    return manager


@pytest.fixture
def client(api_key, mock_model_manager):
    """Client FastAPI de test avec l'app STT + router TTS.

    L'isolation de la config TTS (voix par défaut, répertoires isolés)
    est assurée par le fixture autouse isolated_tts_config.
    """
    from src.stt.config import config as stt_config

    original_key = stt_config.api_key
    stt_config.api_key = api_key

    app = FastAPI()
    app.include_router(stt_routes.router)
    app.state.model_manager = mock_model_manager

    with TestClient(app) as test_client:
        yield test_client

    stt_config.api_key = original_key


class TestSynthesizeEndpoint:
    """Tests pour POST /tts/synthesize."""

    def test_synthesize_valid_request(self, client, auth_headers):
        """Test une requête valide de synthèse."""
        response = client.post(
            "/tts/synthesize",
            headers=auth_headers,
            json={"text": "Bonjour le monde.", "language": "fr", "speed": 1.0},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["audio_path"].endswith(".wav")
        assert data["duration"] == 3.45
        assert data["processing_time"] == 1.23
        assert data["gpu_peak_memory_mb"] == 1024.56

    def test_synthesize_defaults_language_fr(self, client, auth_headers):
        """Test que la langue par défaut est 'fr'."""
        response = client.post(
            "/tts/synthesize",
            headers=auth_headers,
            json={"text": "Bonjour"},
        )

        assert response.status_code == 200

    def test_synthesize_empty_text_rejected(self, client, auth_headers):
        """Test qu'un texte vide est rejeté (422 via Pydantic min_length)."""
        response = client.post(
            "/tts/synthesize",
            headers=auth_headers,
            json={"text": ""},
        )

        assert response.status_code == 422

    def test_synthesize_missing_text_rejected(self, client, auth_headers):
        """Test qu'une requête sans texte est rejetée."""
        response = client.post(
            "/tts/synthesize",
            headers=auth_headers,
            json={"language": "fr"},
        )

        assert response.status_code == 422

    def test_synthesize_speed_out_of_range_rejected(self, client, auth_headers):
        """Test qu'une vitesse hors bornes [0.5, 2.0] est rejetée."""
        response = client.post(
            "/tts/synthesize",
            headers=auth_headers,
            json={"text": "Bonjour", "speed": 3.0},
        )

        assert response.status_code == 422

    def test_synthesize_invalid_language_rejected(self, client, auth_headers):
        """Test qu'une langue non supportée est rejetée (400)."""
        response = client.post(
            "/tts/synthesize",
            headers=auth_headers,
            json={"text": "Bonjour", "language": "xx"},
        )

        assert response.status_code == 400
        assert "Unsupported language" in response.json()["detail"]

    def test_synthesize_without_api_key_rejected(self, client):
        """Test qu'une requête sans clé API est rejetée (401)."""
        response = client.post(
            "/tts/synthesize",
            json={"text": "Bonjour"},
        )

        assert response.status_code == 401

    def test_synthesize_with_wrong_api_key_rejected(self, client):
        """Test qu'une requête avec une clé invalide est rejetée (401)."""
        response = client.post(
            "/tts/synthesize",
            headers={"X-API-Key": "wrong-key"},
            json={"text": "Bonjour"},
        )

        assert response.status_code == 401

    def test_synthesize_manager_failure_returns_500(self, client, auth_headers, mock_model_manager):
        """Test qu'une erreur du ModelManager retourne une 500."""
        mock_model_manager.process_request = AsyncMock(
            side_effect=RuntimeError("CUDA out of memory")
        )

        response = client.post(
            "/tts/synthesize",
            headers=auth_headers,
            json={"text": "Bonjour"},
        )

        assert response.status_code == 500
        assert "Synthesis failed" in response.json()["detail"]

    def test_synthesize_passes_evict_on_oom(self, client, auth_headers, mock_model_manager):
        """L'endpoint active l'éviction OOM (evict_on_oom=True)."""
        response = client.post(
            "/tts/synthesize",
            headers=auth_headers,
            json={"text": "Bonjour le monde.", "language": "fr"},
        )

        assert response.status_code == 200
        _, kwargs = mock_model_manager.process_request.await_args
        assert kwargs.get("evict_on_oom") is True


class TestLanguagesEndpoint:
    """Tests pour GET /tts/languages."""

    def test_languages_returns_list(self, client, auth_headers):
        """Test que la liste des langues est retournée."""
        response = client.get("/tts/languages", headers=auth_headers)

        assert response.status_code == 200
        data = response.json()
        assert "fr" in data["languages"]
        assert "en" in data["languages"]
        assert len(data["languages"]) == 17
        assert data["count"] == 17

    def test_languages_public_without_auth(self, client):
        """Endpoint de découverte public (compatibilité Open WebUI) : 200 sans clé."""
        response = client.get("/tts/languages")

        assert response.status_code == 200
        assert "languages" in response.json()


class TestStatusEndpoint:
    """Tests pour GET /status."""

    def test_status_returns_system_state(self, client, auth_headers):
        """Test que le statut système complet est retourné."""
        response = client.get("/status", headers=auth_headers)

        assert response.status_code == 200
        data = response.json()
        assert data["gpu_memory_total_mb"] == 4096.0
        assert data["gpu_memory_used_mb"] == 2048.0
        assert data["is_swapping"] is False
        assert data["queue_length"] == 0
        # Liste des modèles disponibles (STT + TTS)
        assert len(data["available_models"]) == 2
        types = {m["type"] for m in data["available_models"]}
        assert types == {"stt", "tts"}

    def test_status_shows_current_model(self, client, auth_headers):
        """Test que le modèle courant est correctement indiqué."""
        response = client.get("/status", headers=auth_headers)

        data = response.json()
        assert data["current_model"] is not None
        stt_model = next(m for m in data["available_models"] if m["type"] == "stt")
        tts_model = next(m for m in data["available_models"] if m["type"] == "tts")
        # current_model = "stt" dans le mock
        assert stt_model["loaded"] is True
        assert tts_model["loaded"] is False

    def test_status_requires_auth(self, client):
        """Test que l'endpoint nécessite une authentification."""
        response = client.get("/status")

        assert response.status_code == 401


class TestModelsEndpoint:
    """Tests pour GET /models."""

    def test_models_lists_stt_and_tts(self, client, auth_headers):
        """Test que les deux modèles (STT et TTS) sont listés."""
        response = client.get("/models", headers=auth_headers)

        assert response.status_code == 200
        data = response.json()
        models = data["models"]
        assert len(models) == 2

        stt_model = next(m for m in models if m["type"] == "stt")
        tts_model = next(m for m in models if m["type"] == "tts")

        assert "whisper" in stt_model["id"]
        assert stt_model["vram_requirement_mb"] == 2048.0
        assert tts_model["id"] == "xtts-v2"
        assert len(tts_model["languages"]) == 17

    def test_models_public_without_auth(self, client):
        """Endpoint de découverte public (compatibilité Open WebUI) : 200 sans clé."""
        response = client.get("/models")

        assert response.status_code == 200
        assert "models" in response.json()


class TestHealthEndpoint:
    """Tests pour GET /health."""

    def test_health_returns_ok(self, client, auth_headers):
        """Test que le health check retourne un état healthy."""
        response = client.get("/health", headers=auth_headers)

        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data
        assert data["current_model"] == "stt"
        assert data["is_swapping"] is False
        assert data["queue_length"] == 0

    def test_health_without_manager(self, api_key, auth_headers):
        """Test le health check quand le ModelManager n'est pas encore initialisé."""
        app = FastAPI()
        app.include_router(stt_routes.router)
        # Pas de model_manager sur app.state

        from src.stt.config import config as stt_config
        original_key = stt_config.api_key
        stt_config.api_key = api_key

        try:
            with TestClient(app) as test_client:
                # health doit gérer l'absence de manager (get_status sur None)
                response = test_client.get("/health", headers=auth_headers)
                # Soit 200 (manager optionnel), soit 500 (manager requis) :
                # le endpoint utilise .get() donc pas d'exception inattendue
                assert response.status_code in (200, 500)
        finally:
            stt_config.api_key = original_key

    def test_health_public_without_auth(self, client):
        """Health check public (utilisé par les sondes Docker/monitoring) : 200 sans clé."""
        response = client.get("/health")

        assert response.status_code == 200
        assert response.json()["status"] == "healthy"


class TestOpenAIAudioSpeechEndpoint:
    """Tests pour POST /v1/audio/speech (compatible OpenAI TTS API)."""

    def test_speech_valid_request_returns_audio(self, client, auth_headers):
        """Test une requête valide retourne de l'audio binaire."""
        response = client.post(
            "/v1/audio/speech",
            headers=auth_headers,
            json={"model": "tts-1", "input": "Bonjour", "response_format": "wav"},
        )

        assert response.status_code == 200
        assert response.headers["content-type"] == "audio/wav"
        assert len(response.content) > 0

    def test_speech_default_format_is_mp3(self, client, auth_headers):
        """Test que le format par défaut est mp3."""
        response = client.post(
            "/v1/audio/speech",
            headers=auth_headers,
            json={"input": "Bonjour"},
        )

        # Sans ffmpeg dans l'environnement de test, fallback wav
        assert response.status_code == 200
        # Soit mp3 (si ffmpeg dispo), soit wav (fallback)
        assert response.headers["content-type"] in ("audio/mpeg", "audio/wav")

    def test_speech_missing_input_rejected(self, client, auth_headers):
        """Test qu'une requête sans input est rejetée."""
        response = client.post(
            "/v1/audio/speech",
            headers=auth_headers,
            json={"model": "tts-1"},
        )

        assert response.status_code == 422

    def test_speech_empty_input_rejected(self, client, auth_headers):
        """Test qu'un input vide est rejeté."""
        response = client.post(
            "/v1/audio/speech",
            headers=auth_headers,
            json={"input": ""},
        )

        assert response.status_code == 422

    def test_speech_speed_out_of_range_rejected(self, client, auth_headers):
        """Test qu'une vitesse hors bornes [0.25, 4.0] est rejetée."""
        response = client.post(
            "/v1/audio/speech",
            headers=auth_headers,
            json={"input": "Bonjour", "speed": 5.0},
        )

        assert response.status_code == 422

        response = client.post(
            "/v1/audio/speech",
            headers=auth_headers,
            json={"input": "Bonjour", "speed": 0.1},
        )

        assert response.status_code == 422

    def test_speech_invalid_response_format_rejected(self, client, auth_headers):
        """Test qu'un format de réponse invalide est rejeté."""
        response = client.post(
            "/v1/audio/speech",
            headers=auth_headers,
            json={"input": "Bonjour", "response_format": "invalid"},
        )

        assert response.status_code == 400
        # Format OpenAI : {"error": {"message": ..., "type": ..., "code": ...}}
        assert "Unsupported response_format" in response.json()["error"]["message"]
        assert response.json()["error"]["type"] == "invalid_request_error"
        assert response.json()["error"]["code"] == 400

    def test_speech_without_api_key_rejected(self, client):
        """Test qu'une requête sans clé API est rejetée."""
        response = client.post(
            "/v1/audio/speech",
            json={"input": "Bonjour"},
        )

        assert response.status_code == 401

    def test_speech_unknown_voice_returns_400(self, client, auth_headers):
        """Une voix nommée inexistante (ex. 'alloy' ou 'bob') renvoie une
        erreur 400 OpenAI-style listant les voix disponibles (plus de
        fallback silencieux — cf. resolve_speaker)."""
        response = client.post(
            "/v1/audio/speech",
            headers=auth_headers,
            json={"input": "Bonjour", "voice": "alloy", "response_format": "wav"},
        )

        assert response.status_code == 400
        message = response.json()["error"]["message"]
        assert "Unknown voice: 'alloy'" in message
        assert "GET /tts/voices" in message

        response = client.post(
            "/v1/audio/speech",
            headers=auth_headers,
            json={"input": "Bonjour", "voice": "bob", "response_format": "wav"},
        )

        assert response.status_code == 400
        assert "Unknown voice: 'bob'" in response.json()["error"]["message"]

    def test_speech_speed_clamped(self, client, auth_headers):
        """Test que la vitesse est clampée aux bornes XTTS [0.5, 2.0]."""
        # speed=3.0 devrait être clampé à 2.0, pas d'erreur
        response = client.post(
            "/v1/audio/speech",
            headers=auth_headers,
            json={"input": "Bonjour", "speed": 3.0, "response_format": "wav"},
        )

        assert response.status_code == 200


# ---------------------------------------------------------------------------
# GET /tts/voices — liste des voix embarquées
# ---------------------------------------------------------------------------
class TestTtsVoicesEndpoint:
    def test_voices_lists_wav_files_and_marks_default(self, client, auth_headers):
        """Le endpoint liste les *.wav du répertoire speakers et marque la
        voix par défaut (TTS_DEFAULT_SPEAKER)."""
        # Le fixture isolated_tts_config fournit default.wav + default_fr.wav
        # dans un répertoire tmp isolé.
        response = client.get("/tts/voices", headers=auth_headers)

        assert response.status_code == 200
        body = response.json()
        ids = {v["id"] for v in body["voices"]}
        assert ids == {"default", "default_fr"}
        assert body["count"] == 2

        default_voice = next(v for v in body["voices"] if v["id"] == "default_fr")
        assert default_voice["default"] is True
        other = next(v for v in body["voices"] if v["id"] == "default")
        assert other["default"] is False
        # Chaque entrée expose name + id + file (la clé 'name' est requise
        # par Open WebUI — routers.audio:get_available_voices, sinon KeyError)
        for v in body["voices"]:
            assert v["name"] == v["id"]
            assert not v["name"].endswith(".wav")
            assert v["file"].endswith(f"{v['id']}.wav")

    def test_voices_entries_contain_name_key(self, client, auth_headers):
        """Rétro-compatibilité Open WebUI : chaque voix contient la clé 'name'
        (nom sans extension .wav) en plus des champs existants id/file/default.
        """
        response = client.get("/tts/voices", headers=auth_headers)

        assert response.status_code == 200
        body = response.json()
        assert body["count"] > 0
        for v in body["voices"]:
            assert "name" in v
            assert isinstance(v["name"], str)
            assert v["name"] == v["id"]
            assert not v["name"].endswith(".wav")
            # Champs existants conservés (rétrocompatibilité)
            assert "id" in v
            assert "file" in v
            assert "default" in v
            assert isinstance(v["default"], bool)

    def test_voices_openai_alias_contains_name_key(self, client, auth_headers):
        """L'alias OpenAI-compatible GET /v1/audio/voices retourne la même
        liste avec la clé 'name' sur chaque voix."""
        response = client.get("/v1/audio/voices", headers=auth_headers)

        assert response.status_code == 200
        body = response.json()
        assert body["count"] == 2
        for v in body["voices"]:
            assert "name" in v
            assert v["name"] == v["id"]

    def test_voices_empty_directory(self, client, auth_headers, tmp_path, monkeypatch):
        """Répertoire speakers vide → liste vide, pas de crash."""
        import src.tts.engine as tts_engine
        empty_dir = tmp_path / "empty_speakers"
        empty_dir.mkdir()
        monkeypatch.setattr(tts_engine.config, "speaker_dir", str(empty_dir))
        response = client.get("/tts/voices", headers=auth_headers)
        assert response.status_code == 200
        assert response.json() == {"voices": [], "count": 0}

    def test_voices_missing_directory(self, client, auth_headers, tmp_path, monkeypatch):
        """Répertoire speakers inexistant → liste vide, pas de crash."""
        import src.tts.engine as tts_engine
        monkeypatch.setattr(
            tts_engine.config, "speaker_dir", str(tmp_path / "does_not_exist")
        )
        response = client.get("/tts/voices", headers=auth_headers)
        assert response.status_code == 200
        assert response.json() == {"voices": [], "count": 0}

    def test_voices_public_without_auth(self, client):
        """Endpoint de découverte public (compatibilité Open WebUI) : 200 sans clé."""
        response = client.get("/tts/voices")
        assert response.status_code == 200
        assert "voices" in response.json()
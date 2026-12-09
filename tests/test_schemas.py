"""Tests pour les schémas Pydantic."""

import pytest
from pydantic import ValidationError

from src.stt.api.schemas import (
    Segment,
    TranscriptionResponse,
    TTSSynthesizeRequest,
    TTSSynthesizeResponse,
    ModelStatus,
    SystemStatus,
    ModelInfo,
)


class TestSegment:
    """Tests pour le modèle Segment."""

    def test_segment_creation(self):
        """Test création d'un segment."""
        segment = Segment(start=0.0, end=2.5, text="Bonjour")

        assert segment.start == 0.0
        assert segment.end == 2.5
        assert segment.text == "Bonjour"

    def test_segment_with_negative_start(self):
        """Test segment avec start négatif."""
        # Pydantic ne valide pas les contraintes métier par défaut
        segment = Segment(start=-1.0, end=2.5, text="Test")
        assert segment.start == -1.0

    def test_segment_with_end_before_start(self):
        """Test segment avec end avant start."""
        # Pydantic ne valide pas les contraintes métier par défaut
        segment = Segment(start=5.0, end=2.5, text="Test")
        assert segment.start == 5.0
        assert segment.end == 2.5

    def test_segment_model_dump(self):
        """Test sérialisation du segment."""
        segment = Segment(start=0.0, end=2.5, text="Bonjour")
        dumped = segment.model_dump()

        assert dumped == {"start": 0.0, "end": 2.5, "text": "Bonjour"}


class TestTranscriptionResponse:
    """Tests pour le modèle TranscriptionResponse."""

    def test_response_without_segments(self):
        """Test réponse sans segments."""
        response = TranscriptionResponse(
            text="Bonjour le monde.",
            language="fr",
            duration=12.34,
            processing_time=3.21,
            gpu_peak_memory_mb=1024.56,
            gpu_peak_timestamp="14:32:01.234",
        )

        assert response.text == "Bonjour le monde."
        assert response.language == "fr"
        assert response.duration == 12.34
        assert response.processing_time == 3.21
        assert response.gpu_peak_memory_mb == 1024.56
        assert response.gpu_peak_timestamp == "14:32:01.234"
        assert response.segments == []

    def test_response_with_segments(self):
        """Test réponse avec segments."""
        segments = [
            Segment(start=0.0, end=2.5, text="Bonjour"),
            Segment(start=2.5, end=5.0, text="le monde."),
        ]

        response = TranscriptionResponse(
            text="Bonjour le monde.",
            language="fr",
            duration=12.34,
            processing_time=3.21,
            gpu_peak_memory_mb=1024.56,
            gpu_peak_timestamp="14:32:01.234",
            segments=segments,
        )

        assert len(response.segments) == 2
        assert response.segments[0].start == 0.0
        assert response.segments[0].end == 2.5
        assert response.segments[0].text == "Bonjour"
        assert response.segments[1].start == 2.5
        assert response.segments[1].end == 5.0
        assert response.segments[1].text == "le monde."

    def test_response_model_dump(self):
        """Test sérialisation complète de la réponse."""
        segments = [Segment(start=0.0, end=2.5, text="Test")]

        response = TranscriptionResponse(
            text="Test",
            language="en",
            duration=10.0,
            processing_time=2.0,
            gpu_peak_memory_mb=512.0,
            gpu_peak_timestamp="12:00:00.000",
            segments=segments,
        )

        dumped = response.model_dump()

        assert dumped["text"] == "Test"
        assert dumped["language"] == "en"
        assert dumped["duration"] == 10.0
        assert dumped["processing_time"] == 2.0
        assert dumped["gpu_peak_memory_mb"] == 512.0
        assert dumped["gpu_peak_timestamp"] == "12:00:00.000"
        assert len(dumped["segments"]) == 1
        assert dumped["segments"][0] == {"start": 0.0, "end": 2.5, "text": "Test"}

    def test_response_json_serialization(self):
        """Test sérialisation JSON de la réponse."""
        segments = [Segment(start=0.0, end=2.5, text="Test")]

        response = TranscriptionResponse(
            text="Test",
            language="en",
            duration=10.0,
            processing_time=2.0,
            gpu_peak_memory_mb=512.0,
            gpu_peak_timestamp=None,
            segments=segments,
        )

        json_str = response.model_dump_json()

        assert '"text":"Test"' in json_str
        assert '"language":"en"' in json_str
        assert '"segments":[' in json_str


class TestVerifyApiKey:
    """Tests pour la dépendance verify_api_key."""

    def test_verify_api_key_valid_x_api_key(self):
        """Test avec une clé API valide via X-API-Key."""
        pytest.importorskip("fastapi")
        import asyncio
        from unittest.mock import Mock
        from src.stt.api.routes import verify_api_key
        from src.stt.config import config

        config.api_key = "secret-key"
        
        # Mock request avec header X-API-Key
        request = Mock()
        request.headers = {"x-api-key": "secret-key"}
        
        result = asyncio.run(verify_api_key(request))
        assert result == "secret-key"

    def test_verify_api_key_valid_bearer_token(self):
        """Test avec une clé API valide via Authorization Bearer."""
        pytest.importorskip("fastapi")
        import asyncio
        from unittest.mock import Mock
        from src.stt.api.routes import verify_api_key
        from src.stt.config import config

        config.api_key = "secret-key"
        
        # Mock request avec header Authorization: Bearer
        request = Mock()
        request.headers = {"authorization": "Bearer secret-key"}
        
        result = asyncio.run(verify_api_key(request))
        assert result == "secret-key"

    def test_verify_api_key_invalid_x_api_key(self):
        """Test avec une clé API invalide via X-API-Key."""
        pytest.importorskip("fastapi")
        import asyncio
        from unittest.mock import Mock
        from fastapi import HTTPException
        from src.stt.api.routes import verify_api_key
        from src.stt.config import config

        config.api_key = "secret-key"
        
        # Mock request avec header X-API-Key invalide
        request = Mock()
        request.headers = {"x-api-key": "wrong-key"}
        
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(verify_api_key(request))

        assert exc_info.value.status_code == 401
        assert exc_info.value.detail == "Invalid API key"

    def test_verify_api_key_invalid_bearer_token(self):
        """Test avec une clé API invalide via Authorization Bearer."""
        pytest.importorskip("fastapi")
        import asyncio
        from unittest.mock import Mock
        from fastapi import HTTPException
        from src.stt.api.routes import verify_api_key
        from src.stt.config import config

        config.api_key = "secret-key"
        
        # Mock request avec header Authorization: Bearer invalide
        request = Mock()
        request.headers = {"authorization": "Bearer wrong-key"}
        
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(verify_api_key(request))

        assert exc_info.value.status_code == 401
        assert exc_info.value.detail == "Invalid API key"

    def test_verify_api_key_missing(self):
        """Test sans aucun header d'authentification."""
        pytest.importorskip("fastapi")
        import asyncio
        from unittest.mock import Mock
        from fastapi import HTTPException
        from src.stt.api.routes import verify_api_key
        from src.stt.config import config

        config.api_key = "secret-key"
        
        # Mock request sans headers d'authentification
        request = Mock()
        request.headers = {}
        
        with pytest.raises(HTTPException) as exc_info:
            asyncio.run(verify_api_key(request))

        assert exc_info.value.status_code == 401
        assert exc_info.value.detail == "Missing API key (X-API-Key or Authorization: Bearer)"

    def test_verify_api_key_empty_config_key(self):
        """Test avec config.api_key vide : doit refuser (500)."""
        pytest.importorskip("fastapi")
        import asyncio
        from unittest.mock import Mock
        from fastapi import HTTPException
        from src.stt.api.routes import verify_api_key
        from src.stt.config import config

        original_key = config.api_key
        try:
            config.api_key = ""

            request = Mock()
            request.headers = {"x-api-key": "whatever"}

            with pytest.raises(HTTPException) as exc_info:
                asyncio.run(verify_api_key(request))

            assert exc_info.value.status_code == 500
            assert exc_info.value.detail == "API key not configured"
        finally:
            config.api_key = original_key


class TestTTSSynthesizeRequest:
    """Tests pour le modèle TTSSynthesizeRequest."""

    def test_minimal_request_defaults(self):
        """Test une requête minimale : text seul, valeurs par défaut."""
        request = TTSSynthesizeRequest(text="Bonjour le monde.")

        assert request.text == "Bonjour le monde."
        assert request.language == "fr"
        assert request.speaker_wav is None
        assert request.speed == 1.0

    def test_full_request(self):
        """Test une requête complète avec tous les champs."""
        request = TTSSynthesizeRequest(
            text="Bonjour",
            language="en",
            speaker_wav="/app/speakers/ref.wav",
            speed=1.5,
        )

        assert request.language == "en"
        assert request.speaker_wav == "/app/speakers/ref.wav"
        assert request.speed == 1.5

    def test_empty_text_rejected(self):
        """Test qu'un texte vide est rejeté (min_length=1)."""
        with pytest.raises(ValidationError):
            TTSSynthesizeRequest(text="")

    def test_missing_text_rejected(self):
        """Test que l'absence de text est rejetée (champ requis)."""
        with pytest.raises(ValidationError):
            TTSSynthesizeRequest()

    def test_text_too_long_rejected(self):
        """Test qu'un texte de plus de 5000 caractères est rejeté."""
        with pytest.raises(ValidationError):
            TTSSynthesizeRequest(text="a" * 5001)

    def test_text_at_max_length_accepted(self):
        """Test qu'un texte de exactement 5000 caractères est accepté."""
        request = TTSSynthesizeRequest(text="a" * 5000)
        assert len(request.text) == 5000

    def test_speed_below_minimum_rejected(self):
        """Test qu'une vitesse < 0.5 est rejetée."""
        with pytest.raises(ValidationError):
            TTSSynthesizeRequest(text="Bonjour", speed=0.4)

    def test_speed_above_maximum_rejected(self):
        """Test qu'une vitesse > 2.0 est rejetée."""
        with pytest.raises(ValidationError):
            TTSSynthesizeRequest(text="Bonjour", speed=2.1)

    def test_speed_boundaries_accepted(self):
        """Test que les bornes 0.5 et 2.0 sont acceptées."""
        assert TTSSynthesizeRequest(text="a", speed=0.5).speed == 0.5
        assert TTSSynthesizeRequest(text="a", speed=2.0).speed == 2.0

    def test_model_dump(self):
        """Test la sérialisation de la requête."""
        request = TTSSynthesizeRequest(text="Bonjour")
        dumped = request.model_dump()

        assert dumped == {
            "text": "Bonjour",
            "language": "fr",
            "speaker_wav": None,
            "speed": 1.0,
        }


class TestTTSSynthesizeResponse:
    """Tests pour le modèle TTSSynthesizeResponse."""

    def test_response_creation(self):
        """Test la création d'une réponse TTS complète."""
        response = TTSSynthesizeResponse(
            audio_path="/output/TTS_output/tts_250101_120000.wav",
            duration=3.45,
            processing_time=1.23,
            gpu_peak_memory_mb=1024.56,
        )

        assert response.audio_path.endswith(".wav")
        assert response.duration == 3.45
        assert response.processing_time == 1.23
        assert response.gpu_peak_memory_mb == 1024.56

    def test_response_missing_field_rejected(self):
        """Test que l'absence d'un champ requis est rejetée."""
        with pytest.raises(ValidationError):
            TTSSynthesizeResponse(audio_path="/tmp/out.wav")

    def test_response_model_dump(self):
        """Test la sérialisation de la réponse."""
        response = TTSSynthesizeResponse(
            audio_path="/tmp/out.wav",
            duration=1.0,
            processing_time=0.5,
            gpu_peak_memory_mb=100.0,
        )
        dumped = response.model_dump()

        assert dumped == {
            "audio_path": "/tmp/out.wav",
            "duration": 1.0,
            "processing_time": 0.5,
            "gpu_peak_memory_mb": 100.0,
        }


class TestModelStatus:
    """Tests pour le modèle ModelStatus."""

    def test_model_status_creation(self):
        """Test la création d'un statut de modèle."""
        status = ModelStatus(
            name="whisper-large-v3",
            type="stt",
            loaded=True,
            vram_usage_mb=2048.0,
        )

        assert status.name == "whisper-large-v3"
        assert status.type == "stt"
        assert status.loaded is True
        assert status.vram_usage_mb == 2048.0

    def test_model_status_without_vram(self):
        """Test un statut sans utilisation VRAM (vram_usage_mb optionnel)."""
        status = ModelStatus(name="xtts-v2", type="tts", loaded=False)

        assert status.vram_usage_mb is None

    def test_model_status_missing_required_field(self):
        """Test que l'absence de champ requis est rejetée."""
        with pytest.raises(ValidationError):
            ModelStatus(name="whisper", type="stt")


class TestSystemStatus:
    """Tests pour le modèle SystemStatus."""

    def test_system_status_minimal(self):
        """Test un statut système minimal (aucun modèle chargé)."""
        status = SystemStatus(
            gpu_memory_total_mb=4096.0,
            gpu_memory_used_mb=0.0,
            is_swapping=False,
            queue_length=0,
        )

        assert status.current_model is None
        assert status.available_models == []
        assert status.gpu_memory_total_mb == 4096.0
        assert status.is_swapping is False

    def test_system_status_with_current_model(self):
        """Test un statut système avec un modèle actif."""
        current = ModelStatus(
            name="whisper-large-v3", type="stt", loaded=True, vram_usage_mb=2048.0
        )
        status = SystemStatus(
            current_model=current,
            available_models=[current],
            gpu_memory_total_mb=4096.0,
            gpu_memory_used_mb=2048.0,
            is_swapping=False,
            queue_length=2,
        )

        assert status.current_model.name == "whisper-large-v3"
        assert len(status.available_models) == 1
        assert status.queue_length == 2

    def test_system_status_missing_field_rejected(self):
        """Test que l'absence d'un champ requis est rejetée."""
        with pytest.raises(ValidationError):
            SystemStatus(is_swapping=False, queue_length=0)

    def test_system_status_model_dump(self):
        """Test la sérialisation d'un statut système complet."""
        status = SystemStatus(
            current_model=ModelStatus(name="xtts-v2", type="tts", loaded=True),
            available_models=[],
            gpu_memory_total_mb=4096.0,
            gpu_memory_used_mb=1024.0,
            is_swapping=True,
            queue_length=1,
        )
        dumped = status.model_dump()

        assert dumped["current_model"]["name"] == "xtts-v2"
        assert dumped["is_swapping"] is True
        assert dumped["queue_length"] == 1


class TestModelInfo:
    """Tests pour le modèle ModelInfo."""

    def test_model_info_creation(self):
        """Test la création d'infos de modèle complètes."""
        info = ModelInfo(
            id="whisper-large-v3",
            type="stt",
            name="Whisper Large v3",
            languages=["fr", "en", "es"],
            vram_requirement_mb=2048.0,
        )

        assert info.id == "whisper-large-v3"
        assert info.type == "stt"
        assert info.languages == ["fr", "en", "es"]
        assert info.vram_requirement_mb == 2048.0

    def test_model_info_default_languages(self):
        """Test que languages est vide par défaut."""
        info = ModelInfo(
            id="xtts-v2",
            type="tts",
            name="XTTS-v2",
            vram_requirement_mb=2048.0,
        )

        assert info.languages == []

    def test_model_info_missing_field_rejected(self):
        """Test que l'absence d'un champ requis est rejetée."""
        with pytest.raises(ValidationError):
            ModelInfo(id="xtts-v2", type="tts")

    def test_model_info_model_dump(self):
        """Test la sérialisation des infos de modèle."""
        info = ModelInfo(
            id="xtts-v2",
            type="tts",
            name="XTTS-v2",
            languages=["fr"],
            vram_requirement_mb=2048.0,
        )
        dumped = info.model_dump()

        assert dumped["id"] == "xtts-v2"
        assert dumped["languages"] == ["fr"]
        assert dumped["vram_requirement_mb"] == 2048.0
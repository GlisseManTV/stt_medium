"""Tests pour les schémas Pydantic."""

import pytest
from src.stt.api.schemas import Segment, TranscriptionResponse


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
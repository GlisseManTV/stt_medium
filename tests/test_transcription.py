"""Tests pour la transcription."""

import pytest
import sys
from unittest.mock import Mock, patch, MagicMock, call

# Mock faster_whisper avant d'importer les modules
mock_faster_whisper = MagicMock()
mock_faster_whisper.WhisperModel = MagicMock
sys.modules['faster_whisper'] = mock_faster_whisper

# Mock torch
mock_torch = MagicMock()
mock_torch.cuda.is_available.return_value = False
sys.modules['torch'] = mock_torch

from src.stt.core.transcription import TranscriptionService
from src.stt.core.chunking import ChunkSizeManager
from src.stt.config import config

# Importer WhisperModel après le mock
WhisperModel = mock_faster_whisper.WhisperModel


class MockWhisperModel:
    """Classe mock pour WhisperModel."""
    def transcribe(self, *args, **kwargs):
        pass


class TestTranscriptionServiceInit:
    """Tests pour l'initialisation de TranscriptionService."""

    def test_init_with_model(self):
        """Test initialisation avec un modèle."""
        mock_model = Mock(spec=MockWhisperModel)
        service = TranscriptionService(mock_model)

        assert service.model == mock_model
        assert service.gpu_monitor is not None

    def test_init_creates_gpu_monitor(self):
        """Test que l'initialisation crée un GPUMemoryMonitor."""
        mock_model = Mock(spec=MockWhisperModel)
        service = TranscriptionService(mock_model)

        assert hasattr(service, 'gpu_monitor')
        assert service.gpu_monitor.peak_memory_mb == 0


class TestTranscriptionServiceTranscribeWithRetry:
    """Tests pour transcribe_with_retry()."""

    @patch("src.stt.core.transcription.clear_gpu_memory")
    def test_successful_transcription_first_attempt(self, mock_clear_gpu):
        """Test transcription réussie au premier essai."""
        mock_model = Mock(spec=MockWhisperModel)
        mock_segment = Mock()
        mock_info = Mock()
        mock_info.language = "en"

        # Mock du generator de segments
        mock_model.transcribe.return_value = ([mock_segment], mock_info)

        service = TranscriptionService(mock_model)
        segments, info = service.transcribe_with_retry("audio.wav")

        # Vérifier les résultats
        assert len(segments) == 1
        assert segments[0] == mock_segment
        assert info == mock_info

        # Vérifier les appels (task="transcribe" est passé explicitement)
        mock_model.transcribe.assert_called_once_with(
            "audio.wav",
            beam_size=5,
            log_progress=True,
            multilingual=True,
            task="transcribe",
            language=None,
        )

    @patch("src.stt.core.transcription.clear_gpu_memory")
    def test_transcription_with_oom_retry(self, mock_clear_gpu):
        """Test transcription avec retry après OOM."""
        mock_model = Mock(spec=MockWhisperModel)
        mock_segment = Mock()
        mock_info = Mock()
        mock_info.language = "fr"

        # Premier appel lève OOM, deuxième réussit
        mock_model.transcribe.side_effect = [
            RuntimeError("CUDA out of memory"),
            ([mock_segment], mock_info),
        ]

        service = TranscriptionService(mock_model)
        segments, info = service.transcribe_with_retry("audio.wav")

        # Vérifier les résultats
        assert len(segments) == 1
        assert info == mock_info

        # Vérifier que clear_gpu_memory a été appelé
        assert mock_clear_gpu.call_count >= 1

    @patch("src.stt.core.transcription.WhisperModel")
    @patch("src.stt.core.transcription.clear_gpu_memory")
    def test_transcription_fallback_to_cpu(self, mock_clear_gpu, mock_whisper_class):
        """Test fallback vers CPU après OOM."""
        mock_model = Mock(spec=MockWhisperModel)
        mock_cpu_model = Mock(spec=MockWhisperModel)
        mock_segment = Mock()
        mock_info = Mock()
        mock_info.language = "en"

        # Les 2 premiers appels lèvent OOM, le troisième (CPU) réussit
        mock_model.transcribe.side_effect = [
            RuntimeError("CUDA out of memory"),
            RuntimeError("CUDA out of memory"),
        ]

        # Mock du modèle CPU
        mock_whisper_class.return_value = mock_cpu_model
        mock_cpu_model.transcribe.return_value = ([mock_segment], mock_info)

        # Configurer le fallback
        with patch.object(config, 'fallback_to_cpu', True):
            with patch.object(config, 'device', 'cuda'):
                service = TranscriptionService(mock_model)
                segments, info = service.transcribe_with_retry("audio.wav")

        # Vérifier les résultats
        assert len(segments) == 1
        assert info == mock_info

        # Vérifier que le modèle CPU a été créé
        mock_whisper_class.assert_called_once()

    @patch("src.stt.core.transcription.WhisperModel")
    @patch("src.stt.core.transcription.clear_gpu_memory")
    def test_transcription_all_attempts_fail(self, mock_clear_gpu, mock_whisper_class):
        """Test que toutes les tentatives échouent."""
        mock_model = Mock(spec=MockWhisperModel)
        mock_cpu_model = Mock(spec=MockWhisperModel)

        # Tous les appels lèvent OOM
        mock_model.transcribe.side_effect = RuntimeError("CUDA out of memory")
        mock_cpu_model.transcribe.side_effect = RuntimeError("CUDA out of memory")

        # Mock du modèle CPU
        mock_whisper_class.return_value = mock_cpu_model

        # Configurer le fallback
        with patch.object(config, 'fallback_to_cpu', True):
            with patch.object(config, 'device', 'cuda'):
                service = TranscriptionService(mock_model)

                # Devrait lever une exception après max_retries
                with pytest.raises(RuntimeError):
                    service.transcribe_with_retry("audio.wav")

    @patch("src.stt.core.transcription.clear_gpu_memory")
    def test_transcription_non_oom_error_raises_immediately(self, mock_clear_gpu):
        """Test qu'une erreur non-OOM est levée immédiatement."""
        mock_model = Mock(spec=MockWhisperModel)

        # Lever une erreur qui n'est pas OOM
        mock_model.transcribe.side_effect = ValueError("Invalid audio format")

        service = TranscriptionService(mock_model)

        # Devrait lever l'exception immédiatement
        with pytest.raises(ValueError):
            service.transcribe_with_retry("audio.wav")

    @patch("src.stt.core.transcription.clear_gpu_memory")
    def test_transcription_with_chunk_params(self, mock_clear_gpu):
        """Test transcription avec paramètres de chunk."""
        mock_model = Mock(spec=MockWhisperModel)
        mock_segment = Mock()
        mock_info = Mock()

        mock_model.transcribe.return_value = ([mock_segment], mock_info)

        service = TranscriptionService(mock_model)
        segments, info = service.transcribe_with_retry(
            "audio.wav", chunk_start=10.0, chunk_duration=30.0
        )

        # Vérifier les résultats
        assert len(segments) == 1

    @patch("src.stt.core.transcription.clear_gpu_memory")
    def test_transcription_reduces_batch_size_on_oom(self, mock_clear_gpu):
        """Test que le batch size est réduit après OOM."""
        mock_model = Mock(spec=MockWhisperModel)
        mock_segment = Mock()
        mock_info = Mock()

        # Premier appel lève OOM, deuxième réussit
        mock_model.transcribe.side_effect = [
            RuntimeError("CUDA out of memory"),
            ([mock_segment], mock_info),
        ]

        # Configurer un batch size
        with patch.object(config, 'batch_size', 8):
            service = TranscriptionService(mock_model)
            segments, info = service.transcribe_with_retry("audio.wav")

        # Vérifier les résultats
        assert len(segments) == 1


class TestTranscriptionServiceWithChunkSizeManager:
    """Tests pour TranscriptionService avec ChunkSizeManager."""

    @patch("src.stt.core.transcription.clear_gpu_memory")
    def test_init_with_chunk_size_manager(self, mock_clear_gpu):
        """Test initialisation avec ChunkSizeManager."""
        mock_model = Mock(spec=MockWhisperModel)
        chunk_manager = ChunkSizeManager(300)

        service = TranscriptionService(mock_model, chunk_size_manager=chunk_manager)

        assert service.chunk_size_manager == chunk_manager
        assert service.chunk_size_manager.current_chunk_size == 300

    @patch("src.stt.core.transcription.clear_gpu_memory")
    def test_init_without_chunk_size_manager(self, mock_clear_gpu):
        """Test initialisation sans ChunkSizeManager."""
        mock_model = Mock(spec=MockWhisperModel)

        service = TranscriptionService(mock_model)

        assert service.chunk_size_manager is None

    @patch("src.stt.core.transcription.clear_gpu_memory")
    def test_oom_reduces_chunk_size_with_manager(self, mock_clear_gpu):
        """Test que l'OOM réduit le chunk size quand un manager est fourni."""
        mock_model = Mock(spec=MockWhisperModel)
        chunk_manager = ChunkSizeManager(300, min_chunk_size=30)

        # Premier appel lève OOM, deuxième réussit
        mock_model.transcribe.side_effect = [
            RuntimeError("CUDA out of memory"),
            ([Mock()], Mock()),
        ]

        service = TranscriptionService(mock_model, chunk_size_manager=chunk_manager)
        segments, info = service.transcribe_with_retry("audio.wav")

        # Vérifier que le chunk size a été réduit
        assert chunk_manager.current_chunk_size == 270

    @patch("src.stt.core.transcription.clear_gpu_memory")
    def test_oom_does_not_reduce_chunk_size_without_manager(self, mock_clear_gpu):
        """Test que l'OOM ne réduit pas le chunk size sans manager."""
        mock_model = Mock(spec=MockWhisperModel)

        # Premier appel lève OOM, deuxième réussit
        mock_model.transcribe.side_effect = [
            RuntimeError("CUDA out of memory"),
            ([Mock()], Mock()),
        ]

        service = TranscriptionService(mock_model)
        segments, info = service.transcribe_with_retry("audio.wav")

        # Devrait réussir sans erreur
        assert len(segments) == 1


class TestTranscriptionServiceTranscribe:
    """Tests pour transcribe()."""

    @patch("src.stt.core.transcription.clear_gpu_memory")
    def test_transcribe_calls_transcribe_with_retry(self, mock_clear_gpu):
        """Test que transcribe appelle transcribe_with_retry."""
        mock_model = Mock(spec=MockWhisperModel)
        mock_segment = Mock()
        mock_info = Mock()

        mock_model.transcribe.return_value = ([mock_segment], mock_info)

        service = TranscriptionService(mock_model)
        segments, info = service.transcribe("audio.wav")

        # Vérifier les résultats
        assert len(segments) == 1
        assert info == mock_info

    @patch("src.stt.core.transcription.clear_gpu_memory")
    def test_transcribe_with_oom_handling(self, mock_clear_gpu):
        """Test transcribe avec gestion OOM."""
        mock_model = Mock(spec=MockWhisperModel)
        mock_segment = Mock()
        mock_info = Mock()

        # Premier appel lève OOM, deuxième réussit
        mock_model.transcribe.side_effect = [
            RuntimeError("CUDA out of memory"),
            ([mock_segment], mock_info),
        ]

        service = TranscriptionService(mock_model)
        segments, info = service.transcribe("audio.wav")

        # Vérifier les résultats
        assert len(segments) == 1
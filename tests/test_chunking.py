"""Tests pour le chunking."""

import pytest
import sys
from unittest.mock import Mock, patch, MagicMock, call
import os
import tempfile

# Mock torch avant d'importer les modules
mock_torch = MagicMock()
mock_torch.cuda.is_available.return_value = False
sys.modules['torch'] = mock_torch

# Mock faster_whisper
mock_faster_whisper = MagicMock()
mock_faster_whisper.WhisperModel = MagicMock
sys.modules['faster_whisper'] = mock_faster_whisper

from src.stt.core.chunking import AudioChunker, ChunkSizeManager
from src.stt.core.transcription import TranscriptionService


class TestChunkSizeManager:
    """Tests pour ChunkSizeManager."""

    def test_init_with_defaults(self):
        """Test initialisation avec valeurs par défaut."""
        manager = ChunkSizeManager(300)

        assert manager.current_chunk_size == 300
        assert manager.min_chunk_size == 30
        assert manager.reduction_step == 30

    def test_init_with_custom_values(self):
        """Test initialisation avec valeurs personnalisées."""
        manager = ChunkSizeManager(120, min_chunk_size=20, reduction_step=15)

        assert manager.current_chunk_size == 120
        assert manager.min_chunk_size == 20
        assert manager.reduction_step == 15

    def test_reduce_on_oom(self):
        """Test réduction en cas d'OOM."""
        manager = ChunkSizeManager(300)

        new_size = manager.reduce_on_oom()

        assert new_size == 270
        assert manager.current_chunk_size == 270

    def test_reduce_on_oom_multiple_times(self):
        """Test réduction multiple en cas d'OOM."""
        manager = ChunkSizeManager(300)

        manager.reduce_on_oom()  # 300 -> 270
        manager.reduce_on_oom()  # 270 -> 240
        new_size = manager.reduce_on_oom()  # 240 -> 210

        assert new_size == 210
        assert manager.current_chunk_size == 210

    def test_reduce_on_oom_at_minimum(self):
        """Test réduction à la taille minimum."""
        manager = ChunkSizeManager(60, min_chunk_size=30)

        manager.reduce_on_oom()  # 60 -> 30
        new_size = manager.reduce_on_oom()  # Should stay at 30

        assert new_size == 30
        assert manager.current_chunk_size == 30

    def test_can_reduce_true(self):
        """Test can_reduce quand on peut encore réduire."""
        manager = ChunkSizeManager(300, min_chunk_size=30)

        assert manager.can_reduce() == True

    def test_can_reduce_false_at_minimum(self):
        """Test can_reduce quand on est au minimum."""
        manager = ChunkSizeManager(30, min_chunk_size=30)

        assert manager.can_reduce() == False

    def test_can_reduce_false_after_reduction_to_minimum(self):
        """Test can_reduce après réduction jusqu'au minimum."""
        manager = ChunkSizeManager(60, min_chunk_size=30)

        manager.reduce_on_oom()  # 60 -> 30

        assert manager.can_reduce() == False


class TestAudioChunkerInit:
    """Tests pour l'initialisation d'AudioChunker."""

    def test_init_with_defaults(self):
        """Test initialisation avec valeurs par défaut."""
        chunker = AudioChunker()

        # Les valeurs par défaut viennent de config
        assert chunker.chunk_duration > 0
        assert chunker.overlap >= 0

    def test_init_with_custom_values(self):
        """Test initialisation avec valeurs personnalisées."""
        chunker = AudioChunker(chunk_duration=120, overlap=5)

        assert chunker.chunk_duration == 120
        assert chunker.overlap == 5

    def test_init_with_none_values(self):
        """Test initialisation avec None (utilise les defaults)."""
        chunker = AudioChunker(chunk_duration=None, overlap=None)

        # Devrait utiliser les valeurs de config
        assert chunker.chunk_duration > 0
        assert chunker.overlap >= 0


class TestAudioChunkerSplitAudio:
    """Tests pour split_audio()."""

    @patch("src.stt.core.chunking.split_audio_chunk")
    def test_split_audio_calls_function(self, mock_split):
        """Test que split_audio appelle split_audio_chunk."""
        chunker = AudioChunker()

        chunker.split_audio("input.wav", 10.0, 30.0, "output.wav")

        mock_split.assert_called_once_with("input.wav", 10.0, 30.0, "output.wav")

    @patch("src.stt.core.chunking.split_audio_chunk")
    def test_split_audio_with_different_params(self, mock_split):
        """Test split_audio avec différents paramètres."""
        chunker = AudioChunker()

        chunker.split_audio("test.mp3", 0.0, 60.0, "chunk_0.wav")

        mock_split.assert_called_once_with("test.mp3", 0.0, 60.0, "chunk_0.wav")


class TestAudioChunkerTranscribeChunked:
    """Tests pour transcribe_chunked()."""

    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists", return_value=True)
    @patch("src.stt.core.chunking.AudioChunker.split_audio")
    def test_transcribe_chunked_single_chunk(
        self, mock_split, mock_exists, mock_remove, mock_clear_gpu
    ):
        """Test transcription avec un seul chunk."""
        chunker = AudioChunker(chunk_duration=300, overlap=2)

        # Mock du service de transcription
        mock_service = Mock(spec=TranscriptionService)
        mock_segment = Mock()
        mock_segment.start = 0.0
        mock_segment.end = 5.0
        mock_info = Mock()
        mock_info.language = "en"

        mock_service.transcribe_with_retry.return_value = ([mock_segment], mock_info)

        # Tester avec une durée totale de 100s (un seul chunk)
        segments, info = chunker.transcribe_chunked(
            mock_service, "audio.wav", total_duration=100.0
        )

        # Vérifier les appels
        assert mock_split.call_count == 1
        mock_service.transcribe_with_retry.assert_called_once()
        mock_clear_gpu.assert_called()

        # Vérifier les résultats
        assert len(segments) == 1
        assert info.duration == 100.0
        assert info.language == "en"

    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists", return_value=True)
    @patch("src.stt.core.chunking.AudioChunker.split_audio")
    def test_transcribe_chunked_multiple_chunks(
        self, mock_split, mock_exists, mock_remove, mock_clear_gpu
    ):
        """Test transcription avec plusieurs chunks."""
        chunker = AudioChunker(chunk_duration=60, overlap=2)

        # Mock du service de transcription
        mock_service = Mock(spec=TranscriptionService)
        mock_segment = Mock()
        mock_segment.start = 0.0
        mock_segment.end = 5.0
        mock_info = Mock()
        mock_info.language = "fr"

        mock_service.transcribe_with_retry.return_value = ([mock_segment], mock_info)

        # Tester avec une durée totale de 150s (3 chunks de 60s)
        segments, info = chunker.transcribe_chunked(
            mock_service, "audio.wav", total_duration=150.0
        )

        # Vérifier les appels (3 chunks)
        assert mock_split.call_count == 3
        assert mock_service.transcribe_with_retry.call_count == 3
        assert mock_clear_gpu.call_count == 3

        # Vérifier les résultats
        assert len(segments) == 3
        assert info.duration == 150.0
        assert info.language == "fr"

    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists")
    @patch("src.stt.core.chunking.AudioChunker.split_audio")
    def test_transcribe_chunked_with_overlap(
        self, mock_split, mock_exists, mock_remove, mock_clear_gpu
    ):
        """Test que l'overlap est correctement appliqué."""
        mock_exists.return_value = True
        chunker = AudioChunker(chunk_duration=60, overlap=5)

        # Mock du service de transcription
        mock_service = Mock(spec=TranscriptionService)
        mock_segment = Mock()
        mock_segment.start = 0.0
        mock_segment.end = 5.0
        mock_info = Mock()
        mock_info.language = "en"

        mock_service.transcribe_with_retry.return_value = ([mock_segment], mock_info)

        # Tester avec 2 chunks
        segments, info = chunker.transcribe_chunked(
            mock_service, "audio.wav", total_duration=100.0
        )

        # Vérifier les appels de split_audio avec overlap
        calls = mock_split.call_args_list

        # Premier chunk: pas d'overlap
        assert calls[0][0][1] == 0.0  # start_sec
        assert calls[0][0][2] == 60.0  # duration_sec

        # Deuxième chunk: avec overlap
        # chunk_start = 60, remaining = 100 - 60 = 40
        # current_chunk_duration = min(60, 40) = 40
        # chunk_start_with_overlap = max(0, 60 - 5) = 55
        # current_chunk_duration += 5 = 45
        assert calls[1][0][1] == 55.0  # start_sec (60 - 5 overlap)
        assert calls[1][0][2] == 45.0  # duration_sec (40 remaining + 5 overlap)

    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists", return_value=True)
    @patch("src.stt.core.chunking.AudioChunker.split_audio")
    def test_transcribe_chunked_first_chunk_fails(
        self, mock_split, mock_exists, mock_remove, mock_clear_gpu
    ):
        """Test que la transcription échoue si le premier chunk échoue."""
        chunker = AudioChunker(chunk_duration=60, overlap=2)

        # Mock du service qui lève une exception
        mock_service = Mock(spec=TranscriptionService)
        mock_service.transcribe_with_retry.side_effect = RuntimeError("OOM")

        # Devrait lever l'exception
        with pytest.raises(RuntimeError):
            chunker.transcribe_chunked(mock_service, "audio.wav", total_duration=100.0)

    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists", return_value=True)
    @patch("src.stt.core.chunking.AudioChunker.split_audio")
    def test_transcribe_chunked_subsequent_chunk_fails(
        self, mock_split, mock_exists, mock_remove, mock_clear_gpu
    ):
        """Test que la transcription continue si un chunk ultérieur échoue."""
        chunker = AudioChunker(chunk_duration=60, overlap=2)

        # Mock du service qui réussit le premier chunk mais échoue le second
        mock_service = Mock(spec=TranscriptionService)
        mock_segment = Mock()
        mock_segment.start = 0.0
        mock_segment.end = 5.0
        mock_info = Mock()
        mock_info.language = "en"

        # Premier appel réussit, second échoue
        mock_service.transcribe_with_retry.side_effect = [
            ([mock_segment], mock_info),
            RuntimeError("OOM"),
        ]

        # Ne devrait pas lever d'exception
        segments, info = chunker.transcribe_chunked(
            mock_service, "audio.wav", total_duration=150.0
        )

        # Devrait avoir au moins les segments du premier chunk
        assert len(segments) >= 1

    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists")
    @patch("src.stt.core.chunking.AudioChunker.split_audio")
    def test_transcribe_chunked_segment_timestamps_adjusted(
        self, mock_split, mock_exists, mock_remove, mock_clear_gpu
    ):
        """Test que les timestamps des segments sont ajustés selon le chunk."""
        mock_exists.return_value = True
        chunker = AudioChunker(chunk_duration=60, overlap=0)

        # Mock du service de transcription
        mock_service = Mock(spec=TranscriptionService)

        # Créer des segments différents pour chaque chunk
        mock_segment1 = Mock()
        mock_segment1.start = 0.0
        mock_segment1.end = 5.0

        mock_segment2 = Mock()
        mock_segment2.start = 0.0
        mock_segment2.end = 5.0

        mock_info = Mock()
        mock_info.language = "en"

        # Retourner des segments différents pour chaque chunk
        mock_service.transcribe_with_retry.side_effect = [
            ([mock_segment1], mock_info),
            ([mock_segment2], mock_info),
        ]

        # Tester avec 2 chunks
        segments, info = chunker.transcribe_chunked(
            mock_service, "audio.wav", total_duration=120.0
        )

        # Le premier segment devrait avoir start=0, end=5
        # Le deuxième segment devrait avoir start=60, end=65
        # Note: avec overlap=0, le deuxième chunk commence à 60
        assert len(segments) == 2
        assert segments[0].start == 0.0
        assert segments[0].end == 5.0
        assert segments[1].start == 60.0
        assert segments[1].end == 65.0
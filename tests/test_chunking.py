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

from src.stt.core.chunking import AudioChunker, ChunkSizeManager, BatchSizeManager, Chunk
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


class TestBatchSizeManager:
    """Tests pour BatchSizeManager."""

    def test_init_with_defaults(self):
        """Test initialisation avec valeurs par défaut."""
        manager = BatchSizeManager()

        assert manager.min_batch_size == 1
        assert manager.max_batch_size == 4
        assert manager.current_batch_size == 4

    def test_init_with_custom_values(self):
        """Test initialisation avec valeurs personnalisées."""
        manager = BatchSizeManager(min_batch_size=2, max_batch_size=8)

        assert manager.min_batch_size == 2
        assert manager.max_batch_size == 8
        assert manager.current_batch_size == 8

    def test_calculate_batch_size_high_vram(self):
        """Test calcul du batch size avec beaucoup de VRAM."""
        manager = BatchSizeManager()

        # Avec 10 GB de VRAM, devrait permettre un batch size maximal
        batch_size = manager.calculate_batch_size(10.0)

        assert batch_size == 4  # max_batch_size

    def test_calculate_batch_size_low_vram(self):
        """Test calcul du batch size avec peu de VRAM."""
        manager = BatchSizeManager()

        # Avec 1.5 GB de VRAM (0.5 GB réservé pour le modèle), 
        # devrait permettre un batch size de 2
        batch_size = manager.calculate_batch_size(1.5)

        assert batch_size == 1  # min_batch_size car 0.5 GB / 0.5 GB = 1

    def test_calculate_batch_size_medium_vram(self):
        """Test calcul du batch size avec VRAM moyenne."""
        manager = BatchSizeManager()

        # Avec 3 GB de VRAM (2 GB utilisables), devrait permettre un batch size de 4
        batch_size = manager.calculate_batch_size(3.0)

        assert batch_size == 4  # (3.0 - 1.0) / 0.5 = 4

    def test_reduce_on_oom(self):
        """Test réduction en cas d'OOM."""
        manager = BatchSizeManager()

        new_size = manager.reduce_on_oom()

        assert new_size == 3
        assert manager.current_batch_size == 3

    def test_reduce_on_oom_multiple_times(self):
        """Test réduction multiple en cas d'OOM."""
        manager = BatchSizeManager()

        manager.reduce_on_oom()  # 4 -> 3
        manager.reduce_on_oom()  # 3 -> 2
        new_size = manager.reduce_on_oom()  # 2 -> 1

        assert new_size == 1
        assert manager.current_batch_size == 1

    def test_reduce_on_oom_at_minimum(self):
        """Test réduction à la taille minimum."""
        manager = BatchSizeManager(min_batch_size=2)

        manager.reduce_on_oom()  # 4 -> 3
        manager.reduce_on_oom()  # 3 -> 2
        new_size = manager.reduce_on_oom()  # Should stay at 2

        assert new_size == 2
        assert manager.current_batch_size == 2

    def test_can_reduce_true(self):
        """Test can_reduce quand on peut encore réduire."""
        manager = BatchSizeManager()

        assert manager.can_reduce() == True

    def test_can_reduce_false_at_minimum(self):
        """Test can_reduce quand on est au minimum."""
        manager = BatchSizeManager(min_batch_size=1)
        manager.current_batch_size = 1

        assert manager.can_reduce() == False


class TestAudioChunkerInit:
    """Tests pour l'initialisation d'AudioChunker."""

    def test_init_with_defaults(self):
        """Test initialisation avec valeurs par défaut."""
        chunker = AudioChunker()

        # Les valeurs par défaut viennent de config
        assert chunker.chunk_duration > 0
        assert chunker.overlap >= 0
        assert chunker.batch_size_manager is not None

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

    @patch("src.stt.core.chunking.get_gpu_vram_gb", return_value=8.0)
    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists", return_value=True)
    @patch("src.stt.core.chunking.AudioChunker.split_audio")
    def test_transcribe_chunked_single_chunk(
        self, mock_split, mock_exists, mock_remove, mock_clear_gpu, mock_vram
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

    @patch("src.stt.core.chunking.get_gpu_vram_gb", return_value=8.0)
    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists", return_value=True)
    @patch("src.stt.core.chunking.AudioChunker.split_audio")
    def test_transcribe_chunked_multiple_chunks(
        self, mock_split, mock_exists, mock_remove, mock_clear_gpu, mock_vram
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
        assert mock_clear_gpu.call_count >= 1

        # Vérifier les résultats
        assert len(segments) == 3
        assert info.duration == 150.0
        assert info.language == "fr"

    @patch("src.stt.core.chunking.get_gpu_vram_gb", return_value=8.0)
    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists")
    @patch("src.stt.core.chunking.AudioChunker.split_audio")
    def test_transcribe_chunked_with_overlap(
        self, mock_split, mock_exists, mock_remove, mock_clear_gpu, mock_vram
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

    @patch("src.stt.core.chunking.get_gpu_vram_gb", return_value=8.0)
    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists", return_value=True)
    @patch("src.stt.core.chunking.AudioChunker.split_audio")
    def test_transcribe_chunked_first_chunk_fails(
        self, mock_split, mock_exists, mock_remove, mock_clear_gpu, mock_vram
    ):
        """Test que la transcription continue même si le premier chunk échoue (avec batch processing)."""
        chunker = AudioChunker(chunk_duration=60, overlap=2)

        # Mock du service qui lève une exception
        mock_service = Mock(spec=TranscriptionService)
        mock_service.transcribe_with_retry.side_effect = RuntimeError("OOM")

        # Avec le batch processing, l'exception est gérée et la transcription continue
        # avec un batch size réduit. Le test vérifie que la méthode ne lève pas d'exception
        # et retourne des résultats (même vides).
        segments, info = chunker.transcribe_chunked(
            mock_service, "audio.wav", total_duration=100.0
        )

        # Vérifier que le batch size a été réduit après l'OOM
        assert chunker.batch_size_manager.current_batch_size < 4

    @patch("src.stt.core.chunking.get_gpu_vram_gb", return_value=8.0)
    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists", return_value=True)
    @patch("src.stt.core.chunking.AudioChunker.split_audio")
    def test_transcribe_chunked_subsequent_chunk_fails(
        self, mock_split, mock_exists, mock_remove, mock_clear_gpu, mock_vram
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

    @patch("src.stt.core.chunking.get_gpu_vram_gb", return_value=8.0)
    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists")
    @patch("src.stt.core.chunking.AudioChunker.split_audio")
    def test_transcribe_chunked_segment_timestamps_adjusted(
        self, mock_split, mock_exists, mock_remove, mock_clear_gpu, mock_vram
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

    @patch("src.stt.core.chunking.get_gpu_vram_gb", return_value=8.0)
    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists", return_value=True)
    @patch("src.stt.core.chunking.AudioChunker.split_audio")
    def test_transcribe_chunked_with_reserved_vram(
        self, mock_split, mock_exists, mock_remove, mock_clear_gpu, mock_vram
    ):
        """Test que reserved_vram_gb réduit le batch size utilisé."""
        chunker = AudioChunker(chunk_duration=30, overlap=0)

        mock_service = Mock(spec=TranscriptionService)
        mock_segment = Mock()
        mock_segment.start = 0.0
        mock_segment.end = 5.0
        mock_info = Mock()
        mock_info.language = "en"
        mock_service.transcribe_with_retry.return_value = ([mock_segment], mock_info)

        # Spy sur calculate_batch_size pour vérifier la VRAM effective transmise.
        with patch.object(
            chunker.batch_size_manager,
            "calculate_batch_size",
            wraps=chunker.batch_size_manager.calculate_batch_size,
        ) as mock_calc:
            # 8 GB libres - 2.5 GB réservés (XTTS) => 5.5 GB effective
            # usable = 5.5 - 1.0 = 4.5 GB => batch = min(4, int(4.5/0.5)) = 4
            chunker.transcribe_chunked(
                mock_service,
                "audio.wav",
                total_duration=60.0,
                reserved_vram_gb=2.5,
            )

        mock_calc.assert_called_once()
        (effective_vram,), _kwargs = mock_calc.call_args
        assert abs(effective_vram - 5.5) < 1e-9

    @patch("src.stt.core.chunking.get_gpu_vram_gb", return_value=8.0)
    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists", return_value=True)
    @patch("src.stt.core.chunking.AudioChunker.split_audio")
    def test_transcribe_chunked_reserved_vram_reduces_batch_size(
        self, mock_split, mock_exists, mock_remove, mock_clear_gpu, mock_vram
    ):
        """Test qu'une forte réservation VRAM réduit le batch size calculé."""
        chunker = AudioChunker(chunk_duration=30, overlap=0)

        mock_service = Mock(spec=TranscriptionService)
        mock_segment = Mock()
        mock_segment.start = 0.0
        mock_segment.end = 5.0
        mock_info = Mock()
        mock_info.language = "en"
        mock_service.transcribe_with_retry.return_value = ([mock_segment], mock_info)

        with patch.object(
            chunker.batch_size_manager,
            "calculate_batch_size",
            return_value=1,
        ) as mock_calc:
            chunker.transcribe_chunked(
                mock_service,
                "audio.wav",
                total_duration=120.0,
                reserved_vram_gb=8.0,  # réservation supérieure à la VRAM libre
            )

        # VRAM effective bornée à 0 (jamais négative)
        (effective_vram,), _kwargs = mock_calc.call_args
        assert effective_vram == 0.0

    @patch("src.stt.core.chunking.get_gpu_vram_gb", return_value=8.0)
    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists", return_value=True)
    @patch("src.stt.core.chunking.AudioChunker.split_audio")
    def test_transcribe_chunked_without_reserved_vram_is_backward_compatible(
        self, mock_split, mock_exists, mock_remove, mock_clear_gpu, mock_vram
    ):
        """Test que sans reserved_vram_gb, la VRAM effective = VRAM libre (mode swap)."""
        chunker = AudioChunker(chunk_duration=60, overlap=0)

        mock_service = Mock(spec=TranscriptionService)
        mock_segment = Mock()
        mock_segment.start = 0.0
        mock_segment.end = 5.0
        mock_info = Mock()
        mock_info.language = "en"
        mock_service.transcribe_with_retry.return_value = ([mock_segment], mock_info)

        with patch.object(
            chunker.batch_size_manager,
            "calculate_batch_size",
            wraps=chunker.batch_size_manager.calculate_batch_size,
        ) as mock_calc:
            chunker.transcribe_chunked(
                mock_service, "audio.wav", total_duration=100.0
            )

        (effective_vram,), _kwargs = mock_calc.call_args
        assert effective_vram == 8.0


class TestAudioChunkerTranscribeChunksParallel:
    """Tests pour transcribe_chunks_parallel()."""

    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists", return_value=True)
    def test_transcribe_chunks_parallel_single_chunk(
        self, mock_exists, mock_remove, mock_clear_gpu
    ):
        """Test transcription parallèle avec un seul chunk."""
        chunker = AudioChunker()

        # Mock du service de transcription
        mock_service = Mock(spec=TranscriptionService)
        mock_segment = Mock()
        mock_segment.start = 0.0
        mock_segment.end = 5.0
        mock_info = Mock()
        mock_info.language = "en"

        mock_service.transcribe_with_retry.return_value = ([mock_segment], mock_info)

        # Créer un chunk
        chunk = Chunk(index=0, start_time=0.0, duration=60.0, path="chunk_0.wav")

        # Tester la transcription parallèle
        segments, language, oom_by_chunk = chunker.transcribe_chunks_parallel(
            mock_service, [chunk], max_workers=1
        )

        # Vérifier les résultats
        assert len(segments) == 1
        assert language == "en"
        assert not oom_by_chunk
        mock_service.transcribe_with_retry.assert_called_once()

    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists", return_value=True)
    def test_transcribe_chunks_parallel_multiple_chunks(
        self, mock_exists, mock_remove, mock_clear_gpu
    ):
        """Test transcription parallèle avec plusieurs chunks."""
        chunker = AudioChunker()

        # Mock du service de transcription
        mock_service = Mock(spec=TranscriptionService)
        mock_segment = Mock()
        mock_segment.start = 0.0
        mock_segment.end = 5.0
        mock_info = Mock()
        mock_info.language = "fr"

        mock_service.transcribe_with_retry.return_value = ([mock_segment], mock_info)

        # Créer plusieurs chunks
        chunks = [
            Chunk(index=0, start_time=0.0, duration=60.0, path="chunk_0.wav"),
            Chunk(index=1, start_time=60.0, duration=60.0, path="chunk_1.wav"),
            Chunk(index=2, start_time=120.0, duration=60.0, path="chunk_2.wav"),
        ]

        # Tester la transcription parallèle
        segments, language, oom_by_chunk = chunker.transcribe_chunks_parallel(
            mock_service, chunks, max_workers=2
        )

        # Vérifier les résultats
        assert len(segments) == 3
        assert language == "fr"
        assert not oom_by_chunk
        assert mock_service.transcribe_with_retry.call_count == 3

    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists", return_value=True)
    def test_transcribe_chunks_parallel_with_oom(
        self, mock_exists, mock_remove, mock_clear_gpu
    ):
        """Test transcription parallèle avec gestion d'OOM."""
        chunker = AudioChunker()

        # Mock du service qui lève une exception OOM
        mock_service = Mock(spec=TranscriptionService)
        mock_service.transcribe_with_retry.side_effect = RuntimeError("CUDA out of memory")

        # Créer un chunk
        chunk = Chunk(index=0, start_time=0.0, duration=60.0, path="chunk_0.wav")

        # Tester la transcription parallèle
        segments, language, oom_by_chunk = chunker.transcribe_chunks_parallel(
            mock_service, [chunk], max_workers=1
        )

        # Vérifier que le batch size a été réduit et que l'OOM est remonté
        assert chunker.batch_size_manager.current_batch_size == 3
        assert len(segments) == 0  # Pas de segments en cas d'erreur
        assert 0 in oom_by_chunk

    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists", return_value=True)
    def test_transcribe_chunks_parallel_mixed_results(
        self, mock_exists, mock_remove, mock_clear_gpu
    ):
        """Test transcription parallèle avec résultats mixtes (succès et échecs)."""
        chunker = AudioChunker()

        # Mock du service avec résultats mixtes
        mock_service = Mock(spec=TranscriptionService)
        mock_segment = Mock()
        mock_segment.start = 0.0
        mock_segment.end = 5.0
        mock_info = Mock()
        mock_info.language = "en"

        # Premier chunk réussit, second échoue avec OOM
        mock_service.transcribe_with_retry.side_effect = [
            ([mock_segment], mock_info),
            RuntimeError("CUDA out of memory"),
        ]

        # Créer plusieurs chunks
        chunks = [
            Chunk(index=0, start_time=0.0, duration=60.0, path="chunk_0.wav"),
            Chunk(index=1, start_time=60.0, duration=60.0, path="chunk_1.wav"),
        ]

        # Tester la transcription parallèle
        segments, language, oom_by_chunk = chunker.transcribe_chunks_parallel(
            mock_service, chunks, max_workers=2
        )

        # Vérifier les résultats
        assert len(segments) == 1  # Seulement le premier chunk a réussi
        assert language == "en"
        assert chunker.batch_size_manager.current_batch_size == 3  # Batch size réduit après OOM
        assert 1 in oom_by_chunk  # Le chunk en OOM est remonté

"""Tests de la cascade OOM chunk-level et de la récupération du contexte CUDA.

Couvre :
- ChunkOOMError typée (transcription.py)
- Détection de contexte corrompu + reset (memory.py)
- Réduction du batch size relue entre les batches (chunking.py)
- Re-découpage de la région en cas d'OOM (chunking.py)
- Callback d'éviction appelé après épuisement de la réduction de chunk (chunking.py)
- make_evict_callback (routes.py) : actif en keep-both, None en swap
"""

import asyncio
import sys
from unittest.mock import Mock, patch, AsyncMock, MagicMock

import pytest

# Mock torch avant d'importer les modules (pas de GPU dans l'environnement de test)
mock_torch = MagicMock()
mock_torch.cuda.is_available.return_value = False
sys.modules['torch'] = mock_torch

# Mock faster_whisper
mock_faster_whisper = MagicMock()
mock_faster_whisper.WhisperModel = MagicMock
sys.modules['faster_whisper'] = mock_faster_whisper

from src.stt.core.chunking import AudioChunker, ChunkSizeManager, BatchSizeManager, Chunk
from src.stt.core.transcription import TranscriptionService, ChunkOOMError
from src.stt.core.memory import (
    is_cuda_context_corrupted,
    is_cuda_oom,
    reset_cuda_context,
)
from src.stt.config import config


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class MockWhisperModel:
    """Modèle Whisper factice pour les tests de transcription."""
    def transcribe(self, *args, **kwargs):
        pass


def _make_chunk(index, duration=60.0, start=None):
    return Chunk(
        index=index,
        start_time=start if start is not None else index * duration,
        duration=duration,
        path=f"chunk_{index}.wav",
    )


# ---------------------------------------------------------------------------
# ChunkOOMError
# ---------------------------------------------------------------------------

class TestChunkOOMError:
    """Tests de l'exception typée ChunkOOMError."""

    def test_is_runtime_error(self):
        """ChunkOOMError est un RuntimeError (compatibilité existante)."""
        error = ChunkOOMError("boom")
        assert isinstance(error, RuntimeError)

    def test_cause_preserved(self):
        """La cause d'origine est accessible via .cause."""
        cause = RuntimeError("CUDA out of memory")
        error = ChunkOOMError("échec", cause=cause)
        assert error.cause is cause

    def test_message(self):
        """Le message est conservé."""
        error = ChunkOOMError("All transcription attempts failed")
        assert "All transcription attempts failed" in str(error)


# ---------------------------------------------------------------------------
# Détection contexte corrompu / OOM (memory.py)
# ---------------------------------------------------------------------------

class TestCudaErrorDetection:
    """Tests des helpers de détection d'erreurs CUDA."""

    def test_is_cuda_oom_out_of_memory(self):
        assert is_cuda_oom(RuntimeError("CUDA out of memory")) is True

    def test_is_cuda_oom_runtimeerror_subclass(self):
        """is_cuda_oom détecte une sous-classe de RuntimeError (comme
        torch.cuda.OutOfMemoryError qui en est une dans torch >= 1.13)."""

        class FakeOutOfMemoryError(RuntimeError):
            """Équivalent de torch.cuda.OutOfMemoryError."""

        exc = FakeOutOfMemoryError("CUDA out of memory")
        assert is_cuda_oom(exc) is True

    def test_is_cuda_oom_other_error(self):
        assert is_cuda_oom(ValueError("bad input")) is False

    def test_is_cuda_oom_invalid_device(self):
        """cudaErrorInvalidDevice n'est PAS un OOM (contexte corrompu)."""
        assert is_cuda_oom(
            RuntimeError("parallel_for failed: cudaErrorInvalidDevice: invalid device ordinal")
        ) is False

    def test_is_cuda_context_corrupted_invalid_device(self):
        assert is_cuda_context_corrupted(
            RuntimeError("parallel_for failed: cudaErrorInvalidDevice: invalid device ordinal")
        ) is True

    def test_is_cuda_context_corrupted_cublas(self):
        assert is_cuda_context_corrupted(
            RuntimeError("CUBLAS_STATUS_INTERNAL_ERROR")
        ) is True

    def test_is_cuda_context_corrupted_plain_oom(self):
        """Un OOM simple n'est pas un contexte corrompu."""
        assert is_cuda_context_corrupted(RuntimeError("CUDA out of memory")) is False

    def test_reset_cuda_context_no_gpu(self):
        """reset_cuda_context ne lève pas sans GPU."""
        with patch("src.stt.core.memory.torch.cuda.is_available", return_value=False):
            reset_cuda_context()  # ne doit pas lever


# ---------------------------------------------------------------------------
# transcribe_with_retry : contexte corrompu + ChunkOOMError (transcription.py)
# ---------------------------------------------------------------------------

class TestTranscribeWithRetryCorruptedContext:
    """Tests de la récupération de contexte corrompu dans transcribe_with_retry."""

    @patch("src.stt.core.transcription.WhisperModel")
    @patch("src.stt.core.transcription.clear_gpu_memory")
    @patch("src.stt.core.transcription.reset_cuda_context")
    def test_corrupted_context_recreates_model(
        self, mock_reset, mock_clear, mock_whisper_class
    ):
        """Contexte corrompu → le modèle est recréé avant le retry."""
        mock_model = Mock(spec=MockWhisperModel)
        mock_new_model = Mock(spec=MockWhisperModel)
        mock_segment = Mock()
        mock_info = Mock()
        mock_info.language = "en"

        # 1er appel : contexte corrompu ; 2e appel (modèle recréé) : succès
        mock_model.transcribe.side_effect = RuntimeError(
            "parallel_for failed: cudaErrorInvalidDevice: invalid device ordinal"
        )
        mock_new_model.transcribe.return_value = ([mock_segment], mock_info)

        # WhisperModel recréé sur le contexte neuf
        mock_whisper_class.return_value = mock_new_model

        with patch.object(config, "fallback_to_cpu", False):
            service = TranscriptionService(mock_model)
            segments, info = service.transcribe_with_retry("audio.wav")

        assert len(segments) == 1
        mock_whisper_class.assert_called_once()
        mock_reset.assert_called()

    @patch("src.stt.core.transcription.WhisperModel")
    @patch("src.stt.core.transcription.clear_gpu_memory")
    @patch("src.stt.core.transcription.reset_cuda_context")
    def test_all_attempts_fail_raises_chunk_oom_error(
        self, mock_reset, mock_clear, mock_whisper_class
    ):
        """Échec GPU total (fallback CPU désactivé) → ChunkOOMError."""
        mock_model = Mock(spec=MockWhisperModel)
        mock_model.transcribe.side_effect = RuntimeError("CUDA out of memory")

        with patch.object(config, "fallback_to_cpu", False):
            service = TranscriptionService(mock_model)
            with pytest.raises(ChunkOOMError):
                service.transcribe_with_retry("audio.wav")

    @patch("src.stt.core.transcription.WhisperModel")
    @patch("src.stt.core.transcription.clear_gpu_memory")
    @patch("src.stt.core.transcription.reset_cuda_context")
    def test_recreate_model_failure_raises_chunk_oom_error(
        self, mock_reset, mock_clear, mock_whisper_class
    ):
        """BUG 1 : si la recréation du modèle échoue (contexte toujours
        corrompu), une ChunkOOMError typée est levée — jamais un
        AttributeError 'no attribute model'."""
        mock_model = Mock(spec=MockWhisperModel)
        mock_model.transcribe.side_effect = RuntimeError(
            "parallel_for failed: cudaErrorInvalidDevice: invalid device ordinal"
        )
        # La recréation du modèle échoue aussi (GPU toujours corrompu)
        mock_whisper_class.side_effect = RuntimeError("CUDA init failed")

        with patch.object(config, "fallback_to_cpu", False):
            service = TranscriptionService(mock_model)
            with pytest.raises(ChunkOOMError):
                service.transcribe_with_retry("audio.wav")

        # Le service ne doit pas rester sans attribut 'model'
        assert hasattr(service, "model")
        assert service.model is None

    @patch("src.stt.core.transcription.WhisperModel")
    @patch("src.stt.core.transcription.clear_gpu_memory")
    @patch("src.stt.core.transcription.reset_cuda_context")
    def test_recreate_model_twice_no_attribute_error(
        self, mock_reset, mock_clear, mock_whisper_class
    ):
        """BUG 1 : deux récursions de recréation (contexte corrompu deux
        fois de suite) ne doivent jamais lever
        "'TranscriptionService' object has no attribute 'model'".

        L'ancien code faisait ``del self.model`` : le 2e appel levait
        AttributeError avant même la recréation.
        """
        mock_model = Mock(spec=MockWhisperModel)
        # Erreur corrompue sur chaque tentative
        mock_model.transcribe.side_effect = RuntimeError(
            "parallel_for failed: cudaErrorInvalidDevice: invalid device ordinal"
        )
        # La 1re recréation réussit, la 2e échoue
        mock_new_model = Mock(spec=MockWhisperModel)
        mock_new_model.transcribe.side_effect = RuntimeError(
            "parallel_for failed: cudaErrorInvalidDevice: invalid device ordinal"
        )
        mock_whisper_class.side_effect = [mock_new_model, RuntimeError("GPU dead")]

        with patch.object(config, "fallback_to_cpu", False):
            service = TranscriptionService(mock_model)
            with pytest.raises(ChunkOOMError):
                service.transcribe_with_retry("audio.wav")

        assert hasattr(service, "model")
        # La recréation a bien été tentée 2 fois (1re réussie, 2e échouée)
        assert mock_whisper_class.call_count == 2

    @patch("src.stt.core.transcription.WhisperModel")
    @patch("src.stt.core.transcription.clear_gpu_memory")
    @patch("src.stt.core.transcription.reset_cuda_context")
    def test_cpu_fallback_after_gpu_failures(
        self, mock_reset, mock_clear, mock_whisper_class
    ):
        """Échecs GPU → fallback CPU (une tentative) si FALLBACK_TO_CPU=true."""
        mock_model = Mock(spec=MockWhisperModel)
        mock_cpu_model = Mock(spec=MockWhisperModel)
        mock_segment = Mock()
        mock_info = Mock()
        mock_info.language = "en"

        mock_model.transcribe.side_effect = RuntimeError("CUDA out of memory")
        mock_whisper_class.return_value = mock_cpu_model
        mock_cpu_model.transcribe.return_value = ([mock_segment], mock_info)

        with patch.object(config, "fallback_to_cpu", True):
            with patch.object(config, "device", "cuda"):
                service = TranscriptionService(mock_model)
                segments, info = service.transcribe_with_retry("audio.wav")

        assert len(segments) == 1
        # Le modèle CPU a été créé (WhisperModel(device="cpu"))
        cpu_calls = [
            call for call in mock_whisper_class.call_args_list
            if call.kwargs.get("device") == "cpu"
        ]
        assert len(cpu_calls) == 1


# ---------------------------------------------------------------------------
# transcribe_chunked : re-découpage + batch size relu (chunking.py)
# ---------------------------------------------------------------------------

class TestTranscribeChunkedCascade:
    """Tests de la cascade chunk-level dans transcribe_chunked."""

    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.get_gpu_vram_gb", return_value=8.0)
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists", return_value=True)
    @patch("src.stt.core.chunking.AudioChunker.split_audio")
    def test_batch_size_reduced_then_reused_next_batch(
        self, mock_split, mock_exists, mock_remove, mock_vram, mock_clear
    ):
        """Après un OOM, le batch size réduit est relu pour le batch suivant."""
        chunker = AudioChunker(chunk_duration=60, overlap=2)

        mock_service = Mock(spec=TranscriptionService)
        # Premier chunk échoue (OOM), les suivants réussissent
        mock_segment = Mock()
        mock_info = Mock()
        mock_info.language = "en"
        mock_service.transcribe_with_retry.side_effect = [
            RuntimeError("CUDA out of memory"),
            ([mock_segment], mock_info),
            ([mock_segment], mock_info),
            ([mock_segment], mock_info),
            ([mock_segment], mock_info),
            ([mock_segment], mock_info),
        ]

        segments, info = chunker.transcribe_chunked(
            mock_service, "audio.wav", total_duration=300.0
        )

        # Le batch size a été réduit par l'OOM du premier chunk
        assert chunker.batch_size_manager.current_batch_size < 4

    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.get_gpu_vram_gb", return_value=8.0)
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists", return_value=True)
    @patch("src.stt.core.chunking.AudioChunker.split_audio")
    def test_oom_triggers_resplit_with_smaller_chunks(
        self, mock_split, mock_exists, mock_remove, mock_vram, mock_clear
    ):
        """Un OOM sur un chunk de 300s déclenche un re-découpage plus petit."""
        chunker = AudioChunker(chunk_duration=300, overlap=2)
        # Force un chunk size de départ de 300s
        chunker.chunk_size_manager.current_chunk_size = 300

        mock_service = Mock(spec=TranscriptionService)
        mock_segment = Mock()
        mock_info = Mock()
        mock_info.language = "en"
        # Le premier chunk (300s) échoue en OOM ; les sous-chunks réussissent
        mock_service.transcribe_with_retry.side_effect = [
            RuntimeError("CUDA out of memory"),
            ([mock_segment], mock_info),  # sous-chunk 1
            ([mock_segment], mock_info),  # sous-chunk 2
            ([mock_segment], mock_info),  # sous-chunk 3
        ]

        segments, info = chunker.transcribe_chunked(
            mock_service, "audio.wav", total_duration=300.0
        )

        # Le chunk size a été réduit (300 → 270)
        assert chunker.chunk_size_manager.current_chunk_size == 270
        # Le re-découpage a créé des sous-chunks (split_audio appelé plusieurs fois)
        assert mock_split.call_count >= 2

    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.get_gpu_vram_gb", return_value=8.0)
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists", return_value=True)
    @patch("src.stt.core.chunking.AudioChunker.split_audio")
    def test_evict_callback_called_when_chunk_reduction_exhausted(
        self, mock_split, mock_exists, mock_remove, mock_vram, mock_clear
    ):
        """Quand le chunk size est au minimum et qu'un OOM persiste,
        le callback d'éviction est appelé."""
        chunker = AudioChunker(chunk_duration=30, overlap=2)
        # Chunk size déjà au minimum (30s) : la réduction est épuisée
        chunker.chunk_size_manager.current_chunk_size = 30

        mock_service = Mock(spec=TranscriptionService)
        mock_service.transcribe_with_retry.side_effect = RuntimeError(
            "CUDA out of memory"
        )

        evict_mock = Mock()

        segments, info = chunker.transcribe_chunked(
            mock_service,
            "audio.wav",
            total_duration=60.0,
            evict_callback=evict_mock,
        )

        # Le callback d'éviction a été appelé au moins une fois
        assert evict_mock.call_count >= 1

    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.get_gpu_vram_gb", return_value=8.0)
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists", return_value=True)
    @patch("src.stt.core.chunking.AudioChunker.split_audio")
    def test_no_evict_callback_in_swap_mode(
        self, mock_split, mock_exists, mock_remove, mock_vram, mock_clear
    ):
        """Sans callback (mode swap), l'OOM au minimum échoue proprement
        (aucune exception non gérée, segments vides)."""
        chunker = AudioChunker(chunk_duration=30, overlap=2)
        chunker.chunk_size_manager.current_chunk_size = 30

        mock_service = Mock(spec=TranscriptionService)
        mock_service.transcribe_with_retry.side_effect = RuntimeError(
            "CUDA out of memory"
        )

        segments, info = chunker.transcribe_chunked(
            mock_service, "audio.wav", total_duration=60.0
        )

        # Pas d'exception, segments vides (échec logged)
        assert segments == []


# ---------------------------------------------------------------------------
# make_evict_callback (routes.py)
# ---------------------------------------------------------------------------

class TestMakeEvictCallback:
    """Tests du helper make_evict_callback."""

    def test_returns_none_in_swap_mode(self):
        """Mode swap (keep_both=False) → callback None."""
        from src.stt.api.routes import make_evict_callback

        model_manager = Mock()
        model_manager.oom_eviction = True
        model_manager.keep_both = False

        loop = Mock()
        loop.is_running.return_value = True

        assert make_evict_callback(model_manager, loop) is None

    def test_returns_none_when_eviction_disabled(self):
        """Éviction désactivée → callback None."""
        from src.stt.api.routes import make_evict_callback

        model_manager = Mock()
        model_manager.oom_eviction = False
        model_manager.keep_both = True

        loop = Mock()
        loop.is_running.return_value = True

        assert make_evict_callback(model_manager, loop) is None


# ---------------------------------------------------------------------------
# BUG 2 : batch_size calculé == batch_size exécuté (chunking.py)
# ---------------------------------------------------------------------------

class TestBatchSizeConsistency:
    """calculate_batch_size doit mettre à jour current_batch_size (BUG 2).

    Symptôme prod : le log [Chunking] affichait Batch: 1 (calculé depuis la
    VRAM effective) mais le batch exécuté restait 4 (current_batch_size
    initial jamais mis à jour).
    """

    def test_calculate_updates_current_batch_size(self):
        """calculate_batch_size aligne current_batch_size sur la valeur calculée."""
        manager = BatchSizeManager()

        # 1.2 GB libres → 0.2 GB utilisables → batch 1 (min)
        batch = manager.calculate_batch_size(1.2)

        assert batch == 1
        assert manager.current_batch_size == 1

    def test_calculate_with_reserved_vram_batch_one(self):
        """VRAM effective 0 (réservation totale) → batch 1, pas 4."""
        manager = BatchSizeManager()

        # 8 GB libres - 8 GB réservés (XTTS) → effective 0 → batch 1
        effective = max(0.0, 8.0 - 8.0)
        batch = manager.calculate_batch_size(effective)

        assert batch == 1
        assert manager.current_batch_size == 1

    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.get_gpu_vram_gb", return_value=1.2)
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists", return_value=True)
    @patch("src.stt.core.chunking.AudioChunker.split_audio")
    def test_executed_batch_matches_calculated(
        self, mock_split, mock_exists, mock_remove, mock_vram, mock_clear
    ):
        """Le batch exécuté correspond au batch calculé/loggé (bug prod)."""
        chunker = AudioChunker(chunk_duration=30, overlap=2)

        mock_service = Mock(spec=TranscriptionService)
        mock_segment = Mock()
        mock_info = Mock()
        mock_info.language = "en"
        # 4 chunks (120s / 30s) — tous réussissent
        mock_service.transcribe_with_retry.return_value = ([mock_segment], mock_info)

        # 1.2 GB libres - 2.5 GB réservés → effective 0 → batch 1
        chunker.transcribe_chunked(
            mock_service,
            "audio.wav",
            total_duration=120.0,
            reserved_vram_gb=2.5,
        )

        # current_batch_size == 1 (calculé), donc 4 workers max par batch,
        # et surtout pas le 4 initial : le batch exécuté = batch calculé.
        assert chunker.batch_size_manager.current_batch_size == 1


# ---------------------------------------------------------------------------
# BUG 3 : éviction déclenchée quand le retry en OOM persiste (chunking.py)
# ---------------------------------------------------------------------------

class TestEvictionOnPersistentOom:
    """L'éviction doit être déclenchée quand le retry après réduction de
    chunk échoue en OOM (keep-both), et non pas la région déclarée perdue.
    """

    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.get_gpu_vram_gb", return_value=8.0)
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists", return_value=True)
    @patch("src.stt.core.chunking.AudioChunker.split_audio")
    def test_eviction_after_persistent_retry_oom(
        self, mock_split, mock_exists, mock_remove, mock_vram, mock_clear
    ):
        """OOM sur le batch → réduction chunk → retry en OOM → éviction
        déclenchée puis retry final réussi."""
        chunker = AudioChunker(chunk_duration=300, overlap=2)

        mock_service = Mock(spec=TranscriptionService)
        mock_segment = Mock()
        # segment.start/end sont ajustés (+chunk.start_time) dans
        # _transcribe_single_chunk : ils doivent être numériques.
        mock_segment.start = 0.0
        mock_segment.end = 5.0
        mock_info = Mock()
        mock_info.language = "en"

        # Scénario : chunk 0 OOM ; retry (sous-chunks) OOM à chaque fois ;
        # après éviction, le retry final réussit.
        calls = {"n": 0}

        def transcribe_side_effect(*args, **kwargs):
            calls["n"] += 1
            if calls["n"] <= 6:
                # 1er batch (2 chunks OOM), puis retries/sous-chunks OOM
                raise RuntimeError("CUDA out of memory")
            return ([mock_segment], mock_info)

        mock_service.transcribe_with_retry.side_effect = transcribe_side_effect

        evict_mock = Mock()

        segments, info = chunker.transcribe_chunked(
            mock_service,
            "audio.wav",
            total_duration=600.0,
            evict_callback=evict_mock,
        )

        # L'éviction a été déclenchée (le retry en OOM persistait)
        assert evict_mock.call_count >= 1
        # La région récupérée après éviction a été transcrite (segments présents)
        assert len(segments) >= 1

    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.get_gpu_vram_gb", return_value=8.0)
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists", return_value=True)
    @patch("src.stt.core.chunking.AudioChunker.split_audio")
    def test_eviction_not_called_when_retry_succeeds(
        self, mock_split, mock_exists, mock_remove, mock_vram, mock_clear
    ):
        """Si le retry après réduction chunk réussit, pas d'éviction."""
        chunker = AudioChunker(chunk_duration=300, overlap=2)

        mock_service = Mock(spec=TranscriptionService)
        mock_segment = Mock()
        mock_info = Mock()
        mock_info.language = "en"

        # Premier chunk OOM, retry (sous-chunks) réussit
        mock_service.transcribe_with_retry.side_effect = [
            RuntimeError("CUDA out of memory"),
            ([mock_segment], mock_info),  # sous-chunk 1
            ([mock_segment], mock_info),  # sous-chunk 2
            ([mock_segment], mock_info),
            ([mock_segment], mock_info),
            ([mock_segment], mock_info),
        ]

        evict_mock = Mock()

        chunker.transcribe_chunked(
            mock_service,
            "audio.wav",
            total_duration=600.0,
            evict_callback=evict_mock,
        )

        # Le retry a réussi → pas d'éviction (cascade la moins chère d'abord)
        assert evict_mock.call_count == 0

    def test_returns_none_when_no_manager(self):
        """Pas de ModelManager → callback None."""
        from src.stt.api.routes import make_evict_callback

        loop = Mock()
        loop.is_running.return_value = True

        assert make_evict_callback(None, loop) is None

    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.get_gpu_vram_gb", return_value=8.0)
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists", return_value=True)
    @patch("src.stt.core.chunking.AudioChunker.split_audio")
    def test_cpu_fallback_when_eviction_fails(
        self, mock_split, mock_exists, mock_remove, mock_vram, mock_clear
    ):
        """Éviction qui échoue (exception) → fallback CPU tenté, région récupérée."""
        chunker = AudioChunker(chunk_duration=30, overlap=2)
        chunker.chunk_size_manager.current_chunk_size = 30

        mock_service = Mock(spec=TranscriptionService)
        mock_segment = Mock()
        mock_segment.start = 0.0
        mock_segment.end = 5.0
        mock_info = Mock()
        mock_info.language = "fr"

        # Tous les passages GPU échouent en OOM
        mock_service.transcribe_with_retry.side_effect = ChunkOOMError("OOM")
        # Options et CPU fallback mockés
        mock_service._transcribe_options.return_value = {"task": "transcribe"}
        mock_service._transcribe_on_cpu.return_value = ([mock_segment], mock_info)

        # Callback d'éviction qui échoue (simule le bug prod : message vide)
        def failing_evict():
            raise TimeoutError()

        with patch.object(config, "fallback_to_cpu", True):
            segments, info = chunker.transcribe_chunked(
                mock_service,
                "audio.wav",
                total_duration=60.0,
                evict_callback=failing_evict,
            )

        # Le fallback CPU a été tenté et la région récupérée
        assert mock_service._transcribe_on_cpu.call_count >= 1
        assert len(segments) >= 1

    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.get_gpu_vram_gb", return_value=8.0)
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists", return_value=True)
    @patch("src.stt.core.chunking.AudioChunker.split_audio")
    def test_cpu_fallback_disabled_logs_and_loses_region(
        self, mock_split, mock_exists, mock_remove, mock_vram, mock_clear
    ):
        """Éviction en échec + FALLBACK_TO_CPU=false → région perdue sans crash."""
        chunker = AudioChunker(chunk_duration=30, overlap=2)
        chunker.chunk_size_manager.current_chunk_size = 30

        mock_service = Mock(spec=TranscriptionService)
        mock_service.transcribe_with_retry.side_effect = ChunkOOMError("OOM")

        def failing_evict():
            raise TimeoutError()

        with patch.object(config, "fallback_to_cpu", False):
            segments, info = chunker.transcribe_chunked(
                mock_service,
                "audio.wav",
                total_duration=60.0,
                evict_callback=failing_evict,
            )

        # Pas de fallback CPU, pas de crash, segments vides
        assert segments == []
        mock_service._transcribe_on_cpu.assert_not_called()

    def test_returns_callable_in_keep_both_mode(self):
        """Mode keep-both avec éviction activée → callback non-None."""
        from src.stt.api.routes import make_evict_callback

        model_manager = Mock()
        model_manager.oom_eviction = True
        model_manager.keep_both = True
        model_manager.current_model = Mock()
        model_manager.current_model.value = "stt"

        loop = Mock()
        loop.is_running.return_value = True

        callback = make_evict_callback(model_manager, loop)
        assert callback is not None
        assert callable(callback)

    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.get_gpu_vram_gb", return_value=8.0)
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists", return_value=True)
    @patch("src.stt.core.chunking.AudioChunker.split_audio")
    def test_no_cpu_fallback_when_eviction_succeeds_but_retry_ooms(
        self, mock_split, mock_exists, mock_remove, mock_vram, mock_clear
    ):
        """Éviction RÉUSSIE mais retry post-éviction encore en OOM → pas de
        fallback CPU (l'éviction a été tentée, la région est perdue).

        Le fallback CPU ne se déclenche que quand l'éviction ÉCHOUE ou est
        indisponible — pas quand elle réussit mais que la VRAM libérée ne
        suffit pas.
        """
        chunker = AudioChunker(chunk_duration=30, overlap=2)
        chunker.chunk_size_manager.current_chunk_size = 30

        mock_service = Mock(spec=TranscriptionService)
        # Tous les passages GPU échouent en OOM (même après éviction réussie)
        mock_service.transcribe_with_retry.side_effect = ChunkOOMError("OOM")

        # Callback d'éviction qui RÉUSSIT
        evict_mock = Mock()

        with patch.object(config, "fallback_to_cpu", True):
            segments, info = chunker.transcribe_chunked(
                mock_service,
                "audio.wav",
                total_duration=60.0,
                evict_callback=evict_mock,
            )

        # L'éviction a été tentée
        assert evict_mock.call_count >= 1
        # Pas de fallback CPU : l'éviction a réussi, la région est perdue
        mock_service._transcribe_on_cpu.assert_not_called()
        assert segments == []

"""Tests de la stratégie « swap complet » (décharge des 2 modèles).

Couvre :
- ModelManager.evict_both_for_stt() : décharge STT ET TTS, empty_cache,
  retourne la VRAM libre, marque les modèles évacués
- ModelManager.reload_tts_background() : rechargement fire-and-forget
- make_evict_both_callback() : actif en keep-both, None en swap/désactivé,
  décharge STT + TTS, retourne la VRAM libre
- Chunker : après réduction de chunk épuisée, le swap complet est déclenché,
  Whisper est recréé, la région est re-tentée ; en cas d'échec du callback,
  fallback CPU ; mode swap inchangé
- Routes : le rechargement TTS est planifié après transcription en mode swap
"""

import asyncio
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Mock torch avant import (pas de GPU en CI)
mock_torch = sys.modules.get('torch')
if not isinstance(mock_torch, MagicMock):
    mock_torch = MagicMock()
mock_torch.cuda.is_available.return_value = False
mock_torch.cuda.memory_allocated.return_value = 0
mock_torch.cuda.get_device_properties.return_value.total_memory = 0
mock_torch.cuda.mem_get_info.return_value = (0, 0)
sys.modules['torch'] = mock_torch

# Mock faster_whisper
mock_faster_whisper = sys.modules.get('faster_whisper')
if not isinstance(mock_faster_whisper, MagicMock):
    mock_faster_whisper = MagicMock()
    mock_faster_whisper.WhisperModel = MagicMock
    sys.modules['faster_whisper'] = mock_faster_whisper

import src.core.model_manager as mm
from src.core.model_manager import ModelManager, ModelType

from src.stt.core.chunking import AudioChunker, Chunk
from src.stt.core.transcription import ChunkOOMError
from src.stt.config import config


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_mock_engine(name="engine"):
    engine = MagicMock()
    engine.load = AsyncMock()
    engine.unload = AsyncMock()
    engine.unload_sync = MagicMock()
    engine.name = name
    return engine


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("OOM_EVICTION", raising=False)
    monkeypatch.delenv("KEEP_BOTH_MODELS", raising=False)
    monkeypatch.delenv("KEEP_BOTH_VRAM_MARGIN_GB", raising=False)
    monkeypatch.delenv("FALLBACK_TO_CPU", raising=False)


async def make_manager(keep_both=True, free_gb=8.0):
    """Manager keep-both avec les 2 modèles chargés et VRAM abondante."""
    manager = ModelManager(keep_both=keep_both, oom_eviction=True)
    stt_engine = make_mock_engine("stt")
    tts_engine = make_mock_engine("tts")
    manager.register_engine(ModelType.STT, stt_engine)
    manager.register_engine(ModelType.TTS, tts_engine)
    with patch.object(mm, "_vram_gb", return_value=(free_gb, 8.0)):
        await manager.startup_load()
    # startup_load a déjà appelé load/unload : on remet les compteurs à zéro.
    for engine in (stt_engine, tts_engine):
        engine.load.reset_mock()
        engine.unload.reset_mock()
    return manager, stt_engine, tts_engine


def _make_chunk(index, duration=60.0, start=None):
    return Chunk(
        index=index,
        start_time=start if start is not None else index * duration,
        duration=duration,
        path=f"chunk_{index}.wav",
    )


# ---------------------------------------------------------------------------
# ModelManager.evict_both_for_stt()
# ---------------------------------------------------------------------------

class TestEvictBothForStt:
    """Tests de la décharge des 2 modèles."""

    @pytest.mark.asyncio
    async def test_unloads_both_models(self):
        """STT ET TTS sont déchargés (unload_sync appelé sur les 2)."""
        manager, stt_engine, tts_engine = await make_manager()

        with patch.object(mm, "_vram_gb", return_value=(5.0, 8.0)):
            free_gb = await manager.evict_both_for_stt()

        stt_engine.unload_sync.assert_called_once()
        tts_engine.unload_sync.assert_called_once()
        assert ModelType.STT not in manager.loaded_models
        assert ModelType.TTS not in manager.loaded_models
        assert free_gb == 5.0

    @pytest.mark.asyncio
    async def test_marks_both_models_evicted(self):
        """Les 2 modèles sont marqués dans evicted_models."""
        manager, _, _ = await make_manager()

        with patch.object(mm, "_vram_gb", return_value=(5.0, 8.0)):
            await manager.evict_both_for_stt()

        assert ModelType.STT in manager.evicted_models
        assert ModelType.TTS in manager.evicted_models

    @pytest.mark.asyncio
    async def test_returns_free_vram(self):
        """La VRAM libre après décharge est retournée."""
        manager, _, _ = await make_manager()

        with patch.object(mm, "_vram_gb", return_value=(6.5, 8.0)):
            free_gb = await manager.evict_both_for_stt()

        assert free_gb == 6.5

    @pytest.mark.asyncio
    async def test_unload_failure_does_not_raise(self):
        """Un échec de déchargement d'un modèle ne bloque pas l'autre."""
        manager, stt_engine, tts_engine = await make_manager()
        tts_engine.unload_sync.side_effect = RuntimeError("boom")

        with patch.object(mm, "_vram_gb", return_value=(5.0, 8.0)):
            free_gb = await manager.evict_both_for_stt()

        # STT quand même déchargé (le TTS a échoué mais l'exception est loguée)
        stt_engine.unload_sync.assert_called_once()
        assert ModelType.STT not in manager.loaded_models
        # TTS aussi retiré de loaded_models (état cohérent)
        assert ModelType.TTS not in manager.loaded_models
        assert free_gb == 5.0

    @pytest.mark.asyncio
    async def test_falls_back_to_async_unload(self):
        """Sans unload_sync, le déchargement async est utilisé."""
        # Engine SANS unload_sync (spec explicite : uniquement load/unload)
        manager = ModelManager(keep_both=True, oom_eviction=True)
        stt_engine = MagicMock(spec=["load", "unload"])
        stt_engine.load = AsyncMock()
        stt_engine.unload = AsyncMock()
        tts_engine = MagicMock(spec=["load", "unload"])
        tts_engine.load = AsyncMock()
        tts_engine.unload = AsyncMock()
        manager.register_engine(ModelType.STT, stt_engine)
        manager.register_engine(ModelType.TTS, tts_engine)
        with patch.object(mm, "_vram_gb", return_value=(8.0, 8.0)):
            await manager.startup_load()

        with patch.object(mm, "_vram_gb", return_value=(5.0, 8.0)):
            await manager.evict_both_for_stt()

        stt_engine.unload.assert_awaited_once()
        tts_engine.unload.assert_awaited_once()


# ---------------------------------------------------------------------------
# ModelManager.reload_tts_background()
# ---------------------------------------------------------------------------

class TestReloadTtsBackground:
    """Tests du rechargement TTS en arrière-plan."""

    @pytest.mark.asyncio
    async def test_noop_in_swap_mode(self):
        """Mode swap (keep_both=False) → pas de rechargement."""
        manager = ModelManager(keep_both=False, oom_eviction=True)
        tts_engine = make_mock_engine("tts")
        manager.register_engine(ModelType.TTS, tts_engine)

        assert await manager.reload_tts_background() is False
        tts_engine.load.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_noop_when_tts_already_loaded(self):
        """TTS déjà chargé → pas de rechargement."""
        manager, _, _ = await make_manager()

        assert await manager.reload_tts_background() is False

    @pytest.mark.asyncio
    async def test_schedules_reload_and_tts_reloaded(self):
        """Après éviction des 2 modèles, le rechargement planifié recharge TTS."""
        manager, _, tts_engine = await make_manager()

        with patch.object(mm, "_vram_gb", return_value=(5.0, 8.0)):
            await manager.evict_both_for_stt()

        # TTS non chargé → le rechargement doit être planifié
        assert await manager.reload_tts_background() is True
        # Laisser la tâche de fond s'exécuter
        await asyncio.sleep(0)
        await asyncio.sleep(0)

        tts_engine.load.assert_awaited_once()
        assert ModelType.TTS in manager.loaded_models
        assert ModelType.TTS not in manager.evicted_models

    @pytest.mark.asyncio
    async def test_reload_failure_is_logged_not_raised(self):
        """Un échec de rechargement TTS ne remonte pas d'exception."""
        manager, _, tts_engine = await make_manager()
        tts_engine.load.side_effect = RuntimeError("boom")

        with patch.object(mm, "_vram_gb", return_value=(5.0, 8.0)):
            await manager.evict_both_for_stt()

        assert await manager.reload_tts_background() is True
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        # Pas d'exception propagée, TTS reste non chargé
        assert ModelType.TTS not in manager.loaded_models

    @pytest.mark.asyncio
    async def test_reload_skipped_when_vram_insufficient(self):
        """VRAM insuffisante pour recharger TTS → pas de chargement."""
        manager, _, tts_engine = await make_manager()

        with patch.object(mm, "_vram_gb", return_value=(5.0, 8.0)):
            await manager.evict_both_for_stt()

        # 1 Go libres < requis (2.5 + marge 1.0 = 3.5) → rechargement refusé
        with patch.object(mm, "_vram_gb", return_value=(1.0, 8.0)):
            assert await manager.reload_tts_background() is True
            await asyncio.sleep(0)
            await asyncio.sleep(0)

        tts_engine.load.assert_not_awaited()
        assert ModelType.TTS not in manager.loaded_models


# ---------------------------------------------------------------------------
# make_evict_both_callback (routes.py)
# ---------------------------------------------------------------------------

class TestMakeEvictBothCallback:
    """Tests du helper make_evict_both_callback."""

    def test_returns_none_without_manager(self):
        """Pas de ModelManager → callback None."""
        from src.stt.api.routes import make_evict_both_callback

        assert make_evict_both_callback(None) is None

    def test_returns_none_in_swap_mode(self):
        """Mode swap (keep_both=False) → callback None."""
        from src.stt.api.routes import make_evict_both_callback

        manager = MagicMock()
        manager.oom_eviction = True
        manager.keep_both = False

        assert make_evict_both_callback(manager) is None

    def test_returns_none_when_eviction_disabled(self):
        """Éviction désactivée → callback None."""
        from src.stt.api.routes import make_evict_both_callback

        manager = MagicMock()
        manager.oom_eviction = False
        manager.keep_both = True

        assert make_evict_both_callback(manager) is None

    def test_returns_callback_in_keep_both_mode(self):
        """Mode keep-both avec éviction activée → callback non-None."""
        from src.stt.api.routes import make_evict_both_callback

        manager = MagicMock()
        manager.oom_eviction = True
        manager.keep_both = True

        callback = make_evict_both_callback(manager)
        assert callback is not None
        assert callable(callback)

    @pytest.mark.asyncio
    async def test_callback_unloads_both_models_and_returns_vram(self):
        """Le callback décharge STT ET TTS et retourne la VRAM libre."""
        from src.stt.api import routes as routes_module
        from src.stt.api.routes import make_evict_both_callback

        manager, stt_engine, tts_engine = await make_manager()
        # Patch AVANT la création du callback (résolution au moment de l'appel
        # via le module routes, mais on patche les 2 emplacements par sécurité).
        with patch.object(routes_module, "_vram_gb", create=True, return_value=(5.0, 8.0)), \
             patch("src.core.model_manager._vram_gb", return_value=(5.0, 8.0)):
            callback = make_evict_both_callback(manager)
            assert callback is not None
            free_gb = callback()

        stt_engine.unload_sync.assert_called_once()
        tts_engine.unload_sync.assert_called_once()
        assert ModelType.STT not in manager.loaded_models
        assert ModelType.TTS not in manager.loaded_models
        assert free_gb == 5.0

    @pytest.mark.asyncio
    async def test_callback_marks_models_evicted(self):
        """Le callback marque les 2 modèles dans evicted_models."""
        from src.stt.api import routes as routes_module
        from src.stt.api.routes import make_evict_both_callback

        manager, _, _ = await make_manager()
        with patch.object(routes_module, "_vram_gb", create=True, return_value=(5.0, 8.0)), \
             patch("src.core.model_manager._vram_gb", return_value=(5.0, 8.0)):
            callback = make_evict_both_callback(manager)
            callback()

        assert ModelType.STT in manager.evicted_models
        assert ModelType.TTS in manager.evicted_models


# ---------------------------------------------------------------------------
# Cascade chunker : swap complet après réduction épuisée
# ---------------------------------------------------------------------------

class TestChunkerSwapBothCascade:
    """Tests de la cascade chunk-level avec le swap complet."""

    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.get_gpu_vram_gb", return_value=8.0)
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists", return_value=False)
    @patch("src.stt.core.chunking.AudioChunker.split_audio")
    def test_swap_both_triggered_after_reduction_exhausted(
        self, mock_split, mock_exists, mock_remove, mock_vram, mock_clear
    ):
        """Chunk size au minimum + OOM persistant → swap complet déclenché,
        Whisper recréé, région re-tentée."""
        chunker = AudioChunker(chunk_duration=30, overlap=2)
        chunker.chunk_size_manager.current_chunk_size = 30

        service = MagicMock()
        service._recreate_gpu_model = MagicMock()

        # OOM au premier passage, succès au retry post-swap
        call_count = {"n": 0}

        def fake_transcribe(path, **kwargs):
            call_count["n"] += 1
            if call_count["n"] == 1:
                raise ChunkOOMError("CUDA out of memory")
            segments = MagicMock()
            segments.__iter__ = lambda self: iter([])
            return segments, MagicMock()

        service.transcribe_with_retry.side_effect = fake_transcribe

        evict_both = MagicMock(return_value=5.0)

        chunker.transcribe_chunked(
            service,
            "audio.wav",
            total_duration=60.0,
            evict_both_callback=evict_both,
        )

        # Le swap complet a été déclenché
        evict_both.assert_called_once()
        # Whisper a été recréé depuis zéro
        service._recreate_gpu_model.assert_called()

    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.get_gpu_vram_gb", return_value=8.0)
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists", return_value=False)
    @patch("src.stt.core.chunking.AudioChunker.split_audio")
    def test_no_swap_when_callback_absent(
        self, mock_split, mock_exists, mock_remove, mock_vram, mock_clear
    ):
        """Mode swap (aucun callback) → pas de décharge, échec propre."""
        chunker = AudioChunker(chunk_duration=30, overlap=2)
        chunker.chunk_size_manager.current_chunk_size = 30

        service = MagicMock()
        service.transcribe_with_retry.side_effect = ChunkOOMError("CUDA out of memory")

        segments, info = chunker.transcribe_chunked(
            service, "audio.wav", total_duration=60.0
        )

        # Pas d'exception, segments vides (échec logged)
        assert segments == []

    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.get_gpu_vram_gb", return_value=8.0)
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists", return_value=False)
    @patch("src.stt.core.chunking.AudioChunker.split_audio")
    def test_callback_failure_falls_to_cpu(
        self, mock_split, mock_exists, mock_remove, mock_vram, mock_clear, monkeypatch
    ):
        """Le callback de swap échoue → fallback CPU pour la région."""
        monkeypatch.setattr(config, "fallback_to_cpu", True, raising=False)

        chunker = AudioChunker(chunk_duration=30, overlap=2)
        chunker.chunk_size_manager.current_chunk_size = 30

        service = MagicMock()
        service.transcribe_with_retry.side_effect = ChunkOOMError("CUDA out of memory")
        service._transcribe_on_cpu = MagicMock(return_value=([], MagicMock()))

        failing_callback = MagicMock(side_effect=RuntimeError("boom"))

        chunker.transcribe_chunked(
            service,
            "audio.wav",
            total_duration=60.0,
            evict_both_callback=failing_callback,
        )

        # Le callback a été tenté (2 chunks en OOM dans cet exemple), puis le
        # fallback CPU a été appelé pour les régions récupérables.
        assert failing_callback.call_count >= 1
        service._transcribe_on_cpu.assert_called()

    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.get_gpu_vram_gb", return_value=8.0)
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists", return_value=False)
    @patch("src.stt.core.chunking.AudioChunker.split_audio")
    def test_legacy_evict_callback_still_works(
        self, mock_split, mock_exists, mock_remove, mock_vram, mock_clear
    ):
        """Rétro-compatibilité : l'ancien paramètre evict_callback est utilisé
        comme repli quand evict_both_callback est absent."""
        chunker = AudioChunker(chunk_duration=30, overlap=2)
        chunker.chunk_size_manager.current_chunk_size = 30

        service = MagicMock()
        service.transcribe_with_retry.side_effect = ChunkOOMError("CUDA out of memory")

        legacy = MagicMock(return_value=2.5)

        chunker.transcribe_chunked(
            service,
            "audio.wav",
            total_duration=60.0,
            evict_callback=legacy,
        )

        # Le callback legacy a été déclenché au moins une fois
        legacy.assert_called()

    @patch("src.stt.core.chunking.clear_gpu_memory")
    @patch("src.stt.core.chunking.get_gpu_vram_gb", return_value=8.0)
    @patch("src.stt.core.chunking.os.remove")
    @patch("src.stt.core.chunking.os.path.exists", return_value=False)
    @patch("src.stt.core.chunking.AudioChunker.split_audio")
    def test_chunk_size_reduction_preferred_over_swap(
        self, mock_split, mock_exists, mock_remove, mock_vram, mock_clear
    ):
        """La réduction de chunk size est tentée AVANT le swap complet :
        après le retry post-réduction en OOM, le swap est déclenché."""
        chunker = AudioChunker(chunk_duration=300, overlap=2)

        call_count = {"n": 0}

        def fake_transcribe(path, **kwargs):
            call_count["n"] += 1
            raise ChunkOOMError("CUDA out of memory")

        service = MagicMock()
        service.transcribe_with_retry.side_effect = fake_transcribe

        evict_both = MagicMock(return_value=5.0)

        chunker.transcribe_chunked(
            service,
            "audio.wav",
            total_duration=600.0,
            evict_both_callback=evict_both,
        )

        # La réduction de chunk s'est produite (300 → 270 → 240 : le service
        # TranscriptionService interne réduit aussi entre les tentatives)
        # AVANT le swap.
        assert chunker.chunk_size_manager.current_chunk_size == 240
        # Le swap n'a été déclenché qu'après épuisement de la réduction
        evict_both.assert_called_once()


# ---------------------------------------------------------------------------
# Routes : planification du rechargement TTS après transcription
# ---------------------------------------------------------------------------

class TestScheduleTtsReload:
    """Tests du helper _schedule_tts_reload."""

    def test_noop_without_manager(self):
        """Pas de ModelManager → pas de planification."""
        from src.stt.api.routes import _schedule_tts_reload

        _schedule_tts_reload(None)  # ne doit pas lever

    def test_calls_reload_tts_background(self):
        """Le helper appelle reload_tts_background sur le manager."""
        from src.stt.api.routes import _schedule_tts_reload

        manager = MagicMock()
        manager.reload_tts_background.return_value = True

        _schedule_tts_reload(manager)

        manager.reload_tts_background.assert_called_once()

    def test_failure_is_silent(self):
        """Une exception du manager ne remonte pas."""
        from src.stt.api.routes import _schedule_tts_reload

        manager = MagicMock()
        manager.reload_tts_background.side_effect = RuntimeError("boom")

        _schedule_tts_reload(manager)  # ne doit pas lever
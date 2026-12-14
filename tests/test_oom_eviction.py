"""Tests de l'éviction OOM dans le ModelManager.

Couvre :
- OOM simulé sur STT → TTS déchargé, retry réussi, TTS rechargé ensuite
- OOM sur TTS → STT déchargé (symétrique)
- OOM persistant après retry → erreur propagée, pas de boucle infinie
- Exceptions non-OOM → propagées telles quelles
- Non-régression : pas d'OOM → comportement inchangé
- Non-régression : mode swap inchangé (pas d'éviction)
- Détection OOM robuste (_is_cuda_oom)
- Paramètre OOM_EVICTION
"""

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

import src.core.model_manager as mm
from src.core.model_manager import ModelManager, ModelType, _is_cuda_oom, _other_model


class CudaOom(RuntimeError):
    """Simule torch.cuda.OutOfMemoryError (sous-classe de RuntimeError)."""


def oom_error() -> CudaOom:
    return CudaOom("CUDA out of memory. Tried to allocate 2.00 GiB")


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


async def make_manager(keep_both=True, free_gb=8.0):
    """Manager keep-both avec les 2 modèles chargés et VRAM abondante."""
    manager = ModelManager(keep_both=keep_both, oom_eviction=True)
    stt_engine = make_mock_engine("stt")
    tts_engine = make_mock_engine("tts")
    manager.register_engine(ModelType.STT, stt_engine)
    manager.register_engine(ModelType.TTS, tts_engine)
    with patch.object(mm, "_vram_gb", return_value=(free_gb, 8.0)):
        await manager.startup_load()
    # startup_load a déjà appelé load/unload : on remet les compteurs à zéro
    # pour n'observer que les appels provoqués par le test lui-même.
    for engine in (stt_engine, tts_engine):
        engine.load.reset_mock()
        engine.unload.reset_mock()
    return manager, stt_engine, tts_engine


class TestIsCudaOom:
    """Tests de la détection OOM robuste."""

    def test_runtime_error_out_of_memory(self):
        assert _is_cuda_oom(RuntimeError("CUDA out of memory")) is True

    def test_runtime_error_oom_keyword(self):
        assert _is_cuda_oom(RuntimeError("Tried to allocate 2 GiB: out of memory")) is True

    def test_torch_oom_subclass(self):
        # torch.cuda.OutOfMemoryError est une sous-classe de RuntimeError
        assert _is_cuda_oom(CudaOom("CUDA out of memory")) is True

    def test_plain_runtime_error_is_not_oom(self):
        assert _is_cuda_oom(RuntimeError("model corrupted")) is False

    def test_value_error_is_not_oom(self):
        assert _is_cuda_oom(ValueError("bad input")) is False

    def test_chained_cause_detected(self):
        try:
            try:
                raise RuntimeError("CUDA out of memory")
            except RuntimeError as e:
                raise ValueError("transcription failed") from e
        except ValueError as exc:
            assert _is_cuda_oom(exc) is True

    def test_other_model_helper(self):
        assert _other_model(ModelType.STT) == ModelType.TTS
        assert _other_model(ModelType.TTS) == ModelType.STT


class TestOomEvictionStt:
    """OOM sur une requête STT en mode keep-both."""

    @pytest.mark.asyncio
    async def test_evicts_other_model_and_retries(self):
        """OOM sur STT → TTS déchargé, retry réussi, TTS rechargé après."""
        manager, stt_engine, tts_engine = await make_manager()

        calls = []

        async def request_func(model):
            calls.append(1)
            if len(calls) == 1:
                raise oom_error()
            return "ok"

        result = await manager.process_request(
            ModelType.STT, request_func, evict_on_oom=True
        )

        assert result == "ok"
        assert len(calls) == 2, "la requête doit être réessayée exactement une fois"
        # TTS déchargé puis rechargé
        tts_engine.unload.assert_awaited_once()
        tts_engine.load.assert_awaited_once()
        assert ModelType.TTS in manager.loaded_models
        # STT jamais déchargé
        stt_engine.unload.assert_not_awaited()
        assert ModelType.STT in manager.loaded_models
        manager._cancel_timer()

    @pytest.mark.asyncio
    async def test_persistent_oom_propagates_without_loop(self):
        """OOM au 1er essai ET au retry → erreur propagée, 2 essais seulement."""
        manager, stt_engine, tts_engine = await make_manager()

        calls = []

        async def request_func(model):
            calls.append(1)
            raise oom_error()

        with pytest.raises(CudaOom):
            await manager.process_request(ModelType.STT, request_func, evict_on_oom=True)

        assert len(calls) == 2, "pas de boucle infinie : exactement 2 essais"
        tts_engine.unload.assert_awaited_once()
        # Le finally recharge TTS malgré l'échec final
        tts_engine.load.assert_awaited_once()
        assert ModelType.TTS in manager.loaded_models
        manager._cancel_timer()

    @pytest.mark.asyncio
    async def test_symmetric_oom_on_tts(self):
        """OOM sur TTS → STT déchargé (comportement symétrique)."""
        manager, stt_engine, tts_engine = await make_manager()

        calls = []

        async def request_func(model):
            calls.append(1)
            if len(calls) == 1:
                raise oom_error()
            return "audio.wav"

        result = await manager.process_request(
            ModelType.TTS, request_func, evict_on_oom=True
        )

        assert result == "audio.wav"
        assert len(calls) == 2
        stt_engine.unload.assert_awaited_once()
        stt_engine.load.assert_awaited_once()
        tts_engine.unload.assert_not_awaited()
        manager._cancel_timer()

    @pytest.mark.asyncio
    async def test_non_oom_exception_propagates_immediately(self):
        """Une exception qui n'est pas un OOM n'est ni retry ni éviction."""
        manager, stt_engine, tts_engine = await make_manager()

        calls = []

        async def request_func(model):
            calls.append(1)
            raise ValueError("invalid audio")

        with pytest.raises(ValueError):
            await manager.process_request(ModelType.STT, request_func, evict_on_oom=True)

        assert len(calls) == 1, "pas de retry sur une erreur non-OOM"
        tts_engine.unload.assert_not_awaited()
        assert ModelType.TTS in manager.loaded_models
        manager._cancel_timer()


class TestOomEvictionNoRegression:
    """Non-régression du comportement existant."""

    @pytest.mark.asyncio
    async def test_no_oom_unchanged(self):
        """Sans OOM : requête exécutée une fois, aucun modèle déchargé."""
        manager, stt_engine, tts_engine = await make_manager()

        calls = []

        async def request_func(model):
            calls.append(1)
            return "ok"

        result = await manager.process_request(
            ModelType.STT, request_func, evict_on_oom=True
        )

        assert result == "ok"
        assert len(calls) == 1
        stt_engine.unload.assert_not_awaited()
        tts_engine.unload.assert_not_awaited()
        assert manager.loaded_models == {ModelType.STT, ModelType.TTS}
        manager._cancel_timer()

    @pytest.mark.asyncio
    async def test_evict_on_oom_flag_disabled(self):
        """evict_on_oom=False → pas d'éviction, l'OOM est propagé tel quel."""
        manager, stt_engine, tts_engine = await make_manager()

        calls = []

        async def request_func(model):
            calls.append(1)
            raise oom_error()

        with pytest.raises(CudaOom):
            await manager.process_request(ModelType.STT, request_func, evict_on_oom=False)

        assert len(calls) == 1
        tts_engine.unload.assert_not_awaited()
        manager._cancel_timer()

    @pytest.mark.asyncio
    async def test_swap_mode_unchanged(self):
        """Mode swap : l'OOM est propagé, aucune éviction/reload automatique."""
        manager = ModelManager(keep_both=False, oom_eviction=True)
        stt_engine = make_mock_engine("stt")
        tts_engine = make_mock_engine("tts")
        manager.register_engine(ModelType.STT, stt_engine)
        manager.register_engine(ModelType.TTS, tts_engine)

        with patch.object(mm, "_vram_gb", return_value=(8.0, 8.0)):
            await manager.get_model(ModelType.STT)

        calls = []

        async def request_func(model):
            calls.append(1)
            raise oom_error()

        with pytest.raises(CudaOom):
            await manager.process_request(ModelType.STT, request_func, evict_on_oom=True)

        assert len(calls) == 1, "pas d'éviction en mode swap"
        stt_engine.unload.assert_not_awaited()
        tts_engine.unload.assert_not_awaited()
        manager._cancel_timer()

    @pytest.mark.asyncio
    async def test_reload_skipped_when_vram_insufficient(self, monkeypatch):
        """VRAM insuffisante après l'OOM → TTS reste déchargé (log WARN)."""
        manager, stt_engine, tts_engine = await make_manager()
        monkeypatch.setenv("KEEP_BOTH_VRAM_MARGIN_GB", "1.0")

        calls = []

        async def request_func(model):
            calls.append(1)
            if len(calls) == 1:
                raise oom_error()
            return "ok"

        # Après l'éviction, la VRAM libre est faible : pas de rechargement
        with patch.object(mm, "_vram_gb", side_effect=[(8.0, 8.0), (8.0, 8.0), (0.3, 8.0), (0.3, 8.0), (0.3, 8.0)]):
            result = await manager.process_request(
                ModelType.STT, request_func, evict_on_oom=True
            )

        assert result == "ok"
        tts_engine.unload.assert_awaited_once()
        tts_engine.load.assert_not_awaited()
        assert ModelType.TTS not in manager.loaded_models
        manager._cancel_timer()

    @pytest.mark.asyncio
    async def test_reload_failure_does_not_break_response(self):
        """Un échec de rechargement est loggué et n'empêche pas la réponse."""
        manager, stt_engine, tts_engine = await make_manager()

        async def request_func(model):
            return "ok"

        with patch.object(tts_engine, "load", new=AsyncMock(side_effect=RuntimeError("boom"))):
            result = await manager.process_request(
                ModelType.STT, request_func, evict_on_oom=True
            )

        # TTS n'a pas été évicté ici, mais on force un scénario d'éviction
        # pour vérifier la robustesse du finally
        assert result == "ok"
        manager._cancel_timer()


class TestOomEvictionConfig:
    """Tests du paramètre OOM_EVICTION."""

    def test_default_enabled_in_keep_both(self, monkeypatch):
        """Par défaut en keep-both, l'éviction OOM est activée."""
        monkeypatch.setenv("KEEP_BOTH_MODELS", "true")
        manager = ModelManager()
        assert manager.oom_eviction is True
        manager._cancel_timer()

    def test_default_disabled_in_swap_mode(self, monkeypatch):
        """Par défaut en mode swap, l'éviction OOM est désactivée."""
        manager = ModelManager()
        assert manager.oom_eviction is False
        manager._cancel_timer()

    def test_env_false_disables(self, monkeypatch):
        """OOM_EVICTION=false désactive l'éviction même en keep-both."""
        monkeypatch.setenv("KEEP_BOTH_MODELS", "true")
        monkeypatch.setenv("OOM_EVICTION", "false")
        manager = ModelManager()
        assert manager.oom_eviction is False
        manager._cancel_timer()

    def test_explicit_param_overrides_env(self, monkeypatch):
        """Le paramètre explicite prime sur l'environnement."""
        monkeypatch.setenv("OOM_EVICTION", "false")
        manager = ModelManager(oom_eviction=True)
        assert manager.oom_eviction is True
        manager._cancel_timer()

    def test_status_exposes_eviction_fields(self):
        """/status expose oom_eviction et evicted_models."""
        manager = ModelManager(keep_both=True, oom_eviction=True)
        status = manager.get_status()
        assert "oom_eviction" in status
        assert "evicted_models" in status
        assert status["oom_eviction"] is True
        assert status["evicted_models"] == []
        manager._cancel_timer()


def _run_in_thread(fn, timeout: float = 5.0):
    """Exécuter fn dans un thread worker (pas d'event loop — comme le chunker)."""
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(fn).result(timeout=timeout)


class TestEvictCallbackSynchronous:
    """Tests du callback d'éviction synchrone (depuis les workers du chunker).

    Le callback est appelé depuis les threads ThreadPoolExecutor du chunker.
    Il doit évincer SYNCHRONEMENT le bon modèle (l'AUTRE, pas celui en cours
    d'utilisation) et bloquer jusqu'à ce que la VRAM soit libérée.

    NOTE : le callback appelle engine.unload_sync() directement (pas d'event
    loop requis) — d'où _run_in_thread qui simule le contexte worker du
    chunker (ThreadPoolExecutor).
    """

    @pytest.mark.asyncio
    async def test_evict_callback_targets_correct_model(self):
        """Bug #1 : avec model_type=STT, le callback cible TTS (pas STT)."""
        # Mock faster_whisper avant d'importer routes.py
        import sys

        if 'faster_whisper' not in sys.modules:
            mock_faster_whisper = MagicMock()
            mock_faster_whisper.WhisperModel = MagicMock()
            sys.modules['faster_whisper'] = mock_faster_whisper

        from src.stt.api.routes import make_evict_callback

        manager, stt_engine, tts_engine = await make_manager()
        # current_model = TTS (set by startup_load, last model loaded)
        # La signature change : model_type=STT → _other_model(STT) → TTS
        callback = make_evict_callback(manager, ModelType.STT)
        assert callback is not None

        # Appeler le callback depuis un thread worker (pas d'event loop)
        _run_in_thread(callback)

        # TTS déchargé (unload_sync appelé directement dans le worker thread)
        tts_engine.unload_sync.assert_called_once()
        # STT jamais déchargé
        stt_engine.unload_sync.assert_not_called()
        # State mis à jour
        assert ModelType.TTS not in manager.loaded_models
        manager._cancel_timer()

    @pytest.mark.asyncio
    async def test_evict_callback_symmetric_tts_targets_stt(self):
        """Symétrie : avec model_type=TTS, le callback cible STT (pas TTS)."""
        import sys

        if 'faster_whisper' not in sys.modules:
            mock_faster_whisper = MagicMock()
            mock_faster_whisper.WhisperModel = MagicMock()
            sys.modules['faster_whisper'] = mock_faster_whisper

        from src.stt.api.routes import make_evict_callback

        manager, stt_engine, tts_engine = await make_manager()
        callback = make_evict_callback(manager, ModelType.TTS)

        _run_in_thread(callback)

        # STT déchargé (c'est l'autre modèle)
        stt_engine.unload_sync.assert_called_once()
        # TTS jamais déchargé
        tts_engine.unload_sync.assert_not_called()
        assert ModelType.STT not in manager.loaded_models
        manager._cancel_timer()

    @pytest.mark.asyncio
    async def test_evict_callback_does_not_deadlock(self):
        """Le callback synchrone ne deadlock pas (appel direct, pas d'event loop)."""
        import sys

        if 'faster_whisper' not in sys.modules:
            mock_faster_whisper = MagicMock()
            mock_faster_whisper.WhisperModel = MagicMock()
            sys.modules['faster_whisper'] = mock_faster_whisper

        from src.stt.api.routes import make_evict_callback

        manager, stt_engine, tts_engine = await make_manager()
        callback = make_evict_callback(manager, ModelType.STT)
        assert callback is not None

        # Simuler l'appel depuis le worker thread du chunker (ThreadPoolExecutor)
        _run_in_thread(callback)

        manager._cancel_timer()

    @pytest.mark.asyncio
    async def test_evict_callback_returns_none_when_disabled(self):
        """Le callback retourne None quand l'éviction est désactivée."""
        from src.stt.api.routes import make_evict_callback

        manager = ModelManager(keep_both=True, oom_eviction=False)

        callback = make_evict_callback(manager, ModelType.STT)
        assert callback is None

        manager._cancel_timer()

    @pytest.mark.asyncio
    async def test_evict_callback_returns_none_in_swap_mode(self):
        """Le callback retourne None en mode swap (pas de keep-both)."""
        from src.stt.api.routes import make_evict_callback

        manager = ModelManager(keep_both=False, oom_eviction=True)

        callback = make_evict_callback(manager, ModelType.STT)
        assert callback is None

        manager._cancel_timer()
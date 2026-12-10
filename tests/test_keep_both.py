"""Tests du mode KEEP_BOTH_MODELS du ModelManager.

Couvre :
- chargement des deux modèles au démarrage (startup_load)
- process_request sans swap en mode keep-both
- fallback swap automatique si VRAM insuffisante
- get_status reflétant les deux modèles chargés
- non-régression du mode swap par défaut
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

import src.core.model_manager as mm
from src.core.model_manager import ModelManager, ModelType


def make_mock_engine(name="engine"):
    """Crée un moteur mock avec load/unload async."""
    engine = MagicMock()
    engine.load = AsyncMock()
    engine.unload = AsyncMock()
    engine.name = name
    return engine


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """S'assurer que KEEP_BOTH_MODELS n'est pas hérité de l'environnement."""
    monkeypatch.delenv("KEEP_BOTH_MODELS", raising=False)


class TestKeepBothEnvVar:
    """Tests de la variable d'environnement KEEP_BOTH_MODELS."""

    def test_default_is_false(self):
        """Par défaut (env absent), le mode keep-both est désactivé."""
        manager = ModelManager()
        assert manager.keep_both is False
        manager._cancel_timer()

    def test_env_true_enables_keep_both(self, monkeypatch):
        """KEEP_BOTH_MODELS=true active le mode keep-both."""
        monkeypatch.setenv("KEEP_BOTH_MODELS", "true")
        manager = ModelManager()
        assert manager.keep_both is True
        manager._cancel_timer()

    def test_explicit_param_overrides_env(self, monkeypatch):
        """Le paramètre explicite prime sur l'environnement."""
        monkeypatch.setenv("KEEP_BOTH_MODELS", "true")
        manager = ModelManager(keep_both=False)
        assert manager.keep_both is False
        manager._cancel_timer()


class TestStartupLoad:
    """Tests de startup_load() en mode keep-both."""

    @pytest.mark.asyncio
    async def test_loads_both_models(self):
        """Les deux modèles sont chargés au démarrage."""
        manager = ModelManager(keep_both=True)
        stt_engine = make_mock_engine("stt")
        tts_engine = make_mock_engine("tts")
        manager.register_engine(ModelType.STT, stt_engine)
        manager.register_engine(ModelType.TTS, tts_engine)

        # VRAM largement suffisante
        with patch.object(mm, "_vram_gb", return_value=(8.0, 8.0)):
            result = await manager.startup_load()

        assert result is True
        assert manager.keep_both is True
        stt_engine.load.assert_awaited_once()
        tts_engine.load.assert_awaited_once()
        assert manager.loaded_models == {ModelType.STT, ModelType.TTS}
        # Pas de timer de timeout en mode keep-both
        assert manager.timeout_task is None

    @pytest.mark.asyncio
    async def test_default_model_loaded_first(self):
        """Le modèle par défaut est chargé en premier."""
        manager = ModelManager(default_model=ModelType.TTS, keep_both=True)
        stt_engine = make_mock_engine("stt")
        tts_engine = make_mock_engine("tts")
        manager.register_engine(ModelType.STT, stt_engine)
        manager.register_engine(ModelType.TTS, tts_engine)

        load_order = []
        stt_engine.load.side_effect = lambda: load_order.append("stt")
        tts_engine.load.side_effect = lambda: load_order.append("tts")

        with patch.object(mm, "_vram_gb", return_value=(8.0, 8.0)):
            await manager.startup_load()

        assert load_order == ["tts", "stt"]

    @pytest.mark.asyncio
    async def test_vram_insufficient_falls_back(self):
        """VRAM insuffisante pour le 2e modèle → fallback swap classique."""
        manager = ModelManager(keep_both=True)
        stt_engine = make_mock_engine("stt")
        tts_engine = make_mock_engine("tts")
        manager.register_engine(ModelType.STT, stt_engine)
        manager.register_engine(ModelType.TTS, tts_engine)

        # Après le 1er chargement, seulement 2 Go libres (< 4 Go requis)
        with patch.object(mm, "_vram_gb", side_effect=[(8.0, 8.0), (2.0, 8.0), (2.0, 8.0)]):
            result = await manager.startup_load()

        assert result is False
        # Le mode bascule sur le swap classique
        assert manager.keep_both is False
        # STT chargé, TTS PAS chargé
        stt_engine.load.assert_awaited_once()
        tts_engine.load.assert_not_awaited()
        assert manager.loaded_models == {ModelType.STT}

    @pytest.mark.asyncio
    async def test_load_failure_falls_back(self):
        """Échec de chargement du 2e modèle → fallback swap classique."""
        manager = ModelManager(keep_both=True)
        stt_engine = make_mock_engine("stt")
        tts_engine = make_mock_engine("tts")
        tts_engine.load.side_effect = RuntimeError("CUDA OOM")
        manager.register_engine(ModelType.STT, stt_engine)
        manager.register_engine(ModelType.TTS, tts_engine)

        with patch.object(mm, "_vram_gb", return_value=(8.0, 8.0)):
            result = await manager.startup_load()

        assert result is False
        assert manager.keep_both is False

    @pytest.mark.asyncio
    async def test_noop_when_keep_both_disabled(self):
        """startup_load() ne fait rien si keep_both est désactivé."""
        manager = ModelManager(keep_both=False)
        stt_engine = make_mock_engine("stt")
        manager.register_engine(ModelType.STT, stt_engine)

        result = await manager.startup_load()

        assert result is False
        stt_engine.load.assert_not_awaited()
        manager._cancel_timer()

    @pytest.mark.asyncio
    async def test_vram_unavailable_does_not_block(self):
        """Si mem_get_info échoue (VRAM inconnue), le chargement proceed."""
        manager = ModelManager(keep_both=True)
        stt_engine = make_mock_engine("stt")
        tts_engine = make_mock_engine("tts")
        manager.register_engine(ModelType.STT, stt_engine)
        manager.register_engine(ModelType.TTS, tts_engine)

        # (0, 0) = information VRAM indisponible
        with patch.object(mm, "_vram_gb", return_value=(0.0, 0.0)):
            result = await manager.startup_load()

        assert result is True
        assert manager.loaded_models == {ModelType.STT, ModelType.TTS}


class TestProcessRequestKeepBoth:
    """process_request ne déclenche plus de swap en mode keep-both."""

    @pytest.mark.asyncio
    async def test_no_swap_between_models(self):
        """Après startup_load, STT et TTS sont servis sans déchargement."""
        manager = ModelManager(keep_both=True)
        stt_engine = make_mock_engine("stt")
        tts_engine = make_mock_engine("tts")
        manager.register_engine(ModelType.STT, stt_engine)
        manager.register_engine(ModelType.TTS, tts_engine)

        with patch.object(mm, "_vram_gb", return_value=(8.0, 8.0)):
            await manager.startup_load()

        called = []

        async def stt_func(model):
            called.append(model)
            return "stt-result"

        async def tts_func(model):
            called.append(model)
            return "tts-result"

        r1 = await manager.process_request(ModelType.STT, stt_func)
        r2 = await manager.process_request(ModelType.TTS, tts_func)
        r3 = await manager.process_request(ModelType.STT, stt_func)

        assert r1 == "stt-result"
        assert r2 == "tts-result"
        assert r3 == "stt-result"
        # Aucun déchargement : les deux modèles restent en mémoire
        stt_engine.unload.assert_not_awaited()
        tts_engine.unload.assert_not_awaited()
        assert manager.loaded_models == {ModelType.STT, ModelType.TTS}
        assert manager.timeout_task is None

    @pytest.mark.asyncio
    async def test_loads_model_on_demand_if_missing(self):
        """Si un modèle n'est pas chargé (keep-both), il est chargé à la volée."""
        manager = ModelManager(keep_both=True)
        stt_engine = make_mock_engine("stt")
        tts_engine = make_mock_engine("tts")
        manager.register_engine(ModelType.STT, stt_engine)
        manager.register_engine(ModelType.TTS, tts_engine)

        # Ne pas appeler startup_load : aucun modèle chargé
        model = await manager.get_model(ModelType.TTS)

        assert model is tts_engine
        tts_engine.load.assert_awaited_once()
        # Pas de swap : le modèle existant n'est pas déchargé (il n'y en a aucun)
        stt_engine.unload.assert_not_awaited()
        manager._cancel_timer()


class TestStatusKeepBoth:
    """get_status reflète les deux modèles chargés."""

    def test_status_includes_loaded_models_swap_mode(self):
        """En mode swap, loaded_models est vide et keep_both False."""
        manager = ModelManager()
        status = manager.get_status()

        assert status["keep_both"] is False
        assert status["loaded_models"] == []
        manager._cancel_timer()

    @pytest.mark.asyncio
    async def test_status_reflects_both_models_loaded(self):
        """En mode keep-both après chargement, les deux modèles sont listés."""
        manager = ModelManager(keep_both=True)
        stt_engine = make_mock_engine("stt")
        tts_engine = make_mock_engine("tts")
        manager.register_engine(ModelType.STT, stt_engine)
        manager.register_engine(ModelType.TTS, tts_engine)

        with patch.object(mm, "_vram_gb", return_value=(8.0, 8.0)):
            await manager.startup_load()

        status = manager.get_status()

        assert status["keep_both"] is True
        assert status["loaded_models"] == ["stt", "tts"]
        # Compatibilité : current_model toujours présent
        assert status["current_model"] is not None
        assert status["loaded"] is True

    def test_status_keys_backward_compatible(self):
        """Les clés existantes du statut ne sont pas supprimées."""
        manager = ModelManager()
        status = manager.get_status()

        for key in (
            "current_model",
            "loaded",
            "is_swapping",
            "queue_length",
            "vram_used_mb",
            "vram_total_mb",
            "timeout_minutes",
        ):
            assert key in status
        manager._cancel_timer()


class TestSwapModeRegression:
    """Non-régression : le mode swap par défaut ne change pas."""

    @pytest.mark.asyncio
    async def test_swap_still_unloads(self):
        """En mode swap, demander l'autre modèle décharge toujours le précédent."""
        manager = ModelManager(default_model=ModelType.STT)
        stt_engine = make_mock_engine("stt")
        tts_engine = make_mock_engine("tts")
        manager.register_engine(ModelType.STT, stt_engine)
        manager.register_engine(ModelType.TTS, tts_engine)

        await manager.get_model(ModelType.STT)
        await manager.get_model(ModelType.TTS)

        stt_engine.unload.assert_awaited_once()
        tts_engine.load.assert_awaited_once()
        assert manager.current_model == ModelType.TTS
        assert manager.loaded_model is tts_engine
        manager._cancel_timer()

    @pytest.mark.asyncio
    async def test_timeout_still_active_in_swap_mode(self):
        """Le timer de timeout reste actif en mode swap."""
        manager = ModelManager(default_model=ModelType.STT, swap_timeout_minutes=0)
        stt_engine = make_mock_engine("stt")
        tts_engine = make_mock_engine("tts")
        manager.register_engine(ModelType.STT, stt_engine)
        manager.register_engine(ModelType.TTS, tts_engine)

        await manager.get_model(ModelType.STT)
        await manager.get_model(ModelType.TTS)
        manager.last_access_time = 0  # dans le passé

        import time
        await manager._timeout_check()

        # Retour au modèle par défaut
        assert manager.current_model == ModelType.STT
        manager._cancel_timer()

    @pytest.mark.asyncio
    async def test_unload_current_model_unchanged_in_swap_mode(self):
        """unload_current_model décharge le modèle courant en mode swap."""
        manager = ModelManager()
        stt_engine = make_mock_engine("stt")
        manager.register_engine(ModelType.STT, stt_engine)

        await manager.get_model(ModelType.STT)
        await manager.unload_current_model()

        stt_engine.unload.assert_awaited_once()
        assert manager.loaded_model is None
        manager._cancel_timer()


class TestUnloadAllModels:
    """Tests de unload_all_models (utilisé à l'arrêt en mode keep-both)."""

    @pytest.mark.asyncio
    async def test_unloads_both_models(self):
        """Les deux modèles sont déchargés à l'arrêt."""
        manager = ModelManager(keep_both=True)
        stt_engine = make_mock_engine("stt")
        tts_engine = make_mock_engine("tts")
        manager.register_engine(ModelType.STT, stt_engine)
        manager.register_engine(ModelType.TTS, tts_engine)

        with patch.object(mm, "_vram_gb", return_value=(8.0, 8.0)):
            await manager.startup_load()

        # L'arrêt appelle unload_current_model qui délègue à unload_all_models
        await manager.unload_current_model()

        stt_engine.unload.assert_awaited_once()
        tts_engine.unload.assert_awaited_once()
        assert manager.loaded_models == set()
        assert manager.current_model is None
        assert manager.loaded_model is None
        manager._cancel_timer()
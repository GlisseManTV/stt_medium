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
        """startup_load ne fait rien si keep_both est False."""
        manager = ModelManager(keep_both=False)
        stt_engine = make_mock_engine("stt")
        manager.register_engine(ModelType.STT, stt_engine)

        result = await manager.startup_load()

        assert result is False  # Retourne False car pas de chargement
        stt_engine.load.assert_not_awaited()
        # Note: timeout_task n'est pas créé tant qu'aucun modèle n'est chargé


class TestProcessRequestKeepBoth:
    """Tests de process_request() en mode keep-both."""

    @pytest.mark.asyncio
    async def test_routes_to_correct_engine_without_swap(self):
        """En keep-both, chaque requête va directement à son moteur sans swap."""
        manager = ModelManager(keep_both=True)
        stt_engine = make_mock_engine("stt")
        tts_engine = make_mock_engine("tts")
        manager.register_engine(ModelType.STT, stt_engine)
        manager.register_engine(ModelType.TTS, tts_engine)

        with patch.object(mm, "_vram_gb", return_value=(8.0, 8.0)):
            await manager.startup_load()

        # Charger STT (request_func doit être async)
        async def stt_func(model):
            return "stt_result"
        
        stt_result = await manager.process_request(ModelType.STT, stt_func)
        assert stt_result == "stt_result"
        stt_engine.load.assert_awaited_once()

        # Charger TTS sans décharger STT
        async def tts_func(model):
            return "tts_result"
        
        tts_result = await manager.process_request(ModelType.TTS, tts_func)
        assert tts_result == "tts_result"
        tts_engine.load.assert_awaited_once()

        # Les deux modèles restent chargés
        assert manager.loaded_models == {ModelType.STT, ModelType.TTS}

    @pytest.mark.asyncio
    async def test_queue_not_used_in_keep_both_mode(self):
        """En mode keep-both, les requêtes ne passent pas par la queue."""
        manager = ModelManager(keep_both=True)
        stt_engine = make_mock_engine("stt")
        tts_engine = make_mock_engine("tts")
        manager.register_engine(ModelType.STT, stt_engine)
        manager.register_engine(ModelType.TTS, tts_engine)

        with patch.object(mm, "_vram_gb", return_value=(8.0, 8.0)):
            await manager.startup_load()

        # La requête doit s'exécuter immédiatement (request_func doit être async)
        async def test_func(model):
            return "result"
        
        result = await manager.process_request(ModelType.STT, test_func)

        assert result == "result"
        # La queue reste vide
        assert manager.request_queue.qsize() == 0


class TestGetStatusKeepBoth:
    """Tests de get_status() en mode keep-both."""

    def test_status_shows_both_models_loaded(self):
        """Le statut reflète les deux modèles chargés."""
        manager = ModelManager(keep_both=True)
        stt_engine = make_mock_engine("stt")
        tts_engine = make_mock_engine("tts")
        manager.register_engine(ModelType.STT, stt_engine)
        manager.register_engine(ModelType.TTS, tts_engine)

        # Simuler le chargement des deux modèles
        manager.loaded_models = {ModelType.STT, ModelType.TTS}
        manager.current_model = ModelType.TTS
        manager.loaded_model = tts_engine  # get_status vérifie loaded_model

        status = manager.get_status()

        assert status["loaded"] is True
        assert status["current_model"] == "tts"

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

    def test_status_exposes_oom_eviction_keys(self):
        """Le statut expose oom_eviction et evicted_models (non-régression)."""
        manager = ModelManager(keep_both=True)
        status = manager.get_status()

        assert "oom_eviction" in status
        assert "evicted_models" in status
        assert status["evicted_models"] == []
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
        """unload_current_model décharge toujours le modèle courant en mode swap."""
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


class TestVRAMMarginConfig:
    """Tests pour la marge VRAM configurable (KEEP_BOTH_VRAM_MARGIN_GB)."""

    def test_margin_affects_verification_calculation(self, monkeypatch):
        """La marge configurable affecte le calcul de vérification."""
        # Mock mem_get_info to simulate 4 GB free VRAM
        monkeypatch.setattr(mm, "_vram_gb", lambda: (4.0, 8.0))
        
        # Test with default margin 1.0: required = 2.5 + 1.0 = 3.5 Go
        monkeypatch.setenv("KEEP_BOTH_VRAM_MARGIN_GB", "1.0")
        manager = ModelManager(keep_both=True)
        
        ok, msg = manager._check_vram_for_keep_both(ModelType.TTS)
        
        # Should pass: 4.0 >= 3.5
        assert ok is True

    def test_margin_zero_warns_but_continues(self, monkeypatch):
        """Marge 0 → WARN mais pas de crash."""
        # Mock mem_get_info to simulate 4 GB free VRAM
        monkeypatch.setattr(mm, "_vram_gb", lambda: (4.0, 8.0))
        
        # Set margin to 0
        monkeypatch.setenv("KEEP_BOTH_VRAM_MARGIN_GB", "0.0")
        manager = ModelManager(keep_both=True)
        
        # Should not crash, just log a warning
        ok, msg = manager._check_vram_for_keep_both(ModelType.TTS)
        
        # Should still pass: 4.0 >= 2.5 (required = 2.5 + 0.0)
        assert ok is True

    def test_low_margin_allows_loading_with_less_vram(self, monkeypatch):
        """Avec une marge faible, le chargement réussit avec moins de VRAM."""
        # Mock mem_get_info to simulate 3.0 GB free VRAM
        monkeypatch.setattr(mm, "_vram_gb", lambda: (3.0, 8.0))
        
        # With default margin 1.0: required = 3.5 → should FAIL
        monkeypatch.setenv("KEEP_BOTH_VRAM_MARGIN_GB", "1.0")
        manager = ModelManager(keep_both=True)
        
        ok, msg = manager._check_vram_for_keep_both(ModelType.TTS)
        assert ok is False  # 3.0 < 3.5
        
        # Now with margin 0.1: required = 2.6 → should PASS
        monkeypatch.setenv("KEEP_BOTH_VRAM_MARGIN_GB", "0.1")
        ok, msg = manager._check_vram_for_keep_both(ModelType.TTS)
        assert ok is True  # 3.0 >= 2.6

    def test_invalid_margin_falls_back_to_default(self, monkeypatch):
        """Une valeur invalide pour la marge revient au défaut (1.0)."""
        monkeypatch.setattr(mm, "_vram_gb", lambda: (4.0, 8.0))
        
        # Set invalid margin value
        monkeypatch.setenv("KEEP_BOTH_VRAM_MARGIN_GB", "invalid")
        manager = ModelManager(keep_both=True)
        
        # Should not crash, uses default margin 1.0
        ok, msg = manager._check_vram_for_keep_both(ModelType.TTS)
        assert ok is True  # 4.0 >= 3.5 (default margin 1.0)

"""Tests pour le ModelManager (swap dynamique STT/TTS)."""

import asyncio
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import sys

# Mock torch avant d'importer les modules (pas de GPU dans les tests).
# On réutilise le mock déjà installé par un autre module de test si présent.
mock_torch = sys.modules.get('torch')
if not isinstance(mock_torch, MagicMock):
    mock_torch = MagicMock()
mock_torch.cuda.is_available.return_value = False
mock_torch.cuda.memory_allocated.return_value = 0
mock_torch.cuda.get_device_properties.return_value.total_memory = 0
# mem_get_info est utilisé par les logs VRAM (_vram_gb) — retourne (0, 0) Go
mock_torch.cuda.mem_get_info.return_value = (0, 0)
sys.modules['torch'] = mock_torch

from src.core.model_manager import ModelManager, ModelType


def make_mock_engine(name="engine"):
    """Crée un moteur mock avec load/unload async."""
    engine = MagicMock()
    engine.load = AsyncMock()
    engine.unload = AsyncMock()
    engine.name = name
    return engine


def cancel_pending_tasks():
    """Annule les tâches asyncio pendantes (timers) pour éviter les warnings."""
    pending = [t for t in asyncio.all_tasks() if not t.done()]
    for task in pending:
        task.cancel()


class TestModelManagerInit:
    """Tests pour l'initialisation du ModelManager."""

    def test_default_values(self):
        """Test les valeurs par défaut (STT, 30 min)."""
        manager = ModelManager()

        assert manager.default_model == ModelType.STT
        assert manager.swap_timeout_minutes == 30
        assert manager.current_model is None
        assert manager.loaded_model is None
        assert manager.is_swapping is False
        assert manager.engines == {}
        manager._cancel_timer()

    def test_custom_values(self):
        """Test l'initialisation avec des valeurs personnalisées."""
        manager = ModelManager(
            default_model=ModelType.TTS, swap_timeout_minutes=5
        )

        assert manager.default_model == ModelType.TTS
        assert manager.swap_timeout_minutes == 5
        manager._cancel_timer()


class TestRegisterEngine:
    """Tests pour register_engine()."""

    def test_register_stt_engine(self):
        """Test l'enregistrement d'un moteur STT."""
        manager = ModelManager()
        engine = make_mock_engine("stt")

        manager.register_engine(ModelType.STT, engine)

        assert manager.engines[ModelType.STT] is engine
        manager._cancel_timer()

    def test_register_tts_engine(self):
        """Test l'enregistrement d'un moteur TTS."""
        manager = ModelManager()
        engine = make_mock_engine("tts")

        manager.register_engine(ModelType.TTS, engine)

        assert manager.engines[ModelType.TTS] is engine
        manager._cancel_timer()

    def test_register_overwrites_existing(self):
        """Test que réenregistrer écrase le moteur existant."""
        manager = ModelManager()
        engine1 = make_mock_engine("v1")
        engine2 = make_mock_engine("v2")

        manager.register_engine(ModelType.STT, engine1)
        manager.register_engine(ModelType.STT, engine2)

        assert manager.engines[ModelType.STT] is engine2
        manager._cancel_timer()


class TestGetOtherModelsVram:
    """Tests pour get_other_models_vram_gb()."""

    def test_swap_mode_returns_zero(self):
        """Test qu'en mode swap, la VRAM des autres modèles est 0.0."""
        manager = ModelManager(keep_both=False)

        # Même si loaded_models contenait quelque chose, le mode swap
        # n'a qu'un seul modèle chargé : pas de réservation.
        assert manager.get_other_models_vram_gb(ModelType.STT) == 0.0
        manager._cancel_timer()

    def test_no_models_loaded_returns_zero(self):
        """Test qu'aucun modèle chargé retourne 0.0."""
        manager = ModelManager(keep_both=True)

        assert manager.get_other_models_vram_gb(ModelType.STT) == 0.0
        manager._cancel_timer()

    def test_keep_both_with_tts_loaded_excluding_stt(self):
        """Test qu'en keep-both avec TTS chargé, exclure STT réserve ~2.5 Go."""
        manager = ModelManager(keep_both=True)
        manager.loaded_models.add(ModelType.TTS)

        reserved = manager.get_other_models_vram_gb(ModelType.STT)

        assert reserved == 2.5  # Estimation XTTS-v2
        manager._cancel_timer()

    def test_keep_both_with_both_loaded_excluding_stt(self):
        """Test qu'en keep-both avec les 2 modèles, exclure STT réserve TTS (2.5 Go)."""
        manager = ModelManager(keep_both=True)
        manager.loaded_models.add(ModelType.STT)
        manager.loaded_models.add(ModelType.TTS)

        reserved = manager.get_other_models_vram_gb(ModelType.STT)

        assert reserved == 2.5  # Seul TTS compte (STT exclu)
        manager._cancel_timer()

    def test_keep_both_excluding_tts_reserves_stt(self):
        """Test qu'exclure TTS réserve STT (2.3 Go)."""
        manager = ModelManager(keep_both=True)
        manager.loaded_models.add(ModelType.STT)
        manager.loaded_models.add(ModelType.TTS)

        reserved = manager.get_other_models_vram_gb(ModelType.TTS)

        assert reserved == 2.3  # Estimation Whisper large-v3
        manager._cancel_timer()


class TestGetModel:
    """Tests pour get_model()."""

    @pytest.mark.asyncio
    async def test_loads_default_model_on_first_call(self):
        """Test le chargement du modèle par défaut au premier appel."""
        manager = ModelManager(default_model=ModelType.STT)
        engine = make_mock_engine("stt")
        manager.register_engine(ModelType.STT, engine)

        model = await manager.get_model(ModelType.STT)

        assert model is engine
        engine.load.assert_awaited_once()
        assert manager.current_model == ModelType.STT
        assert manager.loaded_model is engine
        assert manager.is_swapping is False
        manager._cancel_timer()

    @pytest.mark.asyncio
    async def test_same_model_no_reload(self):
        """Test qu'un second appel avec le même modèle ne recharge pas."""
        manager = ModelManager()
        engine = make_mock_engine("stt")
        manager.register_engine(ModelType.STT, engine)

        await manager.get_model(ModelType.STT)
        model = await manager.get_model(ModelType.STT)

        assert model is engine
        # load() n'est appelé qu'une seule fois
        engine.load.assert_awaited_once()
        engine.unload.assert_not_awaited()
        manager._cancel_timer()

    @pytest.mark.asyncio
    async def test_unregistered_model_raises(self):
        """Test qu'une erreur est levée si aucun moteur n'est enregistré."""
        manager = ModelManager()

        with pytest.raises(ValueError, match="No engine registered"):
            await manager.get_model(ModelType.TTS)

        manager._cancel_timer()


class TestSwap:
    """Tests pour le swap STT <-> TTS."""

    @pytest.mark.asyncio
    async def test_swap_stt_to_tts(self):
        """Test le swap STT -> TTS : l'ancien est déchargé, le nouveau chargé."""
        manager = ModelManager(default_model=ModelType.STT)
        stt_engine = make_mock_engine("stt")
        tts_engine = make_mock_engine("tts")
        manager.register_engine(ModelType.STT, stt_engine)
        manager.register_engine(ModelType.TTS, tts_engine)

        # Chargement initial STT
        await manager.get_model(ModelType.STT)

        # Swap vers TTS
        model = await manager.get_model(ModelType.TTS)

        assert model is tts_engine
        # L'ancien moteur a été déchargé
        stt_engine.unload.assert_awaited_once()
        # Le nouveau moteur a été chargé
        tts_engine.load.assert_awaited_once()
        assert manager.current_model == ModelType.TTS
        assert manager.loaded_model is tts_engine
        manager._cancel_timer()

    @pytest.mark.asyncio
    async def test_swap_tts_to_stt(self):
        """Test le swap TTS -> STT (inverse)."""
        manager = ModelManager(default_model=ModelType.STT)
        stt_engine = make_mock_engine("stt")
        tts_engine = make_mock_engine("tts")
        manager.register_engine(ModelType.STT, stt_engine)
        manager.register_engine(ModelType.TTS, tts_engine)

        # Chargement initial TTS
        await manager.get_model(ModelType.TTS)

        # Retour vers STT
        model = await manager.get_model(ModelType.STT)

        assert model is stt_engine
        tts_engine.unload.assert_awaited_once()
        stt_engine.load.assert_awaited_once()
        assert manager.current_model == ModelType.STT
        manager._cancel_timer()

    @pytest.mark.asyncio
    async def test_swap_updates_access_time(self):
        """Test que le swap met à jour last_access_time."""
        manager = ModelManager()
        stt_engine = make_mock_engine("stt")
        tts_engine = make_mock_engine("tts")
        manager.register_engine(ModelType.STT, stt_engine)
        manager.register_engine(ModelType.TTS, tts_engine)

        await manager.get_model(ModelType.STT)
        old_time = manager.last_access_time
        time.sleep(0.01)
        await manager.get_model(ModelType.TTS)

        assert manager.last_access_time > old_time
        manager._cancel_timer()


class TestQueue:
    """Tests pour la file d'attente (requêtes pendant un swap)."""

    @pytest.mark.asyncio
    async def test_concurrent_requests_wait_for_swap(self):
        """Test que les requêtes concurrentes attendent la fin du swap."""
        manager = ModelManager()
        stt_engine = make_mock_engine("stt")
        tts_engine = make_mock_engine("tts")
        manager.register_engine(ModelType.STT, stt_engine)
        manager.register_engine(ModelType.TTS, tts_engine)

        # Le chargement TTS est lent (simule un swap en cours)
        load_started = asyncio.Event()
        load_finished = asyncio.Event()

        async def slow_tts_load():
            load_started.set()
            await load_finished.wait()

        tts_engine.load.side_effect = slow_tts_load

        # Chargement initial STT
        await manager.get_model(ModelType.STT)

        # Requête TTS lente (démarre le swap)
        tts_task = asyncio.create_task(manager.get_model(ModelType.TTS))

        # Attendre que le swap ait commencé
        await load_started.wait()
        assert manager.is_swapping is True

        # Requête concurrente STT pendant le swap :
        # elle doit attendre que le swap soit terminé (lock)
        stt_request_task = asyncio.create_task(manager.get_model(ModelType.STT))

        # La requête STT ne doit pas être résolue avant la fin du swap
        assert not stt_request_task.done()

        # Terminer le swap TTS
        load_finished.set()
        await tts_task

        # La requête STT attend maintenant un nouveau swap TTS -> STT
        result = await asyncio.wait_for(stt_request_task, timeout=2)
        assert result is stt_engine
        # Le moteur TTS a été déchargé lors du retour à STT
        tts_engine.unload.assert_awaited()
        manager._cancel_timer()

    @pytest.mark.asyncio
    async def test_process_request_serializes_access(self):
        """Test que process_request attend le modèle via get_model."""
        manager = ModelManager()
        engine = make_mock_engine("stt")
        manager.register_engine(ModelType.STT, engine)

        called_with = []

        async def request_func(model):
            called_with.append(model)
            return "result"

        result = await manager.process_request(ModelType.STT, request_func)

        assert result == "result"
        assert called_with == [engine]
        manager._cancel_timer()


class TestTimeout:
    """Tests pour le timer de timeout et le retour au modèle par défaut."""

    @pytest.mark.asyncio
    async def test_timeout_swaps_back_to_default(self):
        """Test qu'après expiration, le manager revient au modèle par défaut."""
        manager = ModelManager(
            default_model=ModelType.STT, swap_timeout_minutes=0
        )
        stt_engine = make_mock_engine("stt")
        tts_engine = make_mock_engine("tts")
        manager.register_engine(ModelType.STT, stt_engine)
        manager.register_engine(ModelType.TTS, tts_engine)

        # Chargement initial STT puis swap vers TTS
        await manager.get_model(ModelType.STT)
        await manager.get_model(ModelType.TTS)
        assert manager.current_model == ModelType.TTS

        # forcer last_access_time dans le passé pour déclencher le timeout
        manager.last_access_time = time.time() - 10

        # Lancer manuellement la vérification de timeout
        await manager._timeout_check()

        # Le manager doit être revenu au modèle par défaut STT
        assert manager.current_model == ModelType.STT
        tts_engine.unload.assert_awaited()
        manager._cancel_timer()

    @pytest.mark.asyncio
    async def test_timeout_does_nothing_when_default_model_active(self):
        """Test que le timeout ne fait rien si le modèle par défaut est actif."""
        manager = ModelManager(
            default_model=ModelType.STT, swap_timeout_minutes=0
        )
        stt_engine = make_mock_engine("stt")
        manager.register_engine(ModelType.STT, stt_engine)

        await manager.get_model(ModelType.STT)
        manager.last_access_time = time.time() - 10

        await manager._timeout_check()

        # Toujours sur le modèle par défaut, pas de rechargement inutile
        assert manager.current_model == ModelType.STT
        stt_engine.unload.assert_not_awaited()
        manager._cancel_timer()

    @pytest.mark.asyncio
    async def test_new_request_cancels_timer(self):
        """Test qu'une nouvelle requête réinitialise le timer."""
        manager = ModelManager()
        engine = make_mock_engine("stt")
        manager.register_engine(ModelType.STT, engine)

        await manager.get_model(ModelType.STT)
        first_task = manager.timeout_task
        assert first_task is not None

        # Un nouvel accès doit annuler l'ancien timer
        await manager.get_model(ModelType.STT)
        assert manager.timeout_task is not first_task
        manager._cancel_timer()


class TestErrorHandling:
    """Tests pour la gestion d'erreur lors du chargement d'un modèle."""

    @pytest.mark.asyncio
    async def test_load_failure_raises(self):
        """Test qu'une erreur de chargement est propagée."""
        manager = ModelManager()
        engine = make_mock_engine("tts")
        engine.load.side_effect = RuntimeError("CUDA out of memory")
        manager.register_engine(ModelType.TTS, engine)

        with pytest.raises(RuntimeError, match="CUDA out of memory"):
            await manager.get_model(ModelType.TTS)

        # L'état reste cohérent : aucun modèle chargé
        assert manager.loaded_model is None
        manager._cancel_timer()

    @pytest.mark.asyncio
    async def test_load_failure_keeps_previous_model_unloaded(self):
        """Test qu'en cas d'échec pendant un swap, l'ancien modèle est déchargé."""
        manager = ModelManager()
        stt_engine = make_mock_engine("stt")
        tts_engine = make_mock_engine("tts")
        tts_engine.load.side_effect = RuntimeError("Load failed")
        manager.register_engine(ModelType.STT, stt_engine)
        manager.register_engine(ModelType.TTS, tts_engine)

        await manager.get_model(ModelType.STT)

        with pytest.raises(RuntimeError):
            await manager.get_model(ModelType.TTS)

        # L'ancien modèle a bien été déchargé
        stt_engine.unload.assert_awaited_once()
        assert manager.loaded_model is None
        manager._cancel_timer()

    @pytest.mark.asyncio
    async def test_unload_current_model_without_engine(self):
        """Test unload_current_model() sans moteur chargé ne fait rien."""
        manager = ModelManager()

        await manager.unload_current_model()  # ne doit pas lever d'erreur

        assert manager.loaded_model is None


class TestGetStatus:
    """Tests pour get_status()."""

    def test_status_initial(self):
        """Test le statut initial (aucun modèle chargé)."""
        manager = ModelManager(swap_timeout_minutes=15)
        status = manager.get_status()

        assert status["current_model"] is None
        assert status["loaded"] is False
        assert status["is_swapping"] is False
        assert status["queue_length"] == 0
        assert status["timeout_minutes"] == 15
        assert "vram_used_mb" in status
        assert "vram_total_mb" in status
        manager._cancel_timer()

    @pytest.mark.asyncio
    async def test_status_after_load(self):
        """Test le statut après chargement d'un modèle."""
        manager = ModelManager()
        engine = make_mock_engine("stt")
        manager.register_engine(ModelType.STT, engine)

        await manager.get_model(ModelType.STT)
        status = manager.get_status()

        assert status["current_model"] == "stt"
        assert status["loaded"] is True
        assert status["is_swapping"] is False
        manager._cancel_timer()

    def test_status_without_torch(self):
        """Test get_status() quand torch est indisponible (VRAM à 0)."""
        manager = ModelManager()
        broken_torch = MagicMock()
        broken_torch.cuda.memory_allocated.side_effect = RuntimeError("no cuda")
        with patch.dict(sys.modules, {"torch": broken_torch}):
            status = manager.get_status()

        assert status["vram_used_mb"] == 0.0
        assert status["vram_total_mb"] == 0.0
        manager._cancel_timer()
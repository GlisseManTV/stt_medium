"""Tests du câblage STT -> ModelManager et de l'unload effectif (anti-OOM).

Buts :
1. Anti-OOM : /audio/transcriptions doit passer par
   ``model_manager.process_request(ModelType.STT, ...)`` et donc déclencher
   l'unload du modèle TTS s'il est actuellement chargé.
2. Unload effectif STT : ``STTEngineWrapper.unload()`` remet à ``None`` la
   référence Whisper (singleton ``routes._model``) ET appelle
   ``torch.cuda.empty_cache()``.
3. Swap aller-retour STT <-> TTS : alternance effective décharge/recharge.
"""

import asyncio
import sys
from unittest.mock import MagicMock, patch

import pytest

# --- Mocks de dépendances lourdes AVANT import du code applicatif ---------
# torch (pas de GPU dans les tests)
mock_torch = sys.modules.get("torch")
if not isinstance(mock_torch, MagicMock):
    mock_torch = MagicMock()
mock_torch.cuda.is_available.return_value = False
mock_torch.cuda.memory_allocated.return_value = 0
mock_torch.cuda.get_device_properties.return_value.total_memory = 0
sys.modules["torch"] = mock_torch

# faster_whisper (pas de CTranslate2 / modèle réel)
mock_faster_whisper = MagicMock()
mock_faster_whisper.WhisperModel = MagicMock()
sys.modules.setdefault("faster_whisper", mock_faster_whisper)

from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.core.model_manager import ModelManager, ModelType
from src.stt.api import routes as stt_routes
from src.stt.config import config as stt_config
from src.stt.main import STTEngineWrapper


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------
class FakeEngine:
    """Engine factice conforme à l'interface du ModelManager."""

    def __init__(self, kind):
        self.kind = kind
        self.loaded = False
        self.load_calls = 0
        self.unload_calls = 0
        self.model = None

    async def load(self):
        self.load_calls += 1
        self.loaded = True
        self.model = MagicMock(name=f"{self.kind}_model")

    async def unload(self):
        self.unload_calls += 1
        self.loaded = False
        self.model = None


class _Segment:
    def __init__(self, start=0.0, end=1.0, text="bonjour"):
        self.start = start
        self.end = end
        self.text = text


class _Info:
    language = "fr"
    duration = 0.0


class FakeService:
    def transcribe(self, *args, **kwargs):
        return ([_Segment()], _Info())


class FakeGPUMonitor:
    def start(self):
        return None

    def stop(self):
        return (123.4, "2024-01-01T00:00:00")


def make_client(model_manager, api_key="test-secret-key"):
    """App FastAPI avec le router STT + un model_manager donné."""
    original_key = stt_config.api_key
    stt_config.api_key = api_key

    app = FastAPI()
    app.include_router(stt_routes.router)
    app.state.model_manager = model_manager

    client_cm = TestClient(app)
    client = client_cm.__enter__()
    return client, client_cm, (original_key,)


def post_transcription(client, tmp_path):
    """POST /audio/transcriptions avec les dépendances patchées.

    Retourne la réponse TestClient.
    """
    wav_bytes = b"RIFF\x24\x00\x00\x00WAVEfmt "
    with patch.object(stt_routes, "_is_supported_audio_format", return_value=True), \
         patch.object(stt_routes, "get_audio_duration", return_value=0.0), \
         patch.object(stt_routes, "GPUMemoryMonitor", FakeGPUMonitor), \
         patch.object(stt_routes, "clear_gpu_memory", return_value=None), \
         patch.object(stt_routes, "get_transcription_service", return_value=FakeService()), \
         patch.object(stt_config, "chunk_duration", 10000), \
         patch.object(stt_config, "output_dir", str(tmp_path)):
        return client.post(
            "/audio/transcriptions",
            headers={"X-API-Key": "test-secret-key"},
            files={"file": ("test.wav", wav_bytes, "audio/wav")},
        )


async def _call_transcribe(model_manager, tmp_path):
    """Invoque directement la coroutine transcribe() dans la boucle courante.

    Le ModelManager (asyncio.Lock/Queue) doit vivre dans la même boucle
    d'events que l'exécution de la route : on appelle donc la coroutine
    directement plutôt que de passer par TestClient, afin de ne dépendre
    d'aucune boucle globale résiduelle.
    """
    request = MagicMock()
    request.app.state.model_manager = model_manager

    class _FakeUpload:
        filename = "test.wav"

        async def read(self, size=-1):
            return b""

    with patch.object(stt_routes, "_is_supported_audio_format", return_value=True), \
         patch.object(stt_routes, "get_audio_duration", return_value=0.0), \
         patch.object(stt_routes, "GPUMemoryMonitor", FakeGPUMonitor), \
         patch.object(stt_routes, "clear_gpu_memory", return_value=None), \
         patch.object(stt_routes, "get_transcription_service", return_value=FakeService()), \
         patch.object(stt_config, "chunk_duration", 10000), \
         patch.object(stt_config, "output_dir", str(tmp_path)):
        return await stt_routes.transcribe(
            request=request,
            file=_FakeUpload(),
            model="whisper-1",
            language=None,
            prompt=None,
            response_format="json",
            temperature=0.0,
            model_name=None,
        )


# ---------------------------------------------------------------------------
# Test 1 — Anti-OOM : le STT passe par le manager et décharge le TTS
# ---------------------------------------------------------------------------
class TestTranscriptionRoutesThroughManager:
    def test_transcription_triggers_tts_unload(self, tmp_path):
        """Si le TTS est chargé, /audio/transcriptions le décharge (swap STT)."""

        async def _scenario():
            # Le ModelManager (asyncio.Lock/Queue) est créé DANS la boucle qui
            # exécute la route, pour éviter tout clash de boucle d'events.
            manager = ModelManager(default_model=ModelType.STT)
            manager._start_timeout_timer = lambda: None  # pas de timer d'event loop

            stt_engine = FakeEngine("stt")
            tts_engine = FakeEngine("tts")
            manager.register_engine(ModelType.STT, stt_engine)
            manager.register_engine(ModelType.TTS, tts_engine)

            # Simule un état où le TTS est actuellement chargé sur le GPU.
            manager.current_model = ModelType.TTS
            manager.loaded_model = tts_engine
            tts_engine.loaded = True

            await _call_transcribe(manager, tmp_path)
            return manager, stt_engine, tts_engine

        manager, stt_engine, tts_engine = asyncio.run(_scenario())

        # Swap : le TTS a été déchargé, le STT a été chargé.
        assert tts_engine.unload_calls == 1
        assert stt_engine.load_calls == 1
        assert manager.current_model == ModelType.STT

    def test_transcription_uses_model_type_stt(self, tmp_path):
        """process_request est bien appelé avec ModelType.STT."""
        from unittest.mock import AsyncMock

        manager = MagicMock()
        captured = {}

        async def fake_process_request(model_type, request_func, **kwargs):
            captured["model_type"] = model_type
            fake_engine = MagicMock()
            return await request_func(fake_engine)

        manager.process_request = AsyncMock(side_effect=fake_process_request)

        asyncio.run(_call_transcribe(manager, tmp_path))

        assert captured["model_type"] == ModelType.STT
        manager.process_request.assert_awaited()

    def test_transcription_without_manager_returns_500(self, tmp_path):
        """Sans ModelManager initialisé, la route renvoie une 500."""
        app = FastAPI()
        app.include_router(stt_routes.router)
        # Pas de model_manager sur app.state
        stt_config.api_key = "test-secret-key"
        with TestClient(app) as client:
            resp = client.post(
                "/audio/transcriptions",
                headers={"X-API-Key": "test-secret-key"},
                files={"file": ("test.wav", b"RIFF\x24\x00\x00\x00WAVEfmt ", "audio/wav")},
            )
        assert resp.status_code == 500


# ---------------------------------------------------------------------------
# Test 2 — Unload effectif STT : la VRAM est réellement libérée
# ---------------------------------------------------------------------------
class TestSTTUnloadEffective:
    def test_unload_resets_singleton_and_clears_cache(self):
        """STTEngineWrapper.unload() vide le singleton routes ET le cache CUDA."""
        # Mock torch isolé : on l'injecte via sys.modules pour que l'import
        # interne de STTEngineWrapper.unload() résolve exactement ce mock,
        # indépendamment de la contamination globale par d'autres tests.
        local_torch = MagicMock()
        local_torch.cuda.is_available.return_value = True

        sentinel_model = MagicMock(name="whisper_sentinel")
        sentinel_service = MagicMock(name="service_sentinel")
        # Peuple le singleton des routes comme si le modèle était chargé.
        stt_routes._model = sentinel_model
        stt_routes._service = sentinel_service

        engine = STTEngineWrapper()
        engine._model = sentinel_model

        with patch.dict(sys.modules, {"torch": local_torch}):
            asyncio.run(engine.unload())

        # Référence Whisper réellement relâchée.
        assert stt_routes._model is None
        assert stt_routes._service is None
        assert engine._model is None

        # Cache GPU vidé.
        local_torch.cuda.empty_cache.assert_called_once()
        local_torch.cuda.synchronize.assert_called_once()

    def test_manager_unload_delegates_to_engine(self):
        """unload_current_model() appelle engine.unload() + vide le cache."""
        engine = FakeEngine("stt")

        async def scenario():
            manager = ModelManager()
            manager._start_timeout_timer = lambda: None
            manager.register_engine(ModelType.STT, engine)
            await manager.get_model(ModelType.STT)
            assert manager.current_model == ModelType.STT
            await manager.unload_current_model()

        asyncio.run(scenario())

        assert engine.unload_calls == 1


# ---------------------------------------------------------------------------
# Test 3 — Swap aller-retour STT <-> TTS
# ---------------------------------------------------------------------------
class TestSwapRoundTrip:
    def test_round_trip_stt_tts_stt(self):
        """STT -> TTS -> STT : chaque engine est déchargé puis rechargé."""
        stt_engine = FakeEngine("stt")
        tts_engine = FakeEngine("tts")

        async def scenario():
            manager = ModelManager(default_model=ModelType.STT)
            manager._start_timeout_timer = lambda: None
            manager.register_engine(ModelType.STT, stt_engine)
            manager.register_engine(ModelType.TTS, tts_engine)

            # 1) STT chargé au départ (pas d'unload préexistant).
            await manager.get_model(ModelType.STT)
            assert manager.current_model == ModelType.STT
            assert stt_engine.load_calls == 1
            assert tts_engine.load_calls == 0

            # 2) Swap vers TTS : STT déchargé, TTS chargé.
            await manager.get_model(ModelType.TTS)
            assert manager.current_model == ModelType.TTS
            assert stt_engine.unload_calls == 1
            assert tts_engine.load_calls == 1

            # 3) Retour vers STT : TTS déchargé, STT rechargé.
            await manager.get_model(ModelType.STT)
            assert manager.current_model == ModelType.STT
            assert tts_engine.unload_calls == 1
            assert stt_engine.load_calls == 2
            assert stt_engine.unload_calls == 1

        asyncio.run(scenario())


# ---------------------------------------------------------------------------
# Test 4 — Le STTEngineWrapper expose un unload effectif via reset_model
# ---------------------------------------------------------------------------
class TestResetModelHelper:
    def test_reset_model_clears_globals(self):
        stt_routes._model = MagicMock()
        stt_routes._service = MagicMock()

        stt_routes.reset_model()

        assert stt_routes._model is None
        assert stt_routes._service is None

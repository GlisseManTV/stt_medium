"""FastAPI application entry point."""

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError

from .api.routes import get_model, reset_model, openai_error, router
from .config import config

VERSION_FILE = Path(__file__).resolve().parent.parent.parent / "VERSION"

# Logger configuration — explicit INFO level so action logs are visible in
# `docker logs` (uvicorn's default root level can hide them otherwise).
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def _vram_free_gb() -> float:
    """Free GPU VRAM in GB (device-wide, via CUDA runtime). Returns 0 if unavailable."""
    try:
        import torch
        if torch.cuda.is_available():
            free, _total = torch.cuda.mem_get_info(0)
            return round(free / (1024 ** 3), 2)
    except Exception:
        pass
    return 0.0


class STTEngineWrapper:
    """Wrapper for the Whisper model to comply with the ModelManager interface.

    The actual Whisper model is held in the module-level singleton of
    :mod:`src.stt.api.routes` (``get_model``). ``unload()`` must therefore reset
    that singleton (and the cached transcription service) so the VRAM is really
    freed; otherwise the singleton keeps the model alive and the dynamic swap
    leaks GPU memory (OOM).
    """

    def __init__(self):
        self._model = None

    async def load(self):
        """Load the Whisper model (via the routes singleton)."""
        if self._model is None:
            logger.info(
                "[STT] Chargement Whisper (model_size=%s, compute_type=%s, device=%s)...",
                config.model_size,
                config.compute_type,
                config.device,
            )
            logger.info(
                "[STT] VRAM GPU: libre=%.2f Go avant chargement", _vram_free_gb()
            )
            self._model = get_model()
            logger.info(
                "[STT] Whisper chargé — VRAM GPU: libre=%.2f Go", _vram_free_gb()
            )

    def unload_sync(self):
        """Unload the Whisper model and free GPU memory (synchronous — callable from worker threads).

        Unlike :meth:`unload`, this method is a plain synchronous function that
        can be called from a ``ThreadPoolExecutor`` worker thread without
        needing an event loop.
        """
        import torch

        # Drop the shared singleton defined in the API routes so the Whisper
        # model is no longer referenced (fixes the "fake unload" that left the
        # model in memory).
        reset_model()
        self._model = None

        # Force the actual VRAM release.
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()

        logger.info(
            "[STT] Whisper déchargé (sync) — VRAM GPU: libre=%.2f Go", _vram_free_gb()
        )

    async def unload(self):
        """Unload the Whisper model and actually free the GPU memory (async wrapper).

        Delegates to :meth:`unload_sync` — the actual work is fully
        synchronous; this thin async wrapper exists for callers that
        ``await engine.unload()`` from the event loop.
        """
        self.unload_sync()

    @property
    def model(self):
        return self._model

    def reload_context(self) -> None:
        """Rebuild the Whisper model after a corrupted CUDA context.

        After a hard CUDA error (OOM), the CUDA context may be left broken —
        any subsequent GPU call then fails with ``invalid device ordinal``.
        ``torch.cuda.empty_cache()`` alone does NOT recover: the model must be
        re-created. This method drops the cached model and rebuilds it (the
        routes singleton is re-created on the next ``get_model()`` call).
        """
        import torch

        self._model = None
        reset_model()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        logger.info(
            "[STT] Contexte Whisper réinitialisé après erreur CUDA — "
            "le modèle sera rechargé à la demande"
        )


def get_version() -> str:
    """Reads the version from the VERSION file at the root."""
    try:
        return VERSION_FILE.read_text().strip()
    except Exception:
        return "unknown"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the models at startup and initialize the ModelManager."""
    from src.core.model_manager import ModelManager, ModelType
    from src.tts.engine import TTSEngine
    from src.realtime.config import realtime_config

    logger.info(
        "[REALTIME] Endpoint /v1/realtime: %s (mode=%s, vad_silence=%dms)",
        "ACTIVÉ" if realtime_config.enabled else "désactivé (REALTIME_ENABLED=false)",
        realtime_config.mode,
        realtime_config.vad_silence_ms,
    )

    default_model = (
        ModelType.STT if config.default_model.strip().lower() == "stt" else ModelType.TTS
    )

    logger.info(
        "[ACTION] Démarrage container — modèle par défaut: %s (timeout swap: %s min)",
        default_model.value,
        config.swap_timeout_minutes,
    )
    logger.info(
        "[CONFIG] STT: model_size=%s, device=%s, compute_type=%s | TTS: %s",
        config.model_size,
        config.device,
        config.compute_type,
        config.tts_model,
    )
    logger.info(
        "[ACTION] Engines enregistrés: STT=%s, TTS=%s",
        ModelType.STT.value,
        ModelType.TTS.value,
    )

    # Initialize ModelManager
    model_manager = ModelManager(
        default_model=default_model,
        swap_timeout_minutes=config.swap_timeout_minutes,
        keep_both=config.keep_both_models,
        oom_eviction=config.oom_eviction,
    )

    # Register engines — registration only, NO loading here. Only the default
    # model is loaded below (see pre-load). TTS is loaded on demand via swap.
    tts_engine = TTSEngine(model_name=config.tts_model)

    model_manager.register_engine(ModelType.STT, STTEngineWrapper())
    model_manager.register_engine(ModelType.TTS, tts_engine)

    # Store in app state
    app.state.model_manager = model_manager

    # Startup loading: keep-both mode loads both models (with VRAM check and
    # automatic fallback to single-model swap mode); otherwise pre-load ONLY
    # the default model (single-model VRAM constraint).
    try:
        if not await model_manager.startup_load():
            await model_manager.get_model(default_model)
            logger.info(
                "[ACTION] Modèle par défaut (%s) pré-chargé au démarrage", default_model.value
            )
    except Exception as e:
        logger.error("[ACTION] Échec du pré-chargement du modèle %s: %s", default_model.value, e)

    yield

    # Cleanup on shutdown
    logger.info("[ACTION] Arrêt container — déchargement des modèles...")
    await model_manager.unload_current_model()


app = FastAPI(
    title="STT/TTS API",
    version="1.1.0",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def openai_validation_exception_handler(request: Request, exc: RequestValidationError):
    """Rend les erreurs de validation Pydantic au format OpenAI pour /v1/*."""
    from fastapi.responses import JSONResponse

    if request.url.path.startswith("/v1/"):
        first_error = exc.errors()[0] if exc.errors() else {}
        message = first_error.get("msg", "Validation error")
        return openai_error(message, error_type="invalid_request_error", code=400)
    # Comportement par défaut FastAPI pour les endpoints non-OpenAI
    return JSONResponse(status_code=422, content={"detail": exc.errors()})


app.include_router(router)

# Realtime Voice provider — montage CONDITIONNEL : le router WebSocket
# /v1/realtime n'existe que si REALTIME_ENABLED=true (défaut false → zéro
# régression possible sur le comportement existant).
from src.realtime.config import realtime_config as _realtime_config

if _realtime_config.enabled:
    from src.realtime.routes import realtime_router

    app.include_router(realtime_router)
    logger.info("[REALTIME] Router /v1/realtime monté")

    # Validation du mode d'orchestration (V1 pipeline / V2 direct).
    if _realtime_config.mode == "direct":
        if not _realtime_config.llm_url:
            logger.warning(
                "[REALTIME] Mode direct SANS REALTIME_LLM_URL — les tours "
                "échoueront (événement error). Configurer l'infra LLM Strata."
            )
        else:
            logger.info(
                "[REALTIME] Mode direct: LLM=%s model=%s tools=%s "
                "history_max_tokens=%d",
                _realtime_config.llm_url,
                _realtime_config.llm_model,
                _realtime_config.tools_enabled,
                _realtime_config.history_max_tokens,
            )
    elif _realtime_config.mode != "pipeline":
        logger.warning(
            "[REALTIME] REALTIME_MODE=%r inconnu — le relais V1 (pipeline) "
            "s'appliquera", _realtime_config.mode,
        )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=9200)

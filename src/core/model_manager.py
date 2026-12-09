"""Model lifecycle manager with dynamic GPU swap."""

from enum import Enum
import asyncio
import time
import logging
from typing import Optional, Any, Callable

logger = logging.getLogger(__name__)


def _vram_gb() -> tuple:
    """Return (free_gb, total_gb) of GPU VRAM, or (0, 0) if unavailable."""
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info(0)
            return round(free / (1024 ** 3), 2), round(total / (1024 ** 3), 2)
    except Exception:
        pass
    return 0.0, 0.0


class ModelType(Enum):
    STT = "stt"
    TTS = "tts"


class ModelManager:
    """Manages dynamic loading/unloading of STT and TTS models.

    Constraints:
    - Only one model loaded at a time (VRAM limit 4GB)
    - Automatic swap when calling the other endpoint
    - Timeout timer: after SWAP_TIMEOUT_MINUTES without using the non-default model,
      unloads it and reloads the default model
    - Queue: in-progress requests finish, new ones wait for the swap
    """

    def __init__(self, default_model: ModelType = ModelType.STT, swap_timeout_minutes: int = 30):
        """Initialize the model manager.

        Args:
            default_model: The model to fallback to after timeout
            swap_timeout_minutes: Minutes of inactivity before auto-swap to default
        """
        self.default_model = default_model
        self.swap_timeout_minutes = swap_timeout_minutes
        
        # Engine registry
        self.engines = {}
        
        # Model state
        self.current_model: Optional[ModelType] = None
        self.loaded_model: Optional[Any] = None
        
        # Concurrency control
        self.lock = asyncio.Lock()
        self.is_swapping = False
        self.request_queue: asyncio.Queue = asyncio.Queue()
        
        # Timer management
        self.timeout_task: Optional[asyncio.Task] = None
        self.last_access_time: float = time.time()
        
        logger.info(
            "[MANAGER] Initialisé — modèle par défaut=%s, timeout=%smin",
            default_model.value,
            swap_timeout_minutes,
        )

    def register_engine(self, model_type: ModelType, engine: Any):
        """Register an engine (STT or TTS) for a model type.

        Args:
            model_type: Type of model (STT or TTS)
            engine: The engine instance (WhisperModel, TTSEngine, etc.)
        """
        self.engines[model_type] = engine
        logger.info("[MANAGER] Engine enregistré: %s", model_type.value)

    async def get_model(self, model_type: ModelType) -> Any:
        """Get a model with swap if necessary.

        If the requested model is not loaded:
        1. Mark is_swapping = True
        2. Wait for in-progress requests to finish
        3. Unload current model (del + torch.cuda.empty_cache())
        4. Load the new model
        5. Mark is_swapping = False
        6. Restart timeout timer

        Args:
            model_type: Type of model requested

        Returns:
            The loaded model instance
        """
        async with self.lock:
            # If already loaded, just update access time
            if self.current_model == model_type and self.loaded_model is not None:
                self.last_access_time = time.time()
                self._start_timeout_timer()
                return self.loaded_model

            # Mark swapping in progress
            self.is_swapping = True
            current = self.current_model.value if self.current_model else "aucun"
            logger.info(
                "[MANAGER] Swap demandé: %s -> %s (modèle chargé actuellement: %s)",
                current,
                model_type.value,
                current,
            )

            # Unload current model FIRST, then verify VRAM was actually freed
            # before loading the new model (anti-OOM on 4GB GPUs).
            if self.current_model is not None:
                await self.unload_current_model()

                # Give CUDA a moment to release memory, then check free VRAM.
                free_gb, _ = _vram_gb()
                if free_gb > 0 and free_gb < 1.5:
                    logger.warning(
                        "[MANAGER] VRAM libre faible après déchargement: %.2f Go — "
                        "nouveau chargement %s risque un OOM",
                        free_gb,
                        model_type.value,
                    )
                else:
                    logger.info(
                        "[MANAGER] VRAM libre après déchargement: %.2f Go", free_gb
                    )

            # Load the new model
            await self.load_model(model_type)
            
            # Update state
            self.current_model = model_type
            self.is_swapping = False
            self.last_access_time = time.time()
            
            # Restart timeout timer
            self._start_timeout_timer()
            
            free_gb, _ = _vram_gb()
            logger.info(
                "[MANAGER] Swap terminé: %s chargé — VRAM libre: %.2f Go",
                model_type.value,
                free_gb,
            )
            return self.loaded_model

    async def unload_current_model(self):
        """Unload the current model and free VRAM."""
        if self.loaded_model is None:
            return

        unloaded = self.current_model.value if self.current_model else "?"
        engine = self.engines.get(self.current_model)
        if engine and hasattr(engine, 'unload'):
            logger.info("[MANAGER] Déchargement %s...", unloaded)
            await engine.unload()
        
        # Clean up and clear GPU memory
        del self.loaded_model
        self.loaded_model = None
        
        # Clear GPU cache
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                free_gb, _ = _vram_gb()
                logger.info(
                    "[MANAGER] %s déchargé — VRAM GPU: libre=%.2f Go",
                    unloaded,
                    free_gb,
                )
        except Exception as e:
            logger.warning("[MANAGER] Échec du nettoyage GPU: %s", e)

    async def load_model(self, model_type: ModelType):
        """Load a specific model via registered engines.

        Args:
            model_type: Type of model to load
        """
        engine = self.engines.get(model_type)
        if engine is None:
            raise ValueError(f"No engine registered for model type: {model_type.value}")

        start_time = time.perf_counter()
        free_gb, total_gb = _vram_gb()
        logger.info(
            "[MANAGER] Chargement %s — VRAM GPU: libre=%.2f Go / totale=%.2f Go",
            model_type.value,
            free_gb,
            total_gb,
        )
        
        try:
            if hasattr(engine, 'load'):
                await engine.load()
            
            self.loaded_model = engine
            elapsed = time.perf_counter() - start_time
            free_gb_after, _ = _vram_gb()
            used_gb = round(total_gb - free_gb_after, 2) if total_gb > 0 else 0.0
            logger.info(
                "[MANAGER] %s chargé en %.1fs — VRAM utilisée: ~%.2f Go (libre=%.2f Go)",
                model_type.value,
                elapsed,
                used_gb,
                free_gb_after,
            )
        except Exception as e:
            elapsed = time.perf_counter() - start_time
            logger.error(
                "[MANAGER] Échec du chargement %s après %.1fs: %s",
                model_type.value,
                elapsed,
                e,
            )
            raise

    async def process_request(self, model_type: ModelType, request_func: Callable):
        """Process a request with queue management and automatic swap.

        Args:
            model_type: Type of model needed for this request
            request_func: Async function that takes the model and returns a result

        Returns:
            The result of the request function
        """
        # Wait for model to be ready (handles swapping)
        model = await self.get_model(model_type)
        
        # Execute the request
        return await request_func(model)

    def _cancel_timer(self):
        """Annule le timer de timeout en cours (utilisé notamment en fin de test)."""
        if self.timeout_task is not None and not self.timeout_task.done():
            self.timeout_task.cancel()

    def _start_timeout_timer(self):
        """Start the timeout timer for automatic swap."""
        # Cancel existing timer if any
        if self.timeout_task is not None and not self.timeout_task.done():
            self.timeout_task.cancel()

        # Schedule new timeout check
        self.timeout_task = asyncio.create_task(self._timeout_check())
        logger.info("[MANAGER] Timer de timeout démarré: %smin", self.swap_timeout_minutes)

    async def _timeout_check(self):
        """Check timeout and swap to default model if needed."""
        try:
            # Wait for the timeout duration
            await asyncio.sleep(self.swap_timeout_minutes * 60)
            
            # Check if we should swap back to default
            if (
                self.current_model is not None
                and self.current_model != self.default_model
                and not self.is_swapping
            ):
                elapsed = time.time() - self.last_access_time
                if elapsed >= (self.swap_timeout_minutes * 60):
                    logger.info(
                        "[MANAGER] Timeout atteint (%smin) — swap vers le modèle par défaut %s",
                        self.swap_timeout_minutes,
                        self.default_model.value,
                    )
                    await self.get_model(self.default_model)
                    
        except asyncio.CancelledError:
            # Timer was cancelled (new request or model swap)
            logger.debug("[MANAGER] Timer de timeout annulé")
        except Exception as e:
            logger.error("[MANAGER] Échec du timer de timeout: %s", e)

    def get_status(self) -> dict:
        """Get current status: loaded model, VRAM, queue length, is_swapping.

        Returns:
            Dictionary with status information
        """
        vram_used = 0.0
        vram_total = 0.0
        
        try:
            import torch
            if torch.cuda.is_available():
                vram_used = torch.cuda.memory_allocated(0) / (1024 ** 2)
                vram_total = torch.cuda.get_device_properties(0).total_memory / (1024 ** 2)
        except Exception:
            pass

        return {
            "current_model": self.current_model.value if self.current_model else None,
            "loaded": self.loaded_model is not None,
            "is_swapping": self.is_swapping,
            "queue_length": self.request_queue.qsize(),
            "vram_used_mb": round(vram_used, 2),
            "vram_total_mb": round(vram_total, 2),
            "timeout_minutes": self.swap_timeout_minutes,
        }
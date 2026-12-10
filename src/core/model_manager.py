"""Model lifecycle manager with dynamic GPU swap."""

import os
from enum import Enum
import asyncio
import time
import logging
from typing import Optional, Any, Callable

logger = logging.getLogger(__name__)

# Estimation VRAM (Go) requise pour charger le second modèle en mode keep-both :
# Whisper large-v3 (~2,3 Go) + XTTS-v2 (~2,5 Go) ≈ 4,8 Go, arrondi à 5 Go.
KEEP_BOTH_REQUIRED_VRAM_GB = 5.0
# Marge de sécurité VRAM (Go) devant rester libre après le chargement des deux modèles.
KEEP_BOTH_VRAM_MARGIN_GB = 1.0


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

    Mode "keep both" (env KEEP_BOTH_MODELS=true, ou paramètre keep_both=True) :
    les DEUX modèles restent chargés en mémoire simultanément, le swap et le
    timer de timeout sont désactivés. Si la VRAM libre est insuffisante, le
    manager retombe automatiquement sur le mode swap classique.
    """

    def __init__(
        self,
        default_model: ModelType = ModelType.STT,
        swap_timeout_minutes: int = 30,
        keep_both: Optional[bool] = None,
    ):
        """Initialize the model manager.

        Args:
            default_model: The model to fallback to after timeout
            swap_timeout_minutes: Minutes of inactivity before auto-swap to default
            keep_both: If True, keep both models loaded (no swap). Defaults to
                the KEEP_BOTH_MODELS environment variable (false if unset).
        """
        if keep_both is None:
            keep_both = os.getenv("KEEP_BOTH_MODELS", "false").strip().lower() == "true"
        self.default_model = default_model
        self.swap_timeout_minutes = swap_timeout_minutes
        self.keep_both = keep_both
        
        # Engine registry
        self.engines = {}
        
        # Model state
        self.current_model: Optional[ModelType] = None
        self.loaded_model: Optional[Any] = None
        # Modèles chargés en mode keep-both (vide sinon)
        self.loaded_models: set = set()
        
        # Concurrency control
        self.lock = asyncio.Lock()
        self.is_swapping = False
        self.request_queue: asyncio.Queue = asyncio.Queue()
        
        # Timer management
        self.timeout_task: Optional[asyncio.Task] = None
        self.last_access_time: float = time.time()
        
        if keep_both:
            logger.info(
                "[MANAGER] Initialisé — Mode KEEP_BOTH activé — modèle par défaut=%s, "
                "timeout swap désactivé",
                default_model.value,
            )
        else:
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

    def _get_engine(self, model_type: ModelType):
        """Return the engine instance for a model type, or None."""
        return self.engines.get(model_type)

    async def startup_load(self) -> bool:
        """Load models at startup, honoring the keep-both mode.

        In keep-both mode: load both models sequentially, checking free VRAM
        before the second one. If VRAM is insufficient, log a WARN and fall
        back to the classic single-model (swap) behavior.

        Returns:
            True if keep-both mode ended up active (both models loaded),
            False otherwise (single model loaded, or plain startup failure).
        """
        if not self.keep_both:
            return False

        logger.info("[MANAGER] Mode KEEP_BOTH activé — chargement des 2 modèles...")

        # Load both models, default first
        order = [self.default_model]
        other = ModelType.TTS if self.default_model == ModelType.STT else ModelType.STT
        order.append(other)

        try:
            for model_type in order:
                engine = self._get_engine(model_type)
                if engine is None:
                    raise ValueError(
                        f"No engine registered for model type: {model_type.value}"
                    )

                # VRAM check before loading the second model
                if len(self.loaded_models) > 0:
                    ok, msg = self._check_vram_for_keep_both(model_type)
                    if not ok:
                        logger.warning(
                            "[MANAGER] %s — fallback swap classique (un seul modèle chargé)",
                            msg,
                        )
                        # Keep what is already loaded, act like single-model mode
                        self.keep_both = False
                        return False

                await self.load_model(model_type)
                self.loaded_models.add(model_type)
                # Track the most recently loaded as "current" for compatibility
                self.current_model = model_type
                self.loaded_model = engine

                free_gb, _ = _vram_gb()
                logger.info(
                    "[MANAGER] %s chargé — VRAM libre: %.2f Go",
                    model_type.value,
                    free_gb,
                )

            logger.info(
                "[MANAGER] Les 2 modèles sont actifs, swap désactivé — "
                "VRAM libre: %.2f Go",
                _vram_gb()[0],
            )
            return True
        except Exception as e:
            logger.error(
                "[MANAGER] Échec du chargement keep-both: %s — "
                "fallback swap classique",
                e,
            )
            # Partial failure: fall back to classic single-model mode
            self.keep_both = False
            return False

    def _check_vram_for_keep_both(self, model_type: ModelType) -> tuple:
        """Check that enough free VRAM remains for keep-both mode.

        Estimation: free VRAM must cover KEEP_BOTH_REQUIRED_VRAM_GB minus
        KEEP_BOTH_VRAM_MARGIN_GB. If VRAM info is unavailable, the check is
        skipped (returns True) — never crash on missing telemetry.

        Returns:
            (ok, message)
        """
        free_gb, total_gb = _vram_gb()
        if total_gb <= 0:
            # VRAM info unavailable (no CUDA / torch error): don't block.
            logger.warning(
                "[MANAGER] Information VRAM indisponible pour %s — "
                "chargement proceed sans vérification",
                model_type.value,
            )
            return True, "VRAM indisponible"

        required = max(KEEP_BOTH_REQUIRED_VRAM_GB - KEEP_BOTH_VRAM_MARGIN_GB, 0.0)
        # Marge à préserver : GPU free - 1 Go
        if free_gb - KEEP_BOTH_VRAM_MARGIN_GB < required:
            return False, (
                f"Vérification VRAM pour {model_type.value}: libre={free_gb:.1f} Go, "
                f"estimation requise={KEEP_BOTH_REQUIRED_VRAM_GB:.1f} Go → INSUFFISANT"
            )
        return True, f"Vérification VRAM pour {model_type.value}: libre={free_gb:.1f} Go → OK"

    async def unload_all_models(self):
        """Unload every model loaded in keep-both mode."""
        async with self.lock:
            for model_type in list(self.loaded_models):
                engine = self._get_engine(model_type)
                if engine and hasattr(engine, "unload"):
                    try:
                        await engine.unload()
                        logger.info("[MANAGER] %s déchargé", model_type.value)
                    except Exception as e:
                        logger.warning(
                            "[MANAGER] Échec du déchargement %s: %s",
                            model_type.value,
                            e,
                        )
            self.loaded_models.clear()
            self.current_model = None
            self.loaded_model = None
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
            except Exception as e:
                logger.warning("[MANAGER] Échec du nettoyage GPU: %s", e)

    async def get_model(self, model_type: ModelType) -> Any:
        """Get a model with swap if necessary.

        In keep-both mode, if the model is already loaded it is returned
        directly (no swap). If it is not loaded (edge case), it is loaded
        on demand without unloading the other model.

        If the requested model is not loaded (swap mode):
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
            # Keep-both mode: model already loaded? Return it, no swap, no timer.
            if self.keep_both and model_type in self.loaded_models:
                engine = self._get_engine(model_type)
                if engine is not None:
                    self.last_access_time = time.time()
                    return engine

            # If already loaded, just update access time
            if self.current_model == model_type and self.loaded_model is not None:
                self.last_access_time = time.time()
                if not self.keep_both:
                    self._start_timeout_timer()
                return self.loaded_model

            # Keep-both mode: load on demand WITHOUT unloading the other model
            if self.keep_both:
                engine = self._get_engine(model_type)
                if engine is None:
                    raise ValueError(
                        f"No engine registered for model type: {model_type.value}"
                    )
                await self.load_model(model_type)
                self.loaded_models.add(model_type)
                self.current_model = model_type
                self.loaded_model = engine
                return engine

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
            if self.keep_both:
                self.loaded_models.add(model_type)
            
            # Restart timeout timer (disabled in keep-both mode)
            if not self.keep_both:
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
        if self.keep_both:
            # Keep-both mode: unload ALL loaded models
            await self.unload_all_models()
            return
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
        """Start the timeout timer for automatic swap.

        No-op in keep-both mode: both models stay loaded, no timeout swap.
        """
        if self.keep_both:
            return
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
            # Mode keep-both : liste des modèles chargés (ex. ["stt", "tts"])
            "keep_both": self.keep_both,
            "loaded_models": sorted(m.value for m in self.loaded_models),
        }
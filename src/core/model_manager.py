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
    """Return (free_gb, total_gb) of GPU VRAM.

    RC4 fix : retourne explicitement ``(None, None)`` quand la mesure est
    indisponible (pas de CUDA, driver/``mem_get_info`` en erreur) au lieu de
    ``(0.0, 0.0)`` qui était ambigu (0 Go réel vs. mesure impossible). Un
    WARNING clair est loggé dans ce cas. Les appelants doivent traiter
    ``None`` comme "information indisponible" et non comme "0 Go".

    Returns:
        (free_gb, total_gb) arrondis au centième de Go, ou (None, None) si la
        mesure n'est pas disponible.
    """
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info(0)
            return round(free / (1024 ** 3), 2), round(total / (1024 ** 3), 2)
        logger.warning("[MANAGER] Mesure VRAM indisponible: pas de CUDA détecté")
    except Exception as e:
        logger.warning(
            "[MANAGER] Mesure VRAM indisponible (mem_get_info en erreur): %s", e
        )
    return None, None


def _free_vram_after_release(attempts: int = 3, delay_s: float = 0.2) -> Optional[float]:
    """Lit la VRAM libre après un ``synchronize()``, avec brève attente.

    RC4 fix : la libération mémoire par le driver est asynchrone — lire la
    VRAM immédiatement après ``empty_cache()``/``synchronize()`` peut renvoyer
    une valeur trompeuse ("libre: 0.02 Go"). On tente donc jusqu'à 3 lectures
    espacées de 200 ms, en retenant la première valeur non nulle (la VRAM libre
    croît au fil de la libération driver). Retourne ``None`` si la mesure est
    indisponible.
    """
    last: Optional[float] = None
    for attempt in range(max(1, attempts)):
        free, _ = _vram_gb()
        if free is None:
            return None
        last = free
        if free > 0.0:
            return free
        if attempt < attempts - 1:
            time.sleep(delay_s)
    return last


class ModelType(Enum):
    STT = "stt"
    TTS = "tts"


# Estimation de la VRAM occupée par chaque modèle (Go), utilisée pour réserver
# la part des autres modèles lors du calcul de chunking/batch.
MODEL_VRAM_ESTIMATE_GB = {
    ModelType.STT: 2.3,
    ModelType.TTS: 2.5,
}


def _is_cuda_oom(exc: BaseException) -> bool:
    """Return True if the exception is a CUDA out-of-memory error.

    Handles every shape a CUDA OOM can take:
    - ``torch.cuda.OutOfMemoryError`` (torch >= 1.13)
    - ``RuntimeError`` whose message mentions "out of memory" / "CUDA out of memory"
    - OOM raised while loading a model and wrapped in another exception type
      (chained exceptions are inspected too)

    Never raises: an inspection failure must not mask the original error.
    """
    try:
        import torch

        oom_type = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", None)
        if oom_type is not None and isinstance(exc, oom_type):
            return True
    except Exception:
        pass

    seen = set()
    current: Optional[BaseException] = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, RuntimeError):
            message = str(current).lower()
            if "out of memory" in message:
                return True
            if "cuda" in message and ("oom" in message or "alloc" in message):
                return True
        current = current.__cause__ or current.__context__

    return False


def _other_model(model_type: ModelType) -> ModelType:
    """Return the other model type (STT <-> TTS)."""
    return ModelType.TTS if model_type == ModelType.STT else ModelType.STT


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
        oom_eviction: Optional[bool] = None,
    ):
        """Initialize the model manager.

        Args:
            default_model: The model to fallback to after timeout
            swap_timeout_minutes: Minutes of inactivity before auto-swap to default
            keep_both: If True, keep both models loaded (no swap). Defaults to
                the KEEP_BOTH_MODELS environment variable (false if unset).
            oom_eviction: If True, on a real CUDA OOM the OTHER model is
                unloaded to free VRAM and the request is retried once. Defaults
                to the OOM_EVICTION environment variable, itself defaulting to
                True in keep-both mode and False in swap mode.
        """
        if keep_both is None:
            keep_both = os.getenv("KEEP_BOTH_MODELS", "false").strip().lower() == "true"
        self.default_model = default_model
        self.swap_timeout_minutes = swap_timeout_minutes
        self.keep_both = keep_both

        if oom_eviction is None:
            oom_eviction = os.getenv("OOM_EVICTION", "true" if keep_both else "false").strip().lower() == "true"
        self.oom_eviction = oom_eviction
        # Modèles déchargés par éviction OOM (à recharger si la VRAM le permet)
        self.evicted_models: list = []
        # Tâches de fond (fire-and-forget, ex. rechargement TTS) — empêche le
        # ramassage (GC) avant leur terminaison.
        self._background_tasks: set = set()
        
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

        # Realtime Voice provider (/v1/realtime) : verrou de session. Tant
        # qu'au moins une session realtime est active, le timer de swap
        # automatique et l'éviction OOM sont suspendus (les deux modèles
        # realtime — Whisper + XTTS — doivent rester stables en VRAM).
        self.realtime_active = False
        self._realtime_session_count = 0
        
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
        if self.oom_eviction:
            logger.info(
                "[MANAGER] Éviction OOM activée — en cas d'OOM, l'autre modèle est "
                "déchargé puis la requête est réessayée une fois"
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

    def get_other_models_vram_gb(self, exclude: ModelType) -> float:
        """Return the estimated VRAM (GB) of OTHER loaded models.

        Used to reserve VRAM for co-loaded models (keep-both mode, e.g. XTTS)
        when computing the chunking/batch size.

        Args:
            exclude: Model type to exclude from the estimate (the one about to
                be used).

        Returns:
            Estimated VRAM in GB of the other loaded models. Returns 0.0 in
            swap mode (only one model loaded) or when no other model is loaded.
        """
        if not self.keep_both:
            # Swap mode: only one model is loaded at a time — no reservation.
            return 0.0

        total = 0.0
        for model_type in self.loaded_models:
            if model_type != exclude:
                total += MODEL_VRAM_ESTIMATE_GB.get(model_type, 0.0)

        if total > 0:
            logger.debug(
                "[MANAGER] VRAM réservée (autres modèles): %.2f Go (exclu: %s)",
                total,
                exclude.value,
            )
        return total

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
                    "[MANAGER] %s chargé — VRAM libre: %s Go",
                    model_type.value,
                    "n/d" if free_gb is None else f"{free_gb:.2f}",
                )

            _free_after, _ = _vram_gb()
            logger.info(
                "[MANAGER] Les 2 modèles sont actifs, swap désactivé — "
                "VRAM libre: %s Go",
                "n/d" if _free_after is None else f"{_free_after:.2f}",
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

        Formula: free VRAM must cover MODEL_VRAM_ESTIMATE_GB[TTS] + margin,
        where margin is configurable via KEEP_BOTH_VRAM_MARGIN_GB (default 1.0).
        
        With margin=1.0: required = 2.5 + 1.0 = 3.5 Go
        With margin=0.5: required = 2.5 + 0.5 = 3.0 Go
        With margin=0.1: required = 2.5 + 0.1 = 2.6 Go
        
        If VRAM info is unavailable, the check is skipped (returns True) —
        never crash on missing telemetry.

        Returns:
            (ok, message)
        """
        import os
        
        # Get configurable margin from environment
        try:
            margin = float(os.getenv("KEEP_BOTH_VRAM_MARGIN_GB", "1.0"))
        except ValueError:
            margin = 1.0  # Fallback to default
        
        free_gb, total_gb = _vram_gb()
        # RC4 fix : ``None`` signifie "mesure indisponible" (et non "0 Go") —
        # on ne bloque jamais un chargement sur une information manquante.
        if free_gb is None or total_gb is None or total_gb <= 0:
            # VRAM info unavailable (no CUDA / torch error): don't block.
            logger.warning(
                "[MANAGER] Information VRAM indisponible pour %s — "
                "chargement proceed sans vérification",
                model_type.value,
            )
            return True, "VRAM indisponible"

        # New formula: required = TTS model estimate + configurable margin
        required = MODEL_VRAM_ESTIMATE_GB[ModelType.TTS] + margin
        
        if margin <= 0:
            logger.warning(
                "[MANAGER] Marge VRAM nulle ou négative (%.1f Go) — risque d'OOM élevé!",
                margin,
            )

        if free_gb < required:
            return False, (
                f"Vérification VRAM pour {model_type.value}: libre={free_gb:.2f} Go, "
                f"estimation requise={required:.2f} Go (marge={margin:.1f} Go) → INSUFFISANT"
            )
        return True, f"Vérification VRAM pour {model_type.value}: libre={free_gb:.2f} Go, estimation requise={required:.2f} Go (marge={margin:.1f} Go) → OK"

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

                # Give CUDA a moment to release memory (RC4 : la libération
                # driver est asynchrone — attente de 3 x 200 ms), then check
                # free VRAM. None = mesure indisponible : ne pas bloquer.
                free_gb = _free_vram_after_release()
                if free_gb is not None and free_gb < 1.5:
                    logger.warning(
                        "[MANAGER] VRAM libre faible après déchargement: %.2f Go — "
                        "nouveau chargement %s risque un OOM",
                        free_gb,
                        model_type.value,
                    )
                else:
                    logger.info(
                        "[MANAGER] VRAM libre après déchargement: %s Go",
                        "n/d" if free_gb is None else f"{free_gb:.2f}",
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
                "[MANAGER] Swap terminé: %s chargé — VRAM libre: %s Go",
                model_type.value,
                "n/d" if free_gb is None else f"{free_gb:.2f}",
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
                free_gb = _free_vram_after_release()
                logger.info(
                    "[MANAGER] %s déchargé — VRAM GPU: libre=%s Go",
                    unloaded,
                    "n/d" if free_gb is None else f"{free_gb:.2f}",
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
            "[MANAGER] Chargement %s — VRAM GPU: libre=%s Go / totale=%s Go",
            model_type.value,
            "n/d" if free_gb is None else f"{free_gb:.2f}",
            "n/d" if total_gb is None else f"{total_gb:.2f}",
        )
        
        try:
            if hasattr(engine, 'load'):
                await engine.load()
            
            self.loaded_model = engine
            elapsed = time.perf_counter() - start_time
            free_gb_after, _ = _vram_gb()
            used_gb = (
                round(total_gb - free_gb_after, 2)
                if total_gb and free_gb_after is not None
                else None
            )
            logger.info(
                "[MANAGER] %s chargé en %.1fs — VRAM utilisée: ~%s Go (libre=%s Go)",
                model_type.value,
                elapsed,
                "n/d" if used_gb is None else f"{used_gb:.2f}",
                "n/d" if free_gb_after is None else f"{free_gb_after:.2f}",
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

    def _eviction_enabled(self, evict_on_oom: bool) -> bool:
        """Return whether OOM eviction applies to this request.

        Eviction only makes sense when more than one model is loaded (keep-both
        mode). It can be forced on/off per call and globally via OOM_EVICTION.

        Pendant une session realtime active, l'éviction est BLOQUÉE : décharger
        un modèle en plein tour vocale provoquerait des latences de plusieurs
        secondes (rechargement) coupant la conversation.
        """
        if self.realtime_active:
            return False
        if not evict_on_oom:
            return False
        return self.oom_eviction and self.keep_both and len(self.loaded_models) > 1

    async def _evict_model(self, model_type: ModelType) -> Optional[float]:
        """Unload a model and free the GPU cache. Returns free VRAM (GB).

        RC4 fix : après ``synchronize()``, la libération driver est
        asynchrone — on attend brièvement (3 x 200 ms) avant de lire la VRAM
        pour éviter le log trompeur "libre: 0.02 Go". Retourne ``None`` quand
        la mesure est indisponible.
        """
        engine = self._get_engine(model_type)
        if engine is not None and hasattr(engine, "unload"):
            try:
                await engine.unload()
            except Exception as e:
                logger.warning(
                    "[MANAGER] Échec du déchargement %s pendant l'éviction OOM: %s",
                    model_type.value,
                    e,
                )

        self.loaded_models.discard(model_type)
        if self.current_model == model_type:
            self.current_model = None
            self.loaded_model = None

        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
        except Exception as e:
            logger.warning("[MANAGER] Échec du nettoyage GPU: %s", e)

        return _free_vram_after_release()

    async def evict_both_for_stt(self) -> float:
        """Décharge STT ET TTS pour libérer un maximum de VRAM (mode swap).

        Stratégie « swap complet » : quand les chunks restent en OOM même après
        l'éviction du seul modèle co-chargé (~2.5 Go libérés), Whisper large-v3
        peut avoir besoin de davantage de VRAM que disponible, ou la
        fragmentation CUDA peut bloquer l'allocation. Décharger les DEUX modèles
        libère alors ~5 Go : Whisper peut être rechargé seul avec ~5 Go libres.

        Appelé depuis le thread worker du chunker (cascade OOM) via un callback
        synchrone : les engines sont déchargés via ``unload_sync()`` quand
        disponible (pas d'event loop requis), sinon via ``unload()``.

        Returns:
            VRAM libre après décharge (Go). 0.0 si l'information n'est pas
            disponible.
        """
        free_before, _ = _vram_gb()
        logger.warning(
            "[OOM Cascade] VRAM insuffisante — décharge des 2 modèles pour "
            "maximiser VRAM (libre avant: %.2f Go)",
            free_before,
        )

        # Décharger chaque modèle chargé (STT et TTS en mode keep-both).
        for model_type in list(self.loaded_models):
            engine = self._get_engine(model_type)
            if engine is None:
                continue
            try:
                if hasattr(engine, "unload_sync"):
                    engine.unload_sync()
                elif hasattr(engine, "unload"):
                    # async unloading may need the event loop — handle both
                    # contexts (worker thread vs. event loop) gracefully.
                    try:
                        import asyncio as _asyncio
                        _asyncio.get_running_loop()
                        await engine.unload()
                    except RuntimeError:
                        if hasattr(engine, "unload_sync"):
                            engine.unload_sync()
                        else:
                            _asyncio.run(engine.unload())
            except Exception as e:
                logger.warning(
                    "[OOM Cascade] Échec du déchargement %s: %s",
                    model_type.value,
                    e,
                )
            self.loaded_models.discard(model_type)
            if self.current_model == model_type:
                self.current_model = None
                self.loaded_model = None

        # FIX Bug #3 : après un OOM (et au-delà de empty_cache()), la VRAM
        # peut rester "pinned" par le contexte CUDA corrompu. On appelle le
        # reset complet (empty_cache + synchronize + ipc_collect) et on log
        # la VRAM APRÈS le reset pour confirmer la libération.
        try:
            from src.stt.core.memory import reset_cuda_context
            reset_cuda_context()
        except Exception as e:
            logger.warning(
                "[OOM Cascade] Échec du reset CUDA après décharge: %s", e
            )

        # Marquer les DEUX modèles comme évacués (rechargés à la demande ou en
        # arrière-plan après la transcription via reload_tts_background).
        for model_type in (ModelType.STT, ModelType.TTS):
            if model_type not in self.evicted_models:
                self.evicted_models.append(model_type)

        free_after = _free_vram_after_release()
        def _fmt(v):
            return "n/d" if v is None else f"{v:.2f}"

        _delta = (
            "n/d"
            if free_after is None or free_before is None
            else f"{free_after - free_before:.2f}"
        )
        logger.warning(
            "[OOM Cascade] STT déchargé, TTS déchargé — VRAM libre: %s Go "
            "(libre avant: %s, libéré: %s Go)",
            _fmt(free_after),
            _fmt(free_before),
            _delta,
        )
        return free_after

    # RC5 fix : délais (secondes) des tentatives de rechargement TTS après un
    # échec (3 tentatives au total, backoff croissant). Surchargeable via
    # TTS_RELOAD_RETRY_DELAYS (ex. "30,120").
    TTS_RELOAD_RETRY_DELAYS: list = [30.0, 120.0]

    async def reload_tts_background(self) -> bool:
        """Recharge TTS en arrière-plan (fire-and-forget, ne bloque pas la réponse).

        Utilisé après une transcription en mode swap (les 2 modèles ont été
        déchargés) : le client a reçu sa réponse, le rechargement de XTTS se
        fait en tâche de fond pour ne pas retarder la réponse.

        Returns:
            True si le rechargement a été planifié (ou terminé), False sinon
            (TTS déjà chargé, pas de TTS, ou boucle d'event loop indisponible).
        """
        if not self.keep_both:
            return False
        if ModelType.TTS in self.loaded_models:
            return False
        engine = self._get_engine(ModelType.TTS)
        if engine is None:
            return False

        logger.info("[MANAGER] Rechargement TTS en arrière-plan")

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop is not None:
            # Tâche de fond sur la boucle en cours (fire-and-forget).
            task = loop.create_task(self._reload_tts_task())
            # Empêcher le ramassage (GC) de la tâche avant sa fin.
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)
        else:
            # Pas de boucle en cours : lancer dans une boucle dédiée.
            import threading

            def _run():
                async def _main():
                    await self._reload_tts_task()

                try:
                    asyncio.run(_main())
                except Exception as e:
                    logger.warning(
                        "[MANAGER] Échec du rechargement TTS en arrière-plan: %s", e
                    )

            threading.Thread(
                target=_run, name="tts-reload-bg", daemon=True
            ).start()
        return True

    async def _reload_tts_task(self):
        """Coroutine de rechargement TTS en arrière-plan (best-effort).

        RC5 fix : au lieu d'un seul échec définitif, le rechargement est
        reprogrammé jusqu'à 3 tentatives espacées (30 s puis 2 min, via le
        même mécanisme de scheduling que ``routes._schedule_tts_reload``).
        ``_reload_evicted_model`` retourne True/False ; en cas d'échec, le
        modèle reste dans ``evicted_models`` et une nouvelle tentative est
        planifiée. Chaque tentative est loggée.
        """
        attempt = getattr(self, "_tts_reload_attempt", 0) + 1
        self._tts_reload_attempt = attempt
        try:
            # _reload_evicted_model logue déjà l'échec éventuel.
            reloaded = await self._reload_evicted_model(ModelType.TTS, attempt=attempt)
            if reloaded or ModelType.TTS in self.loaded_models:
                self._tts_reload_attempt = 0
                free_gb, _ = _vram_gb()
                logger.info(
                    "[MANAGER] TTS rechargé (tentative %d) — VRAM libre: %s Go",
                    attempt,
                    "n/d" if free_gb is None else f"{free_gb:.2f}",
                )
                return
            # Échec : reprogrammer une tentative si le backoff n'est pas épuisé.
            self._schedule_tts_reload_retry()
        except Exception as e:
            logger.warning(
                "[MANAGER] Échec du rechargement TTS en arrière-plan (tentative %d): %s",
                attempt,
                e,
            )
            self._schedule_tts_reload_retry()

    def _schedule_tts_reload_retry(self) -> None:
        """Reprogramme une tentative de rechargement TTS avec backoff (RC5).

        Délais configurables via ``TTS_RELOAD_RETRY_DELAYS`` (ex. "30,120",
        défaut 30 s puis 2 min). Utilise le mécanisme de scheduling existant
        (``asyncio.call_later`` sur la boucle en cours, sinon thread dédié).
        """
        delays = self.TTS_RELOAD_RETRY_DELAYS
        attempt = getattr(self, "_tts_reload_attempt", 1)
        if attempt > len(delays):
            logger.warning(
                "[MANAGER] TTS non rechargé après %d tentatives — sera chargé "
                "à la demande",
                attempt - 1,
            )
            self._tts_reload_attempt = 0
            return

        delay = delays[attempt - 1]
        logger.info(
            "[MANAGER] Nouvelle tentative de rechargement TTS dans %.0fs "
            "(tentative %d/%d)",
            delay,
            attempt + 1,
            len(delays) + 1,
        )

        try:
            loop = asyncio.get_running_loop()
            handle = loop.call_later(delay, lambda: self._spawn_tts_reload())
            self._background_tasks.add(handle)
        except RuntimeError:
            # Pas de boucle en cours : thread dédié avec attente.
            import threading

            def _run():
                time.sleep(delay)
                try:
                    asyncio.run(self._reload_tts_task())
                except Exception as e:
                    logger.warning(
                        "[MANAGER] Échec du rechargement TTS différé: %s", e
                    )

            threading.Thread(target=_run, name="tts-reload-retry", daemon=True).start()

    def _spawn_tts_reload(self) -> None:
        """Déclenche une tentative de rechargement TTS (call_later, RC5)."""
        try:
            loop = asyncio.get_running_loop()
            task = loop.create_task(self._reload_tts_task())
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)
        except RuntimeError:
            import threading

            threading.Thread(
                target=lambda: asyncio.run(self._reload_tts_task()),
                name="tts-reload-retry",
                daemon=True,
            ).start()

    async def _reload_evicted_model(
        self, model_type: ModelType, attempt: int = 1
    ) -> bool:
        """Try to reload a model evicted by OOM eviction, if VRAM allows it.

        RC5 fix : retourne True si le rechargement a réussi, False sinon. À
        chaque transition, les ensembles ``evicted_models``/``loaded_models``
        sont réconciliés (retrait de ``evicted_models`` au succès, remise en
        cas d'échec). Best-effort : aucun échec n'est propagé — le modèle sera
        rechargé à la demande ou reprogrammé (TTS via
        ``_schedule_tts_reload_retry``).

        Returns:
            True si le modèle est rechargé et présent dans
            ``loaded_models``, False sinon.
        """
        engine = self._get_engine(model_type)
        if engine is None:
            return False

        try:
            margin = float(os.getenv("KEEP_BOTH_VRAM_MARGIN_GB", "1.0"))
        except ValueError:
            margin = 1.0

        required = MODEL_VRAM_ESTIMATE_GB.get(model_type, 0.0) + margin
        free_gb, total_gb = _vram_gb()
        # RC4 fix : une mesure VRAM indisponible (None) ne doit jamais bloquer
        # un rechargement — on tente le chargement quand même.
        if total_gb is not None and free_gb is not None and total_gb > 0 and free_gb < required:
            logger.warning(
                "[MANAGER] %s non rechargé (tentative %d, VRAM insuffisante: "
                "libre=%.2f Go, requis=%.2f Go) — sera chargé à la demande",
                model_type.value,
                attempt,
                free_gb,
                required,
            )
            # Réconciliation : le modèle reste dans evicted_models.
            if model_type not in self.evicted_models:
                self.evicted_models.append(model_type)
            return False

        try:
            await self.load_model(model_type)
            self.loaded_models.add(model_type)
            # Réconciliation des ensembles au succès.
            if model_type in self.evicted_models:
                self.evicted_models.remove(model_type)
            free_gb_after, _ = _vram_gb()
            logger.info(
                "[MANAGER] %s rechargé après requête (tentative %d, libre: %s Go)",
                model_type.value,
                attempt,
                "n/d" if free_gb_after is None else f"{free_gb_after:.2f}",
            )
            return True
        except Exception as e:
            logger.warning(
                "[MANAGER] Échec du rechargement de %s après éviction OOM "
                "(tentative %d): %s",
                model_type.value,
                attempt,
                e,
            )
            # Réconciliation : le modèle reste dans evicted_models (déjà le cas
            # s'il y a été ajouté ; on s'assure qu'il n'est pas dans loaded).
            self.loaded_models.discard(model_type)
            if model_type not in self.evicted_models:
                self.evicted_models.append(model_type)
            return False

    async def _run_with_oom_eviction(
        self,
        model_type: ModelType,
        request_func: Callable,
        model: Any,
    ):
        """Run a request, evicting the other model on a real CUDA OOM.

        On OOM: unload the OTHER model, free the GPU cache, then retry the
        request exactly once (a second OOM is propagated, no loop).
        Evicted models are reloaded afterwards if VRAM allows it.
        """
        other = _other_model(model_type)
        local_evicted: list = []

        try:
            try:
                result = await request_func(model)
            except Exception as e:
                if not _is_cuda_oom(e):
                    raise
                free_before, _ = _vram_gb()
                logger.warning(
                    "[MANAGER] OOM détecté sur %s — déchargement de %s "
                    "(libre avant: %s Go)",
                    model_type.value,
                    other.value,
                    "n/d" if free_before is None else f"{free_before:.2f}",
                )
                free_after = await self._evict_model(other)
                if other not in self.evicted_models:
                    self.evicted_models.append(other)
                local_evicted.append(other)
                logger.warning(
                    "[MANAGER] %s déchargé — VRAM libre: %s Go — retry %s",
                    other.value,
                    "n/d" if free_after is None else f"{free_after:.2f}",
                    model_type.value,
                )
                # Single retry only — a second OOM is propagated as-is.
                result = await request_func(model)
                logger.info(
                    "[MANAGER] Requête %s réussie après éviction", model_type.value
                )
            return result
        except Exception as e:
            if _is_cuda_oom(e):
                _persist_free, _ = _vram_gb()
                logger.error(
                    "[MANAGER] OOM persistant sur %s après éviction de %s "
                    "(libre: %s Go) — erreur propagée",
                    model_type.value,
                    other.value,
                    "n/d" if _persist_free is None else f"{_persist_free:.2f}",
                )
            raise
        finally:
            # Restore the keep-both state: reload the model(s) evicted by THIS
            # request only (a concurrent request may own other evictions).
            for evicted_model in local_evicted:
                await self._reload_evicted_model(evicted_model)

    async def process_request(
        self,
        model_type: ModelType,
        request_func: Callable,
        evict_on_oom: bool = False,
    ):
        """Process a request with queue management, swap and OOM eviction.

        Args:
            model_type: Type of model needed for this request
            request_func: Async function taking the model and returning a result
            evict_on_oom: If True (and OOM_EVICTION / keep-both allow it), a real
                CUDA OOM unloads the OTHER model to free VRAM, then the request
                is retried once.

        Returns:
            The result of the request function
        """
        # Wait for model to be ready (handles swapping)
        model = await self.get_model(model_type)

        if self._eviction_enabled(evict_on_oom):
            return await self._run_with_oom_eviction(model_type, request_func, model)

        # Execute the request
        return await request_func(model)

    def acquire_realtime_session(self):
        """Marque une session Realtime active (verrou realtime).

        Effets pendant la session :
        - le timer de swap automatique est annulé et ne redémarrera pas
          (``_start_timeout_timer`` devient un no-op) ;
        - l'éviction OOM est bloquée (``_eviction_enabled`` retourne False) :
          Whisper et XTTS doivent rester chargés pour la durée du tour.

        Compteur : plusieurs sessions concurrentes sont supportées — le
        verrou ne relâche qu'à la dernière (``release_realtime_session``).
        """
        self._realtime_session_count += 1
        if not self.realtime_active:
            self.realtime_active = True
            # Annule un éventuel timer de swap en attente.
            self._cancel_timer()
            logger.info(
                "[MANAGER] Session realtime active — timer swap et éviction "
                "OOM suspendus (%d session(s))",
                self._realtime_session_count,
            )

    def release_realtime_session(self):
        """Relâche le verrou realtime (appelé à la fermeture de chaque session)."""
        self._realtime_session_count = max(0, self._realtime_session_count - 1)
        if self._realtime_session_count == 0 and self.realtime_active:
            self.realtime_active = False
            logger.info(
                "[MANAGER] Plus de session realtime — timer swap et éviction "
                "OOM réactivés"
            )

    def _cancel_timer(self):
        """Annule le timer de timeout en cours (utilisé notamment en fin de test)."""
        if self.timeout_task is not None and not self.timeout_task.done():
            self.timeout_task.cancel()

    def _start_timeout_timer(self):
        """Start the timeout timer for automatic swap.

        No-op in keep-both mode: both models stay loaded, no timeout swap.
        No-op pendant une session realtime active (verrou realtime).
        """
        if self.realtime_active:
            return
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
            # Éviction OOM : activée ou non, et modèles en attente de rechargement
            "oom_eviction": self.oom_eviction,
            "evicted_models": sorted(m.value for m in self.evicted_models),
            # Verrou Realtime : une session /v1/realtime est-elle active ?
            "realtime_active": self.realtime_active,
        }
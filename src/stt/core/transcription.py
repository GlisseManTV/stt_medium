"""Transcription logic with OOM management and CUDA cascade recovery."""

import threading
from typing import List, Tuple, Optional, TYPE_CHECKING

from faster_whisper import WhisperModel

from ..config import config
from .memory import (
    clear_gpu_memory,
    get_gpu_vram_gb,
    is_cuda_context_corrupted,
    is_cuda_oom,
    reset_cuda_context,
    GPUMemoryMonitor,
)

if TYPE_CHECKING:
    from .chunking import ChunkSizeManager


class ChunkOOMError(RuntimeError):
    """Raised when a transcription chunk fails with an out-of-memory error.

    Carries the last underlying CUDA error so the caller (chunker cascade,
    ModelManager eviction callback) can decide the next fallback level:
    reduce batch size, reduce chunk size, evict the other model, or fall
    back to CPU.
    """

    def __init__(self, message: str, cause: Optional[BaseException] = None):
        super().__init__(message)
        self.cause = cause


class TranscriptionService:
    """Transcription service with retry logic and fallback.

    OOM cascade (per attempt, from cheapest to most expensive):

    1. **OOM on GPU** → clear GPU memory + reset CUDA state → retry.
       If the context is detected as corrupted (``cudaErrorInvalidDevice``,
       CUBLAS failures — typical after a hard OOM), the Whisper model is
       re-created before the retry so the next attempt runs on a clean
       context instead of the corrupted one.
    2. **Chunk OOM exhausted** (all GPU attempts failed) → ``ChunkOOMError``
       is raised. The chunker (orchestrator) then decides the next level:
       reduce chunk size and re-split, or call the ModelManager eviction
       callback (keep-both mode) to unload the other model.
    3. **CPU fallback** (last resort, ``FALLBACK_TO_CPU=true``) → a CPU int8
       model is created and the chunk transcribed on CPU, once.
    """

    def __init__(self, model: WhisperModel, chunk_size_manager: Optional["ChunkSizeManager"] = None):
        self.model = model
        self.gpu_monitor = GPUMemoryMonitor()
        self.chunk_size_manager = chunk_size_manager
        # Lock for model recreation (prevents concurrent access during rebuild)
        self._model_lock = threading.RLock()

    def _transcribe_options(
        self,
        task: str,
        language: Optional[str],
        prompt: Optional[str],
        temperature: float,
    ) -> dict:
        options = {"task": task, "language": language}
        if prompt is not None:
            options["prompt"] = prompt
        if temperature:
            options["temperature"] = temperature
        return options

    def _run_gpu_transcription(
        self,
        audio_path: str,
        options: dict,
    ) -> Tuple[List, object]:
        """Consume a transcription generator into a list (fixes double-consumption).
        
        BUG FIX (NoneType): vérifie que self.model n'est pas None avant
        d'appeler transcribe(). Pendant la fenêtre de recréation du modèle
        (après un OOM/corruption CUDA), self.model peut être None temporairement.
        Au lieu de planter avec 'NoneType' object has no attribute 'transcribe',
        on lève une ChunkOOMError typée que la cascade OOM peut gérer.
        """
        with self._model_lock:
            # BUG FIX: vérifier que le modèle est valide avant de l'utiliser.
            # Pendant la recréation (après OOM/corruption), self.model peut être None.
            if self.model is None:
                # Modèle indisponible (recréation en cours ou échec) : on tente
                # UNE recréation synchrone pour que les retries des workers
                # (cascade chunk-level) repartent sur un modèle valide. Si la
                # recréation échoue, on lève une ChunkOOMError typée que la
                # cascade OOM peut escalader (éviction / fallback CPU).
                try:
                    self._recreate_gpu_model()
                except ChunkOOMError as recreate_error:
                    raise ChunkOOMError(
                        "Modèle Whisper non disponible et recréation impossible "
                        "(contexte GPU toujours corrompu)",
                        cause=recreate_error,
                    ) from recreate_error

            segments_gen, info = self.model.transcribe(
                audio_path,
                beam_size=5,
                log_progress=True,
                multilingual=True,
                **options,
            )
        segments = list(segments_gen)
        return segments, info

    def _recreate_gpu_model(self) -> None:
        """Re-create the GPU Whisper model after a corrupted CUDA context.

        After a hard CUDA error (OOM), the context may be left broken and any
        subsequent GPU call fails with ``invalid device ordinal``. The model
        must be rebuilt (fresh CUDA context) — ``empty_cache()`` alone is not
        enough. The previous model reference is dropped so VRAM can be freed.

        BUG 1 fix: previously, if ``WhisperModel(...)`` itself failed (GPU still
        corrupted), the exception propagated and ``self.model`` was left in a
        deleted state — the next ``self.model.transcribe(...)`` then raised
        ``AttributeError: 'TranscriptionService' object has no attribute
        'model'`` (the observed prod error). The model reference is now cleared
        to ``None`` FIRST (never ``del``), and a failed re-creation raises a
        typed ``ChunkOOMError`` so the chunker cascade can react (eviction /
        CPU fallback) instead of hitting a missing attribute.

        BUG 2 fix: when multiple parallel workers retry recovered chunks after
        a successful re-creation, they must all use the NEW model. A lock
        guarantees that ``self.model`` is never observed as ``None`` by
        concurrent transcribers during the rebuild window.
        """
        logger_name = "src.stt.core.transcription"
        import logging

        logger = logging.getLogger(logger_name)
        logger.warning(
            "[CUDA] Contexte corrompu détecté — recréation du modèle Whisper "
            "pour repartir sur un contexte neuf"
        )

        with self._model_lock:
            # Hold the lock while rebuilding so concurrent workers block
            # instead of reading a transient ``None`` model reference.
            # The old model stays assigned until the new one is ready, then
            # it is atomically replaced (single attribute assignment).
            reset_cuda_context()
            try:
                new_model = WhisperModel(
                    config.model_size,
                    device=config.device,
                    compute_type=config.compute_type,
                    download_root=config.whisper_model_dir,
                )
            except Exception as e:
                # Re-creation failed (GPU context still corrupted): clear the
                # reference so the next access fails cleanly, and raise a typed
                # error so the chunker cascade can escalate (eviction / CPU).
                self.model = None
                raise ChunkOOMError(
                    "Échec de la recréation du modèle Whisper après "
                    "contexte CUDA corrompu",
                    cause=e,
                ) from e

            # Atomic swap: the new model replaces the old one in a single
            # assignment, so parallel workers never see ``None`` on success.
            self.model = new_model

            try:
                free_vram_gb = get_gpu_vram_gb()
                logger.info(
                    "[CUDA] Modèle Whisper recréé avec succès — VRAM libre: %.2f Go",
                    free_vram_gb,
                )
            except Exception:
                # VRAM logging must never break the recreation flow.
                logger.info("[CUDA] Modèle Whisper recréé avec succès")

    def transcribe_with_retry(
        self,
        audio_path: str,
        chunk_start: float = 0.0,
        chunk_duration: Optional[float] = None,
        task: str = "transcribe",
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        temperature: float = 0.0,
    ) -> Tuple[List, object]:
        """
        Transcribe audio with OOM retry logic and CPU fallback.

        Cascade order (cheapest → most expensive):
        1. GPU attempts (up to ``max_retries``), with CUDA state reset between
           attempts and model re-creation if the context is corrupted.
        2. Chunk-level escalation is delegated to the caller via
           ``ChunkOOMError`` (chunk size reduction, ModelManager eviction).
        3. CPU fallback (one attempt) if ``FALLBACK_TO_CPU`` is enabled.

        Args:
            audio_path: Path to the audio file
            chunk_start: Chunk start offset (unused, kept for compatibility)
            chunk_duration: Chunk duration (unused, kept for compatibility)
            task: "transcribe" or "translate" (Whisper task)
            language: Optional language code; None = auto-detect
            prompt: Optional prompt to bias the transcription
            temperature: Sampling temperature

        Returns: (segments_list, info)

        Raises:
            ChunkOOMError: when all GPU attempts failed with OOM/CUDA errors
                (before the CPU fallback, which the chunker may skip).
        """
        options = self._transcribe_options(task, language, prompt, temperature)
        last_error: Optional[BaseException] = None

        # Attempt 1..N-1: GPU attempts. Final attempt: CPU fallback (if enabled).
        gpu_attempts = max(1, config.max_retries - 1)

        for attempt in range(gpu_attempts):
            try:
                return self._run_gpu_transcription(audio_path, options)

            except Exception as e:
                message = str(e).lower()
                is_oom = is_cuda_oom(e)
                is_corrupted = is_cuda_context_corrupted(e)

                # Modèle None après échec de recréation : le GPU ne peut plus
                # servir. On bascule immédiatement sur le fallback CPU (si
                # activé) au lieu de propaguer et de perdre la région.
                if self.model is None and config.fallback_to_cpu and config.device == "cuda":
                    print(
                        "[WARNING] Modèle GPU indisponible (recréation échouée) — "
                        "fallback CPU direct"
                    )
                    clear_gpu_memory()
                    try:
                        return self._transcribe_on_cpu(audio_path, options)
                    except Exception as cpu_error:
                        print(
                            f"[ERROR] Fallback CPU échoué: {cpu_error} — "
                            "ChunkOOMError propagé"
                        )
                        raise ChunkOOMError(
                            "All transcription attempts failed (GPU + CPU fallback)",
                            cause=cpu_error,
                        ) from cpu_error

                # Non-CUDA errors: propagate immediately (no retry loop).
                if not (is_oom or is_corrupted or "cuda" in message):
                    raise

                last_error = e
                print(
                    f"[WARNING] Attempt {attempt + 1}/{config.max_retries} failed: {e}"
                )

                # Clean up GPU state, then recover the context for the next
                # attempt: re-create the model if the context is corrupted.
                reset_cuda_context()
                if is_corrupted:
                    self._recreate_gpu_model()
                elif is_oom:
                    clear_gpu_memory()

                # Reduce chunk size if a manager is available (kept from the
                # original behavior — the chunker cascade re-splits the region
                # using the reduced size).
                if (
                    self.chunk_size_manager is not None
                    and self.chunk_size_manager.can_reduce()
                ):
                    old_size = self.chunk_size_manager.current_chunk_size
                    new_size = self.chunk_size_manager.reduce_on_oom()
                    print(
                        f"[WARNING] OOM détecté, réduction chunk size "
                        f"{old_size}s → {new_size}s"
                    )

        # Final attempt: CPU fallback (if enabled), otherwise fail.
        if config.fallback_to_cpu and config.device == "cuda":
            print(
                f"[WARNING] GPU OOM persistant, tentative de fallback CPU "
                f"({config.compute_type_fallback})..."
            )
            clear_gpu_memory()
            try:
                return self._transcribe_on_cpu(audio_path, options)
            except Exception as cpu_error:
                print(
                    f"[ERROR] Fallback CPU échoué: {cpu_error} — "
                    " ChunkOOMError propagé"
                )
                raise ChunkOOMError(
                    "All transcription attempts failed (GPU + CPU fallback)",
                    cause=cpu_error,
                ) from cpu_error

        raise ChunkOOMError(
            "All transcription attempts failed (GPU)",
            cause=last_error,
        ) from last_error

    def _transcribe_on_cpu(
        self,
        audio_path: str,
        options: dict,
    ) -> Tuple[List, object]:
        """Last-resort CPU transcription with int8 compute type.

        Creates a dedicated CPU model, transcribes, then cleans it up.
        Only called when the GPU cascade is exhausted and
        ``FALLBACK_TO_CPU`` is enabled.
        """
        import logging

        logging.getLogger("src.stt.core.transcription").warning(
            "[CPU] Fallback CPU int8 (modèle dédié à cette transcription)"
        )
        cpu_model = WhisperModel(
            config.model_size,
            device="cpu",
            compute_type=config.compute_type_fallback,
        )
        try:
            segments_gen, info = cpu_model.transcribe(
                audio_path,
                beam_size=5,
                log_progress=True,
                multilingual=True,
                **options,
            )
            segments = list(segments_gen)
            return segments, info
        finally:
            del cpu_model
            clear_gpu_memory()

    def transcribe(
        self,
        audio_path: str,
        task: str = "transcribe",
        language: Optional[str] = None,
        prompt: Optional[str] = None,
        temperature: float = 0.0,
    ) -> Tuple[List, object]:
        """Transcribes an audio file with OOM management.

        Args:
            audio_path: Path to the audio file
            task: "transcribe" or "translate"
            language: Optional language code; None = auto-detect
            prompt: Optional prompt to bias the transcription
            temperature: Sampling temperature
        """
        return self.transcribe_with_retry(
            audio_path,
            task=task,
            language=language,
            prompt=prompt,
            temperature=temperature,
        )
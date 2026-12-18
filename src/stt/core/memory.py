"""GPU memory management."""

import logging
import threading
import time
import subprocess
import os
from datetime import datetime
from typing import Tuple, Optional

import torch

logger = logging.getLogger(__name__)


def get_process_gpu_memory_mb(pid: int = None) -> float:
    """Get GPU memory used by a process in MB."""
    if pid is None:
        pid = os.getpid()
    
    try:
        # Use nvidia-smi to retrieve process memory
        result = subprocess.run(
            ['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
            capture_output=True,
            text=True,
            timeout=1
        )
        
        if result.returncode == 0:
            for line in result.stdout.strip().split('\n'):
                if line:
                    parts = line.split(', ')
                    if len(parts) == 2:
                        proc_pid, mem_mb = parts
                        if int(proc_pid) == pid:
                            return float(mem_mb)
        return 0.0
    except Exception:
        return 0.0


def get_gpu_vram_gb() -> float:
    """
    Get available GPU VRAM in GB, measured at the driver level.

    Uses ``torch.cuda.mem_get_info(0)`` which reports FREE VRAM including all
    processes (XTTS, Whisper, Ollama, etc.), instead of the PyTorch-only
    counters (memory_allocated/memory_reserved) which over-estimate the
    available VRAM when other models are co-loaded (keep-both mode).

    Returns 0 if no GPU available.
    """
    if torch.cuda.is_available():
        try:
            free, total = torch.cuda.mem_get_info(0)
            free_gb = free / (1024**3)
            total_gb = total / (1024**3)
            if free_gb < 0.5:
                logger.warning(
                    f"[VRAM] VRAM libre très faible: {free_gb:.2f} GB / {total_gb:.2f} GB"
                )
            return free_gb
        except Exception as e:
            # mem_get_info unavailable (old driver / MPS / error):
            # fall back to a conservative estimate based on PyTorch counters.
            logger.warning(f"[VRAM] mem_get_info a échoué: {e} — estimation conservatrice")
            try:
                total_vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
                allocated = torch.cuda.memory_allocated(0) / (1024**3)
                reserved = torch.cuda.memory_reserved(0) / (1024**3)
                available = max(0.0, total_vram - allocated - reserved)
                return available
            except Exception:
                return 0.0

    return 0.0


# Motifs d'erreur CUDA indiquant un contexte corrompu après un OOM
# (le retry sur un contexte déjà endommagé échoue avec "invalid device ordinal").
_CORRUPTED_CONTEXT_MARKERS = (
    "invalid device ordinal",
    "cudaerrorinvaliddevice",
    "cublas_status_internal_error",
    "cublas_status_execution_failed",
    "cublas_status_alloc_failed",
    "the cuda error",
    "cuda runtime error",
    "unspecified launch failure",
    "an illegal memory access",
)


def is_cuda_context_corrupted(exc: BaseException) -> bool:
    """Return True if the exception indicates a corrupted CUDA context.

    After a CUDA OOM (or any fatal CUDA error), the CUDA context may be left in
    a broken state: subsequent GPU calls then fail with errors like
    ``cudaErrorInvalidDevice: invalid device ordinal`` or CUBLAS failures.
    ``torch.cuda.empty_cache()`` alone does NOT recover from this — the model
    must be re-created on a fresh context.
    """
    try:
        message = str(exc).lower()
    except Exception:
        return False
    return any(marker in message for marker in _CORRUPTED_CONTEXT_MARKERS)


def is_cuda_oom(exc: BaseException) -> bool:
    """Return True if the exception is a CUDA out-of-memory error.

    Strict OOM detection (memory-related only), used by the transcription
    cascade to decide between "retry after cleanup" and "re-create model".
    """
    try:
        import torch as _torch

        oom_type = getattr(getattr(_torch, "cuda", None), "OutOfMemoryError", None)
        if oom_type is not None and isinstance(exc, oom_type):
            return True
    except Exception:
        pass

    try:
        message = str(exc).lower()
    except Exception:
        return False
    return "out of memory" in message


def clear_gpu_memory() -> None:
    """Clear GPU memory cache."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def reset_cuda_context() -> None:
    """Reset GPU memory state after a CUDA error (OOM / contexte corrompu).

    Goes beyond ``clear_gpu_memory()``: ajoute ``torch.cuda.ipc_collect()``
    (libère les blocs mémoire IPC échangés entre processus — la VRAM peut
    rester "pinned" par un contexte CUDA mort après un OOM) puis synchronise.
    Used by the transcription retry cascade and by the swap-complet OOM
    strategy to give the next attempt a clean slate (the corrupted-context
    recovery itself requires re-creating the model — see
    ``TranscriptionService``).
    """
    if torch.cuda.is_available():
        try:
            # Libère les blocs IPC partagés entre processus (best-effort).
            try:
                torch.cuda.ipc_collect()
            except Exception:
                pass
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        except Exception as e:
            logger.warning("[CUDA] reset_cuda_context a échoué: %s", e)


# ---------------------------------------------------------------------------
# Circuit breaker CUDA (RC3)
# ---------------------------------------------------------------------------
# Après un OOM dur, le contexte CUDA peut rester corrompu : chaque recréation
# du modèle échoue alors et relance une nouvelle tentative, en boucle (~5 s),
# jusqu'à tuer définitivement le TTS (déchargé puis jamais rechargé). Ce
# compteur d'échecs consécutifs "dégrade" le GPU : les recréations sont
# refusées pendant un backoff exponentiel (10 s → 5 min), le temps que le
# contexte se rétablisse. Le fallback CPU reste disponible pendant ce temps.


def _env_float(name: str, default: float) -> float:
    """Lit une variable d'environnement en float avec valeur par défaut sûre."""
    try:
        value = os.environ.get(name)
        return float(value) if value not in (None, "") else default
    except (TypeError, ValueError):
        return default


def _env_int(name: str, default: int) -> int:
    """Lit une variable d'environnement en int avec valeur par défaut sûre."""
    try:
        value = os.environ.get(name)
        return int(value) if value not in (None, "") else default
    except (TypeError, ValueError):
        return default


class GPUCircuitBreaker:
    """Circuit breaker pour les échecs CUDA consécutifs (contexte corrompu / OOM).

    Comportement :
    - ``record_failure()`` : incrémente le compteur d'échecs consécutifs.
      Au seuil (``CUDA_RECOVERY_MAX_FAILURES``, défaut 3), bascule en état
      "GPU dégradé" et calcule un backoff exponentiel
      (``CUDA_RECOVERY_BACKOFF_BASE``, défaut 10 s ; plafond
      ``CUDA_RECOVERY_BACKOFF_MAX``, défaut 300 s).
    - ``allow_recreation()`` : retourne False pendant le backoff — la
      recréation du modèle est alors refusée (la requête échoue rapidement
      et le fallback CPU existant prend le relais).
    - ``record_success()`` : après ``CUDA_RECOVERY_SUCCESS_RESET``
      réussites consécutives (défaut 20), ou après un rechargement réussi
      explicite (``reset()``), le compteur est remis à zéro et l'état
      redevient sain.
    """

    def __init__(
        self,
        max_failures: Optional[int] = None,
        backoff_base: Optional[float] = None,
        backoff_max: Optional[float] = None,
        success_reset: Optional[int] = None,
    ):
        self.max_failures = max_failures or _env_int("CUDA_RECOVERY_MAX_FAILURES", 3)
        self.backoff_base = backoff_base if backoff_base is not None else _env_float(
            "CUDA_RECOVERY_BACKOFF_BASE", 10.0
        )
        self.backoff_max = backoff_max if backoff_max is not None else _env_float(
            "CUDA_RECOVERY_BACKOFF_MAX", 300.0
        )
        self.success_reset = success_reset or _env_int(
            "CUDA_RECOVERY_SUCCESS_RESET", 20
        )
        # RLock (ré-entrant) : ``record_success()`` détient déjà le verrou
        # quand il appelle ``reset()`` (qui le reacquiert). Un ``Lock``
        # normal provoquerait un auto-deadlock dès que le seuil de réussites
        # est atteint en état dégradé.
        self._lock = threading.RLock()
        self._consecutive_failures = 0
        self._consecutive_successes = 0
        self._degraded = False
        self._backoff_until = 0.0
        self._backoff_step = 0

    def record_failure(self) -> float:
        """Enregistre un échec CUDA (OOM / contexte corrompu).

        Returns:
            Le backoff en cours (secondes) s'il vient d'être déclenché,
            0.0 sinon.
        """
        with self._lock:
            self._consecutive_failures += 1
            self._consecutive_successes = 0
            if self._consecutive_failures >= self.max_failures:
                self._degraded = True
                backoff = min(
                    self.backoff_base * (2 ** self._backoff_step),
                    self.backoff_max,
                )
                self._backoff_step += 1
                self._backoff_until = time.monotonic() + backoff
                logger.warning(
                    "[CUDA] Circuit breaker : %d échec(s) CUDA consécutif(s) — "
                    "GPU dégradé, recréations refusées pendant %.0fs "
                    "(le fallback CPU reste disponible)",
                    self._consecutive_failures,
                    backoff,
                )
                return backoff
            return 0.0

    def allow_recreation(self) -> bool:
        """Retourne True si une recréation de modèle est autorisée.

        False pendant le backoff du circuit breaker ("GPU dégradé") : la
        requête doit échouer rapidement plutôt que de boucler sur un contexte
        corrompu.
        """
        with self._lock:
            if not self._degraded:
                return True
            if time.monotonic() >= self._backoff_until:
                # Fin du backoff : on relâche l'état dégradé, une tentative
                # de recréation est autorisée (si elle échoue de nouveau, le
                # backoff sera doublé).
                self._degraded = False
                self._consecutive_failures = 0
                self._backoff_step = 0
                logger.info(
                    "[CUDA] Circuit breaker : backoff écoulé — nouvelle "
                    "tentative de recréation autorisée"
                )
            return not self._degraded

    def record_success(self) -> None:
        """Enregistre une réussite : remise à zéro après N réussites."""
        with self._lock:
            self._consecutive_successes += 1
            if (
                self._consecutive_successes >= self.success_reset
                and (self._consecutive_failures > 0 or self._degraded)
            ):
                logger.info(
                    "[CUDA] Circuit breaker : %d réussites consécutives — "
                    "état GPU sain, compteur remis à zéro",
                    self._consecutive_successes,
                )
                self.reset()

    def reset(self) -> None:
        """Remet le compteur à zéro (rechargement réussi, GPU rétabli)."""
        with self._lock:
            if self._consecutive_failures > 0 or self._degraded:
                logger.info("[CUDA] Circuit breaker : remise à zéro (GPU rétabli)")
            self._consecutive_failures = 0
            self._consecutive_successes = 0
            self._degraded = False
            self._backoff_until = 0.0
            self._backoff_step = 0

    @property
    def is_degraded(self) -> bool:
        """True si le GPU est actuellement en état dégradé (backoff en cours)."""
        with self._lock:
            if self._degraded and time.monotonic() >= self._backoff_until:
                return False
            return self._degraded

    @property
    def consecutive_failures(self) -> int:
        """Nombre d'échecs CUDA consécutifs actuels."""
        with self._lock:
            return self._consecutive_failures


# Breaker global du processus (une seule contexte CUDA par processus).
_cuda_circuit_breaker = GPUCircuitBreaker()


def get_cuda_circuit_breaker() -> GPUCircuitBreaker:
    """Retourne le circuit breaker CUDA global du processus."""
    return _cuda_circuit_breaker


class GPUMemoryMonitor:
    """Monitor GPU memory usage peak during transcription."""

    def __init__(self) -> None:
        self.peak_memory_mb = 0
        self.peak_timestamp: Optional[str] = None
        self.monitoring = False
        self.thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Start monitoring GPU memory in a separate thread."""
        self.monitoring = True
        self.peak_memory_mb = 0
        self.thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.thread.start()

    def stop(self) -> Tuple[float, Optional[str]]:
        """Stop monitoring and return peak memory."""
        self.monitoring = False
        if self.thread:
            self.thread.join(timeout=1)
        return self.peak_memory_mb, self.peak_timestamp

    def _monitor_loop(self) -> None:
        """Monitor GPU memory usage."""
        while self.monitoring:
            if torch.cuda.is_available():
                # Get current GPU memory used by this process via nvidia-smi
                current_memory = get_process_gpu_memory_mb()

                if current_memory > self.peak_memory_mb:
                    self.peak_memory_mb = current_memory
                    self.peak_timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]

            time.sleep(0.1)  # Check every 100ms

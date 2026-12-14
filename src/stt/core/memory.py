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

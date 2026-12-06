"""Gestion mémoire GPU."""

import threading
import time
import subprocess
import os
from datetime import datetime
from typing import Tuple, Optional

import torch


def get_process_gpu_memory_mb(pid: int = None) -> float:
    """Get GPU memory used by a process in MB."""
    if pid is None:
        pid = os.getpid()
    
    try:
        # Utiliser nvidia-smi pour récupérer la mémoire du processus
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
    Get available GPU VRAM in GB (total minus used by other processes).
    Returns 0 if no GPU available.
    """
    if torch.cuda.is_available():
        # Total VRAM
        total_vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)

        # Currently allocated VRAM (by this process)
        allocated = torch.cuda.memory_allocated(0) / (1024**3)

        # Reserved but not allocated (cache)
        reserved = torch.cuda.memory_reserved(0) / (1024**3)

        # Available = total - (allocated + reserved)
        # Note: This doesn't account for other processes (Ollama, etc.)
        # We'll use a conservative estimate: assume 50% of total is available
        # if we can't detect other processes
        available = total_vram - allocated - reserved

        # If available is very low, use conservative estimate
        if available < 1.0:
            # Assume other processes are using significant VRAM
            # Use 50% of total as estimate
            available = total_vram * 0.5

        return available

    return 0.0


def calculate_optimal_chunk_size(available_vram_gb: float, model_size: str) -> int:
    """
    Calculate optimal chunk size in seconds based on available VRAM.

    Args:
        available_vram_gb: Available GPU VRAM in GB (after subtracting used memory)
        model_size: Model size name (e.g., 'large-v3', 'medium', 'small')

    Returns:
        Optimal chunk duration in seconds (bounded between 60s and 600s)
    """
    # Model memory requirements in GB (idle usage with int8_float16)
    model_memory_map = {
        "large-v3": 2.0,  # int8_float16 - ~2 GB idle
        "large-v2": 1.8,
        "medium": 1.2,
        "small": 0.8,
        "base": 0.5,
        "tiny": 0.3,
    }

    # Get model memory, default to 2.5 GB if unknown
    model_memory = model_memory_map.get(model_size, 2.5)

    # Calculate remaining VRAM after model load
    remaining_vram = available_vram_gb - model_memory

    # If no remaining VRAM, use minimum chunk size
    if remaining_vram <= 0:
        print(
            f"[WARNING] No VRAM available for audio processing "
            f"(available: {available_vram_gb:.2f} GB, model: {model_memory} GB)"
        )
        return 60

    # Approximation: 1 minute of audio ≈ 150 MB VRAM
    # Convert remaining VRAM to MB and calculate minutes
    remaining_vram_mb = remaining_vram * 1024
    estimated_minutes = remaining_vram_mb / 150

    # Convert to seconds and apply bounds
    chunk_seconds = estimated_minutes * 60
    chunk_seconds = max(60, min(600, chunk_seconds))

    # Round to nearest 30 seconds
    chunk_seconds = round(chunk_seconds / 30) * 30

    return int(chunk_seconds)


def clear_gpu_memory() -> None:
    """Clear GPU memory cache."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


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

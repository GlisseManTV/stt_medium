"""Transcription logic with OOM management."""

from typing import List, Tuple, Optional, TYPE_CHECKING

from faster_whisper import WhisperModel

from ..config import config
from .memory import clear_gpu_memory, GPUMemoryMonitor

if TYPE_CHECKING:
    from .chunking import ChunkSizeManager


class TranscriptionService:
    """Transcription service with retry logic and fallback."""

    def __init__(self, model: WhisperModel, chunk_size_manager: Optional["ChunkSizeManager"] = None):
        self.model = model
        self.gpu_monitor = GPUMemoryMonitor()
        self.chunk_size_manager = chunk_size_manager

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

        Args:
            audio_path: Path to the audio file
            chunk_start: Chunk start offset (unused, kept for compatibility)
            chunk_duration: Chunk duration (unused, kept for compatibility)
            task: "transcribe" or "translate" (Whisper task)
            language: Optional language code; None = auto-detect
            prompt: Optional prompt to bias the transcription
            temperature: Sampling temperature

        Returns: (segments_list, info)
        """
        def _transcribe_options():
            options = {"task": task, "language": language}
            if prompt is not None:
                options["prompt"] = prompt
            if temperature:
                options["temperature"] = temperature
            return options
        last_error = None
        batch_size = config.batch_size

        for attempt in range(config.max_retries):
            try:
                # Attempt 1-2: Try with current compute type on GPU
                if attempt < 2:
                    segments_gen, info = self.model.transcribe(
                        audio_path,
                        beam_size=5,
                        log_progress=True,
                        multilingual=True,
                        **_transcribe_options(),
                    )
                    # Consume generator into list (fixes the double-consumption bug)
                    segments = list(segments_gen)
                    return segments, info

                # Attempt 3: Fallback to CPU with int8 if enabled
                if config.fallback_to_cpu and config.device == "cuda":
                    print(f"[WARNING] OOM detected, falling back to CPU with {config.compute_type_fallback}")
                    clear_gpu_memory()

                    # Create CPU model with int8
                    cpu_model = WhisperModel(
                        config.model_size,
                        device="cpu",
                        compute_type=config.compute_type_fallback,
                    )

                    segments_gen, info = cpu_model.transcribe(
                        audio_path,
                        beam_size=5,
                        log_progress=True,
                        multilingual=True,
                        **_transcribe_options(),
                    )
                    segments = list(segments_gen)

                    # Clean up CPU model
                    del cpu_model
                    clear_gpu_memory()

                    return segments, info

                raise RuntimeError("All transcription attempts failed")

            except RuntimeError as e:
                error_msg = str(e).lower()
                if "out of memory" in error_msg or "cuda" in error_msg:
                    last_error = e
                    print(f"[WARNING] Attempt {attempt + 1}/{config.max_retries} failed with OOM: {e}")
                    clear_gpu_memory()

                    # Reduce batch size for next attempt if using batched pipeline
                    if batch_size is not None:
                        batch_size = max(1, batch_size // 2)
                        print(f"[INFO] Reduced batch size to {batch_size}")
                    
                    # Reduce chunk size if manager is available
                    if self.chunk_size_manager is not None and self.chunk_size_manager.can_reduce():
                        old_size = self.chunk_size_manager.current_chunk_size
                        new_size = self.chunk_size_manager.reduce_on_oom()
                        print(f"[WARNING] OOM detected, reducing chunk size from {old_size} to {new_size} seconds")
                else:
                    raise

        raise last_error or RuntimeError("Transcription failed after all retries")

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

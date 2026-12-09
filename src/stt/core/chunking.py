"""Audio chunking."""

import os
import tempfile
import logging
from typing import List, Tuple, Optional, NamedTuple
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..config import config
from ..utils.audio import split_audio_chunk
from .memory import clear_gpu_memory, get_gpu_vram_gb
from .transcription import TranscriptionService

# Logger configuration
logger = logging.getLogger(__name__)


class Chunk(NamedTuple):
    """Represents an audio chunk with its metadata."""
    index: int
    start_time: float
    duration: float
    path: str


class BatchSizeManager:
    """Manages batch size based on available VRAM."""

    # Estimation of VRAM needed per chunk (in GB)
    # Based on experience with Whisper models
    VRAM_PER_CHUNK_GB = 0.5  # ~500 MB per chunk in parallel

    def __init__(self, min_batch_size: int = 1, max_batch_size: int = 4):
        """
        Initializes the batch size manager.

        Args:
            min_batch_size: Minimum batch size
            max_batch_size: Maximum batch size
        """
        self.min_batch_size = min_batch_size
        self.max_batch_size = max_batch_size
        self.current_batch_size = max_batch_size

    def calculate_batch_size(self, available_vram_gb: float) -> int:
        """
        Calculates the optimal batch size based on available VRAM.

        Args:
            available_vram_gb: Available VRAM in GB

        Returns:
            Recommended batch size
        """
        # Reserve 1 GB for model and system
        usable_vram = max(0, available_vram_gb - 1.0)
        
        # Calculate how many chunks can be processed in parallel
        max_parallel_chunks = int(usable_vram / self.VRAM_PER_CHUNK_GB)
        
        # Limit between min and max
        batch_size = max(self.min_batch_size, min(self.max_batch_size, max_parallel_chunks))
        
        logger.info(
            f"[BatchSize] Available VRAM: {available_vram_gb:.2f} GB, "
            f"VRAM per chunk: {self.VRAM_PER_CHUNK_GB} GB, "
            f"Calculated batch size: {batch_size}"
        )
        
        return batch_size

    def reduce_on_oom(self) -> int:
        """
        Reduces batch size in case of OOM.

        Returns:
            New batch size
        """
        if self.current_batch_size > self.min_batch_size:
            self.current_batch_size = max(self.min_batch_size, self.current_batch_size - 1)
            logger.warning(f"[BatchSize] OOM detected, reducing batch size to {self.current_batch_size}")
        return self.current_batch_size

    def can_reduce(self) -> bool:
        """
        Checks if batch size can still be reduced.

        Returns:
            True if batch size can be reduced, False otherwise
        """
        return self.current_batch_size > self.min_batch_size


class ChunkSizeManager:
    """Manages dynamic chunk size reduction in case of OOM."""

    def __init__(self, initial_chunk_size: int, min_chunk_size: int = 30, reduction_step: int = 30):
        """
        Initializes the chunk size manager.

        Args:
            initial_chunk_size: Initial chunk size in seconds
            min_chunk_size: Minimum chunk size in seconds
            reduction_step: Reduction step in case of OOM in seconds
        """
        self.current_chunk_size = initial_chunk_size
        self.min_chunk_size = min_chunk_size
        self.reduction_step = reduction_step

    def reduce_on_oom(self) -> int:
        """
        Reduces chunk size in case of OOM.

        Returns:
            New chunk size in seconds
        """
        if self.current_chunk_size > self.min_chunk_size:
            self.current_chunk_size = max(self.min_chunk_size, self.current_chunk_size - self.reduction_step)
        return self.current_chunk_size

    def can_reduce(self) -> bool:
        """
        Checks if chunk size can still be reduced.

        Returns:
            True if chunk size can be reduced, False otherwise
        """
        return self.current_chunk_size > self.min_chunk_size


class AudioChunker:
    """Audio splitter with ffmpeg and batch processing support."""

    def __init__(self, chunk_duration: Optional[int] = None, overlap: Optional[int] = None):
        self.chunk_duration = chunk_duration if chunk_duration is not None else config.chunk_duration
        self.overlap = overlap if overlap is not None else config.chunk_overlap
        self.chunk_size_manager = ChunkSizeManager(self.chunk_duration)
        self.batch_size_manager = BatchSizeManager()
        logger.info(f"[INFO] Initial chunk size: {self.chunk_size_manager.current_chunk_size} seconds")

    def split_audio(self, input_path: str, start_sec: float, duration_sec: float, output_path: str):
        """Splits an audio file."""
        split_audio_chunk(input_path, start_sec, duration_sec, output_path)

    def _create_chunks(self, audio_path: str, total_duration: float, temp_dir: str) -> List[Chunk]:
        """
        Creates the list of chunks to process.

        Args:
            audio_path: Path to the source audio file
            total_duration: Total audio duration in seconds
            temp_dir: Temporary directory for chunks

        Returns:
            List of created chunks
        """
        chunks = []
        chunk_start = 0.0
        chunk_idx = 0

        while chunk_start < total_duration:
            # Calculate chunk boundaries using current chunk size from manager
            remaining = total_duration - chunk_start
            current_chunk_duration = min(self.chunk_size_manager.current_chunk_size, remaining)

            # Add overlap for previous chunk (except first)
            if chunk_idx > 0:
                chunk_start_with_overlap = max(0, chunk_start - self.overlap)
                current_chunk_duration += self.overlap
            else:
                chunk_start_with_overlap = chunk_start

            chunk_path = os.path.join(temp_dir, f"chunk_{chunk_idx}.wav")

            # Split audio chunk
            self.split_audio(audio_path, chunk_start_with_overlap, current_chunk_duration, chunk_path)

            chunks.append(Chunk(
                index=chunk_idx,
                start_time=chunk_start_with_overlap,
                duration=current_chunk_duration,
                path=chunk_path
            ))

            logger.info(
                f"[INFO] Created chunk {chunk_idx + 1}: "
                f"{chunk_start_with_overlap:.1f}s - {chunk_start_with_overlap + current_chunk_duration:.1f}s"
            )

            # Move to next chunk using current chunk size
            chunk_start += self.chunk_size_manager.current_chunk_size
            chunk_idx += 1

        return chunks

    def _transcribe_single_chunk(
        self,
        service: TranscriptionService,
        chunk: Chunk,
        options: Optional[dict] = None,
    ) -> Tuple[List, object, Optional[str]]:
        """
        Transcribes a single chunk.

        Args:
            service: Transcription service
            chunk: The chunk to transcribe
            options: Optional Whisper options (task, language, prompt, temperature)

        Returns:
            Tuple (segments, info, error_message)
        """
        try:
            segments, chunk_info = service.transcribe_with_retry(
                chunk.path, **(options or {})
            )
            
            # Adjust segment timestamps to account for chunk offset
            for segment in segments:
                segment.start += chunk.start_time
                segment.end += chunk.start_time

            logger.info(f"[INFO] Chunk {chunk.index + 1} completed: {len(segments)} segments")
            return segments, chunk_info, None

        except Exception as e:
            error_msg = str(e).lower()
            if "out of memory" in error_msg or "cuda" in error_msg:
                logger.warning(f"[WARNING] OOM detected on chunk {chunk.index + 1}")
                return [], None, "OOM"
            else:
                logger.error(f"[ERROR] Chunk {chunk.index + 1} failed: {e}")
                return [], None, str(e)

        finally:
            # Clean up chunk file
            if os.path.exists(chunk.path):
                os.remove(chunk.path)

    def transcribe_chunks_parallel(
        self,
        service: TranscriptionService,
        chunks: List[Chunk],
        max_workers: int = 2,
        options: Optional[dict] = None,
    ) -> Tuple[List, str]:
        """
        Transcribes multiple chunks in parallel.

        Args:
            service: Transcription service
            chunks: List of chunks to process
            max_workers: Maximum number of parallel workers
            options: Optional Whisper options (task, language, prompt, temperature)

        Returns:
            Tuple (all_segments, detected_language)
        """
        all_segments = []
        detected_language = "unknown"
        oom_detected = False

        logger.info(f"[Batch] Starting parallel transcription with {max_workers} workers for {len(chunks)} chunks")

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all chunks for processing
            future_to_chunk = {
                executor.submit(
                    self._transcribe_single_chunk, service, chunk, options
                ): chunk
                for chunk in chunks
            }

            # Process results as they complete
            for future in as_completed(future_to_chunk):
                chunk = future_to_chunk[future]
                segments, chunk_info, error = future.result()

                if error == "OOM":
                    oom_detected = True
                    # Reduce batch size for future batches
                    self.batch_size_manager.reduce_on_oom()
                elif error:
                    logger.error(f"[ERROR] Chunk {chunk.index + 1} failed with error: {error}")
                else:
                    # Store language from first chunk
                    if chunk.index == 0 and chunk_info:
                        detected_language = chunk_info.language
                    
                    all_segments.extend(segments)

        # Clear GPU memory after batch processing
        clear_gpu_memory()

        if oom_detected:
            logger.warning(f"[Batch] OOM detected, new batch size: {self.batch_size_manager.current_batch_size}")

        return all_segments, detected_language

    def transcribe_chunked(
        self,
        service: TranscriptionService,
        audio_path: str,
        total_duration: float,
        options: Optional[dict] = None,
    ) -> Tuple[List, object]:
        """
        Transcribe long audio in chunks with batch processing support.

        Args:
            service: TranscriptionService instance
            audio_path: Path to audio file
            total_duration: Total audio duration in seconds
            options: Optional Whisper options (task, language, prompt, temperature)

        Returns: (all_segments, info)
        """
        # Check available VRAM and determine batch size
        available_vram = get_gpu_vram_gb()
        batch_size = self.batch_size_manager.calculate_batch_size(available_vram)
        
        logger.info(
            f"[INFO] Starting chunked transcription: "
            f"duration={total_duration:.1f}s, "
            f"chunk_size={self.chunk_size_manager.current_chunk_size}s, "
            f"batch_size={batch_size}, "
            f"available_vram={available_vram:.2f}GB"
        )

        all_segments = []
        detected_language = "unknown"

        # Use temporary directory for chunks
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create all chunks
            chunks = self._create_chunks(audio_path, total_duration, temp_dir)
            
            # Process chunks in batches
            current_batch_size = batch_size
            batch_start = 0
            
            while batch_start < len(chunks):
                batch_end = min(batch_start + current_batch_size, len(chunks))
                batch_chunks = chunks[batch_start:batch_end]
                
                logger.info(
                    f"[Batch] Processing batch {batch_start // current_batch_size + 1}: "
                    f"chunks {batch_start + 1}-{batch_end} (batch_size={current_batch_size})"
                )
                
                # Transcribe batch in parallel
                batch_segments, batch_language = self.transcribe_chunks_parallel(
                    service, batch_chunks, max_workers=current_batch_size, options=options
                )
                
                # Update language if detected
                if batch_language != "unknown":
                    detected_language = batch_language
                
                all_segments.extend(batch_segments)
                
                # Check if we need to reduce batch size due to OOM
                if not self.batch_size_manager.can_reduce():
                    logger.warning("[Batch] Cannot reduce batch size further (at minimum)")
                
                batch_start = batch_end

        # Create a mock info object with aggregated data
        class AggregatedInfo:
            def __init__(self, duration: float, language: str):
                self.duration = duration
                self.language = language

        info = AggregatedInfo(total_duration, detected_language)

        return all_segments, info

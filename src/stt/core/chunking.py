"""Découpage audio en chunks."""

import os
import tempfile
from typing import List, Tuple, Optional

from ..config import config
from ..utils.audio import split_audio_chunk
from .memory import clear_gpu_memory
from .transcription import TranscriptionService


class ChunkSizeManager:
    """Gère la réduction dynamique du chunk size en cas d'OOM."""

    def __init__(self, initial_chunk_size: int, min_chunk_size: int = 30, reduction_step: int = 30):
        """
        Initialise le gestionnaire de taille de chunk.

        Args:
            initial_chunk_size: Taille initiale du chunk en secondes
            min_chunk_size: Taille minimale du chunk en secondes
            reduction_step: Pas de réduction en cas d'OOM en secondes
        """
        self.current_chunk_size = initial_chunk_size
        self.min_chunk_size = min_chunk_size
        self.reduction_step = reduction_step

    def reduce_on_oom(self) -> int:
        """
        Réduit le chunk size en cas d'OOM.

        Returns:
            Nouvelle taille du chunk en secondes
        """
        if self.current_chunk_size > self.min_chunk_size:
            self.current_chunk_size = max(self.min_chunk_size, self.current_chunk_size - self.reduction_step)
        return self.current_chunk_size

    def can_reduce(self) -> bool:
        """
        Vérifie si on peut encore réduire le chunk size.

        Returns:
            True si le chunk size peut être réduit, False sinon
        """
        return self.current_chunk_size > self.min_chunk_size


class AudioChunker:
    """Découpeur audio avec ffmpeg."""

    def __init__(self, chunk_duration: Optional[int] = None, overlap: Optional[int] = None):
        self.chunk_duration = chunk_duration if chunk_duration is not None else config.chunk_duration
        self.overlap = overlap if overlap is not None else config.chunk_overlap
        self.chunk_size_manager = ChunkSizeManager(self.chunk_duration)
        print(f"[INFO] Initial chunk size: {self.chunk_size_manager.current_chunk_size} seconds (from VRAM calculation or environment)")

    def split_audio(self, input_path: str, start_sec: float, duration_sec: float, output_path: str):
        """Découpe un fichier audio."""
        split_audio_chunk(input_path, start_sec, duration_sec, output_path)

    def transcribe_chunked(
        self,
        service: TranscriptionService,
        audio_path: str,
        total_duration: float,
    ) -> Tuple[List, object]:
        """
        Transcribe long audio in chunks to prevent OOM.

        Args:
            service: TranscriptionService instance
            audio_path: Path to audio file
            total_duration: Total audio duration in seconds

        Returns: (all_segments, info)
        """
        all_segments = []
        chunk_start = 0.0
        chunk_idx = 0
        detected_language = "unknown"

        # Use temporary directory for chunks
        with tempfile.TemporaryDirectory() as temp_dir:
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

                print(
                    f"[INFO] Processing chunk {chunk_idx + 1}: "
                    f"{chunk_start_with_overlap:.1f}s - {chunk_start_with_overlap + current_chunk_duration:.1f}s"
                )

                try:
                    # Split audio chunk
                    self.split_audio(audio_path, chunk_start_with_overlap, current_chunk_duration, chunk_path)

                    # Transcribe chunk with retry logic
                    segments, chunk_info = service.transcribe_with_retry(chunk_path)

                    # Store language from first chunk
                    if chunk_idx == 0:
                        detected_language = chunk_info.language

                    # Adjust segment timestamps to account for chunk offset
                    for segment in segments:
                        segment.start += chunk_start_with_overlap
                        segment.end += chunk_start_with_overlap
                        all_segments.append(segment)

                    print(f"[INFO] Chunk {chunk_idx + 1} completed: {len(segments)} segments")

                except Exception as e:
                    error_msg = str(e).lower()
                    if "out of memory" in error_msg or "cuda" in error_msg:
                        print(f"[WARNING] OOM detected on chunk {chunk_idx + 1}")
                        
                        # Try to reduce chunk size if possible
                        if self.chunk_size_manager.can_reduce():
                            old_size = self.chunk_size_manager.current_chunk_size
                            new_size = self.chunk_size_manager.reduce_on_oom()
                            print(f"[WARNING] OOM detected, reducing chunk size from {old_size} to {new_size} seconds")
                            
                            # Retry with reduced chunk size
                            try:
                                # Recalculate chunk boundaries with new size
                                remaining = total_duration - chunk_start
                                current_chunk_duration = min(self.chunk_size_manager.current_chunk_size, remaining)
                                
                                if chunk_idx > 0:
                                    chunk_start_with_overlap = max(0, chunk_start - self.overlap)
                                    current_chunk_duration += self.overlap
                                else:
                                    chunk_start_with_overlap = chunk_start
                                
                                # Re-split audio with new size
                                self.split_audio(audio_path, chunk_start_with_overlap, current_chunk_duration, chunk_path)
                                
                                # Retry transcription
                                segments, chunk_info = service.transcribe_with_retry(chunk_path)
                                
                                # Store language from first chunk
                                if chunk_idx == 0:
                                    detected_language = chunk_info.language
                                
                                # Adjust segment timestamps
                                for segment in segments:
                                    segment.start += chunk_start_with_overlap
                                    segment.end += chunk_start_with_overlap
                                    all_segments.append(segment)
                                
                                print(f"[INFO] Chunk {chunk_idx + 1} completed after retry: {len(segments)} segments")
                                
                            except Exception as retry_error:
                                print(f"[ERROR] Retry failed for chunk {chunk_idx + 1}: {retry_error}")
                                if chunk_idx == 0:
                                    raise
                        else:
                            print(f"[ERROR] OOM at minimum chunk size ({self.chunk_size_manager.min_chunk_size}s), cannot reduce further")
                            if chunk_idx == 0:
                                raise
                    else:
                        print(f"[ERROR] Chunk {chunk_idx + 1} failed: {e}")
                        if chunk_idx == 0:
                            raise

                finally:
                    # Clean up chunk file
                    if os.path.exists(chunk_path):
                        os.remove(chunk_path)

                    # Clear GPU memory between chunks
                    clear_gpu_memory()

                # Move to next chunk using current chunk size
                chunk_start += self.chunk_size_manager.current_chunk_size
                chunk_idx += 1

        # Create a mock info object with aggregated data
        class AggregatedInfo:
            def __init__(self, duration: float, language: str):
                self.duration = duration
                self.language = language

        info = AggregatedInfo(total_duration, detected_language)

        return all_segments, info

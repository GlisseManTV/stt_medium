"""Découpage audio en chunks."""

import os
import tempfile
from typing import List, Tuple, Optional

from ..config import config
from ..utils.audio import split_audio_chunk
from .memory import clear_gpu_memory
from .transcription import TranscriptionService


class AudioChunker:
    """Découpeur audio avec ffmpeg."""

    def __init__(self, chunk_duration: Optional[int] = None, overlap: Optional[int] = None):
        self.chunk_duration = chunk_duration if chunk_duration is not None else config.chunk_duration
        self.overlap = overlap if overlap is not None else config.chunk_overlap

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
                # Calculate chunk boundaries
                remaining = total_duration - chunk_start
                current_chunk_duration = min(self.chunk_duration, remaining)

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
                    print(f"[ERROR] Chunk {chunk_idx + 1} failed: {e}")
                    # Continue with next chunk rather than failing completely
                    if chunk_idx == 0:
                        raise  # Fail completely if first chunk fails

                finally:
                    # Clean up chunk file
                    if os.path.exists(chunk_path):
                        os.remove(chunk_path)

                    # Clear GPU memory between chunks
                    clear_gpu_memory()

                # Move to next chunk
                chunk_start += self.chunk_duration
                chunk_idx += 1

        # Create a mock info object with aggregated data
        class AggregatedInfo:
            def __init__(self, duration: float, language: str):
                self.duration = duration
                self.language = language

        info = AggregatedInfo(total_duration, detected_language)

        return all_segments, info

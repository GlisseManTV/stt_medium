"""Routes FastAPI pour l'API STT."""

import os
import uuid
from datetime import datetime
from time import perf_counter
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import JSONResponse
from faster_whisper import WhisperModel

from ..config import config
from ..core.chunking import AudioChunker
from ..core.memory import GPUMemoryMonitor, clear_gpu_memory
from ..core.transcription import TranscriptionService
from ..utils.audio import get_audio_duration
from .schemas import TranscriptionResponse, Segment

router = APIRouter()

async def verify_api_key(request: Request):
    """Vérifie l'API key depuis X-API-Key ou Authorization Bearer."""
    # Essayer d'abord X-API-Key
    api_key = request.headers.get("x-api-key")
    if api_key:
        if api_key == config.api_key:
            return api_key
        else:
            print(f"[ERROR] API key mismatch!")
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid API key"
            )
    
    # Essayer ensuite Authorization: Bearer
    auth_header = request.headers.get("authorization")
    if auth_header and auth_header.startswith("Bearer "):
        bearer_token = auth_header[7:]  # Enlever "Bearer "
        if bearer_token == config.api_key:
            return bearer_token
        else:
            print(f"[ERROR] Bearer token mismatch!")
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid API key"
            )
    
    # Aucun header d'authentification trouvé
    print(f"[ERROR] Missing API key (X-API-Key or Authorization: Bearer)")
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Missing API key (X-API-Key or Authorization: Bearer)",
    )

# Lazy-loaded model singleton (loaded on first request or via main.py)
_model: Optional[WhisperModel] = None
_service: Optional[TranscriptionService] = None


def get_model() -> WhisperModel:
    """Return the cached Whisper model, loading it on first use."""
    global _model
    if _model is None:
        try:
            _model = WhisperModel(
                config.model_size,
                device=config.device,
                compute_type=config.compute_type,
            )
            print(
                f"[INFO] Model {config.model_size} loaded on "
                f"{config.device} with {config.compute_type}"
            )
        except Exception as e:
            print(f"[ERROR] Failed to load model: {e}")
            if config.device == "cuda":
                print("[INFO] Attempting fallback to CPU with int8...")
                try:
                    _model = WhisperModel(
                        config.model_size, device="cpu", compute_type="int8"
                    )
                    print("[INFO] Fallback successful: Model loaded on CPU with int8")
                except Exception as e2:
                    print(f"[ERROR] Fallback failed: {e2}")
                    raise
            else:
                raise
    return _model


def get_transcription_service() -> TranscriptionService:
    """Return the cached TranscriptionService, creating it on first use."""
    global _service
    if _service is None:
        _service = TranscriptionService(get_model())
    return _service


@router.post(
    "/audio/transcriptions",
    response_model=TranscriptionResponse,
    summary="Transcrire un fichier audio",
    dependencies=[Depends(verify_api_key)],
)
async def transcribe(
    file: UploadFile = File(...),
    model_name: str = Form("whisper-1"),
):
    """
    Transcribe an uploaded audio file.

    Uses chunked transcription for files longer than CHUNK_DURATION seconds.
    """
    # Save uploaded file to a temporary path
    filename = f"temp_{uuid.uuid4()}.wav"
    content = await file.read()
    with open(filename, "wb") as f:
        f.write(content)

    # Initialize GPU memory monitor for this request
    gpu_monitor = GPUMemoryMonitor()
    service = get_transcription_service()
    chunker = AudioChunker()

    try:
        start_time = perf_counter()

        # Start GPU monitoring
        gpu_monitor.start()
        print("[INFO] GPU memory monitoring started")

        # Get audio duration
        duration = get_audio_duration(filename)
        print(f"[INFO] Audio duration: {duration:.2f} seconds")

        # Determine if chunking is needed
        if duration > config.chunk_duration:
            print(
                f"[INFO] Audio exceeds {config.chunk_duration}s, "
                "using chunked transcription"
            )
            segments, info = chunker.transcribe_chunked(service, filename, duration)
        else:
            print("[INFO] Audio within limits, using direct transcription")
            segments, info = service.transcribe(filename)

        # Build text from segments
        text = "".join([segment.text for segment in segments])
        processing_time = perf_counter() - start_time

        # Stop GPU monitoring and get peak
        peak_memory_mb, peak_timestamp = gpu_monitor.stop()
        print(
            f"[INFO] GPU memory peak: {peak_memory_mb:.2f} MB at {peak_timestamp}"
        )

        # Clear GPU memory after transcription
        clear_gpu_memory()

        # Write output file with metadata header
        header = (
            f"Used model      : {config.model_size}\n"
            f"Device          : {config.device}\n"
            f"Compute type    : {config.compute_type}\n"
            f"Audio duration  : {info.duration:.2f} sec\n"
            f"Nr of char      : {len(text)}\n"
            f"Treatment duration: {processing_time:.2f} sec\n"
            f"GPU peak memory : {peak_memory_mb:.2f} MB\n"
            f"Peak timestamp  : {peak_timestamp}\n"
            f"{'-' * 40}\n\n"
        )

        output_dir = os.path.join(config.output_dir, "STT_output")
        os.makedirs(output_dir, exist_ok=True)

        current_datetime = datetime.now().strftime("%y%m%d_%H%M")
        original_basename = os.path.splitext(file.filename)[0]
        output_filename = f"{current_datetime}_{original_basename}.txt"
        output_path = os.path.join(output_dir, output_filename)

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(header)
            f.write(text)

    except Exception as e:
        print(f"[ERROR] Transcription failed: {e}")
        # Stop monitoring even on error
        gpu_monitor.stop()
        raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")

    finally:
        # Clean up temporary file
        if os.path.exists(filename):
            os.remove(filename)

    # Build segments list with timestamps
    segments_list = [
        Segment(start=segment.start, end=segment.end, text=segment.text)
        for segment in segments
    ]

    return JSONResponse(
        content={
            "text": text,
            "language": info.language,
            "duration": info.duration,
            "processing_time": processing_time,
            "gpu_peak_memory_mb": round(peak_memory_mb, 2),
            "gpu_peak_timestamp": peak_timestamp,
            "segments": [segment.model_dump() for segment in segments_list],
        }
    )


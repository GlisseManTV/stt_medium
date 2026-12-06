from faster_whisper import WhisperModel, BatchedInferencePipeline, available_models, download_model
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from datetime import datetime
from time import perf_counter
import uvicorn
import os
import uuid
import sys
import tempfile
import torch
import wave
import threading
import time

app = FastAPI()

# Configuration environment variables
MODEL_SIZE_ENV = os.getenv("MODEL_SIZE", "large-v3")
DEVICE_ENV = os.getenv("DEVICE", "cuda")
COMPUTE_TYPE_ENV = os.getenv("COMPUTE_TYPE", "float16")
COMPUTE_TYPE_FALLBACK = os.getenv("COMPUTE_TYPE_FALLBACK", "int8")
OUTPUT_DIR_ENV = os.getenv("OUTPUT_DIR", "/rootPath/STT_Output")
BATCH_SIZE_ENV = os.getenv("BATCH_SIZE", None)
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 2))  # 2 seconds overlap
FALLBACK_TO_CPU = os.getenv("FALLBACK_TO_CPU", "true").lower() == "true"
MAX_RETRIES = int(os.getenv("MAX_RETRIES", 3))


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
        print(f"[WARNING] No VRAM available for audio processing (available: {available_vram_gb:.2f} GB, model: {model_memory} GB)")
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


# Calculate optimal chunk size based on VRAM
gpu_vram_gb = get_gpu_vram_gb()
if gpu_vram_gb > 0:
    calculated_chunk_size = calculate_optimal_chunk_size(gpu_vram_gb, MODEL_SIZE_ENV)
    print(f"[INFO] GPU VRAM: {gpu_vram_gb:.2f} GB")
    print(f"[INFO] Calculated optimal chunk size: {calculated_chunk_size}s")
else:
    calculated_chunk_size = 300  # Default 5 minutes for CPU
    print(f"[INFO] No GPU detected, using default chunk size: {calculated_chunk_size}s")

# Use CHUNK_DURATION env var if set, otherwise use calculated size
CHUNK_DURATION = int(os.getenv("CHUNK_DURATION", calculated_chunk_size))
if os.getenv("CHUNK_DURATION"):
    print(f"[INFO] Using CHUNK_DURATION from environment: {CHUNK_DURATION}s")


def get_audio_duration(filepath: str) -> float:
    """Get audio duration in seconds using wave module."""
    try:
        with wave.open(filepath, 'rb') as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return frames / rate
    except Exception:
        # Fallback: try with faster-whisper's internal decoder
        try:
            from faster_whisper.audio import decode_audio
            audio = decode_audio(filepath, sampling_rate=16000)
            return len(audio) / 16000
        except Exception:
            return 0.0


def split_audio_chunk(input_path: str, start_sec: float, duration_sec: float, output_path: str):
    """Split audio file into a chunk using ffmpeg via subprocess."""
    import subprocess
    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-ss", str(start_sec),
        "-t", str(duration_sec),
        "-ar", "16000",
        "-ac", "1",
        output_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr}")


def clear_gpu_memory():
    """Clear GPU memory cache."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def transcribe_with_retry(model, audio_path, chunk_start=0.0, chunk_duration=None):
    """
    Transcribe audio with OOM retry logic and CPU fallback.
    
    Returns: (segments_list, info)
    """
    global BATCH_SIZE_ENV
    last_error = None
    
    for attempt in range(MAX_RETRIES):
        try:
            # Attempt 1-2: Try with current compute type on GPU
            if attempt < 2:
                segments_gen, info = model.transcribe(
                    audio_path,
                    beam_size=5,
                    log_progress=True,
                    multilingual=True,
                    language=None
                )
                # Consume generator into list (fixes the double-consumption bug)
                segments = list(segments_gen)
                return segments, info
            
            # Attempt 3: Fallback to CPU with int8 if enabled
            if FALLBACK_TO_CPU and DEVICE_ENV == "cuda":
                print(f"[WARNING] OOM detected, falling back to CPU with {COMPUTE_TYPE_FALLBACK}")
                clear_gpu_memory()
                
                # Create CPU model with int8
                cpu_model = WhisperModel(
                    MODEL_SIZE_ENV,
                    device="cpu",
                    compute_type=COMPUTE_TYPE_FALLBACK
                )
                
                segments_gen, info = cpu_model.transcribe(
                    audio_path,
                    beam_size=5,
                    log_progress=True,
                    multilingual=True,
                    language=None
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
                print(f"[WARNING] Attempt {attempt + 1}/{MAX_RETRIES} failed with OOM: {e}")
                clear_gpu_memory()
                
                # Reduce batch size for next attempt if using batched pipeline
                if BATCH_SIZE_ENV is not None:
                    old_batch = int(BATCH_SIZE_ENV)
                    BATCH_SIZE_ENV = str(max(1, old_batch // 2))
                    print(f"[INFO] Reduced batch size to {BATCH_SIZE_ENV}")
            else:
                raise
    
    raise last_error or RuntimeError("Transcription failed after all retries")


class GPUMemoryMonitor:
    """Monitor GPU memory usage peak during transcription."""
    
    def __init__(self):
        self.peak_memory_mb = 0
        self.peak_timestamp = None
        self.monitoring = False
        self.thread = None
    
    def start(self):
        """Start monitoring GPU memory in a separate thread."""
        self.monitoring = True
        self.peak_memory_mb = 0
        self.thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self.thread.start()
    
    def stop(self):
        """Stop monitoring and return peak memory."""
        self.monitoring = False
        if self.thread:
            self.thread.join(timeout=1)
        return self.peak_memory_mb, self.peak_timestamp
    
    def _monitor_loop(self):
        """Monitor GPU memory usage."""
        while self.monitoring:
            if torch.cuda.is_available():
                # Get current memory allocated by this process
                current_memory = torch.cuda.memory_allocated(0) / (1024**2)  # Convert to MB
                
                if current_memory > self.peak_memory_mb:
                    self.peak_memory_mb = current_memory
                    self.peak_timestamp = datetime.now().strftime("%H:%M:%S.%f")[:-3]
            
            time.sleep(0.1)  # Check every 100ms


def transcribe_chunked(model, audio_path, total_duration):
    """
    Transcribe long audio in chunks to prevent OOM.
    
    Args:
        model: WhisperModel instance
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
            current_chunk_duration = min(CHUNK_DURATION, remaining)
            
            # Add overlap for previous chunk (except first)
            if chunk_idx > 0:
                chunk_start_with_overlap = max(0, chunk_start - CHUNK_OVERLAP)
                current_chunk_duration += CHUNK_OVERLAP
            else:
                chunk_start_with_overlap = chunk_start
            
            chunk_path = os.path.join(temp_dir, f"chunk_{chunk_idx}.wav")
            
            print(f"[INFO] Processing chunk {chunk_idx + 1}: {chunk_start_with_overlap:.1f}s - {chunk_start_with_overlap + current_chunk_duration:.1f}s")
            
            try:
                # Split audio chunk
                split_audio_chunk(audio_path, chunk_start_with_overlap, current_chunk_duration, chunk_path)
                
                # Transcribe chunk with retry logic
                segments, chunk_info = transcribe_with_retry(model, chunk_path)
                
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
            chunk_start += CHUNK_DURATION
            chunk_idx += 1
    
    # Create a mock info object with aggregated data
    class AggregatedInfo:
        def __init__(self, duration, language):
            self.duration = duration
            self.language = language
    
    info = AggregatedInfo(total_duration, detected_language)
    
    return all_segments, info


def test_available_models():
    models = available_models()
    assert isinstance(models, list)
    assert "tiny" in models


# Load model at startup with error handling
try:
    model = WhisperModel(MODEL_SIZE_ENV, device=DEVICE_ENV, compute_type=COMPUTE_TYPE_ENV)
    print(f"[INFO] Model {MODEL_SIZE_ENV} loaded on {DEVICE_ENV} with {COMPUTE_TYPE_ENV}")
except Exception as e:
    print(f"[ERROR] Failed to load model: {e}")
    # Try fallback to CPU with int8
    if DEVICE_ENV == "cuda":
        print("[INFO] Attempting fallback to CPU with int8...")
        try:
            model = WhisperModel(MODEL_SIZE_ENV, device="cpu", compute_type="int8")
            DEVICE_ENV = "cpu"
            COMPUTE_TYPE_ENV = "int8"
            print(f"[INFO] Fallback successful: Model loaded on CPU with int8")
        except Exception as e2:
            print(f"[ERROR] Fallback failed: {e2}")
            raise


@app.post("/audio/transcriptions")
async def transcribe(file: UploadFile = File(...), model_name: str = Form("whisper-1")):
    # Save uploaded file
    filename = f"temp_{uuid.uuid4()}.wav"
    content = await file.read()
    with open(filename, "wb") as f:
        f.write(content)

    # Initialize GPU memory monitor
    gpu_monitor = GPUMemoryMonitor()
    
    try:
        start_time = perf_counter()
        
        # Start GPU monitoring
        gpu_monitor.start()
        print(f"[INFO] GPU memory monitoring started")
        
        # Get audio duration
        duration = get_audio_duration(filename)
        print(f"[INFO] Audio duration: {duration:.2f} seconds")
        
        # Determine if chunking is needed
        if duration > CHUNK_DURATION:
            print(f"[INFO] Audio exceeds {CHUNK_DURATION}s, using chunked transcription")
            segments, info = transcribe_chunked(model, filename, duration)
        else:
            print(f"[INFO] Audio within limits, using direct transcription")
            segments, info = transcribe_with_retry(model, filename)
        
        # Build text from segments
        text = "".join([segment.text for segment in segments])
        processing_time = perf_counter() - start_time
        
        # Stop GPU monitoring and get peak
        peak_memory_mb, peak_timestamp = gpu_monitor.stop()
        print(f"[INFO] GPU memory peak: {peak_memory_mb:.2f} MB at {peak_timestamp}")
        
        # Clear GPU memory after transcription
        clear_gpu_memory()
        
        header = (
            f"Used model      : {MODEL_SIZE_ENV}\n"
            f"Device          : {DEVICE_ENV}\n"
            f"Compute type    : {COMPUTE_TYPE_ENV}\n"
            f"Audio duration  : {info.duration:.2f} sec\n"
            f"Nr of char      : {len(text)}\n"
            f"Treatment duration: {processing_time:.2f} sec\n"
            f"GPU peak memory : {peak_memory_mb:.2f} MB\n"
            f"Peak timestamp  : {peak_timestamp}\n"
            f"{'-'*40}\n\n"
        )

        output_dir = os.path.join(OUTPUT_DIR_ENV, "STT_output")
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

    return JSONResponse(content={
        "text": text,
        "language": info.language,
        "duration": info.duration,
        "processing_time": processing_time,
        "gpu_peak_memory_mb": round(peak_memory_mb, 2),
        "gpu_peak_timestamp": peak_timestamp
    })


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=9200)
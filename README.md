# STT Whisper API

![Version](https://img.shields.io/badge/version-1.0.0-blue.svg)
![GitHub release](https://img.shields.io/github/v/release/glissemantv/stt-medium)

FastAPI audio transcription service based on [faster-whisper](https://github.com/SYSTRAN/faster-whisper), with adaptive chunking and OOM (Out Of Memory) management for GPU with limited memory.

## 📌 Features

- Real-time audio transcription (WAV)
- Multi-language support with automatic detection
- Adaptive chunking for long audio files (> `CHUNK_DURATION` seconds)
- OOM management: automatic retry, CPU fallback with `int8`, GPU memory cleanup
- GPU memory usage peak monitoring
- CUDA acceleration with `float16` / `int8_float16`
- Results saved in timestamped `.txt` file with metadata
- Documented REST API (OpenAPI/Swagger)

## 📂 Project Structure

```
stt_medium/
├── src/
│   └── stt/
│       ├── main.py              # FastAPI entry point
│       ├── config.py            # Centralized configuration (dataclass)
│       ├── api/
│       │   ├── routes.py        # FastAPI routes (/audio/transcriptions)
│       │   └── schemas.py       # Pydantic models (API responses)
│       ├── core/
│       │   ├── chunking.py      # Audio chunking (AudioChunker)
│       │   ├── memory.py        # GPU memory management (GPUMemoryMonitor, clear_gpu_memory)
│       │   └── transcription.py # Transcription service with retry/fallback
│       ├── models/
│       │   └── whisper.py       # WhisperModel wrapper
│       └── utils/
│           ├── audio.py         # Audio utilities (duration, ffmpeg slicing)
│           └── monitoring.py    # Monitoring
├── Docker/
│   ├── dockerfile               # Docker image (CUDA 12.3.2)
│   ├── compose.template.yaml    # Docker Compose template
│   └── requirements.txt         # Python dependencies
├── docs/
│   ├── API.md                   # API documentation
│   ├── DEPLOYMENT.md            # Deployment guide
│   └── ENV_CONFIG.md            # Environment variables configuration
├── scripts/
│   ├── monitor-gpu.sh           # GPU monitoring
│   ├── monitor-gpu-peak.sh      # GPU peak monitoring
│   └── monitor-transcription.sh # Transcription monitoring
└── tests/
    ├── test_audio.py            # Audio utility tests
    ├── test_chunking.py         # Chunking tests
    ├── test_memory.py           # Memory management tests
    └── test_transcription.py    # Transcription tests
```

## 🛠️ Prerequisites

- Python 3.8+
- NVIDIA GPU with CUDA (recommended) — CPU fallback possible
- `ffmpeg` (for audio slicing)
- Dependencies: `fastapi`, `uvicorn`, `faster-whisper`, `torch`, `pydantic`, `python-multipart`

## 📦 Installation

### Local Installation

```bash
# Clone the project
git clone <repo-url>
cd stt_medium

# Create a virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r Docker/requirements.txt

# Start the server
python -m src.stt.main
```

The server is accessible at `http://0.0.0.0:9200`.

### Installation with Docker

```bash
cd Docker

# Copy the compose template
cp compose.template.yaml compose.yaml

# Adjust environment variables in compose.yaml (see docs/ENV_CONFIG.md)

# Build and start
docker compose up --build -d
```

The server is accessible at `http://localhost:9200`.

## 🚀 Usage

### Example with curl

```bash
curl -X POST http://localhost:9200/audio/transcriptions \
  -F "file=@sample.wav" \
  -F "model_name=whisper-1"
```

### Example with Python (requests)

```python
import requests

url = "http://localhost:9200/audio/transcriptions"

with open("sample.wav", "rb") as f:
    files = {"file": ("sample.wav", f, "audio/wav")}
    data = {"model_name": "whisper-1"}
    response = requests.post(url, files=files, data=data)

print(response.json())
```

### Response

```json
{
  "text": "Hello world.",
  "language": "fr",
  "duration": 12.34,
  "processing_time": 3.21,
  "gpu_peak_memory_mb": 1024.56,
  "gpu_peak_timestamp": "14:32:01.234"
}
```

## 📄 Documentation

- [API](docs/API.md) — Complete documentation for the `/audio/transcriptions` endpoint
- [Deployment](docs/DEPLOYMENT.md) — Docker and server deployment guide
- [Configuration](docs/ENV_CONFIG.md) — Environment variables and recommendations

## 📌 Notes

- Temporary audio files are deleted after processing.
- Transcriptions are saved in `OUTPUT_DIR/STT_output/` with the format `YYMMDD_HHMM_original_filename.txt`.
- For long files, adaptive chunking splits the audio into segments of `CHUNK_DURATION` seconds with `CHUNK_OVERLAP` seconds of overlap.
- In case of GPU OOM, the service automatically retries then falls back to CPU with `int8` if `FALLBACK_TO_CPU=true`.

## 📄 License

MIT License

---

*Built with ❤️ using `faster-whisper` and `FastAPI`.*
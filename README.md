# STT Whisper API

![Version](https://img.shields.io/badge/version-1.0.0-blue.svg)
![GitHub release](https://img.shields.io/github/v/release/glissemantv/stt-medium)

FastAPI audio transcription (STT) and text-to-speech (TTS) service based on [faster-whisper](https://github.com/SYSTRAN/faster-whisper) and [XTTS-v2](https://github.com/idiap/coqui-ai-TTS) (Coqui TTS fork), with adaptive chunking, OOM (Out Of Memory) management and dynamic model swapping for GPU with limited memory.

## 📌 Features

- Real-time audio transcription (WAV)
- Text-to-speech synthesis with XTTS-v2 (17 languages, voice cloning)
- Built-in sample voices (generated at image build with espeak-ng): `default_fr`, `fr_homme`, `fr_femme`, `fr_rapide`, `fr_lent` — listed by `GET /tts/voices`; an unknown voice name returns a `400` error listing the available voices
- Dynamic model swap: only one model (STT or TTS) loaded at a time to fit in VRAM
- Keep-Both Mode: load STT and TTS simultaneously when ~5 GB VRAM is free (`KEEP_BOTH_MODELS=true`)
- OOM eviction: in keep-both mode, if a request fails with OOM, the other model is automatically unloaded to free VRAM, then the request is retried once (`OOM_EVICTION=true`)
- OpenAI-compatible API: `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/audio/translations`, `/v1/models` — drop-in replacement for OpenAI clients
- Custom voices: drop WAV files into `./voices/` on the host — no rebuild needed, custom voices take priority over built-in voices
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
│   ├── core/
│   │   └── model_manager.py     # Dynamic model manager (STT/TTS swap)
│   ├── stt/
│   │   ├── main.py              # FastAPI entry point
│   │   ├── config.py            # Centralized configuration (dataclass)
│   │   ├── api/
│   │   │   ├── routes.py        # FastAPI routes (transcription, TTS, status, health)
│   │   │   └── schemas.py       # Pydantic models (API responses)
│   │   ├── core/
│   │   │   ├── chunking.py      # Audio chunking (AudioChunker)
│   │   │   ├── memory.py        # GPU memory management (GPUMemoryMonitor, clear_gpu_memory)
│   │   │   └── transcription.py # Transcription service with retry/fallback
│   │   ├── models/
│   │   │   └── whisper.py       # WhisperModel wrapper
│   │   └── utils/
│   │       ├── audio.py         # Audio utilities (duration, ffmpeg slicing)
│   │       └── monitoring.py    # Monitoring
│   └── tts/
│       ├── config.py            # TTS configuration (dataclass)
│       ├── engine.py            # XTTS-v2 engine (Coqui TTS)
│       └── routes.py            # TTS routes
├── Docker/
│   ├── dockerfile               # Docker image (CUDA 12.3.2)
│   ├── compose.template.yaml    # Docker Compose template
│   └── requirements.txt         # Python dependencies
├── docs/
│   ├── API.md                   # API documentation
│   ├── DEPLOYMENT.md            # Deployment guide
│   └── ENV_CONFIG.md            # Environment variables configuration
├── scripts/
│   ├── export-deploy.sh         # Deploy bundle export (Docker + compose)
│   ├── generate_default_voice.py # Generate default_fr.wav via espeak-ng
│   ├── monitor-gpu.sh           # GPU monitoring
│   ├── monitor-gpu-peak.sh      # GPU peak monitoring
│   └── monitor-transcription.sh # Transcription monitoring
├── voices/                      # Custom voice WAV files (mounted to /app/voices_custom)
└── tests/
    ├── test_audio.py            # Audio utility tests
    ├── test_chunking.py         # Chunking tests
    ├── test_cuda_recovery.py    # CUDA OOM recovery tests
    ├── test_generate_default_voice.py # Default voice generation tests
    ├── test_keep_both.py        # Keep-both mode tests
    ├── test_memory.py           # Memory management tests
    ├── test_model_manager.py    # Model manager tests
    ├── test_oom_cascade.py      # OOM cascade tests
    ├── test_oom_eviction.py     # OOM eviction tests
    ├── test_oom_swap_both.py    # OOM swap-both tests
    ├── test_openai_endpoints.py # OpenAI-compatible endpoint tests
    ├── test_schemas.py          # Pydantic schema tests
    ├── test_stt_swap.py         # STT swap tests
    ├── test_transcription.py    # Transcription tests
    ├── test_tts_engine.py       # TTS engine tests
    ├── test_tts_routes.py       # TTS route tests
    └── test_tts_speaker_resolution.py # Speaker resolution tests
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

### Transcription example with curl

```bash
curl -X POST http://localhost:9200/audio/transcriptions \
  -H "X-API-Key: your-api-key" \
  -F "file=@sample.wav" \
  -F "model_name=whisper-1"
```

### TTS example with curl

```bash
curl -X POST http://localhost:9200/tts/synthesize \
  -H "X-API-Key: your-api-key" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Bonjour le monde.",
    "language": "fr",
    "speed": 1.0
  }'
```

The generated audio file is saved in `/output/TTS_output/` (configurable via `TTS_OUTPUT_DIR`).

### Available TTS voices

Five reference voices are baked into the image at build time (espeak-ng, deterministic):

| Voice ID | Description |
|----------|-------------|
| `default_fr` | Default French voice (reference for zero-shot synthesis) |
| `fr_homme` | Male French voice |
| `fr_femme` | Female French voice |
| `fr_rapide` | French voice, fast speed |
| `fr_lent` | French voice, slow speed |

List them with (public endpoint, no API key needed — Open WebUI compatible):

```bash
curl http://localhost:9200/tts/voices
```

> Note: discovery endpoints (`/v1/models`, `/v1/audio/models`, `/v1/audio/voices`, `/tts/voices`, `/tts/languages`, `/models`, `/health`, `/version`) are public — Open WebUI queries them without credentials. Endpoints that consume GPU resources (`/v1/audio/speech`, `/tts/synthesize`, `/v1/audio/transcriptions`, `/v1/audio/translations`, `/status`) still require the `X-API-Key`.

**Adding your own voices**: drop WAV files (mono, 16-24 kHz, 6-10 s of clean speech works best) into the `./voices/` folder at the root of the project — it is mounted to `/app/voices_custom` in the container (`TTS_CUSTOM_SPEAKERS_DIR`). The file name becomes the voice ID (e.g. `fr_fr_denise.wav` → voice `fr_fr_denise`), no rebuild needed. Custom voices take priority over the built-in espeak voices when names collide. Alternatively, without the mount: `docker cp mon_voice.wav stt-container:/app/speakers/`.

Any unknown voice name (including the OpenAI voices `alloy`, `echo`, ... unless a matching WAV was deposited on disk) returns a `400` error listing the available voices — there is no silent fallback to the default voice. See [docs/API.md](docs/API.md) for details.

### Example with Python (requests)

#### Transcription

```python
import requests

url = "http://localhost:9200/audio/transcriptions"
headers = {"X-API-Key": "your-api-key"}

with open("sample.wav", "rb") as f:
    files = {"file": ("sample.wav", f, "audio/wav")}
    data = {"model_name": "whisper-1"}
    response = requests.post(url, files=files, data=data, headers=headers)

print(response.json())
```

#### TTS

```python
import requests

url = "http://localhost:9200/tts/synthesize"
headers = {"X-API-Key": "your-api-key"}
payload = {"text": "Bonjour le monde.", "language": "fr", "speed": 1.0}

response = requests.post(url, json=payload, headers=headers)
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

- [API](docs/API.md) — Complete documentation for the transcription (`/audio/transcriptions`, `/v1/audio/transcriptions`, `/v1/audio/translations`), TTS (`/tts/synthesize`, `/v1/audio/speech`, `/v1/audio/voices`), status (`/status`, `/models`, `/health`, `/version`) endpoints, dynamic model swap and keep-both mode
- [Deployment](docs/DEPLOYMENT.md) — Docker and server deployment guide
- [Configuration](docs/ENV_CONFIG.md) — Environment variables and recommendations

## 🔌 OpenAI-compatible API

The service exposes OpenAI-compatible endpoints, allowing drop-in replacement with OpenAI clients and Open WebUI:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v1/audio/speech` | `POST` | Text-to-speech, returns audio binary (compatible with OpenAI TTS API) |
| `/v1/audio/transcriptions` | `POST` | Transcribe audio (compatible with OpenAI STT API) |
| `/v1/audio/translations` | `POST` | Translate audio to English |
| `/v1/audio/voices` | `GET` | List TTS voices (public — used by Open WebUI) |
| `/v1/audio/models` | `GET` | List models (public — used by Open WebUI) |
| `/v1/models` | `GET` | List models in OpenAI format (public) |

Example with the OpenAI Python client:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:9200/v1",
    api_key="your-api-key",
)

# TTS
response = client.audio.speech.create(
    model="tts-1",
    voice="fr_homme",
    input="Bonjour le monde.",
)
response.stream_to_file("output.mp3")

# STT
with open("sample.wav", "rb") as f:
    transcript = client.audio.transcriptions.create(
        model="whisper-1",
        file=f,
    )
print(transcript.text)
```

## ⚙️ Configuration

The service is configured through environment variables (see [docs/ENV_CONFIG.md](docs/ENV_CONFIG.md)). Main variables:

| Variable | Default | Description |
|----------|---------|-------------|
| `API_KEY` | *(required)* | API key required in the `X-API-Key` header |
| `MODEL_SIZE` | `large-v3-turbo` | Whisper model size (French WER nearly equivalent to `large-v3`, lower latency) |
| `DEVICE` | `cuda` | Execution device (`cuda` or `cpu`) |
| `COMPUTE_TYPE` | `float16` | Whisper compute type (`float16`, `int8_float16`, `int8`) |
| `DEFAULT_MODEL` | `stt` | Model loaded at startup (`stt` or `tts`) |
| `SWAP_TIMEOUT_MINUTES` | `30` | Minutes of inactivity before swapping back to the default model |
| `KEEP_BOTH_MODELS` | `false` | Load STT+TTS simultaneously (requires ~5 GB free VRAM); `false` = dynamic swap |
| `KEEP_BOTH_VRAM_MARGIN_GB` | `1.0` | VRAM margin (GB) to preserve after loading both models |
| `OOM_EVICTION` | `true` | On CUDA OOM in keep-both mode, unload the other model and retry once |
| `TTS_MODEL` | `tts_models/multilingual/multi-dataset/xtts_v2` | XTTS-v2 TTS model |
| `TTS_SPEAKER_DIR` | `/app/speakers` | Directory of reference audio files for voice cloning (built-in espeak voices) |
| `TTS_CUSTOM_SPEAKERS_DIR` | `/app/voices_custom` | Directory for custom voices (mounted from host `./voices/`) — scanned first, custom wins on name collision |
| `TTS_OUTPUT_DIR` | `/output/TTS_output` | Output directory for generated TTS audio files |
| `WHISPER_MODEL_DIR` | `/app/models/whisper` | Whisper model cache directory (persisted via volume) |
| `TTS_MODEL_DIR` | `/app/models/tts` | XTTS-v2 model cache directory (persisted via volume) |
| `CHUNK_DURATION` | `300` | Chunk duration in seconds for long audio files |
| `FALLBACK_TO_CPU` | `true` | Automatic CPU fallback on GPU OOM |

## 📌 Notes

- Temporary audio files are deleted after processing.
- Transcriptions are saved in `OUTPUT_DIR/STT_output/` with the format `YYMMDD_HHMM_original_filename.txt`.
- TTS audio files are saved in `TTS_OUTPUT_DIR` (default `/output/TTS_output/`) with the format `tts_YYMMDD_HHMMSS.wav`.
- For long files, adaptive chunking splits the audio into segments of `CHUNK_DURATION` seconds with `CHUNK_OVERLAP` seconds of overlap.
- In case of GPU OOM, the service automatically retries then falls back to CPU with `int8` if `FALLBACK_TO_CPU=true`.
- By default (swap mode), only one model (STT or TTS) is loaded at a time. Swapping is automatic and requests are queued during a swap (see [Dynamic Model Swap](docs/API.md#dynamic-model-swap)).
- With `KEEP_BOTH_MODELS=true`, both models are loaded simultaneously (~5 GB VRAM). If a request still triggers OOM, the other model is automatically evicted (`OOM_EVICTION=true`) to free VRAM, then the request is retried once.
- Model weights are persisted via Docker volumes (`WHISPER_MODEL_DIR`, `TTS_MODEL_DIR`) — no re-download on container restart.
- Custom voices in `./voices/` are hot-reloaded without rebuild — the file name becomes the voice ID.

## 📄 License

MIT License

---

*Built with ❤️ using `faster-whisper` and `FastAPI`.*
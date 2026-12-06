# Environment Variables Configuration

## Variables for GPU Memory Management

| Variable | Default | Description |
|----------|---------|-------------|
| `CHUNK_DURATION` | `300` | Chunk duration in seconds (300 = 5 min). Reduce to `180` (3 min) if OOM persists. |
| `CHUNK_OVERLAP` | `2` | Overlap between chunks in seconds to avoid cutting sentences. |
| `COMPUTE_TYPE_FALLBACK` | `int8` | Compute type used in CPU fallback. `int8` reduces memory by ~50%. |
| `FALLBACK_TO_CPU` | `true` | Enables automatic fallback to CPU if GPU OOM. Set to `false` to disable. |
| `MAX_RETRIES` | `3` | Number of attempts before CPU fallback. |

## Authentication Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `API_KEY` | *(required)* | **Required** API key required in the `X-API-Key` header (or `Authorization: Bearer`) to access the `/audio/transcriptions` endpoint. If empty or missing, the API rejects any request (error 500). |

> **Security**: `API_KEY` must be defined only in the `.env` file (loaded via `env_file` in compose). It must never be defined in the `compose.yaml`.

## Operational Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `UPLOAD_TIMEOUT_SECONDS` | `3600` | Timeout (in seconds) applied to upload + processing of each transcription request. Protects against slow/abandoned connections (DoS) without limiting file size. |

## Existing Variables (unchanged)

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_SIZE` | `large-v3` | Whisper model size. |
| `DEVICE` | `cuda` | Execution device (`cuda` or `cpu`). |
| `COMPUTE_TYPE` | `float16` | GPU compute type (`float16`, `int8`, `int8_float16`). |
| `OUTPUT_DIR` | `/rootPath/STT_Output` | Output directory for transcriptions. |
| `BATCH_SIZE` | `None` | Batch size for `BatchedInferencePipeline`. |

## Recommendations for 8 GB VRAM

### Default Configuration (recommended)
```bash
CHUNK_DURATION=300
CHUNK_OVERLAP=2
COMPUTE_TYPE=float16
COMPUTE_TYPE_FALLBACK=int8
FALLBACK_TO_CPU=true
```

### If OOM Persists
```bash
CHUNK_DURATION=180  # Reduce to 3 minutes
COMPUTE_TYPE=int8   # Use int8 directly on GPU
```

### For Very Long Files (> 1h)
```bash
CHUNK_DURATION=120  # 2 minutes per chunk
FALLBACK_TO_CPU=true
```

## Usage Example with Docker

### Docker Compose (recommended)

```bash
cd Docker
cp compose.template.yaml compose.yaml
# Adjust compose.yaml according to your configuration
docker compose up --build -d
```

### Docker run

```bash
docker run -d \
  --gpus all \
  -e MODEL_SIZE=large-v3 \
  -e DEVICE=cuda \
  -e COMPUTE_TYPE=int8_float16 \
  -e CHUNK_DURATION=300 \
  -e CHUNK_OVERLAP=2 \
  -e FALLBACK_TO_CPU=true \
  -e MAX_RETRIES=3 \
  -v ./output:/output \
  -v ~/.cache/whisper:/root/.cache/whisper \
  -p 9200:9200 \
  --name stt-container \
  your-stt-image
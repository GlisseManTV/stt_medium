# Deployment Guide

## Prerequisites

- NVIDIA GPU with CUDA driver installed
- Docker and Docker Compose (for containerized deployment)
- `ffmpeg` installed on the system (for audio slicing)

---

## Deployment with Docker Compose (recommended)

### 1. Prepare the configuration

```bash
cd Docker
cp compose.template.yaml compose.yaml
```

Adjust the `compose.yaml` file according to your configuration:

- **Volumes**: Adjust paths for outputs and Whisper cache.
- **Environment variables**: See [docs/ENV_CONFIG.md](ENV_CONFIG.md) for recommendations.

Minimal example:

```yaml
services:
  stt-whisper:
    build:
      context: .
      dockerfile: dockerfile
    image: stt-whisper:local
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities:
                - gpu
    ports:
      - 9200:9200
    restart: always
    environment:
      - MODEL_SIZE=large-v3
      - DEVICE=cuda
      - COMPUTE_TYPE=int8_float16
      - OUTPUT_DIR=/output
      - CHUNK_DURATION=300
      - CHUNK_OVERLAP=2
      - FALLBACK_TO_CPU=true
      - MAX_RETRIES=3
    volumes:
      - ./output:/output
      - ~/.cache/whisper:/root/.cache/whisper
    container_name: stt-container
```

### 2. Build and start

```bash
docker compose up --build -d
```

### 3. Verify operation

```bash
# Check logs
docker compose logs -f stt-whisper

# Test the API
curl -X POST http://localhost:9200/audio/transcriptions \
  -F "file=@sample.wav"
```

---

## Local Docker Build

If you prefer to build the image manually:

```bash
cd Docker
docker build -t stt-whisper:local -f dockerfile .
```

Start the container:

```bash
docker run -d \
  --gpus all \
  -p 9200:9200 \
  -e MODEL_SIZE=large-v3 \
  -e DEVICE=cuda \
  -e COMPUTE_TYPE=int8_float16 \
  -e OUTPUT_DIR=/output \
  -e CHUNK_DURATION=300 \
  -e FALLBACK_TO_CPU=true \
  -v ./output:/output \
  -v ~/.cache/whisper:/root/.cache/whisper \
  --name stt-container \
  stt-whisper:local
```

---

## Local Deployment (without Docker)

```bash
# Create a virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r Docker/requirements.txt

# Start the server
python -m src.stt.main
```

The server listens on `http://0.0.0.0:9200`.

---

## Environment Variables Configuration

See [docs/ENV_CONFIG.md](ENV_CONFIG.md) for the complete list of variables and recommendations based on available VRAM.

### Main Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_SIZE` | `large-v3` | Whisper model size |
| `DEVICE` | `cuda` | Device (`cuda` or `cpu`) |
| `COMPUTE_TYPE` | `float16` | GPU compute type |
| `OUTPUT_DIR` | `/rootPath/STT_Output` | Output directory |
| `CHUNK_DURATION` | `300` | Chunk duration in seconds |
| `CHUNK_OVERLAP` | `2` | Overlap between chunks |
| `FALLBACK_TO_CPU` | `true` | CPU fallback in case of OOM |
| `MAX_RETRIES` | `3` | Number of attempts |

---

## GPU Monitoring

### Monitoring Scripts

Scripts are provided in the `scripts/` folder:

| Script | Description |
|--------|-------------|
| `monitor-gpu.sh` | Real-time GPU monitoring |
| `monitor-gpu-peak.sh` | GPU usage peak monitoring |
| `monitor-transcription.sh` | Monitoring of ongoing transcriptions |

### Manual Monitoring

```bash
# Real-time GPU memory monitoring
watch -n 1 nvidia-smi

# Container logs monitoring
docker compose logs -f stt-whisper
```

### Metrics in the API

The `/audio/transcriptions` endpoint response includes:

- `gpu_peak_memory_mb`: GPU memory usage peak in MB
- `gpu_peak_timestamp`: Peak timestamp

These metrics allow you to monitor memory consumption and adjust `CHUNK_DURATION` if necessary.

---

## Server Deployment

### Recommendations

1. **VRAM 8 GB**: Use `COMPUTE_TYPE=int8_float16` and `CHUNK_DURATION=300`.
2. **VRAM < 8 GB**: Reduce `CHUNK_DURATION` to `180` or `120`.
3. **Very long files (> 1h)**: Use `CHUNK_DURATION=120` and `FALLBACK_TO_CPU=true`.

### Security

- Expose the API only behind a reverse proxy (nginx, traefik) in production.
- Limit the size of uploaded files at the reverse proxy level.
- Use HTTPS in production.

### Persistence

- Mount a volume for `OUTPUT_DIR` to preserve transcriptions.
- Mount a volume for `~/.cache/whisper` to avoid re-downloading the model on each restart.

---

## Troubleshooting

### The model does not load

```bash
# Verify that CUDA is available in the container
docker exec stt-container python -c "import torch; print(torch.cuda.is_available())"
```

### Frequent OOM

- Reduce `CHUNK_DURATION` (e.g.: `180` or `120`).
- Use `COMPUTE_TYPE=int8` instead of `float16`.
- Verify that `FALLBACK_TO_CPU=true` is enabled.

### The server does not respond

```bash
# Check logs
docker compose logs stt-whisper

# Verify that port 9200 is free
lsof -i :9200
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

- **Volumes**: Adjust paths for outputs and model storage.
- **Environment variables**: See [docs/ENV_CONFIG.md](ENV_CONFIG.md) for recommendations.

### Basculer entre mode Realtime pipeline (OWUI) et direct (Strata)

Le endpoint Realtime `/v1/realtime` fonctionne en deux modes, choisis par `REALTIME_MODE` dans le compose et **figés au démarrage** :

- **`pipeline` (V1)** — relais tool call `generate_chat_completion` vers Open WebUI : la réponse est générée par OWUI (mémoire, RAG, tools custom et prompt système OWUI), avec un relay supplémentaire (latence un peu plus élevée). **Aucune URL OWUI côté serveur** : c'est OWUI qui se connecte en WebSocket à ce serveur (auth = `API_KEY` du `.env`).
- **`direct` (V2)** — le serveur appelle l'infra LLM Strata directement (streaming SSE) : latence minimale, `web_search` SearxNG côté serveur, mais **pas de mémoire ni d'outils OWUI**.

**La bascule = changer `REALTIME_MODE`, c'est tout.** Le compose contient les variables des DEUX modes actives simultanément (aucune ligne à commenter/décommenter) : en mode `pipeline`, le bloc « Realtime LLM (mode direct) » est ignoré, et inversement.

Procédure de bascule (serveur, via Dockge) :

1. Éditer le `compose.yaml` déployé (pile Dockge → Edit Compose) : passer `REALTIME_MODE=pipeline` (ou `direct`). **Rien d'autre à changer** — `REALTIME_LLM_URL`, `REALTIME_LLM_MODEL`, `REALTIME_TOOLS_ENABLED`, `REALTIME_WEB_SEARCH_*` sont déjà présents et actifs (seules `REALTIME_LLM_API_KEY` et `REALTIME_LLM_EXTRA_BODY` vivent dans le `.env`, lus dans les deux modes).
2. Redémarrer la pile (Dockge → Restart, ou `docker compose up -d`). Le mode est relu au démarrage du container — jamais en cours de session.
3. Côté OWUI : aucune modification — la même connexion WebSocket `/v1/realtime?model=stt-realtime` sert aux deux modes.

Détail des variables : voir [docs/ENV_CONFIG.md](ENV_CONFIG.md), section « Basculer entre mode pipeline (OWUI) et direct (Strata) ».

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
      - MODEL_SIZE=large-v3-turbo
      - DEVICE=cuda
      - COMPUTE_TYPE=int8_float16
      - OUTPUT_DIR=/output
      - CHUNK_DURATION=300
      - CHUNK_OVERLAP=2
      - FALLBACK_TO_CPU=true
      - MAX_RETRIES=3
    volumes:
      - ./output:/output
      - /mnt/Nvme_Apps/Faster_Whisper/Models:/app/models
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
  -e MODEL_SIZE=large-v3-turbo \
  -e DEVICE=cuda \
  -e COMPUTE_TYPE=int8_float16 \
  -e OUTPUT_DIR=/output \
  -e CHUNK_DURATION=300 \
  -e FALLBACK_TO_CPU=true \
  -v ./output:/output \
  -v /mnt/Nvme_Apps/Faster_Whisper/Models:/app/models \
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
| `MODEL_SIZE` | `large-v3-turbo` | Whisper model size (French WER nearly equivalent to `large-v3`, lower latency) |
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

### VRAM Budget — Keep Both Models (`KEEP_BOTH_MODELS=true`)

To eliminate swap latency between STT and TTS, both models can be kept loaded in VRAM simultaneously. Estimated budget:

| Model | Peak VRAM |
|-------|-----------|
| Whisper large-v3 (`int8_float16`) | ~2.3 GB |
| XTTS-v2 | ~1.8–2.5 GB |
| **Total** | **~4.8 GB** |

**Recommended margins**: keep at least ~1 GB of free VRAM on top of the models (~5.8 GB free at startup) to account for other GPU processes (e.g. Ollama), CUDA context overhead and peak usage during inference.

The verification formula is: `required = estimate_TTS (2.5 Go) + margin` where margin defaults to 1.0 Go (configurable via `KEEP_BOTH_VRAM_MARGIN_GB`).

- On an 8 GB GPU with ~4.3 GB free at startup (other processes running), `KEEP_BOTH_MODELS=true` is **too tight** — prefer the default swap mode (`KEEP_BOTH_MODELS=false`).
- If enabled anyway and free VRAM is insufficient at startup, the server logs a WARN and automatically falls back to the classic single-model swap mode (no crash). Check with `nvidia-smi` before enabling.
- To test on a shared GPU (e.g. Ollama occupying ~3 GB), you can reduce the safety margin: `KEEP_BOTH_VRAM_MARGIN_GB=0.3` or `0.1`. This allows loading both models even with less free VRAM, but **increases the risk of OOM**. Use this only for testing if you understand the risks.

### Éviction OOM (`OOM_EVICTION`)

Le keep-both réduit la latence mais rapproche les deux modèles de la limite de VRAM : un très gros fichier STT peut déclencher un `CUDA out of memory` **même après** que le chunking a réduit le batch et la taille des chunks. Plutôt que d'estimer la VRAM à l'avance, le `ModelManager` peut **réagir à l'OOM réel**.

Comportement (activé par défaut en mode keep-both) :

1. La requête s'exécute normalement (chunking dynamique inclus).
2. Si elle lève un OOM CUDA (`torch.cuda.OutOfMemoryError` ou `RuntimeError` contenant `out of memory`) :
   - l'**autre** modèle est déchargé (`unload()` + `empty_cache()` + `synchronize()`),
   - la requête est **réexécutée une seule fois**.
3. Une fois la requête terminée (succès ou échec final), le modèle évicté est **rechargé** si la VRAM libre le permet (`estimate + KEEP_BOTH_VRAM_MARGIN_GB`). Sinon il reste déchargé et sera rechargé à la demande lors de la prochaine requête.

Logs typiques :

```
[MANAGER] OOM détecté sur stt — déchargement de tts (libre avant: 0.30 Go)
[MANAGER] tts déchargé — VRAM libre: 2.80 Go — retry stt
[MANAGER] Requête stt réussie après éviction
[MANAGER] tts rechargé après requête (libre: 2.50 Go)
```

Points importants :

- **Une seule retry.** Un second OOM est propagé : la requête échoue (HTTP 500), sans boucle infinie.
- Les erreurs qui ne sont pas des OOM (audio invalide, modèle corrompu…) sont propagées immédiatement, sans éviction ni retry.
- **Aucun effet en mode swap** (`KEEP_BOTH_MODELS=false`) : un seul modèle est chargé, il n'y a rien à évicté.
- L'éviction et le rechargement sont best-effort : un échec de `unload()` ou de `load()` est loggué en WARN et n'empêche pas la réponse.
- Pour désactiver : `OOM_EVICTION=false` (retour au comportement strict « OOM = erreur »).
- `GET /status` expose `oom_eviction` et `evicted_models` pour surveiller l'état.

Si des OOM surviennent régulièrement malgré l'éviction, réduisez `CHUNK_DURATION` ou passez `COMPUTE_TYPE=int8` : l'éviction est un filet de sécurité, pas un substitut à un budget VRAM correctement dimensionné.

### Security

- Expose the API only behind a reverse proxy (nginx, traefik) in production.
- Limit the size of uploaded files at the reverse proxy level.
- Use HTTPS in production.

### Persistence

- Mount a volume for `OUTPUT_DIR` to preserve transcriptions.
- Mount a persistent host volume over `/app/models` (e.g. `/mnt/Nvme_Apps/Faster_Whisper/Models:/app/models`) to preserve both Whisper (`WHISPER_MODEL_DIR=/app/models/whisper`) and XTTS-v2 (`TTS_MODEL_DIR=/app/models/tts`, used as coqui-tts `TTS_HOME`) models. Requires ~5 GB of host disk space.
- **First launch after this change**: models are downloaded **once** into `/app/models` (i.e. into the host directory mounted there), then never re-downloaded. Follow progress via the `[STT]` / `[TTS]` log lines (`docker compose logs -f stt-whisper`).
- The old `~/.cache/whisper` and `~/.cache/tts` mounts are no longer needed and have been removed from the compose template.

---

## Troubleshooting

### The model does not load

```bash
# Verify that CUDA is available in the container
docker exec stt-container python -c "import torch; print(torch.cuda.is_available())"
```

### Pinned versions (TTS / XTTS-v2)

| Package | Version | Source |
|---------|---------|--------|
| `torch` | `2.5.1+cu121` | `https://download.pytorch.org/whl/cu121` |
| `torchaudio` | `2.5.1+cu121` | `https://download.pytorch.org/whl/cu121` |
| `transformers` | `5.17.0` | PyPI (pinned in `Docker/requirements.txt`) |
| `coqui-tts` | `0.28.0` (idiap fork) | PyPI |
| `faster-whisper` | `1.2.1` (latest) | PyPI |

**Rationale:**

- The `coqui-tts` package (idiap fork) requires `torch>=2.2` and `torchaudio>=2.2.0`, but declares them **only as `cpu`/`cuda` extras** — they are never hard dependencies. A plain `pip install coqui-tts` therefore does **not** install `torchaudio`, which triggers the runtime error `Coqui TTS requires the PyTorch and Torchaudio libraries but they were not found` on `POST /v1/audio/speech`. Torch and torchaudio are therefore pinned and installed **first** in `Docker/dockerfile`, from the CUDA `cu121` index, before the rest of `requirements.txt`.
- The `cu121` wheels are CUDA 12.1 builds, compatible with the base image runtime `nvidia/cuda:12.3.2-cudnn9-runtime-ubuntu22.04` (CUDA minor-version backward compatibility). They also support Python 3.10 (Ubuntu 22.04). They run on the TrueNAS host with a CUDA 12.3 driver: cu121 wheels only require driver >= 530, whereas cu124 wheels would require driver >= 550 (CUDA 12.4) — **not** available on this host. `torch==2.5.1` is also the last release published on the cu121 index (2.6+ only exists as cu124/cu126), which is why torch stays pinned at 2.5.1+cu121.
- `transformers==5.17.0` is **pinned on purpose** (verified empirically in a Python 3.10 venv with torch 2.5.1, not guessed): `coqui-tts 0.28.0` declares `transformers>=4.57` with no upper bound, so pip would otherwise resolve the latest release. But **transformers 5.18.0** introduced `get_device_type()` in `transformers/utils/import_utils.py`, which calls `torch.accelerator.current_accelerator()` **unconditionally** — an API that only exists in torch >= 2.6. Since `import transformers.masking_utils` evaluates `is_torch_flex_attn_available()` → `get_device_type()`, every transformers release >= 5.18.0 crashes at import time with torch 2.5.1 (`AttributeError: module 'torch' has no attribute 'accelerator'`; reproduced with 5.19.0). Older failures (5.20+ `TransformGetItemToIndex` import) are subsumed by this. `transformers 5.17.0` is the **last release compatible with torch 2.5.1**: its `is_torch_flex_attn_available()` is just `is_torch_available() and torch >= 2.5.0` (no `torch.accelerator`), and its `TransformGetItemToIndex` import is guarded by `is_torch_greater_or_equal("2.6")`. All XTTS/coqui-tts imports verified to work with it (`from transformers import GenerationMixin, GPT2PreTrainedModel`, `from transformers.modeling_outputs import CausalLMOutputWithCrossAttentions`, `from TTS.api import TTS`, `from TTS.tts.models.xtts import Xtts`); it satisfies `coqui-tts 0.28.0` (`>=4.57`). `faster-whisper` does **not** import transformers — STT is unaffected. Do **not** bump `transformers` without also bumping torch to >= 2.6 (cu124+), which requires a CUDA >= 12.4 host driver (not available on this host).
- Installing torch before the other requirements prevents pip's resolver from pulling a CPU-only torch from PyPI as a transitive dependency.
- The Dockerfile ends with an explicit verification step (run in a subprocess, no GPU needed — `cuda False` is expected in build and only printed) that fails the build if `torch`/`torchaudio` cannot be imported together **or** if the real XTTS import chain breaks: `transformers.masking_utils`, `GenerationMixin`/`GPT2PreTrainedModel`, `CausalLMOutputWithCrossAttentions`, then the full coqui-tts chain (`TTS.api`, `TTS.tts.models.xtts`, `TTS.tts.layers.xtts.gpt_inference`). A dependency regression breaks the build instead of surfacing in production. If you ever see the TTS load error mentioning PyTorch/Torchaudio/transformers in production, rebuild the image: `docker compose build --no-cache`.

### Default Voice Quality

The container ships with espeak-ng generated French voices as fallback (see `Docker/dockerfile`). These voices sound artificial because espeak-ng only has a generic French voice. For a natural French voice from France with XTTS-v2 quality, you can generate a custom default voice sample.

#### Generate a Custom Default Voice

The `scripts/generate_default_voice.py` script loads XTTS-v2 and synthesizes a French phrase using a reference speaker WAV, then overwrites the default voice file (`TTS_DEFAULT_SPEAKER`, default `/app/speakers/default_fr.wav`).

**With your own reference speaker (recommended for natural French from France):**

```bash
# Inside the container, with GPU available
docker exec -it stt-container python scripts/generate_default_voice.py \
  --speaker-wav /path/to/your_french_speaker.wav \
  --yes
```

The reference WAV should contain 6-10 seconds of clean speech from a native French speaker (mono, 16-24 kHz recommended).

**Without a reference speaker (fallback mode):**

```bash
# Uses the current espeak fallback as reference (imperfect timbre, but allows testing)
docker exec -it stt-container python scripts/generate_default_voice.py \
  --use-fallback-speaker \
  --yes
```

**Restart the container** to load the new default voice (or wait for the next automatic restart).

#### Alternative: Replace the Default Voice Manually

If you already have a high-quality French voice sample, you can replace the default voice file directly:

```bash
# Copy your WAV file to the container
docker cp your_french_voice.wav stt-container:/app/speakers/default_fr.wav

# Restart the container
docker restart stt-container
```

The voice is immediately listed by `GET /tts/voices` and used for all synthesis requests that don't specify a voice.

### Frequent OOM

- Reduce `CHUNK_DURATION` (e.g.: `180` or `120`).
- Use `COMPUTE_TYPE=int8` instead of `float16`.
- Verify that `FALLBACK_TO_CPU=true` is enabled.
- In keep-both mode, check that OOM eviction is enabled (`OOM_EVICTION=true`, the default) — see [Éviction OOM](#évhiction-oom-oom_eviction). The logs show whether the other model was evicted and reloaded.
- Check `GET /status`: a non-empty `evicted_models` means a model could not be reloaded (insufficient VRAM).
- In keep-both mode, check that OOM eviction is enabled (`OOM_EVICTION=true`, default) — see [Éviction OOM](#évhiction-oom-oom_eviction). The logs show whether the other model was evicted and reloaded.
- Check `GET /status`: `evicted_models` non vide indique un modèle qui n'a pas pu être rechargé (VRAM insuffisante).

### The server does not respond

```bash
# Check logs
docker compose logs stt-whisper

# Verify that port 9200 is free
lsof -i :9200
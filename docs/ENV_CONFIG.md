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

## Model Manager Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `DEFAULT_MODEL` | `stt` | Model loaded at startup (`stt` or `tts`). Only one model is loaded at a time due to GPU memory limits (unless `KEEP_BOTH_MODELS=true`). |
| `SWAP_TIMEOUT_MINUTES` | `30` | Minutes of inactivity before swapping back to the default model. When the non-default model is not used for this duration, it is unloaded and the default model is reloaded. Disabled when `KEEP_BOTH_MODELS=true`. |
| `KEEP_BOTH_MODELS` | `false` | `true` = charge STT+TTS simultaneously at startup (no swap, no timeout timer — eliminates swap latency); requires ~4.8 GB of free VRAM (Whisper large-v3 ~2.3 GB + XTTS-v2 ~2.5 GB), plus ~1 GB safety margin. If not enough free VRAM is available, the server logs a WARN and automatically falls back to the classic single-model swap mode. `false` = dynamic swap (default, unchanged behavior). |
| `KEEP_BOTH_VRAM_MARGIN_GB` | `1.0` | **Marge VRAM (Go)** à préserver après le chargement des deux modèles. La formule de vérification est : `requis = estimate_TTS (2.5) + marge`. Avec la valeur par défaut (1.0), il faut ≥ 3.5 Go libres pour activer le mode keep-both. Pour tester avec un GPU partagé (ex. Ollama), vous pouvez réduire cette marge (ex. `0.3` ou `0.1`) — mais **risque d'OOM accru**. Ne descendre sous 0.5 que si vous assumez le risque. Valeurs conseillées : `1.0` (sûr), `0.3` (test), `0.1` (expérimental). Cette marge est aussi utilisée pour décider si le modèle évicté peut être rechargé après un OOM. |
| `OOM_EVICTION` | `true` (keep-both) / `false` (swap) | **Éviction OOM** : réagir à l'OOM réel au lieu de l'anticiper. Si une requête STT ou TTS provoque un `CUDA out of memory` (même après réduction du batch par le chunking), le `ModelManager` décharge l'**autre** modèle, libère la VRAM (`empty_cache` + `synchronize`) puis **réessaie la requête une seule fois**. Après la requête, le modèle évicté est rechargé si la VRAM libre le permet (`estimate + KEEP_BOTH_VRAM_MARGIN_GB`), sinon il reste déchargé et sera rechargé à la demande. Une seule tentative de retry : un second OOM est propagé en erreur (pas de boucle infinie). N'a **aucun effet en mode swap** (un seul modèle chargé). Désactiver via `OOM_EVICTION=false` pour retrouver le comportement strict « OOM = erreur 500 ». |

## Model Storage Variables

Models are downloaded **once** on first use, then served from this directory. Mount a persistent host directory over `/app/models` (see compose) so they survive container recreation. Requires ~5 GB of host disk space.

| Variable | Default | Description |
|----------|---------|-------------|
| `WHISPER_MODEL_DIR` | `/app/models/whisper` | faster-whisper download root (passed as `download_root` to `WhisperModel`). Replaces the old `~/.cache/whisper` / HF hub cache location. |
| `TTS_MODEL_DIR` | `/app/models/tts` | coqui-tts `TTS_HOME` directory (XTTS-v2 model). Set before the `TTS` package is imported, so models are written here instead of `~/.local/share/tts`. |

## TTS Configuration

| Variable | Default | Description |
|----------|---------|-------------|
| `TTS_MODEL` | `tts_models/multilingual/multi-dataset/xtts_v2` | XTTS-v2 TTS model (Coqui TTS / idiap fork). |
| `TTS_SPEAKER_DIR` | `/app/speakers` | Directory of reference audio files for voice cloning (passed via `speaker_wav`). Built-in espeak voices are baked into the image at build time. Named voices in the `voice` field of `/v1/audio/speech` are resolved from `TTS_CUSTOM_SPEAKERS_DIR` first, then here. |
| `TTS_CUSTOM_SPEAKERS_DIR` | `/app/voices_custom` | Directory for custom voices, mounted from the host `./voices/` folder (see `Docker/compose.yaml`). Scanned before `TTS_SPEAKER_DIR`: if the same voice name exists in both, the custom one wins. Drop WAV files into `./voices/` on the host (e.g. `fr_fr_denise.wav` → voice `fr_fr_denise`), no rebuild needed. |
| `TTS_DEFAULT_SPEAKER` | `/app/speakers/default_fr.wav` | Default reference WAV used when the request provides no voice at all (XTTS-v2 zero-shot requires a reference WAV). Generated during the Docker build with espeak-ng (baked into the image, not a volume). Point it to any existing WAV to change the default voice. If the file is missing, TTS requests fail with a 400 error (actionable message, not a 500). Unknown voice names no longer fall back to it: they return a 400 error listing the voices available via `GET /tts/voices`. |
| `TTS_OUTPUT_DIR` | `/output/TTS_output` | Output directory for generated TTS audio files (WAV). |
| `TTS_DEFAULT_LANGUAGE` | `fr` | Default language for synthesis (ISO 639-1 code). |
| `TTS_DEFAULT_SPEED` | `1.0` | Default playback speed (between 0.5 and 2.0). |
| `COQUI_TOS_AGREED` | `1` | Accepts the CPML non-commercial license for XTTS-v2. Required in headless environments to avoid interactive license prompts. Set to `1` by default. |

## Realtime Voice Configuration (`/v1/realtime`)

Provider Realtime compatible OpenAI Realtime API pour Open WebUI (pipeline V1 : VAD Silero serveur → Whisper partagé → tool call `generate_chat_completion` délégué à OWUI → XTTS partagé). Voir `docs/API.md` (section `WS /v1/realtime`) et `plans/realtime-voice-plan.md`.

| Variable | Default | Description |
|----------|---------|-------------|
| `REALTIME_ENABLED` | `false` | Monte le endpoint WebSocket `/v1/realtime`. Désactivé par défaut : comportement existant inchangé (zéro régression). |
| `REALTIME_VAD_SILENCE_MS` | `600` | Silence consécutif (ms) constaté par le VAD Silero pour clôturer un tour de parole. |
| `REALTIME_VAD_THRESHOLD` | `0.5` | Sensibilité du VAD Silero (probabilité de parole, 0–1). |
| `REALTIME_TTS_VOICE` | `fr_fr_denise` | Voix XTTS utilisée pour la parole (nom du WAV dans `voices/` ou `TTS_SPEAKER_DIR`). |
| `REALTIME_TTS_LANGUAGE` | `fr` | Langue de synthèse passante à XTTS (ISO 639-1). |
| `REALTIME_TOOL_ACK` | `je regarde` | Phrase TTS prononcée immédiatement (« je regarde ») avant l'attente de la réponse du chat OWUI. Chaîne vide = pas d'ack. |
| `REALTIME_MAX_TURNS` | `0` | Nombre maximum de tours par session (garde-fou). `0` = illimité. |
| `REALTIME_SESSION_TIMEOUT_S` | `300` | Timeout d'inactivité (secondes) : la session est fermée sans activité client. |
| `REALTIME_MODE` | `pipeline` | Mode d'orchestration : `pipeline` (V1, délégation OWUI). Le mode `direct` (V2, Strata) n'est pas implémenté. |
| `REALTIME_SAMPLE_RATE` | `24000` | Fréquence PCM imposée par OWUI (les deux sens). Ne pas changer. |
| `REALTIME_STT_SAMPLE_RATE` | `16000` | Fréquence d'entrée native de Whisper (resample 24k → 16k interne). Ne pas changer. |
| `REALTIME_MODEL_ID` | `stt-realtime` | Identifiant du Voice Model déclaré dans `/v1/models` et attendu par OWUI. |

Dépendances associées (ajoutées à `Docker/requirements.txt`) : `websockets`, `silero-vad`, `soxr`, `numpy`.

### Comportement pendant une session

- Le `ModelManager` prend un **verrou realtime** (`acquire_realtime_session`) : le timer de swap automatique et l'éviction OOM sont suspendus, `GET /status` expose `realtime_active: true`.
- Les modèles sont **partagés** (Whisper via le singleton existant, XTTS via l'engine existant) — aucun modèle additionnel n'est instancié. VRAM realtime ≈ Whisper turbo (~1,5 Go) + XTTS (~2,5 Go).
- Télémétrie par tour journalisée : `t_speech_end → t_transcript → t_tool_result → t_first_audio` (ms).

### Configuration Open WebUI attendue

Dans **Paramètres → Audio → Temps réel** :

| Champ OWUI | Valeur |
|---|---|
| Provider | OpenAI / compatible |
| API Base URL | `http://<hôte>:9200/v1` (sans query string, sans user/password) |
| API Key | la `API_KEY` du serveur (envoyée en bearer au handshake WS) |
| Voice Model | `stt-realtime` |
| Voice | `fr_fr_denise` |
| Input Transcription Model | `whisper-1` (nom libre — la transcription est côté serveur) |

Ne pas toucher `format`, `transcription` ni `turn_detection` dans les Input Parameters : OWUI les pose lui-même (le VAD serveur est la responsabilité du provider).

### Capture de trafic (validation OWUI)

```bash
python -m src.realtime.capture_server --port 9300
```

Faux serveur WS autonome qui journalise le trafic réel d'OWUI (noms d'événements, contenu de `session.update`, en-têtes bearer) dans `realtime_capture.jsonl`.

## Operational Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `UPLOAD_TIMEOUT_SECONDS` | `3600` | Timeout (in seconds) applied to upload + processing of each transcription request. Protects against slow/abandoned connections (DoS) without limiting file size. |

## Existing Variables (unchanged)

| Variable | Default | Description |
|----------|---------|-------------|
| `MODEL_SIZE` | `large-v3-turbo` | Whisper model size. Shared by batch transcription and realtime `/v1/realtime`. Default switched to `large-v3-turbo`: French WER is nearly equivalent to `large-v3` while latency is significantly reduced (decoder with fewer layers). Set `MODEL_SIZE=large-v3` to restore the previous model. |
| `DEVICE` | `cuda` | Execution device (`cuda` or `cpu`). |
| `COMPUTE_TYPE` | `float16` | GPU compute type (`float16`, `int8`, `int8_float16`). |
| `OUTPUT_DIR` | `/rootPath/STT_Output` | Output directory for transcriptions. |
| `BATCH_SIZE` | `None` | Batch size for `BatchedInferencePipeline`. |

## Recommendations for 8 GB VRAM

### Keep Both Models Loaded (`KEEP_BOTH_MODELS=true`)

To eliminate swap latency between transcription and speech synthesis, both models can stay loaded simultaneously. VRAM budget estimate:

| Component | VRAM (peak) |
|-----------|-------------|
| Whisper large-v3 (`int8_float16`) | ~2.3 GB |
| XTTS-v2 | ~1.8–2.5 GB |
| **Total (both models)** | **~4.8 GB** |
| Recommended safety margin (other GPU processes, CUDA overhead) | ~1 GB |

**Requirements**: at least ~5.8 GB of free VRAM at startup. On an 8 GB GPU shared with other processes (e.g. Ollama), this is tight: check free VRAM before enabling (`nvidia-smi`). If insufficient, the server falls back automatically to swap mode (WARN log at startup) — no crash, just the classic behavior.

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
  -e MODEL_SIZE=large-v3-turbo \
  -e DEVICE=cuda \
  -e COMPUTE_TYPE=int8_float16 \
  -e CHUNK_DURATION=300 \
  -e CHUNK_OVERLAP=2 \
  -e FALLBACK_TO_CPU=true \
  -e MAX_RETRIES=3 \
  -v ./output:/output \
  -v /mnt/Nvme_Apps/Faster_Whisper/Models:/app/models \
  -p 9200:9200 \
  --name stt-container \
  your-stt-image
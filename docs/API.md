# API Documentation

## Overview

The STT Whisper API exposes REST endpoints for audio file transcription (STT) and speech synthesis (TTS). It is built with FastAPI and uses [faster-whisper](https://github.com/SYSTRAN/faster-whisper) for transcription and [XTTS-v2](https://github.com/idiap/coqui-ai-TTS) for speech synthesis, with dynamic model swapping to fit within GPU memory limits.

> [!IMPORTANT]
> **Protected endpoints** (transcription, translation, speech synthesis, `/status`) require an API key in the HTTP header `X-API-Key` (or `Authorization: Bearer <key>`).
>
> **Public endpoints** (model/voice discovery, languages, `/health`, `/version`) do **not** require a key. Open WebUI pings `/v1/models`, `/v1/audio/models` and `/v1/audio/voices` *without* credentials for discovery; these endpoints expose no sensitive data (model names, WAV file names), so they are intentionally public for Open WebUI compatibility.

- **Base URL**: `http://localhost:9200`
- **Interactive documentation**: `http://localhost:9200/docs` (Swagger UI)
- **Request format**: `multipart/form-data` (transcription/translation) or `application/json` (TTS and status endpoints)

---

## Endpoint Summary

### OpenAI-compatible endpoints

| Endpoint | Method | Auth | OpenAI compliance | Description |
|----------|--------|------|-------------------|-------------|
| `/v1/audio/transcriptions` | `POST` | 🔒 Protected | ✅ Compatible | Transcribe audio (multipart: file, model, language, prompt, response_format, temperature) |
| `/v1/audio/translations` | `POST` | 🔒 Protected | ✅ Compatible | Translate audio to English (Whisper task=translate) |
| `/v1/audio/speech` | `POST` | 🔒 Protected | ✅ Compatible | Text-to-speech, returns audio binary (JSON: input, voice, response_format, speed) |
| `/v1/audio/voices` | `GET` | 🌐 Public | ✅ Compatible | List TTS voices (alias of `/tts/voices` — used by Open WebUI to populate the TTS voice dropdown) |
| `/v1/audio/models` | `GET` | 🌐 Public | ✅ Compatible | List models (alias of `/v1/models` — used by Open WebUI for model discovery) |
| `/v1/models` | `GET` | 🌐 Public | ✅ Compatible | List models in the OpenAI format `{"object": "list", "data": [...]}` |
| `/v1/realtime` | `WS` | 🔒 Protected | ✅ Realtime API subset | Realtime Voice provider for Open WebUI (VAD → Whisper → tool call → XTTS). Mounted only when `REALTIME_ENABLED=true` |

**Why are discovery endpoints public?** Open WebUI queries the model/voice lists without sending credentials (a known behavior). Blocking them with 401 makes model/voice discovery fail in Open WebUI. These endpoints only expose non-sensitive metadata (model IDs, voice file names), so they are left public; any endpoint that consumes GPU resources (speech, transcription, translation) stays protected.

### Custom (non-OpenAI) endpoints

| Endpoint | Method | Auth | Description |
|----------|--------|------|-------------|
| `/audio/transcriptions` | `POST` | 🔒 Protected | Legacy alias of `/v1/audio/transcriptions` (kept for backward compatibility) |
| `/tts/synthesize` | `POST` | 🔒 Protected | Synthesize speech, returns JSON metadata (audio path, duration, GPU peak) |
| `/tts/voices` | `GET` | 🌐 Public | List the TTS voices available in the speakers directory |
| `/tts/languages` | `GET` | 🌐 Public | List the 17 languages supported by XTTS-v2 |
| `/models` | `GET` | 🌐 Public | List available models in the legacy custom format `{"models": [...]}` |
| `/status` | `GET` | 🔒 Protected | System status (loaded model, VRAM, swap state, queue) — **kept protected**: it reveals system information (VRAM usage, loaded models) |
| `/health` | `GET` | 🌐 Public | Health check (model loaded, version, queue length) — used by Docker/monitoring probes |
| `/version` | `GET` | 🌐 Public | Application version |

### OpenAI error format

Errors on `/v1/*` endpoints use the OpenAI error format instead of FastAPI's default `{"detail": ...}`:

```json
{
  "error": {
    "message": "Unsupported response_format: xml. Supported: ['json', 'text', 'verbose_json', 'srt', 'vtt']",
    "type": "invalid_request_error",
    "code": 400
  }
}
```

---

## Endpoint: `POST /v1/audio/transcriptions`

Transcribes an uploaded audio file (OpenAI-compatible). For files whose duration exceeds `CHUNK_DURATION` seconds (default: 300s), adaptive chunking is used automatically. The legacy alias `POST /audio/transcriptions` behaves identically.

### Authentication

The API uses an API key transmitted via the HTTP header `X-API-Key` (or `Authorization: Bearer <key>`).

If the key is missing or invalid, the API returns a `401 Unauthorized` error.

### Parameters (multipart/form-data)

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `file` | `File` | ✅ | Audio file (WAV, MP3, FLAC, OGG, M4A, MP4, WMA, AIFF — validated by magic bytes) |
| `model` | `string` | ❌ | Model name (default: `whisper-1`). The actual model used is defined by the `MODEL_SIZE` environment variable. |
| `language` | `string` | ❌ | Language code (ISO 639-1) to force. Default: auto-detect. |
| `prompt` | `string` | ❌ | Optional prompt to bias the transcription (phrases, vocabulary). |
| `response_format` | `string` | ❌ | `json` (default), `text`, `verbose_json`, `srt`, `vtt` |
| `temperature` | `float` | ❌ | Sampling temperature (default: `0.0`) |
| `model_name` | `string` | ❌ | **Legacy** alias of `model`, kept for backward compatibility. |

### Response

**`response_format=json` (default) — Code 200**

```json
{
  "task": "transcribe",
  "language": "fr",
  "duration": 12.34,
  "text": "Hello world."
}
```

**`response_format=text` — Code 200** — raw transcribed text (`text/plain`).

**`response_format=verbose_json` — Code 200** — adds segments and server metrics:

```json
{
  "task": "transcribe",
  "language": "fr",
  "duration": 12.34,
  "text": "Hello world.",
  "processing_time": 3.21,
  "gpu_peak_memory_mb": 1024.56,
  "gpu_peak_timestamp": "14:32:01.234",
  "segments": [
    {"start": 0.0, "end": 2.5, "text": "Hello "},
    {"start": 2.5, "end": 5.0, "text": "world."}
  ]
}
```

**`response_format=srt` / `vtt` — Code 200** — subtitle file (`text/plain`), built from the segments with timestamps.

### Request Examples

#### curl (JSON, default)

```bash
curl -X POST http://localhost:9200/v1/audio/transcriptions \
  -H "X-API-Key: your-api-key" \
  -F "file=@sample.wav" \
  -F "model=whisper-1" \
  -F "language=fr"
```

#### curl (SRT subtitles)

```bash
curl -X POST http://localhost:9200/v1/audio/transcriptions \
  -H "X-API-Key: your-api-key" \
  -F "file=@sample.wav" \
  -F "response_format=srt" \
  --output sample.srt
```

#### Python (openai client)

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:9200/v1",
    api_key="your-api-key",
)

with open("sample.wav", "rb") as f:
    result = client.audio.transcriptions.create(
        model="whisper-1",
        file=f,
        language="fr",
        response_format="verbose_json",
    )
print(result.text)
```

### Error Codes

| Code | Description |
|------|-------------|
| `200` | Successful transcription |
| `400` | Invalid `response_format` or unsupported file type (OpenAI error format) |
| `401` | Missing or invalid API key |
| `415` | Unsupported audio format (magic bytes validation) |
| `422` | Validation error (missing file) |
| `500` | Internal error (transcription failure, unrecoverable OOM) |

---

## Endpoint: `POST /v1/audio/translations`

Translates an uploaded audio file to English (OpenAI-compatible, Whisper `task=translate`). Same multipart fields as `/v1/audio/transcriptions` (except `language`, which is ignored for translation).

### Parameters (multipart/form-data)

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `file` | `File` | ✅ | Audio file |
| `model` | `string` | ❌ | Model name (default: `whisper-1`) |
| `prompt` | `string` | ❌ | Optional prompt to bias the translation |
| `response_format` | `string` | ❌ | `json` (default), `text`, `verbose_json`, `srt`, `vtt` |
| `temperature` | `float` | ❌ | Sampling temperature (default: `0.0`) |

### Response

**Code 200 — `response_format=json` (default)**

```json
{
  "task": "translate",
  "language": "en",
  "duration": 12.34,
  "text": "Hello world."
}
```

### Request Example

```bash
curl -X POST http://localhost:9200/v1/audio/translations \
  -H "X-API-Key: your-api-key" \
  -F "file=@french_sample.wav" \
  -F "model=whisper-1"
```

### Error Codes

| Code | Description |
|------|-------------|
| `200` | Successful translation |
| `400` | Invalid `response_format` or unsupported file type (OpenAI error format) |
| `401` | Missing or invalid API key |
| `415` | Unsupported audio format |
| `500` | Internal error (translation failure) |

---

## Endpoint: `POST /v1/audio/speech`

**OpenAI TTS API compatible** — Returns audio binary data directly. This endpoint follows the OpenAI TTS API format, making it compatible with Open WebUI, Home Assistant, and other tools that support the OpenAI TTS API.

### Authentication

The API uses an API key transmitted via the HTTP header `X-API-Key` (or `Authorization: Bearer <key>`).

### Parameters

The request body is JSON.

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `model` | `string` | ❌ | Model name (default: `tts-1`). Ignored — the actual model used is XTTS-v2. |
| `input` | `string` | ✅ | Text to synthesize (1 to 4096 characters) |
| `voice` | `string` | ❌ | Voice name or WAV path. A name like `mon_voice` is resolved to `<TTS_CUSTOM_SPEAKERS_DIR>/mon_voice.wav` then `<TTS_SPEAKER_DIR>/mon_voice.wav` (see `GET /tts/voices` for the list of available voices). Any unknown voice — including the standard OpenAI voices (`alloy`, `echo`, ...) unless a matching WAV was deposited on disk — returns a `400` error listing the available voices (see below). |
| `response_format` | `string` | ❌ | Audio format: `mp3` (default), `opus`, `aac`, `flac`, `wav`, or `pcm` |
| `speed` | `float` | ❌ | Playback speed between `0.25` and `4.0`, default `1.0` (clamped to XTTS range `0.5`-`2.0`) |

### Built-in voices

The image ships with several reference voices generated at build time with espeak-ng (deterministic, no downloads — see `Docker/dockerfile`). They are listed by `GET /tts/voices`:

| Voice ID | Description |
|----------|-------------|
| `default_fr` | Default French voice (reference for zero-shot synthesis — do not rename) |
| `fr_homme` | Male French voice (`fr-m`, 150 wpm) |
| `fr_femme` | Female French voice (`fr-f`, 150 wpm) |
| `fr_rapide` | French voice, fast speed (200 wpm) |
| `fr_lent` | French voice, slow speed (120 wpm) |

### `GET /tts/voices`

Returns the voices available in the two speaker directories: `TTS_CUSTOM_SPEAKERS_DIR` (default `/app/voices_custom`, custom voices mounted from the host `./voices/` folder) and `TTS_SPEAKER_DIR` (default `/app/speakers`, built-in espeak voices). The custom directory is scanned first; if the same voice name exists in both directories, the custom one wins. Protected by the API key, like the other TTS endpoints. The voice matching `TTS_DEFAULT_SPEAKER` is flagged `default: true`. A missing or empty directory simply contributes no voices.

```bash
curl http://192.168.0.100:9200/tts/voices -H "X-API-Key: your-api-key"
```

```json
{
  "voices": [
    {"id": "default_fr", "file": "/app/speakers/default_fr.wav", "default": true},
    {"id": "fr_femme", "file": "/app/speakers/fr_femme.wav", "default": false},
    {"id": "fr_homme", "file": "/app/speakers/fr_homme.wav", "default": false},
    {"id": "fr_lent", "file": "/app/speakers/fr_lent.wav", "default": false},
    {"id": "fr_rapide", "file": "/app/speakers/fr_rapide.wav", "default": false}
  ],
  "count": 5
}
```

### `GET /v1/audio/voices`

Alias of `GET /tts/voices` in the OpenAI audio-compatible route namespace. Returns the exact same response. Used by **Open WebUI** to populate the TTS voice dropdown.

```bash
curl http://192.168.0.100:9200/v1/audio/voices -H "X-API-Key: your-api-key"
```

### Voice resolution & unknown voices

XTTS-v2 performs **zero-shot voice cloning**: every synthesis needs a reference WAV describing the target voice. This endpoint resolves the voice in the following order (also applies to `POST /tts/synthesize`):

1. **Explicit reference WAV** — a `speaker_wav` path (via `/tts/synthesize`) is used as-is, unchanged (voice cloning).
2. **Named voice** — `voice: "fr_homme"` is resolved to `<TTS_CUSTOM_SPEAKERS_DIR>/fr_homme.wav` first (custom voices, from the host `./voices/` folder), then `<TTS_SPEAKER_DIR>/fr_homme.wav` (built-in espeak voices) if that file exists. When both directories contain the same name, the custom voice wins.
3. **Unknown voice → `400` error** — any voice name that does not match a WAV file on disk — including the standard OpenAI voices (`alloy`, `echo`, `fable`, `onyx`, `nova`, `shimmer`) and arbitrary names like `"bob"` — returns a `400` error (OpenAI error format for `/v1/audio/speech`) listing the available voices and pointing to `GET /tts/voices`. There is no silent fallback to the default voice: voices are discoverable via `GET /tts/voices` / `GET /v1/audio/voices`, and a voice like `alloy` works only if a matching `alloy.wav` was deposited on disk.
4. **Default voice** — when no voice is provided at all (empty/None `voice`), the container's default voice `TTS_DEFAULT_SPEAKER` (default `/app/speakers/default_fr.wav`) is used. If that file is missing (e.g. custom image built without the espeak-ng step), TTS requests fail with a `400` error explaining how to fix it — never a bare `500`.

**Adding your own voices**: drop one or more WAV files (mono, 16-24 kHz, 6-10 s of clean speech works best) into the `./voices/` folder on the host — it is mounted to `/app/voices_custom` (`TTS_CUSTOM_SPEAKERS_DIR`) — or, alternatively, copy them into the container's speakers directory (`docker cp alice.wav stt-container:/app/speakers/`). The voice is immediately listed by `GET /tts/voices` and usable by name:

```bash
curl http://192.168.0.100:9200/v1/audio/speech \
  -H "X-API-Key: your-api-key" \
  -H "Content-Type: application/json" \
  -d '{"input":"Bonjour","voice":"alice","response_format":"mp3"}' \
  --output speech.mp3
```

This synthesizes with `/app/speakers/alice.wav` as the voice reference.

**Replacing the default voice with a high-quality sample**: the default voice (`default_fr.wav`) is generated at build time with espeak-ng and sounds artificial. For a natural French voice from France with XTTS-v2 quality, you can either:

1. **Generate it with the provided script** (uses XTTS-v2 to synthesize a French phrase with your reference speaker):
   ```bash
   docker exec -it stt-container python scripts/generate_default_voice.py \
     --speaker-wav /path/to/your_french_speaker.wav --yes
   ```

2. **Replace it manually** with a high-quality sample:
   ```bash
   docker cp your_french_voice.wav stt-container:/app/speakers/default_fr.wav
   docker restart stt-container
   ```

See [docs/DEPLOYMENT.md](DEPLOYMENT.md#default-voice-quality) for more details.

### Response

**Code 200 — Success**

Returns binary audio data with the appropriate `Content-Type` header:

| `response_format` | Content-Type |
|-------------------|--------------|
| `mp3` | `audio/mpeg` |
| `opus` | `audio/opus` |
| `aac` | `audio/aac` |
| `flac` | `audio/flac` |
| `wav` | `audio/wav` |
| `pcm` | `audio/L16` |

> [!NOTE]
> If `ffmpeg` is not available or the conversion fails, the endpoint falls back to `audio/wav`.

### Request Examples

#### curl (MP3 output)

```bash
curl http://192.168.0.100:9200/v1/audio/speech \
  -H "X-API-Key: your-api-key" \
  -H "Content-Type: application/json" \
  -d '{"model":"tts-1","input":"Bonjour le monde","voice":"default_fr","response_format":"mp3"}' \
  --output speech.mp3
```

#### Python (openai client)

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://192.168.0.100:9200/v1",
    api_key="your-api-key"
)

response = client.audio.speech.create(
    model="tts-1",
    input="Bonjour le monde",
    voice="default_fr",
    response_format="mp3"
)

response.stream_to_file("speech.mp3")
```

#### Open WebUI Configuration

In Open WebUI, configure the TTS engine:

1. Go to **Admin Panel** → **Settings** → **Audio**
2. Set **TTS Engine** to **OpenAI**
3. Set **TTS API Base URL** to `http://192.168.0.100:9200/v1`
4. Set **TTS API Key** to your API key
5. Select a model (e.g., `tts-1`)

### Error Codes

| Code | Description |
|------|-------------|
| `200` | Successful synthesis, returns audio binary |
| `400` | Unsupported `response_format` or unknown voice (OpenAI error format; the unknown-voice message lists the available voices) |
| `401` | Missing or invalid API key |
| `422` | Validation error (missing `input`, `speed` out of range) |
| `500` | Internal error (synthesis failure) |

#### Error Response Example

```json
{
  "error": {
    "message": "Unsupported response_format: xyz. Supported: ['mp3', 'opus', 'aac', 'flac', 'wav', 'pcm']",
    "type": "invalid_request_error",
    "code": 400
  }
}
```

---

## Endpoint: `GET /v1/models`

Returns the list of models available on the server in the OpenAI `/v1/models` format.

### Authentication

The API uses an API key transmitted via the HTTP header `X-API-Key` (or `Authorization: Bearer <key>`).

### Response

**Code 200 — Success**

```json
{
  "object": "list",
  "data": [
    {"id": "whisper-large-v3", "object": "model", "created": 1677610602, "owned_by": "stt-tts-server"},
    {"id": "tts-1", "object": "model", "created": 1686647400, "owned_by": "stt-tts-server"},
    {"id": "tts-1-hd", "object": "model", "created": 1686647401, "owned_by": "stt-tts-server"},
    {"id": "whisper-1", "object": "model", "created": 1677610603, "owned_by": "stt-tts-server"}
  ]
}
```

> [!NOTE]
> The Whisper model ID reflects the `MODEL_SIZE` environment variable (default: `large-v3-turbo`). The `tts-1`/`tts-1-hd` identifiers are accepted for OpenAI client compatibility; the underlying model is XTTS-v2.

### Request Example

```bash
curl http://localhost:9200/v1/models \
  -H "X-API-Key: your-api-key"
```

### Error Codes

| Code | Description |
|------|-------------|
| `200` | Success |
| `401` | Missing or invalid API key |

---

## Endpoint: `POST /tts/synthesize`

Synthesizes speech from text using the XTTS-v2 model. The audio file is saved in `TTS_OUTPUT_DIR` (default: `/output/TTS_output`).

### Authentication

The API uses an API key transmitted via the HTTP header `X-API-Key` (or `Authorization: Bearer <key>`).

### Parameters

The request body is JSON.

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `text` | `string` | ✅ | Text to synthesize (1 to 5000 characters) |
| `language` | `string` | ❌ | Language code (ISO 639-1), default `fr`. Must be one of the 17 supported languages (see `GET /tts/languages`). |
| `speaker_wav` | `string \| null` | ❌ | Path to a reference WAV file for voice cloning (optional) |
| `speed` | `float` | ❌ | Playback speed, between `0.5` and `2.0`, default `1.0` |

### Response

**Code 200 — Success**

```json
{
  "audio_path": "/output/TTS_output/tts_250101_120000.wav",
  "duration": 3.45,
  "processing_time": 1.23,
  "gpu_peak_memory_mb": 1024.56
}
```

### Request Example

```bash
curl -X POST http://localhost:9200/tts/synthesize \
  -H "X-API-Key: your-api-key" \
  -H "Content-Type: application/json" \
  -d '{
    "text": "Bonjour le monde.",
    "language": "fr",
    "speaker_wav": null,
    "speed": 1.0
  }'
```

### Error Codes

| Code | Description |
|------|-------------|
| `200` | Successful synthesis |
| `400` | Validation error (empty text, text > 5000 chars, unsupported language, speed out of range, unknown voice — the error message lists the available voices) |
| `401` | Missing or invalid API key |
| `422` | Validation error (missing field, invalid body) |
| `500` | Internal error (synthesis failure, model not loaded) |

---

## Endpoint: `GET /tts/languages`

Returns the list of languages supported by XTTS-v2 (17 languages).

### Authentication

The API uses an API key transmitted via the HTTP header `X-API-Key` (or `Authorization: Bearer <key>`).

### Response

**Code 200 — Success**

```json
{
  "languages": ["en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru", "nl", "cs", "ar", "zh-cn", "ja", "hu", "ko", "hi"],
  "count": 17
}
```

### Request Example

```bash
curl -X GET http://localhost:9200/tts/languages \
  -H "X-API-Key: your-api-key"
```

---

## Endpoint: `GET /models` (legacy custom format)

Returns the list of models available in the service (STT and TTS) in the legacy custom format. For the OpenAI-compatible listing, use `GET /v1/models`.

### Authentication

The API uses an API key transmitted via the HTTP header `X-API-Key` (or `Authorization: Bearer <key>`).

### Response

**Code 200 — Success**

```json
{
  "models": [
    {
      "id": "whisper-large-v3",
      "type": "stt",
      "name": "Whisper large-v3",
      "languages": ["fr", "en", "es", "de", "it", "pt", "nl", "ru", "zh", "ja"],
      "vram_requirement_mb": 2048.0
    },
    {
      "id": "xtts-v2",
      "type": "tts",
      "name": "XTTS-v2",
      "languages": ["en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru", "nl", "cs", "ar", "zh-cn", "ja", "hu", "ko", "hi"],
      "vram_requirement_mb": 2048.0
    }
  ]
}
```

### Request Example

```bash
curl -X GET http://localhost:9200/models \
  -H "X-API-Key: your-api-key"
```

---

## Endpoint: `GET /status`

> **OOM eviction**: the response includes `"oom_eviction"` (`true` when the `OOM_EVICTION` safety net is active — default in keep-both mode) and `"evicted_models"`, listing models currently unloaded after a CUDA OOM and waiting to be reloaded. An empty list means both models are back in memory. See [Éviction OOM](DEPLOYMENT.md#évhiction-oom-oom_eviction) for details.

Returns the current system status: the model currently loaded in memory, GPU memory usage, whether a model swap is in progress, and the number of queued requests.

> **Keep-both mode**: when `KEEP_BOTH_MODELS=true`, both models (STT + TTS) are loaded at startup and stay in memory. The response then reports `"keep_both": true` and `"loaded_models": ["stt", "tts"]` — no swap ever occurs (the `SWAP_TIMEOUT_MINUTES` timer is disabled). In the default swap mode, `keep_both` is `false` and `loaded_models` contains at most one model.

### Authentication

The API uses an API key transmitted via the HTTP header `X-API-Key` (or `Authorization: Bearer <key>`).

### Response

**Code 200 — Success**

```json
{
  "current_model": {
    "name": "stt",
    "type": "stt",
    "loaded": true,
    "vram_usage_mb": 2048.0
  },
  "available_models": [
    {
      "name": "large-v3",
      "type": "stt",
      "loaded": true,
      "vram_usage_mb": 2048.0
    },
    {
      "name": "tts_models/multilingual/multi-dataset/xtts_v2",
      "type": "tts",
      "loaded": false,
      "vram_usage_mb": null
    }
  ],
  "gpu_memory_total_mb": 4096.0,
  "gpu_memory_used_mb": 2048.0,
  "is_swapping": false,
  "queue_length": 0,
  "keep_both": false,
  "loaded_models": ["stt"],
  "oom_eviction": false,
  "evicted_models": []
}
```

### Request Example

```bash
curl -X GET http://localhost:9200/status \
  -H "X-API-Key: your-api-key"
```

---

## Endpoint: `GET /health`

Enhanced health check that indicates which model is currently loaded and the state of the model manager.

### Authentication

The API uses an API key transmitted via the HTTP header `X-API-Key` (or `Authorization: Bearer <key>`).

### Response

**Code 200 — Success**

```json
{
  "status": "healthy",
  "version": "1.1.0",
  "current_model": "stt",
  "loaded": true,
  "is_swapping": false,
  "queue_length": 0,
  "keep_both": false,
  "loaded_models": ["stt"]
}
```

### Request Example

```bash
curl -X GET http://localhost:9200/health \
  -H "X-API-Key: your-api-key"
```

---

## Endpoint: `GET /version`

Returns the application version read from the `VERSION` file.

### Request Example

```bash
curl -X GET http://localhost:9200/version
```

---

## Endpoint: `WS /v1/realtime` (Realtime Voice provider)

> [!IMPORTANT]
> **Disabled by default.** The WebSocket endpoint is mounted only when `REALTIME_ENABLED=true` (see `docs/ENV_CONFIG.md`). With the default `false`, the server behaves exactly as before — zero regression.

WebSocket endpoint implementing a subset of the OpenAI Realtime API, designed as the **Realtime provider of Open WebUI**: this server listens (server-side Silero VAD), transcribes (shared Whisper, resampled 24 kHz → 16 kHz), delegates the real question to Open WebUI via the `generate_chat_completion` tool (which keeps OWUI's chat model, tools, RAG and history), then speaks the result with the shared XTTS-v2.

### Handshake & authentication

- **URL**: `ws://<host>:9200/v1/realtime?model=stt-realtime`
- **Auth**: `Authorization: Bearer <API_KEY>` header (same key as the REST endpoints, `hmac.compare_digest`). `X-API-Key` is also accepted. If the server has no `API_KEY` configured, any placeholder is accepted (local server).
- On success the server sends `session.created`; on rejection it sends an `error` event then closes the connection (code 1008).
- **Audio format (both directions)**: PCM 16-bit / **24 kHz** / mono, base64-encoded.

### Turn flow

```
IDLE → LISTENING → CAPTURING → (600 ms silence) → TRANSCRIBING → GENERATING → SPEAKING → LISTENING
```

#### V2 direct mode (`REALTIME_MODE=direct`)

1. User speaks → `input_audio_buffer.speech_started` (Silero VAD).
2. Silence (600 ms, `REALTIME_VAD_SILENCE_MS`) → `input_audio_buffer.speech_stopped`.
3. Whisper (shared model) → `conversation.item.input_audio_transcription.completed` (OWUI adds the message to the chat).
   - **Discarded utterances also emit a terminal event**: an empty transcript, a transcript rejected by the language-probability guard (`REALTIME_MIN_LANGUAGE_PROB`, echo hallucinations) **or a Whisper failure** still emits `conversation.item.input_audio_transcription.completed` with an **empty** transcript — never the ghost text, never a turn. This is mandatory: the OWUI client only releases its audio player (`paused` flag) and its `receivingSpeech` state inside the `conversation.item.input_audio_transcription.*` handler (Open WebUI `src/lib/utils/realtime.ts` transcription handler + `src/lib/utils/realtime-audio.js` `paused` gate). The OWUI Bridge never forwards `error` events to the browser client, so the empty terminal event is the only unblock signal. A `speech_started` without a terminal event leaves the client's audio path stuck and silences every following turn in the same call.
4. Server calls Strata LLM directly (streaming SSE) → sentences split incrementally.
5. Each sentence: XTTS (shared model) → `response.output_audio.delta` (PCM 24 kHz base64, ~100 ms chunks).
6. Turn ends with the full lifecycle sequence (see below).

#### V1 pipeline mode (`REALTIME_MODE=pipeline`)

1. Steps 1–3 identical.
2. A short TTS ack is pronounced immediately (`REALTIME_TOOL_ACK`, default « je regarde »): `response.output_audio_transcript.delta` + `response.output_audio.delta` chunks.
3. Tool call `generate_chat_completion` emitted in the **exact format required by the OWUI Bridge** (verified in `backend/open_webui/routers/audio/realtime.py` `CallProtocol.observe` and frontend `src/lib/utils/realtime.ts`):
   - `response.created` with `response.metadata.input_item_id` = the transcribed input item id (the OWUI frontend binds the tool call to its transcribed input — without it the frontend raises `Function has no transcribed input`);
   - `response.output_item.added` (item `type: "function_call"`, status `in_progress`);
   - `response.function_call_arguments.done` (arguments = `{"request": "<transcript>"}`);
   - `response.output_item.done` (same item, status `completed`) — **the only event that triggers chat delegation on the OWUI side**; `response.function_call_arguments.done` alone is ignored by the Bridge;
   - `response.done` (releases the client's `responseRequested` flag).
   - Arguments must be a JSON object whose keys are **exactly** `{"request"}` (truncated to 32 000 characters) — any other shape makes the Bridge close the connection (`Invalid voice function arguments`).
4. OWUI returns the result via `conversation.item.create` with an item `type: "function_call_output"` carrying the `call_id` of the pending tool call and `output` = JSON `{"status": ..., "answer": ...}`. **Strict matching**: only the item whose `call_id` matches the pending tool call (`pending_tool_call`) is consumed. Context snapshots (`chat_context_N` items sent by the Bridge via `bridge.context`) and stale results (unknown `call_id`) are stored/ignored silently — never synthesized (production bug: the English OWUI snapshot was consumed as a tool result and read aloud sentence by sentence).
5. The answer is spoken with the **full response lifecycle** (same sequence as direct mode — see below), `response.created` carrying `metadata.call_id`.
6. **Timeout**: if no matching `function_call_output` arrives within `REALTIME_TOOL_RESULT_TIMEOUT_S` (default 120 s), the wait is abandoned — `response.done` with status `failed` is emitted (the Bridge does not forward `error` events; it would close the connection) and the session returns to listening.
7. `response.create` received in pipeline mode (Bridge `bridge.respond` after transcription or after a tool result) triggers no turn (the VAD/relay drives turns) but is **absorbed** with a minimal `response.created` → `response.done` lifecycle: the OWUI frontend freezes its command queue (`flush()`) while `responseRequested`/`activeResponse` are set, and only those events release them.

### Response event lifecycle (per turn)

Each response turn emits the following event sequence (OpenAI Realtime API compliant, required by OWUI Bridge ≥ 0.12):

```
response.created                          ← start of turn (unique response_id)
response.output_item.added                ← allocates output buffer (unique item_id)
response.content_part.added               ← prepares audio player (type: "audio")
response.output_audio_transcript.delta    ← streamed text (one per sentence)
response.output_audio.delta               ← PCM 24 kHz base64 chunks (many)
response.output_audio_transcript.done     ← full transcript
response.output_audio.done                ← audio stream complete
response.content_part.done                ← closes audio content part
response.output_item.done                 ← finalizes output item
response.done                             ← end of turn (includes output array)
```

> **Important**: All IDs (`response_id`, `item_id`) are unique per turn. OWUI uses `response.output_item.added` to allocate an audio buffer for each response — without it, audio from subsequent turns is silently discarded.

#### Interruption (`response.cancel`)

The OWUI client may cancel the running response (barge-in). The server tracks the cancelled `response_id` and stops emitting audio deltas / transcript deltas for it immediately; the turn is then closed with `response.done` carrying `"status": "cancelled"` (the client shows no error for that status). This keeps the server and the client response state machines in sync — a server that keeps streaming a cancelled response desynchronizes the client player and can mark the *next* response as interrupted at birth (silent audio from turn 2 onward).

A `response.cancel` arriving **after** the matching `response.done` (the OWUI client sends these when its internal state was desynchronized by an echo-triggered `stopSpeaking()`) is logged « réponse déjà terminée » and **ignored**: the id is never added to the cancelled set, so it can never affect any following turn (response ids are unique per turn).

#### Response request (`response.create`)

The OWUI Bridge configures the provider with `turn_detection: {type: server_vad, create_response: False}` and its frontend asks for every response via `bridge.respond` → `response.create` (with `metadata.input_item_id`). The server's own VAD already launches the turn as soon as a transcript is accepted, so the `response.create` handling is:

- turn already running (TRANSCRIBING/GENERATING/SPEAKING) → ignored (the running lifecycle releases the client's `responseRequested` flag);
- input item already answered → ignored (never launch a second turn for the same input);
- transcription pending but no turn launched (edge case) → the turn is launched for the last accepted transcript, so the client is never left waiting (its `responseRequested` flag would otherwise stay set and freeze its command `flush()` — a deaf session).

#### Echo backlog guard (end of turn)

While a direct turn runs, the WebSocket read loop is blocked on LLM/TTS and the client keeps streaming microphone frames (which contain the echo of the TTS played on the user's side). At the end of every turn the server arms a **fixed** mute window (`REALTIME_ECHO_GUARD_MS`) and purges the VAD: the accumulated backlog frames are dropped as they are read instead of reaching the VAD. Without this, echo utterances triggered spurious `speech_started` events (which pause the client's audio worklet) and echo transcripts (which trigger the client's `stopSpeaking()` → the *next* response gets cancelled/marked interrupted at birth — the production « no audio from turn 2 on » bug). The window is never extended frame-by-frame (the client streams a frame every 40 ms — that would mute the microphone permanently).

#### Turn failure lifecycle

If the LLM or the turn fails after `response.created` was emitted, the server still closes the lifecycle with `response.done` carrying `"status": "failed"` (in addition to the `error` event, which the OWUI Bridge does not forward to the browser). Without it, the client would stay blocked with `activeResponse` set and never request another response.

#### Protocol debug mode (`REALTIME_PROTOCOL_DEBUG=true`)

Logs every event sent (→) and received (←) on the WebSocket: type, ids (`item_id`, `response_id`, `output_index`, `content_index`), payload size in bytes and a preview truncated to 32 characters — the base64 audio payload is **never** logged. Use it to reconcile server logs with the exact client event stream during field tests:

```
[REALTIME][PROTOCOL] → response.output_audio.delta item_id=item_… response_id=resp_… output_index=0 content_index=0 delta_chars=6400 preview='AAAAAAAA…' pcm_bytes=4800
[REALTIME][PROTOCOL] ← input_audio_buffer.append audio_chars=2560 preview='…' pcm_bytes=1920
```

### Events (subset)

| Direction | Event | Description |
|---|---|---|
| client → server | `session.update` | Audio format, turn_detection, transcription, tools, instructions → answered with `session.updated` |
| client → server | `input_audio_buffer.append` | Base64 PCM 24 kHz frame |
| client → server | `input_audio_buffer.commit` / `clear` | Forced end of turn / cancellation |
| client → server | `conversation.item.create` | `function_call_output` (matching `call_id`) = `generate_chat_completion` result from OWUI → spoken with full lifecycle (V1); context snapshots (`chat_context_N`) stored/ignored silently (both modes) |
| client → server | `conversation.item.delete` / `truncate` | Client lifecycle signals (snapshot replacement, real playback position) → recognized, no server action |
| client → server | `response.create` | Bridge response request after each user transcript → honored only if a turn was not already launched for that input |
| client → server | `response.cancel` | Client cancels the running response → audio deltas stop, turn closed with `response.done` status `cancelled`; post-`response.done` cancels are ignored |
| server → client | `session.created` / `session.updated` | Session lifecycle |
| server → client | `input_audio_buffer.speech_started` / `speech_stopped` / `committed` / `cleared` | VAD + buffer |
| server → client | `conversation.item.input_audio_transcription.completed` | Whisper transcript (empty transcript = terminal event for discarded/echo utterances) |
| server → client | `response.created` | Start of a response turn |
| server → client | `response.output_item.added` | New output item (allocates audio buffer) |
| server → client | `response.content_part.added` | Audio content part started |
| server → client | `response.function_call_arguments.done` + `response.output_item.added`/`.done` (item `function_call`) | Tool call `generate_chat_completion` (V1) — the `output_item.done` (status `completed`) is the event OWUI uses to delegate the chat |
| server → client | `response.output_audio_transcript.delta` / `.done` | Spoken text (displayed by OWUI) |
| server → client | `response.output_audio.delta` / `.done` | PCM 24 kHz base64 chunks |
| server → client | `response.content_part.done` | Audio content part complete |
| server → client | `response.output_item.done` | Output item finalized |
| server → client | `response.done` | End of turn (includes `output` array; status `completed`, `cancelled` or `failed` — always emitted, even on LLM/turn failure, to release the client state machine) |
| server → client | `error` | OpenAI-shaped errors (auth, transcription, TTS...) |

### Session safeguards

- `REALTIME_SESSION_TIMEOUT_S` (default 300): inactivity timeout — the session is closed.
- `REALTIME_MAX_TURNS` (default 0 = unlimited): maximum turns per session.
- `REALTIME_TOOL_RESULT_TIMEOUT_S` (default 120, pipeline mode): max wait for the OWUI tool result — on expiry the pending tool call is abandoned, `response.done` status `failed` is emitted and the session returns to listening.
- **ModelManager realtime lock**: while a session is active, the automatic swap timer and OOM eviction are suspended (see [Dynamic Model Swap](#dynamic-model-swap)); `GET /status` exposes `realtime_active`.
- Per-turn telemetry is logged: `t_speech_end → t_transcript → t_tool_result → t_first_audio` (ms).

### Open WebUI configuration

In **Settings → Audio → Realtime**:

| Field | Value |
|---|---|
| Provider | OpenAI / compatible |
| API Base URL | `http://<host>:9200/v1` (no query string, no user/password) |
| API Key | the server's `API_KEY` (sent as bearer) |
| Voice Model | `stt-realtime` |
| Voice | `fr_fr_denise` (or any voice deposited in `voices/`) |
| Input Transcription Model | `whisper-1` (free name — we transcribe server-side) |

Do not touch `format`, `transcription` and `turn_detection` in Input Parameters: OWUI sets them itself (server-side VAD is our responsibility).

### Example (minimal client)

```python
import asyncio, base64, json, websockets

async def main():
    url = "ws://localhost:9200/v1/realtime?model=stt-realtime"
    async with websockets.connect(url, additional_headers={"Authorization": "Bearer <API_KEY>"}) as ws:
        print(json.loads(await ws.recv()))  # session.created
        await ws.send(json.dumps({
            "type": "session.update",
            "session": {
                "modalities": ["text", "audio"],
                "audio": {"input": {"format": {"type": "audio/pcm", "rate": 24000}}},
                "turn_detection": {"type": "server_vad"},
            },
        }))
        print(json.loads(await ws.recv()))  # session.updated
        # Then: input_audio_buffer.append (base64 PCM 24 kHz) ...

asyncio.run(main())
```

> Tip: `python -m src.realtime.capture_server --port 9300` runs a standalone fake Realtime server that logs the exact traffic sent by Open WebUI (event names, `session.update` content, bearer header) — useful to validate your OWUI version.

---

## Dynamic Model Swap

### How It Works

The service can host two types of models:

- **STT**: Whisper (transcription)
- **TTS**: XTTS-v2 (speech synthesis)

Because of GPU memory constraints (e.g. 4 GB VRAM), **only one model is loaded at a time**. The `ModelManager` handles the model lifecycle automatically:

1. **At startup**, the default model (defined by `DEFAULT_MODEL`, `stt` or `tts`) is loaded.
2. **When you call the other endpoint** (e.g. `/v1/audio/speech` while the STT model is loaded), the `ModelManager` automatically:
   - waits for in-progress requests,
   - unloads the current model and frees VRAM (`torch.cuda.empty_cache()`),
   - loads the required model.
3. **During a swap**, new requests are queued: they wait until the swap is complete before being processed. The `GET /status` and `GET /health` endpoints indicate the swap state (`is_swapping`) and the queue length (`queue_length`).
4. **After inactivity**: if the non-default model has not been used for `SWAP_TIMEOUT_MINUTES` minutes (default: 30), it is automatically unloaded and the default model is reloaded. Any new request on the other model triggers a new swap.

### Keep-Both Mode (`KEEP_BOTH_MODELS=true`)

On GPUs with enough free VRAM (~4.8 GB for both models + ~1 GB safety margin), both models can be kept loaded simultaneously to eliminate swap latency:

- **At startup**, both STT and TTS models are loaded (default model first).
- **No swap, no timeout timer**: requests to either endpoint are served immediately.
- **Automatic fallback**: if free VRAM is insufficient at startup, the server logs a WARN and falls back to the classic single-model swap mode — no crash.
- `GET /status` and `GET /health` report `keep_both: true` and `loaded_models: ["stt", "tts"]`.
- **OOM eviction** (`OOM_EVICTION=true`, the default in keep-both mode): if a request raises a CUDA out-of-memory error, the manager unloads the other model, frees the VRAM and retries the request once, then reloads the evicted model if VRAM allows it. `GET /status` exposes `oom_eviction` and `evicted_models`. No effect in swap mode.
- **Realtime lock**: while a `/v1/realtime` session is active (`realtime_active: true` in `GET /status`), the swap timeout timer is not started and OOM eviction is blocked — the voice pipeline needs Whisper and XTTS to stay stable in VRAM for the whole session.

### Swap Behavior Example

| Scenario | Result |
|----------|--------|
| STT loaded, call `/v1/audio/speech` | STT is unloaded, XTTS-v2 is loaded, then the synthesis is executed |
| STT loaded, call `/v1/audio/transcriptions` | No swap, transcription is executed immediately |
| TTS loaded, 30 min of inactivity (`SWAP_TIMEOUT_MINUTES=30`) | XTTS-v2 is unloaded, Whisper is reloaded automatically |
| Swap in progress + new request | The request waits in the queue until the swap completes |
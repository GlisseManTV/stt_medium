# API Documentation

## Overview

The STT Whisper API exposes a REST endpoint for audio file transcription. It is built with FastAPI and uses [faster-whisper](https://github.com/SYSTRAN/faster-whisper) for transcription.

> [!IMPORTANT]
> The `/audio/transcriptions` endpoint is protected by an API key. The key must be provided in the HTTP header `X-API-Key` for each request.

- **Base URL**: `http://localhost:9200`
- **Interactive documentation**: `http://localhost:9200/docs` (Swagger UI)
- **Request format**: `multipart/form-data`

---

## Endpoint: `POST /audio/transcriptions`

Transcribes an uploaded audio file. For files whose duration exceeds `CHUNK_DURATION` seconds (default: 300s), adaptive chunking is used automatically.

### Authentication

The API uses an API key transmitted via the HTTP header `X-API-Key`.

| Header | Type | Required | Description |
|--------|------|----------|-------------|
| `X-API-Key` | `string` | ✅ | API key defined by the `API_KEY` environment variable. |

If the key is missing or invalid, the API returns a `401 Unauthorized` error.

### Parameters

| Parameter | Type | Required | Description |
|-----------|------|----------|-------------|
| `file` | `File` | ✅ | Audio file in WAV format |
| `model_name` | `string` | ❌ | Model name (default: `whisper-1`). The actual model used is defined by the `MODEL_SIZE` environment variable. |

### Response

**Code 200 — Success**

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

| Field | Type | Description |
|-------|------|-------------|
| `text` | `string` | Complete transcribed text |
| `language` | `string` | Detected language (ISO 639-1 code, e.g.: `fr`, `en`) |
| `duration` | `float` | Audio duration in seconds |
| `processing_time` | `float` | Processing time in seconds |
| `gpu_peak_memory_mb` | `float` | GPU memory usage peak in MB |
| `gpu_peak_timestamp` | `string \| null` | GPU memory peak timestamp (format `HH:MM:SS.mmm`) |

### Request Examples

#### curl

```bash
curl -X POST http://localhost:9200/audio/transcriptions \
  -H "X-API-Key: your-api-key" \
  -F "file=@sample.wav" \
  -F "model_name=whisper-1"
```

#### Python (requests)

```python
import requests

url = "http://localhost:9200/audio/transcriptions"
headers = {"X-API-Key": "your-api-key"}

with open("sample.wav", "rb") as f:
    files = {"file": ("sample.wav", f, "audio/wav")}
    data = {"model_name": "whisper-1"}
    response = requests.post(url, files=files, data=data, headers=headers)

if response.status_code == 200:
    result = response.json()
    print(result["text"])
else:
    print(f"Error {response.status_code}: {response.json()}")
```

### Error Codes

| Code | Description |
|------|-------------|
| `200` | Successful transcription |
| `401` | Missing or invalid API key |
| `422` | Validation error (missing file, invalid format) |
| `500` | Internal error (transcription failure, unrecoverable OOM) |

#### Error Response Example

```json
{
  "detail": "Transcription failed: CUDA out of memory"
}
```

---

## Chunking Behavior

For audio files whose duration exceeds `CHUNK_DURATION` seconds:

1. The audio is split into chunks of `CHUNK_DURATION` seconds with `CHUNK_OVERLAP` seconds of overlap.
2. Each chunk is transcribed independently with retry/fallback logic.
3. Segments are reassembled with adjusted timestamps.
4. GPU memory is cleaned between each chunk.

---

## OOM Management

In case of GPU memory error (OOM):

1. **Attempts 1-2**: Retry with the current compute type on GPU.
2. **Attempt 3**: Automatic fallback to CPU with `int8` (if `FALLBACK_TO_CPU=true`).
3. Batch size is reduced on each failure if `BATCH_SIZE` is defined.

---

## Results Saving

Each transcription is saved in `OUTPUT_DIR/STT_output/` with the format:

```
YYMMDD_HHMM_original_name.txt
```

The file contains a header with metadata (model, device, duration, processing time, GPU memory peak) followed by the transcribed text.
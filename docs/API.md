# Documentation de l'API

## Vue d'ensemble

L'API STT Whisper expose un endpoint REST pour la transcription de fichiers audio. Elle est construite avec FastAPI et utilise [faster-whisper](https://github.com/SYSTRAN/faster-whisper) pour la transcription.

> [!IMPORTANT]
> L'endpoint `/audio/transcriptions` est protégé par une API key. La clé doit être fournie dans l'en-tête HTTP `X-API-Key` pour chaque requête.

- **Base URL** : `http://localhost:9200`
- **Documentation interactive** : `http://localhost:9200/docs` (Swagger UI)
- **Format des requêtes** : `multipart/form-data`

---

## Endpoint : `POST /audio/transcriptions`

Transcrit un fichier audio uploadé. Pour les fichiers dont la durée dépasse `CHUNK_DURATION` secondes (défaut : 300s), le chunking adaptatif est utilisé automatiquement.

### Authentification

L'API utilise une clé API transmise via l'en-tête HTTP `X-API-Key`.

| En-tête | Type | Requis | Description |
|---------|------|--------|-------------|
| `X-API-Key` | `string` | ✅ | Clé API définie par la variable d'environnement `API_KEY`. |

Si la clé est absente ou invalide, l'API retourne une erreur `401 Unauthorized`.

### Paramètres

| Paramètre | Type | Requis | Description |
|-----------|------|--------|-------------|
| `file` | `File` | ✅ | Fichier audio au format WAV |
| `model_name` | `string` | ❌ | Nom du modèle (défaut : `whisper-1`). Le modèle réel utilisé est défini par la variable d'environnement `MODEL_SIZE`. |

### Réponse

**Code 200 — Succès**

```json
{
  "text": "Bonjour le monde.",
  "language": "fr",
  "duration": 12.34,
  "processing_time": 3.21,
  "gpu_peak_memory_mb": 1024.56,
  "gpu_peak_timestamp": "14:32:01.234"
}
```

| Champ | Type | Description |
|-------|------|-------------|
| `text` | `string` | Texte transcrit complet |
| `language` | `string` | Langue détectée (code ISO 639-1, ex : `fr`, `en`) |
| `duration` | `float` | Durée de l'audio en secondes |
| `processing_time` | `float` | Temps de traitement en secondes |
| `gpu_peak_memory_mb` | `float` | Pic d'utilisation mémoire GPU en MB |
| `gpu_peak_timestamp` | `string \| null` | Horodatage du pic mémoire GPU (format `HH:MM:SS.mmm`) |

### Exemples de requêtes

#### curl

```bash
curl -X POST http://localhost:9200/audio/transcriptions \
  -H "X-API-Key: votre-cle-api" \
  -F "file=@sample.wav" \
  -F "model_name=whisper-1"
```

#### Python (requests)

```python
import requests

url = "http://localhost:9200/audio/transcriptions"
headers = {"X-API-Key": "votre-cle-api"}

with open("sample.wav", "rb") as f:
    files = {"file": ("sample.wav", f, "audio/wav")}
    data = {"model_name": "whisper-1"}
    response = requests.post(url, files=files, data=data, headers=headers)

if response.status_code == 200:
    result = response.json()
    print(result["text"])
else:
    print(f"Erreur {response.status_code}: {response.json()}")
```

### Codes d'erreur

| Code | Description |
|------|-------------|
| `200` | Transcription réussie |
| `401` | Clé API manquante ou invalide |
| `422` | Erreur de validation (fichier manquant, format invalide) |
| `500` | Erreur interne (échec de transcription, OOM non récupérable) |

#### Exemple de réponse d'erreur

```json
{
  "detail": "Transcription failed: CUDA out of memory"
}
```

---

## Comportement du chunking

Pour les fichiers audio dont la durée dépasse `CHUNK_DURATION` secondes :

1. L'audio est découpé en chunks de `CHUNK_DURATION` secondes avec un chevauchement de `CHUNK_OVERLAP` secondes.
2. Chaque chunk est transcrit indépendamment avec la logique de retry/fallback.
3. Les segments sont réassemblés avec des timestamps ajustés.
4. La mémoire GPU est nettoyée entre chaque chunk.

---

## Gestion OOM

En cas d'erreur mémoire GPU (OOM) :

1. **Tentatives 1-2** : Réessai avec le type de calcul actuel sur GPU.
2. **Tentative 3** : Fallback automatique vers CPU avec `int8` (si `FALLBACK_TO_CPU=true`).
3. La taille du batch est réduite à chaque échec si `BATCH_SIZE` est défini.

---

## Sauvegarde des résultats

Chaque transcription est sauvegardée dans `OUTPUT_DIR/STT_output/` avec le format :

```
YYMMDD_HHMM_nom_original.txt
```

Le fichier contient un en-tête avec les métadonnées (modèle, device, durée, temps de traitement, pic mémoire GPU) suivi du texte transcrit.
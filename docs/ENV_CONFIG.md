# Configuration des variables d'environnement

## Variables pour la gestion mémoire GPU

| Variable | Défaut | Description |
|----------|--------|-------------|
| `CHUNK_DURATION` | `300` | Durée des chunks en secondes (300 = 5 min). Réduire à `180` (3 min) si OOM persiste. |
| `CHUNK_OVERLAP` | `2` | Chevauchement entre chunks en secondes pour éviter de couper les phrases. |
| `COMPUTE_TYPE_FALLBACK` | `int8` | Type de calcul utilisé en fallback CPU. `int8` réduit la mémoire de ~50%. |
| `FALLBACK_TO_CPU` | `true` | Active le fallback automatique vers CPU si OOM GPU. Mettre `false` pour désactiver. |
| `MAX_RETRIES` | `3` | Nombre de tentatives avant fallback CPU. |

## Variables d'authentification

| Variable | Défaut | Description |
|----------|--------|-------------|
| `API_KEY` | *(obligatoire)* | Clé API **obligatoire** requise dans l'en-tête `X-API-Key` (ou `Authorization: Bearer`) pour accéder à l'endpoint `/audio/transcriptions`. Si elle est vide ou absente, l'API refuse toute requête (erreur 500). |

> **Sécurité** : `API_KEY` doit être définie uniquement dans le fichier `.env` (chargé via `env_file` dans le compose). Elle ne doit jamais être définie dans le `compose.yaml`.

## Variables d'exploitation

| Variable | Défaut | Description |
|----------|--------|-------------|
| `UPLOAD_TIMEOUT_SECONDS` | `3600` | Timeout (en secondes) appliqué à l'upload + traitement de chaque requête de transcription. Protège contre les connexions lentes/abandonnées (DoS) sans limiter la taille des fichiers. |

## Variables existantes (inchangées)

| Variable | Défaut | Description |
|----------|--------|-------------|
| `MODEL_SIZE` | `large-v3` | Taille du modèle Whisper. |
| `DEVICE` | `cuda` | Device d'exécution (`cuda` ou `cpu`). |
| `COMPUTE_TYPE` | `float16` | Type de calcul GPU (`float16`, `int8`, `int8_float16`). |
| `OUTPUT_DIR` | `/rootPath/STT_Output` | Répertoire de sortie des transcriptions. |
| `BATCH_SIZE` | `None` | Taille du batch pour `BatchedInferencePipeline`. |

## Recommandations pour 8 GB VRAM

### Configuration par défaut (recommandée)
```bash
CHUNK_DURATION=300
CHUNK_OVERLAP=2
COMPUTE_TYPE=float16
COMPUTE_TYPE_FALLBACK=int8
FALLBACK_TO_CPU=true
```

### Si OOM persiste
```bash
CHUNK_DURATION=180  # Réduire à 3 minutes
COMPUTE_TYPE=int8   # Utiliser int8 directement sur GPU
```

### Pour fichiers très longs (> 1h)
```bash
CHUNK_DURATION=120  # 2 minutes par chunk
FALLBACK_TO_CPU=true
```

## Exemple d'utilisation avec Docker

### Docker Compose (recommandé)

```bash
cd Docker
cp compose.template.yaml compose.yaml
# Adapter compose.yaml selon votre configuration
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
  votre-image-stt
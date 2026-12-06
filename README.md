# STT Whisper API

![Version](https://img.shields.io/badge/version-1.0.0-blue.svg)
![GitHub release](https://img.shields.io/github/v/release/glissemantv/stt-medium)

Service FastAPI de transcription audio basée sur [faster-whisper](https://github.com/SYSTRAN/faster-whisper), avec chunking adaptatif et gestion OOM (Out Of Memory) pour les GPU à mémoire limitée.

## 📌 Fonctionnalités

- Transcription audio en temps réel (WAV)
- Support multi-langues avec détection automatique
- Chunking adaptatif pour les fichiers audio longs (> `CHUNK_DURATION` secondes)
- Gestion OOM : retry automatique, fallback CPU avec `int8`, nettoyage mémoire GPU
- Monitoring du pic d'utilisation mémoire GPU
- Accélération CUDA avec `float16` / `int8_float16`
- Sauvegarde des résultats dans un fichier `.txt` horodaté avec métadonnées
- API REST documentée (OpenAPI/Swagger)

## 📂 Structure du projet

```
stt_medium/
├── src/
│   └── stt/
│       ├── main.py              # Point d'entrée FastAPI
│       ├── config.py            # Configuration centralisée (dataclass)
│       ├── api/
│       │   ├── routes.py        # Routes FastAPI (/audio/transcriptions)
│       │   └── schemas.py       # Modèles Pydantic (réponses API)
│       ├── core/
│       │   ├── chunking.py      # Découpage audio en chunks (AudioChunker)
│       │   ├── memory.py        # Gestion mémoire GPU (GPUMemoryMonitor, clear_gpu_memory)
│       │   └── transcription.py # Service de transcription avec retry/fallback
│       ├── models/
│       │   └── whisper.py       # Wrapper WhisperModel
│       └── utils/
│           ├── audio.py         # Utilitaires audio (durée, découpage ffmpeg)
│           └── monitoring.py    # Monitoring
├── Docker/
│   ├── dockerfile               # Image Docker (CUDA 12.3.2)
│   ├── compose.template.yaml    # Template Docker Compose
│   └── requirements.txt         # Dépendances Python
├── docs/
│   ├── API.md                   # Documentation de l'API
│   ├── DEPLOYMENT.md            # Guide de déploiement
│   └── ENV_CONFIG.md            # Configuration des variables d'environnement
├── scripts/
│   ├── monitor-gpu.sh           # Monitoring GPU
│   ├── monitor-gpu-peak.sh      # Monitoring pic GPU
│   └── monitor-transcription.sh # Monitoring transcription
└── tests/
    ├── test_audio.py            # Tests utilitaires audio
    ├── test_chunking.py         # Tests chunking
    ├── test_memory.py           # Tests gestion mémoire
    └── test_transcription.py    # Tests transcription
```

## 🛠️ Prérequis

- Python 3.8+
- GPU NVIDIA avec CUDA (recommandé) — fallback CPU possible
- `ffmpeg` (pour le découpage audio)
- Dépendances : `fastapi`, `uvicorn`, `faster-whisper`, `torch`, `pydantic`, `python-multipart`

## 📦 Installation

### Installation locale

```bash
# Cloner le projet
git clone <repo-url>
cd stt_medium

# Créer un environnement virtuel
python3 -m venv venv
source venv/bin/activate

# Installer les dépendances
pip install -r Docker/requirements.txt

# Lancer le serveur
python -m src.stt.main
```

Le serveur est accessible sur `http://0.0.0.0:9200`.

### Installation avec Docker

```bash
cd Docker

# Copier le template de compose
cp compose.template.yaml compose.yaml

# Adapter les variables d'environnement dans compose.yaml (voir docs/ENV_CONFIG.md)

# Construire et lancer
docker compose up --build -d
```

Le serveur est accessible sur `http://localhost:9200`.

## 🚀 Utilisation

### Exemple avec curl

```bash
curl -X POST http://localhost:9200/audio/transcriptions \
  -F "file=@sample.wav" \
  -F "model_name=whisper-1"
```

### Exemple avec Python (requests)

```python
import requests

url = "http://localhost:9200/audio/transcriptions"

with open("sample.wav", "rb") as f:
    files = {"file": ("sample.wav", f, "audio/wav")}
    data = {"model_name": "whisper-1"}
    response = requests.post(url, files=files, data=data)

print(response.json())
```

### Réponse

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

## 📄 Documentation

- [API](docs/API.md) — Documentation complète de l'endpoint `/audio/transcriptions`
- [Déploiement](docs/DEPLOYMENT.md) — Guide de déploiement Docker et serveur
- [Configuration](docs/ENV_CONFIG.md) — Variables d'environnement et recommandations

## 📌 Notes

- Les fichiers audio temporaires sont supprimés après traitement.
- Les transcriptions sont sauvegardées dans `OUTPUT_DIR/STT_output/` avec le format `YYMMDD_HHMM_original_filename.txt`.
- Pour les fichiers longs, le chunking adaptatif découpe l'audio en segments de `CHUNK_DURATION` secondes avec un chevauchement de `CHUNK_OVERLAP` secondes.
- En cas d'OOM GPU, le service réessaie automatiquement puis bascule sur CPU avec `int8` si `FALLBACK_TO_CPU=true`.

## 📄 License

MIT License

---

*Construit avec ❤️ using `faster-whisper` et `FastAPI`.*
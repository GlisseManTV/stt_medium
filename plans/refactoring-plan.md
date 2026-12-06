# Plan de Refactoring - Architecture STT Whisper

## 📋 État Actuel

### Structure actuelle
```
stt_medium/
├── Docker/
│   ├── STT_output.py          # 468 lignes - Tout-en-un (API + logique + config)
│   ├── dockerfile
│   ├── requirements.txt
│   ├── compose.yaml
│   ├── compose.template.yaml
│   ├── ENV_CONFIG.md
│   ├── monitor-gpu.sh
│   ├── monitor-gpu-peak.sh
│   └── monitor-transcription.sh
├── .github/
├── LICENSE.txt
└── README.md
```

### Problèmes identifiés
1. **Fichier monolithique** : `STT_output.py` contient tout (468 lignes)
   - Configuration
   - Logique métier (chunking, transcription)
   - API FastAPI
   - Gestion mémoire GPU
   - Monitoring

2. **Pas de séparation des responsabilités**
   - Difficile à tester
   - Difficile à maintenir
   - Difficile à étendre

3. **Scripts de monitoring dispersés**
   - Pas intégrés au projet
   - Duplication de logique

4. **Pas de structure de package Python**
   - Imports relatifs compliqués
   - Pas de `__init__.py`

---

## 🎯 Objectifs du Refactoring

1. **Séparation des responsabilités** : Un module = une responsabilité
2. **Testabilité** : Code facile à unit tester
3. **Maintenabilité** : Code clair et organisé
4. **Extensibilité** : Facile d'ajouter de nouvelles fonctionnalités
5. **Structure professionnelle** : Architecture Python standard

---

## 📁 Nouvelle Structure Proposée

```
stt_medium/
├── src/
│   └── stt/
│       ├── __init__.py
│       ├── main.py                 # Point d'entrée FastAPI
│       ├── config.py               # Configuration (env vars)
│       ├── api/
│       │   ├── __init__.py
│       │   ├── routes.py           # Routes FastAPI
│       │   └── schemas.py          # Modèles Pydantic
│       ├── core/
│       │   ├── __init__.py
│       │   ├── transcription.py    # Logique de transcription
│       │   ├── chunking.py         # Découpage audio
│       │   └── memory.py           # Gestion mémoire GPU
│       ├── models/
│       │   ├── __init__.py
│       │   └── whisper.py          # Wrapper WhisperModel
│       └── utils/
│           ├── __init__.py
│           ├── audio.py            # Utilitaires audio (ffmpeg, duration)
│           └── monitoring.py       # Monitoring GPU
├── tests/
│   ├── __init__.py
│   ├── test_transcription.py
│   ├── test_chunking.py
│   └── test_memory.py
├── scripts/
│   ├── monitor-gpu.sh
│   ├── monitor-gpu-peak.sh
│   └── monitor-transcription.sh
├── Docker/
│   ├── dockerfile
│   ├── requirements.txt
│   ├── compose.yaml
│   └── compose.template.yaml
├── docs/
│   ├── ENV_CONFIG.md
│   ├── API.md
│   └── DEPLOYMENT.md
├── .github/
│   └── workflows/
│       └── build.yml
├── .gitignore
├── LICENSE.txt
└── README.md
```

---

## 🔧 Détails du Refactoring

### 1. **Configuration** (`src/stt/config.py`)

```python
"""Configuration centralisée du projet STT."""
import os
from dataclasses import dataclass

@dataclass
class STTConfig:
    """Configuration STT chargée depuis les variables d'environnement."""
    model_size: str = os.getenv("MODEL_SIZE", "large-v3")
    device: str = os.getenv("DEVICE", "cuda")
    compute_type: str = os.getenv("COMPUTE_TYPE", "float16")
    compute_type_fallback: str = os.getenv("COMPUTE_TYPE_FALLBACK", "int8")
    output_dir: str = os.getenv("OUTPUT_DIR", "/rootPath/STT_Output")
    batch_size: int | None = int(os.getenv("BATCH_SIZE")) if os.getenv("BATCH_SIZE") else None
    chunk_duration: int = int(os.getenv("CHUNK_DURATION", 300))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", 2))
    fallback_to_cpu: bool = os.getenv("FALLBACK_TO_CPU", "true").lower() == "true"
    max_retries: int = int(os.getenv("MAX_RETRIES", 3))

config = STTConfig()
```

**Avantages :**
- Configuration centralisée et typée
- Facile à tester (mock config)
- Validation des types

---

### 2. **Core - Transcription** (`src/stt/core/transcription.py`)

```python
"""Logique de transcription avec gestion OOM."""
from faster_whisper import WhisperModel
from ..config import config
from .memory import clear_gpu_memory, GPUMemoryMonitor

class TranscriptionService:
    """Service de transcription avec retry logic et fallback."""
    
    def __init__(self, model: WhisperModel):
        self.model = model
        self.gpu_monitor = GPUMemoryMonitor()
    
    def transcribe(self, audio_path: str) -> tuple[list, object]:
        """Transcrit un fichier audio avec gestion OOM."""
        # Logique de transcription avec retry
        # Monitoring GPU intégré
        pass
    
    def transcribe_chunked(self, audio_path: str, duration: float) -> tuple[list, object]:
        """Transcrit un fichier long en chunks."""
        pass
```

**Avantages :**
- Séparation de la logique métier
- Facile à tester avec mock model
- Réutilisable (API, CLI, tests)

---

### 3. **Core - Chunking** (`src/stt/core/chunking.py`)

```python
"""Découpage audio en chunks."""
import subprocess
import tempfile
import os

class AudioChunker:
    """Découpeur audio avec ffmpeg."""
    
    def __init__(self, chunk_duration: int, overlap: int):
        self.chunk_duration = chunk_duration
        self.overlap = overlap
    
    def split_audio(self, input_path: str, start_sec: float, duration_sec: float, output_path: str):
        """Découpe un fichier audio."""
        pass
    
    def calculate_optimal_chunk_size(self, available_vram_gb: float) -> int:
        """Calcule la taille optimale des chunks selon la VRAM."""
        pass
```

**Avantages :**
- Logique de chunking isolée
- Testable indépendamment
- Réutilisable

---

### 4. **Core - Memory** (`src/stt/core/memory.py`)

```python
"""Gestion mémoire GPU."""
import torch
import threading
import time
from datetime import datetime

class GPUMemoryMonitor:
    """Monitor le pic d'utilisation mémoire GPU."""
    
    def __init__(self):
        self.peak_memory_mb = 0
        self.peak_timestamp = None
        self.monitoring = False
        self.thread = None
    
    def start(self):
        """Démarre le monitoring."""
        pass
    
    def stop(self) -> tuple[float, str]:
        """Arrête le monitoring et retourne le pic."""
        pass

def clear_gpu_memory():
    """Libère la mémoire GPU."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

def get_gpu_vram_gb() -> float:
    """Retourne la VRAM disponible en GB."""
    pass
```

**Avantages :**
- Gestion mémoire centralisée
- Réutilisable dans tout le projet
- Testable

---

### 5. **API - Routes** (`src/stt/api/routes.py`)

```python
"""Routes FastAPI pour l'API STT."""
from fastapi import APIRouter, File, UploadFile, Form, HTTPException
from fastapi.responses import JSONResponse
from ..core.transcription import TranscriptionService
from ..config import config

router = APIRouter()

@router.post("/audio/transcriptions")
async def transcribe(file: UploadFile = File(...), model_name: str = Form("whisper-1")):
    """Endpoint de transcription."""
    # Logique d'API uniquement
    # Délègue au service de transcription
    pass
```

**Avantages :**
- API séparée de la logique métier
- Facile à versionner
- Documentation OpenAPI automatique

---

### 6. **Utils - Audio** (`src/stt/utils/audio.py`)

```python
"""Utilitaires audio."""
import wave
from faster_whisper.audio import decode_audio

def get_audio_duration(filepath: str) -> float:
    """Retourne la durée d'un fichier audio en secondes."""
    pass

def validate_audio_file(filepath: str) -> bool:
    """Valide qu'un fichier audio est lisible."""
    pass
```

**Avantages :**
- Utilitaires réutilisables
- Testables indépendamment

---

### 7. **Main** (`src/stt/main.py`)

```python
"""Point d'entrée de l'application FastAPI."""
from fastapi import FastAPI
from .api.routes import router
from .config import config

app = FastAPI(title="STT Whisper API", version="1.0.0")

app.include_router(router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=9200)
```

**Avantages :**
- Point d'entrée clair
- Configuration centralisée
- Facile à déployer

---

## 📝 Plan d'Exécution

### Phase 1 : Structure de base
1. Créer la structure de dossiers
2. Créer les `__init__.py`
3. Déplacer la configuration dans `config.py`

### Phase 2 : Extraction de la logique métier
1. Extraire `TranscriptionService` de `STT_output.py`
2. Extraire `AudioChunker`
3. Extraire `GPUMemoryMonitor` et fonctions mémoire

### Phase 3 : Refactoring de l'API
1. Créer les routes dans `api/routes.py`
2. Créer les schemas Pydantic dans `api/schemas.py`
3. Mettre à jour `main.py`

### Phase 4 : Tests
1. Créer les tests unitaires
2. Tester la transcription
3. Tester le chunking
4. Tester la gestion mémoire

### Phase 5 : Documentation
1. Mettre à jour `README.md`
2. Créer `docs/API.md`
3. Créer `docs/DEPLOYMENT.md`

### Phase 6 : Nettoyage
1. Supprimer l'ancien `STT_output.py`
2. Mettre à jour `dockerfile`
3. Mettre à jour `compose.yaml`
4. Tester le déploiement

---

## ✅ Critères d'Acceptation

- [ ] Structure de dossiers créée
- [ ] Configuration extraite dans `config.py`
- [ ] Logique métier extraite dans `core/`
- [ ] API extraite dans `api/`
- [ ] Tests unitaires créés
- [ ] Documentation mise à jour
- [ ] Dockerfile mis à jour
- [ ] Compose mis à jour
- [ ] Tous les tests passent
- [ ] Déploiement fonctionnel

---

## 🚀 Bénéfices Attendus

1. **Code plus propre** : Séparation des responsabilités
2. **Plus testable** : Chaque module est isolé
3. **Plus maintenable** : Code organisé et clair
4. **Plus extensible** : Facile d'ajouter de nouvelles fonctionnalités
5. **Plus professionnel** : Architecture Python standard

---

## ⚠️ Risques et Mitigations

| Risque | Mitigation |
|--------|------------|
| Casser la fonctionnalité existante | Tests unitaires avant/après |
| Perte de temps | Phases courtes et testables |
| Complexité accrue | Documentation claire |
| Réticence de l'équipe | Montrer les bénéfices avec des exemples |

---

## 📅 Estimation

- **Phase 1-3** : Structure et extraction (cœur du refactoring)
- **Phase 4** : Tests (validation)
- **Phase 5-6** : Documentation et nettoyage (finalisation)

Le refactoring peut être fait progressivement, phase par phase, sans casser la production.
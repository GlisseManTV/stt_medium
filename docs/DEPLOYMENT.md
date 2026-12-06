# Guide de déploiement

## Prérequis

- GPU NVIDIA avec pilote CUDA installé
- Docker et Docker Compose (pour le déploiement containerisé)
- `ffmpeg` installé sur le système (pour le découpage audio)

---

## Déploiement avec Docker Compose (recommandé)

### 1. Préparer la configuration

```bash
cd Docker
cp compose.template.yaml compose.yaml
```

Adapter le fichier `compose.yaml` selon votre configuration :

- **Volumes** : Adapter les chemins pour les sorties et le cache Whisper.
- **Variables d'environnement** : Voir [docs/ENV_CONFIG.md](ENV_CONFIG.md) pour les recommandations.

Exemple minimal :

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

### 2. Construire et lancer

```bash
docker compose up --build -d
```

### 3. Vérifier le fonctionnement

```bash
# Vérifier les logs
docker compose logs -f stt-whisper

# Tester l'API
curl -X POST http://localhost:9200/audio/transcriptions \
  -F "file=@sample.wav"
```

---

## Build Docker local

Si vous préférez construire l'image manuellement :

```bash
cd Docker
docker build -t stt-whisper:local -f dockerfile .
```

Lancer le container :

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

## Déploiement local (sans Docker)

```bash
# Créer un environnement virtuel
python3 -m venv venv
source venv/bin/activate

# Installer les dépendances
pip install -r Docker/requirements.txt

# Lancer le serveur
python -m src.stt.main
```

Le serveur écoute sur `http://0.0.0.0:9200`.

---

## Configuration des variables d'environnement

Voir [docs/ENV_CONFIG.md](ENV_CONFIG.md) pour la liste complète des variables et les recommandations selon la VRAM disponible.

### Variables principales

| Variable | Défaut | Description |
|----------|--------|-------------|
| `MODEL_SIZE` | `large-v3` | Taille du modèle Whisper |
| `DEVICE` | `cuda` | Device (`cuda` ou `cpu`) |
| `COMPUTE_TYPE` | `float16` | Type de calcul GPU |
| `OUTPUT_DIR` | `/rootPath/STT_Output` | Répertoire de sortie |
| `CHUNK_DURATION` | `300` | Durée des chunks en secondes |
| `CHUNK_OVERLAP` | `2` | Chevauchement entre chunks |
| `FALLBACK_TO_CPU` | `true` | Fallback CPU en cas d'OOM |
| `MAX_RETRIES` | `3` | Nombre de tentatives |

---

## Monitoring GPU

### Scripts de monitoring

Des scripts sont fournis dans le dossier `scripts/` :

| Script | Description |
|--------|-------------|
| `monitor-gpu.sh` | Monitoring GPU en temps réel |
| `monitor-gpu-peak.sh` | Monitoring du pic d'utilisation GPU |
| `monitor-transcription.sh` | Monitoring des transcriptions en cours |

### Monitoring manuel

```bash
# Surveillance de la mémoire GPU en temps réel
watch -n 1 nvidia-smi

# Surveillance des logs du container
docker compose logs -f stt-whisper
```

### Métriques dans l'API

La réponse de l'endpoint `/audio/transcriptions` inclut :

- `gpu_peak_memory_mb` : Pic d'utilisation mémoire GPU en MB
- `gpu_peak_timestamp` : Horodatage du pic

Ces métriques permettent de surveiller la consommation mémoire et d'ajuster `CHUNK_DURATION` si nécessaire.

---

## Déploiement sur serveur

### Recommandations

1. **VRAM 8 GB** : Utiliser `COMPUTE_TYPE=int8_float16` et `CHUNK_DURATION=300`.
2. **VRAM < 8 GB** : Réduire `CHUNK_DURATION` à `180` ou `120`.
3. **Fichiers très longs (> 1h)** : Utiliser `CHUNK_DURATION=120` et `FALLBACK_TO_CPU=true`.

### Sécurité

- Exposer l'API uniquement derrière un reverse proxy (nginx, traefik) en production.
- Limiter la taille des fichiers uploadés au niveau du reverse proxy.
- Utiliser HTTPS en production.

### Persistance

- Monter un volume pour `OUTPUT_DIR` afin de conserver les transcriptions.
- Monter un volume pour `~/.cache/whisper` afin de ne pas re-télécharger le modèle à chaque redémarrage.

---

## Dépannage

### Le modèle ne se charge pas

```bash
# Vérifier que CUDA est disponible dans le container
docker exec stt-container python -c "import torch; print(torch.cuda.is_available())"
```

### OOM fréquent

- Réduire `CHUNK_DURATION` (ex : `180` ou `120`).
- Utiliser `COMPUTE_TYPE=int8` au lieu de `float16`.
- Vérifier que `FALLBACK_TO_CPU=true` est activé.

### Le serveur ne répond pas

```bash
# Vérifier les logs
docker compose logs stt-whisper

# Vérifier que le port 9200 est libre
lsof -i :9200
# Rapport final : Architecture TTS/STT avec bascule dynamique sur TrueNAS

## 📊 État actuel de l'infrastructure (TrueNAS HomeNAS)

### Matériel
- **GPU** : NVIDIA GeForce RTX 4060 (8 Go VRAM)
- **RAM** : 64 Go DDR4
- **OS** : TrueNAS 27.0.0-RC.1

### Charge actuelle (vérifiée le 8 décembre 2026)
- **STT (Whisper/faster-whisper)** : 2 Go au repos, peut monter à **3,7 Go en charge**
- **Ollama llama-server** : ~3,7 Go (2 instances)
- **Total utilisé** : ~5,7 Go au repos, jusqu'à **7,4 Go en charge**
- **VRAM disponible** : **~0,8 Go en pire cas**

### Contrainte critique
Le STT peut prendre 3,7 Go pendant les transcriptions. Avec Ollama à 3,7 Go, il ne reste que ~0,8 Go de VRAM. Piper TTS a besoin de ~600 MB au chargement mais peut monter à **800 MB - 1 Go pendant la génération** (buffers d'inférence).

**Conclusion** : Impossible de faire tourner Piper ou Coqui XTTS en parallèle sur GPU sans risque d'OOM.

---

## 🎯 Objectif

Générer automatiquement chaque matin un résumé vocal (1 min à 1min30) des tâches à faire, en français et anglais mélangés si nécessaire, **sans interférer avec le STT existant**.

---

## 💡 Architecture proposée : Endpoint central avec bascule dynamique

### Concept
Un seul endpoint qui écoute sur un port unique et bascule entre deux modèles selon la requête :
- **Endpoint `/stt`** : garde Whisper/faster-whisper en mémoire (prioritaire)
- **Endpoint `/tts`** : charge Piper ou Coqui XTTS à la demande, libère après timeout

### Avantages
- ✅ Un seul container Docker, un seul port
- ✅ Pas de conflit VRAM : les modèles se chargent/déchargent à la demande
- ✅ STT reste en mémoire (prioritaire), TTS se charge seulement quand nécessaire
- ✅ Timeout configurable pour libérer la VRAM après utilisation

### Inconvénients
- ❌ Latence au premier appel TTS (chargement du modèle : 2-5 secondes)
- ❌ Complexité accrue du script (gestion du chargement/déchargement)

---

## 🔧 Implémentation

### Option 1 : Piper TTS sur CPU (RECOMMANDÉ)

**Pourquoi ?**
- Zéro conflit VRAM : fonctionne entièrement sur CPU
- Latence acceptable : 2-3 secondes pour 1 minute d'audio
- Automatisation trivial avec cron
- Pas besoin de bascule dynamique

**Architecture :**
```dockerfile
FROM nvidia/cuda:12.1-runtime-ubuntu22.04

# Installer les dépendances
RUN apt-get update && apt-get install -y python3 python3-pip ffmpeg

# Installer STT (Whisper)
RUN pip install openai-whisper

# Installer TTS (Piper) - CPU only
RUN pip install piper-tts

# Télécharger les modèles
RUN wget [modèle Whisper]
RUN wget [modèle Piper multilingual FR/EN]

# Copier le script
COPY server.py /app/server.py

EXPOSE 8080

CMD ["python3", "/app/server.py"]
```

**Script Python (FastAPI) :**
```python
from fastapi import FastAPI, File, UploadFile
import subprocess
import whisper
import os

app = FastAPI()

# Charger le modèle STT au démarrage (reste en mémoire)
stt_model = whisper.load_model("large-v3")

# Piper se charge à la demande (CPU)
TTS_MODEL_PATH = "/models/fr_FR-siwis-medium.onnx"

@app.post("/stt")
async def speech_to_text(audio: UploadFile = File(...)):
    """Endpoint pour Speech-to-Text (GPU)"""
    audio_path = f"/tmp/{audio.filename}"
    with open(audio_path, "wb") as f:
        f.write(await audio.read())
    
    result = stt_model.transcribe(audio_path)
    return {"text": result["text"]}

@app.post("/tts")
async def text_to_speech(text: str):
    """Endpoint pour Text-to-Speech (CPU, Piper)"""
    output_path = "/tmp/output.mp3"
    
    # Générer l'audio avec Piper sur CPU
    process = subprocess.Popen(
        ["piper", "--model", TTS_MODEL_PATH, "--output_file", output_path],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}  # Forcer CPU
    )
    stdout, stderr = process.communicate(input=text.encode())
    
    from fastapi.responses import FileResponse
    return FileResponse(output_path, media_type="audio/mpeg")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
```

**Utilisation :**
```bash
# STT (GPU)
curl -X POST http://truenas:8080/stt -F "audio=@ma_voix.mp3"

# TTS (CPU)
curl -X POST "http://truenas:8080/tts?text=Bonjour, voici votre résumé" --output resume.mp3
```

---

### Option 2 : Coqui XTTS avec bascule dynamique

**Pourquoi ?**
- Si tu veux la meilleure qualité et le clonage de voix
- Nécessite de décharger Ollama temporairement

**Architecture :**
Un seul endpoint qui gère le chargement/déchargement des modèles selon la requête.

**Script Python (FastAPI) :**
```python
from fastapi import FastAPI, File, UploadFile
import subprocess
import whisper
import torch
from TTS.api import TTS
import os
import time

app = FastAPI()

# Charger le modèle STT au démarrage (reste en mémoire)
stt_model = whisper.load_model("large-v3")

# Coqui XTTS se charge à la demande
tts_model = None
TTS_MODEL_NAME = "tts_models/multilingual/multi-dataset/xtts_v2"
TTS_TIMEOUT = 300  # 5 minutes après la dernière utilisation

last_tts_use = 0

def load_tts_model():
    """Charge le modèle TTS et décharge Ollama si nécessaire"""
    global tts_model, last_tts_use
    
    if tts_model is None:
        print("Chargement du modèle TTS...")
        # Décharger Ollama (optionnel, selon ta config)
        # subprocess.run(["docker", "stop", "ollama"], check=False)
        
        tts_model = TTS(TTS_MODEL_NAME).to("cuda")
        print("Modèle TTS chargé.")
    
    last_tts_use = time.time()
    return tts_model

def unload_tts_model_if_timeout():
    """Décharge le modèle TTS après timeout"""
    global tts_model, last_tts_use
    
    if tts_model is not None and (time.time() - last_tts_use) > TTS_TIMEOUT:
        print("Déchargement du modèle TTS (timeout)...")
        del tts_model
        tts_model = None
        torch.cuda.empty_cache()
        
        # Redémarrer Ollama (optionnel)
        # subprocess.run(["docker", "start", "ollama"], check=False)

@app.post("/stt")
async def speech_to_text(audio: UploadFile = File(...)):
    """Endpoint pour Speech-to-Text (GPU)"""
    unload_tts_model_if_timeout()  # Libérer la VRAM si TTS n'est plus utilisé
    
    audio_path = f"/tmp/{audio.filename}"
    with open(audio_path, "wb") as f:
        f.write(await audio.read())
    
    result = stt_model.transcribe(audio_path)
    return {"text": result["text"]}

@app.post("/tts")
async def text_to_speech(text: str, language: str = "fr"):
    """Endpoint pour Text-to-Speech (GPU, Coqui XTTS)"""
    unload_tts_model_if_timeout()  # Libérer la VRAM si TTS n'est plus utilisé
    
    model = load_tts_model()
    
    output_path = "/tmp/output.mp3"
    model.tts_to_file(
        text=text,
        language=language,
        file_path=output_path
    )
    
    from fastapi.responses import FileResponse
    return FileResponse(output_path, media_type="audio/mpeg")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8080)
```

**Utilisation :**
```bash
# STT (GPU)
curl -X POST http://truenas:8080/stt -F "audio=@ma_voix.mp3"

# TTS (GPU, Coqui XTTS)
curl -X POST "http://truenas:8080/tts?text=Bonjour, voici votre résumé&language=fr" --output resume.mp3
```

**Note :** Le premier appel TTS prendra 2-5 secondes pour charger le modèle. Les appels suivants seront plus rapides tant que le timeout n'est pas dépassé.

---

## 📅 Automatisation quotidienne

### Script bash avec cron (Piper CPU)

```bash
#!/bin/bash
# resume_quotidien.sh

DATE=$(date +%Y-%m-%d)
HEURE=$(date +%H:%M)

# Récupérer les tâches (depuis un fichier, API, etc.)
TACHES="Révoir le rapport mensuel. Appeler le client. Préparer la présentation."

# Générer le texte du résumé
TEXTE="Bonjour, voici votre résumé du $DATE à $HEURE. $TACHES"

# Générer l'audio avec Piper (CPU)
echo "$TEXTE" | piper --model /models/fr_FR-siwis-medium.onnx --output_file /audios/resume_$DATE.mp3

# Optionnel : envoyer par email, notification, etc.
# mail -s "Résumé du jour" user@example.com -A /audios/resume_$DATE.mp3
```

### Cron pour exécution quotidienne

```bash
# Éditer crontab
crontab -e

# Ajouter cette ligne pour 8h du matin tous les jours
0 8 * * * /home/user/scripts/resume_quotidien.sh >> /var/log/tts.log 2>&1
```

---

## 💰 Comparatif des coûts sur 1 an

| Solution | Coût/an | Notes |
|----------|---------|-------|
| **Higgsfield Seed Audio** | ~840 crédits (~8-15€) | Selon le plan, nécessite internet |
| **Piper TTS local (CPU)** | 0€ | Déjà amorti, fonctionne même si GPU saturés |
| **Coqui XTTS local (GPU)** | 0€ | Nécessite de gérer le chargement/déchargement |

---

## 🎯 Recommandation finale

### Pour ton cas d'usage spécifique :

**✅ Solution recommandée : Piper TTS sur CPU**

**Raisons :**
1. Ton STT peut prendre 3,7 Go en charge + Ollama 3,7 Go = ~7,4 Go utilisés
2. Il ne reste que ~0,8 Go de VRAM, insuffisant pour Piper ou Coqui en parallèle
3. Piper sur CPU fonctionne sans conflit (2-3 secondes de latence acceptable)
4. Automatisation trivial avec cron
5. Zéro risque d'OOM

**Alternative si tu veux la meilleure qualité :**
- Coqui XTTS avec bascule dynamique (chargement/déchargement à la demande)
- Nécessite de gérer les timeouts et potentiellement décharger Ollama
- Plus complexe mais permet le clonage de voix

### Prochaines étapes :

1. **Installer Piper TTS** sur le TrueNAS
2. **Télécharger le modèle multilingue** FR/EN
3. **Tester la génération** manuellement sur CPU
4. **Créer le script d'automatisation** avec cron
5. **Optionnel** : créer l'endpoint FastAPI pour STT + TTS dans le même container

---

## 🔧 Commandes utiles

```bash
# Vérifier l'utilisation GPU
nvidia-smi

# Vérifier les processus Python
ps aux | grep python

# Tester Piper manuellement (CPU)
CUDA_VISIBLE_DEVICES="" echo "Test" | piper --model fr_FR-siwis-medium.onnx --output_file test.mp3

# Voir les logs cron
tail -f /var/log/tts.log

# Vérifier l'espace disque
df -h
```

---

## 📚 Ressources

- **Piper TTS** : https://github.com/rhasspy/piper
- **Modèles Piper** : https://huggingface.co/rhasspy/piper-voices
- **Coqui TTS** : https://github.com/coqui-ai/TTS
- **Documentation XTTS v2** : https://docs.coqui.ai/en/latest/model_types/xtts.html

---

**Document créé le :** 8 décembre 2026  
**Serveur analysé :** TrueNAS HomeNAS (RTX 4060 8 Go, STT + Ollama)  
**Recommandation :** Piper TTS sur CPU pour compatibilité maximale sans conflit VRAM
#!/bin/bash
# Script d'export pour déploiement en production
# Crée un dossier deploy_YYYYMMDD_HHMMSS avec uniquement les fichiers nécessaires

set -e  # Arrêter en cas d'erreur

# Couleurs pour l'affichage
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Fonction d'affichage avec couleurs
log_info() {
    echo -e "${BLUE}ℹ️  $1${NC}"
}

log_success() {
    echo -e "${GREEN}✅ $1${NC}"
}

log_warning() {
    echo -e "${YELLOW}⚠️  $1${NC}"
}

log_error() {
    echo -e "${RED}❌ $1${NC}"
}

# Récupérer le dossier du script et remonter à la racine du projet
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

# Générer le nom du dossier de déploiement avec timestamp
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
DEPLOY_DIR="deploy_${TIMESTAMP}"
DEPLOY_PATH="${PROJECT_ROOT}/${DEPLOY_DIR}"

log_info "Démarrage de l'export pour déploiement..."
log_info "Projet: ${PROJECT_ROOT}"
log_info "Dossier de destination: ${DEPLOY_DIR}"

# Vérifier que les dossiers sources existent
if [ ! -d "${PROJECT_ROOT}/src" ]; then
    log_error "Le dossier src/ n'existe pas!"
    exit 1
fi

if [ ! -d "${PROJECT_ROOT}/Docker" ]; then
    log_error "Le dossier Docker/ n'existe pas!"
    exit 1
fi

# Créer le dossier de déploiement
mkdir -p "${DEPLOY_PATH}"
log_success "Dossier ${DEPLOY_DIR} créé"

# Compteur de fichiers copiés
FILES_COPIED=0
DIRS_COPIED=0

# 1. Copier src/ (avec exclusions: caches Python, artefacts)
# NOTE: on copie depuis le disque de travail (pas git archive) pour inclure
# les fichiers non suivis par git (ex: src/core/, src/tts/, src/__init__.py)
log_info "Copie de src/..."
mkdir -p "${DEPLOY_PATH}/src"
rsync -a \
    --exclude='__pycache__/' \
    --exclude='*.pyc' \
    --exclude='.pytest_cache/' \
    --exclude='.DS_Store' \
    "${PROJECT_ROOT}/src/" "${DEPLOY_PATH}/src/"
FILES_COPIED=$((FILES_COPIED + $(find "${DEPLOY_PATH}/src" -type f | wc -l)))
DIRS_COPIED=$((DIRS_COPIED + 1))
log_success "src/ copié (caches Python exclus)"

# 2. Copier Docker/
log_info "Copie de Docker/..."
mkdir -p "${DEPLOY_PATH}/Docker"

# Copier les fichiers Docker obligatoires (dockerfile et requirements.txt restent dans Docker/)
for file in dockerfile requirements.txt; do
    if [ -f "${PROJECT_ROOT}/Docker/${file}" ]; then
        cp "${PROJECT_ROOT}/Docker/${file}" "${DEPLOY_PATH}/Docker/"
        FILES_COPIED=$((FILES_COPIED + 1))
        log_success "Docker/${file} copié"
    else
        log_warning "Docker/${file} manquant!"
    fi
done

# Copier compose.template.yaml à la racine du dossier de déploiement
if [ -f "${PROJECT_ROOT}/Docker/compose.template.yaml" ]; then
    cp "${PROJECT_ROOT}/Docker/compose.template.yaml" "${DEPLOY_PATH}/compose.template.yaml"
    FILES_COPIED=$((FILES_COPIED + 1))
    log_success "compose.template.yaml copié à la racine"
else
    log_warning "Docker/compose.template.yaml manquant!"
fi

# Copier compose.yaml à la racine du dossier de déploiement (pour Dockge)
if [ -f "${PROJECT_ROOT}/Docker/compose.yaml" ]; then
    cp "${PROJECT_ROOT}/Docker/compose.yaml" "${DEPLOY_PATH}/compose.yaml"
    FILES_COPIED=$((FILES_COPIED + 1))
    log_success "compose.yaml copié à la racine"
else
    log_warning "Docker/compose.yaml n'existe pas (utilisation de compose.template.yaml)"
fi

DIRS_COPIED=$((DIRS_COPIED + 1))

# 3. Copier docs/ (optionnel)
if [ -d "${PROJECT_ROOT}/docs" ]; then
    log_info "Copie de docs/..."
    mkdir -p "${DEPLOY_PATH}/docs"
    rsync -a --exclude='.DS_Store' "${PROJECT_ROOT}/docs/" "${DEPLOY_PATH}/docs/"
    FILES_COPIED=$((FILES_COPIED + $(find "${DEPLOY_PATH}/docs" -type f | wc -l)))
    DIRS_COPIED=$((DIRS_COPIED + 1))
    log_success "docs/ copié"
else
    log_warning "docs/ n'existe pas (optionnel)"
fi

# 3bis. Copier tests/ (optionnel, utile pour valider le déploiement)
if [ -d "${PROJECT_ROOT}/tests" ]; then
    log_info "Copie de tests/..."
    mkdir -p "${DEPLOY_PATH}/tests"
    rsync -a \
        --exclude='__pycache__/' \
        --exclude='*.pyc' \
        --exclude='.pytest_cache/' \
        --exclude='.DS_Store' \
        "${PROJECT_ROOT}/tests/" "${DEPLOY_PATH}/tests/"
    FILES_COPIED=$((FILES_COPIED + $(find "${DEPLOY_PATH}/tests" -type f | wc -l)))
    DIRS_COPIED=$((DIRS_COPIED + 1))
    log_success "tests/ copié"
else
    log_warning "tests/ n'existe pas (optionnel)"
fi

# 3ter. Copier VERSION, LICENSE.txt et pytest.ini (optionnels)
for file in VERSION LICENSE.txt pytest.ini; do
    if [ -f "${PROJECT_ROOT}/${file}" ]; then
        cp "${PROJECT_ROOT}/${file}" "${DEPLOY_PATH}/"
        FILES_COPIED=$((FILES_COPIED + 1))
        log_success "${file} copié"
    else
        log_warning "${file} n'existe pas (optionnel)"
    fi
done

# 3quater. Copier speakers/ si présent (optionnel: voix de référence pour TTS)
# Les modèles Whisper/XTTS sont téléchargés au runtime, ils ne sont JAMAIS exportés.
if [ -d "${PROJECT_ROOT}/speakers" ]; then
    log_info "Copie de speakers/ (voix de référence TTS)..."
    mkdir -p "${DEPLOY_PATH}/speakers"
    rsync -a --exclude='.DS_Store' "${PROJECT_ROOT}/speakers/" "${DEPLOY_PATH}/speakers/"
    FILES_COPIED=$((FILES_COPIED + $(find "${DEPLOY_PATH}/speakers" -type f | wc -l)))
    DIRS_COPIED=$((DIRS_COPIED + 1))
    log_success "speakers/ copié"
else
    log_warning "speakers/ n'existe pas (optionnel: créé au runtime si nécessaire)"
fi

# 3quinquies. Copier voices/ si présent (voix personnalisées utilisateur, montées
# dans le conteneur via le volume ./voices:/app/voices_custom du compose)
if [ -d "${PROJECT_ROOT}/voices" ]; then
    log_info "Copie de voices/ (voix personnalisées utilisateur)..."
    mkdir -p "${DEPLOY_PATH}/voices"
    rsync -a --exclude='.DS_Store' "${PROJECT_ROOT}/voices/" "${DEPLOY_PATH}/voices/"
    FILES_COPIED=$((FILES_COPIED + $(find "${DEPLOY_PATH}/voices" -type f | wc -l)))
    DIRS_COPIED=$((DIRS_COPIED + 1))
    log_success "voices/ copié"
else
    log_warning "voices/ n'existe pas (optionnel: déposez vos WAV personnalisés dans ./voices/ avant déploiement, cf. compose volume ./voices:/app/voices_custom)"
fi

# 4. Copier scripts/ (optionnel)
if [ -d "${PROJECT_ROOT}/scripts" ]; then
    log_info "Copie de scripts/..."
    mkdir -p "${DEPLOY_PATH}/scripts"
    # Copier les scripts de monitoring et la génération de voix par défaut
    # (export-deploy.sh est exclu: utilitaire de cette machine, pas de déploiement)
    for script in "${PROJECT_ROOT}"/scripts/monitor-*.sh "${PROJECT_ROOT}"/scripts/generate_default_voice.py; do
        if [ -f "$script" ]; then
            cp "$script" "${DEPLOY_PATH}/scripts/"
            FILES_COPIED=$((FILES_COPIED + 1))
            chmod +x "${DEPLOY_PATH}/scripts/$(basename "$script")"
        fi
    done
    # Vérification: generate_default_voice.py est requis par le dockerfile (build)
    if [ ! -f "${DEPLOY_PATH}/scripts/generate_default_voice.py" ]; then
        log_warning "scripts/generate_default_voice.py manquant (utilisé pendant le build Docker pour générer la voix par défaut)!"
    fi
    DIRS_COPIED=$((DIRS_COPIED + 1))
    log_success "scripts/ copié"
else
    log_warning "scripts/ n'existe pas (optionnel)"
fi

# 5. Copier README.md (optionnel)
if [ -f "${PROJECT_ROOT}/README.md" ]; then
    log_info "Copie de README.md..."
    cp "${PROJECT_ROOT}/README.md" "${DEPLOY_PATH}/"
    FILES_COPIED=$((FILES_COPIED + 1))
    log_success "README.md copié"
else
    log_warning "README.md n'existe pas (optionnel)"
fi

# 6. Copier .env (optionnel, contient les secrets)
if [ -f "${PROJECT_ROOT}/.env" ]; then
    log_info "Copie de .env..."
    cp "${PROJECT_ROOT}/.env" "${DEPLOY_PATH}/.env"
    FILES_COPIED=$((FILES_COPIED + 1))
    log_success ".env copié"
else
    log_warning ".env n'existe pas (optionnel)"
fi

# Créer deploy.sh
log_info "Création de deploy.sh..."
cat > "${DEPLOY_PATH}/deploy.sh" << 'EOF'
#!/bin/bash
# Script de déploiement rapide
cd "$(dirname "$0")"
docker compose build --no-cache
docker compose up -d
echo "✅ Déploiement terminé !"
echo "📊 Logs: docker compose logs -f"
EOF

chmod +x "${DEPLOY_PATH}/deploy.sh"
FILES_COPIED=$((FILES_COPIED + 1))
log_success "deploy.sh créé"

# Créer DEPLOY_README.md
log_info "Création de DEPLOY_README.md..."
cat > "${DEPLOY_PATH}/DEPLOY_README.md" << 'EOF'
# Guide de Déploiement

## Structure du dossier

```
deploy_YYYYMMDD_HHMMSS/
├── compose.yaml            # Configuration Docker Compose (pour Dockge)
├── compose.template.yaml   # Template de configuration (TTS/DEFAULT_MODEL/SWAP_TIMEOUT)
├── src/                    # Code source de l'application (STT + TTS + core/model_manager)
├── Docker/                 # Configuration Docker
│   ├── dockerfile          # (libsndfile1, espeak-ng, génération multi-voix, cache XTTS)
│   └── requirements.txt    # (coqui-tts, torch/torchaudio/transformers épinglés)
├── tests/                  # Tests (STT, TTS, model_manager, endpoints OpenAI, génération voix)
├── docs/                   # Documentation (DEPLOYMENT, ENV_CONFIG, API)
├── scripts/                # Scripts de monitoring + generate_default_voice.py
├── voices/                 # Voix personnalisées utilisateur (montées dans /app/voices_custom)
├── speakers/               # Voix de référence TTS (si présent)
├── pytest.ini              # Configuration pytest (pour valider le déploiement)
├── VERSION                 # Version de l'application
├── LICENSE.txt             # Licence
├── README.md              # Documentation principale
├── deploy.sh              # Script de déploiement rapide
└── DEPLOY_README.md       # Ce fichier
```

## Démarrage rapide

### Méthode 1: Script automatique

```bash
./deploy.sh
```

### Méthode 2: Manuellement

```bash
# Depuis la racine du dossier de déploiement
docker compose up --build -d
```

## Management

### Voir les logs

```bash
docker compose logs -f
```

### Arrêter les services

```bash
docker compose down
```

### Redémarrer les services

```bash
docker compose restart
```

### Voir l'état des services

```bash
docker compose ps
```

## Configuration

### Variables d'environnement

Créez un fichier `.env` à la racine du dossier de déploiement si nécessaire.
Voir `docs/ENV_CONFIG.md` pour la liste exhaustive. Variables principales :

- `MODEL_SIZE`, `DEVICE`, `COMPUTE_TYPE` — modèle et accélération Whisper
- `DEFAULT_MODEL` — modèle chargé au démarrage (`stt` ou `tts`)
- `SWAP_TIMEOUT_MINUTES` — minutes d'inactivité avant swap vers le modèle par défaut
- `TTS_MODEL` — modèle XTTS-v2
- `TTS_SPEAKER_DIR` — répertoire des voix de référence espeak (`/app/speakers`)
- `TTS_CUSTOM_SPEAKERS_DIR` — répertoire des voix personnalisées (`/app/voices_custom`, prioritaires sur espeak)
- `TTS_DEFAULT_SPEAKER` — voix TTS utilisée par défaut (ex. `fr_fr_denise`)
- `TTS_OUTPUT_DIR` — dossier de sortie des audios générés
- `COQUI_TOS_AGREED` — accepter la licence CPML (obligatoire en headless)
- `WHISPER_MODEL_DIR` — cache faster-whisper (persisté dans `/app/models/whisper`)
- `TTS_MODEL_DIR` — cache XTTS-v2 (persisté dans `/app/models/tts`)

### Voix personnalisées

Déposez vos fichiers WAV dans `voices/` (ex. `fr_fr_denise.wav` → voix `fr_fr_denise`).
Le compose monte `./voices` dans `/app/voices_custom` (variable `TTS_CUSTOM_SPEAKERS_DIR`).
**Ne montez PAS de volume sur `/app/speakers`** — l'image contient déjà la voix par défaut
générée pendant le build (`scripts/generate_default_voice.py`, espeak-ng).

### Modèles persistés (Whisper + XTTS-v2, ~5 Go)

Les modèles sont téléchargés au premier démarrage et **persistés dans `/app/models`**
via un volume hôte (défini dans `compose.yaml`) :

- `/app/models/whisper` — cache faster-whisper (`WHISPER_MODEL_DIR`)
- `/app/models/tts` — cache XTTS-v2 (`TTS_MODEL_DIR`)

Adaptez le chemin hôte dans `compose.yaml` (ex. `/mnt/Nvme_Apps/Faster_Whisper/Models:/app/models`).
En cas de changement de chemin hôte, les modèles seront retéléchargés.

### Ports

Les ports sont configurés dans `compose.yaml` ou `compose.template.yaml` à la racine du dossier de déploiement.

## Monitoring

Des scripts de monitoring sont disponibles dans `scripts/`:

- `monitor-gpu.sh` - Surveillance GPU
- `monitor-gpu-peak.sh` - Surveillance des pics GPU
- `monitor-transcription.sh` - Surveillance des transcriptions

Utilisation:
```bash
./scripts/monitor-gpu.sh
```

## Validation

Les tests sont inclus (`tests/`) ainsi que la configuration pytest (`pytest.ini`) :

```bash
pip install -r Docker/requirements.txt
pytest
```

## Dépannage

### Le conteneur ne démarre pas

1. Vérifiez les logs: `docker compose logs`
2. Vérifiez que les ports ne sont pas utilisés
3. Vérifiez la configuration dans `compose.yaml`

### Problème de mémoire

Ajustez les limites de mémoire dans `compose.yaml`.

## Support

Pour toute question, consultez la documentation dans `docs/`.
EOF

log_success "DEPLOY_README.md créé"

# Créer .gitignore
log_info "Création de .gitignore..."
cat > "${DEPLOY_PATH}/.gitignore" << 'EOF'
# Fichiers temporaires
*.tmp
*.temp
*.swp
*.swo
*~

# Logs
*.log
logs/

# Environnement
.env
.env.local
.env.*.local

# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
*.egg-info/
.installed.cfg
*.egg

# Docker
docker-compose.override.yml

# IDE
.vscode/
.idea/
*.sublime-workspace
*.sublime-project

# OS
.DS_Store
Thumbs.db
EOF

log_success ".gitignore créé"

# Résumé final
echo ""
echo "========================================"
log_success "EXPORT TERMINÉ AVEC SUCCÈS!"
echo "========================================"
echo ""
log_info "Dossier créé: ${DEPLOY_DIR}"
log_info "Emplacement: ${DEPLOY_PATH}"
echo ""
log_info "Statistiques:"
echo "  - Dossiers copiés: ${DIRS_COPIED}"
echo "  - Fichiers copiés: ${FILES_COPIED}"
echo ""
log_info "Contenu du dossier:"
ls -lh "${DEPLOY_PATH}" | tail -n +2
echo ""
log_info "Fichiers exportés (src/, tests/, docs/):"
find "${DEPLOY_PATH}/src" "${DEPLOY_PATH}/tests" "${DEPLOY_PATH}/docs" -type f 2>/dev/null | sed "s|${DEPLOY_PATH}/||" | sort
echo ""
log_info "Note: les modèles Whisper/XTTS ne sont PAS exportés (téléchargés au runtime)"
echo ""
log_info "Prochaines étapes:"
echo "  1. cd ${DEPLOY_DIR}"
echo "  2. Vérifiez la configuration dans compose.yaml (racine) et Docker/"
echo "  3. Exécutez: ./deploy.sh"
echo ""
log_success "Export prêt pour la production! 🚀"
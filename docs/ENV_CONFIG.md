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
| `REALTIME_HALF_DUPLEX` | `true` | Half-duplex strict anti-auto-écho : les trames micro OWUI sont ignorées pendant que l'assistant génère ou parle (GENERATING/SPEAKING) + fenêtre de vidage du backlog post-TTS. `false` = comportement historique (barge-in, non géré en V2). |
| `REALTIME_ECHO_GUARD_MS` | `1000` | Fenêtre (ms) de « vidage d'écho » : armée en **fin de tour** (deadline FIXE, jamais repoussée trame par trame — le client streame en continu, un report à chaque jet garderait le micro muet indéfiniment). Les trames bufferisées pendant le blocage LLM/TTS (écho du TTS joué chez l'utilisateur) sont jetées à leur lecture. `0` = pas de garde post-tour. |
| `REALTIME_MIN_LANGUAGE_PROB` | `0.5` | Probabilité de langue minimale pour accepter un transcript Whisper (filet anti-hallucination : écho = 0,17–0,38, vraie parole > 0,95). `0` = contrôle désactivé. |
| `REALTIME_TTS_VOICE` | `fr_fr_denise` | Voix XTTS utilisée pour la parole (nom du WAV dans `voices/` ou `TTS_SPEAKER_DIR`). |
| `REALTIME_TTS_LANGUAGE` | `fr` | Langue de synthèse passante à XTTS (ISO 639-1). |
| `REALTIME_TOOL_ACK` | *(non défini)* | Override statique **optionnel** de la phrase TTS prononcée avant l'attente de la réponse du chat OWUI. **Non défini (défaut)** = mode contextuel : la phrase est choisie heuristiquement selon le transcript utilisateur (`src/realtime/ack_phrases.py`, sans appel LLM — pools « recherche », « rapide » et « générique »). Définie **non vide** = phrase statique (ex. `je regarde`, rétrocompatibilité). Définie **vide** = ack désactivé. |
| `REALTIME_FILLER_ENABLED` | `true` | Phrase de remplissage TTS émise si l'attente du résultat OWUI dépasse `REALTIME_FILLER_DELAY_S` ( UNE SEULE FOIS par tool call, indépendant de l'ack — peut s'émettre même sans ack initial). `false` = filler désactivé. |
| `REALTIME_FILLER_DELAY_S` | `10.0` | Délai (secondes) d'attente du résultat OWUI avant émission du filler. `0` ou négatif = filler jamais émis. |
| `REALTIME_TOOL_RESULT_TIMEOUT_S` | `120` | Timeout d'attente du résultat OWUI (mode `pipeline`) : si aucun `function_call_output` correspondant au tool call en attente n'arrive dans ce délai, l'attente est abandonnée (`response.done` status `failed`, session débloquée). `0` = pas de timeout. |
| `REALTIME_MAX_TURNS` | `0` | Nombre maximum de tours par session (garde-fou). `0` = illimité. |
| `REALTIME_SESSION_TIMEOUT_S` | `300` | Timeout d'inactivité (secondes) : la session est fermée sans activité client. |
| `REALTIME_MODE` | `pipeline` | Mode d'orchestration : `pipeline` (V1, délégation OWUI) ou `direct` (V2, appel LLM Strata direct — OWUI hors de la boucle LLM). **FIGÉ au démarrage** (contrainte Strata : signature de requête constante). |
| `REALTIME_SAMPLE_RATE` | `24000` | Fréquence PCM imposée par OWUI (les deux sens). Ne pas changer. |
| `REALTIME_STT_SAMPLE_RATE` | `16000` | Fréquence d'entrée native de Whisper (resample 24k → 16k interne). Ne pas changer. |
| `REALTIME_MODEL_ID` | `stt-realtime` | Identifiant du Voice Model déclaré dans `/v1/models` et attendu par OWUI. |
| `REALTIME_PROTOCOL_DEBUG` | `false` | Mode diagnostic protocole : journalise chaque événement émis (`→`) et reçu (`←`) sur le WebSocket Realtime — type, ids (`item_id`, `response_id`, `output_index`, `content_index`), taille du payload en octets et prévisualisation tronquée à 32 caractères (le base64 audio complet n'est **jamais** journalisé). À activer pour les tests terrain (diagnostic du bug « un seul flux audio par ouverture de call »). |

Dépendances associées (ajoutées à `Docker/requirements.txt`) : `websockets`, `silero-vad`, `soxr`, `numpy`, `httpx` (mode direct).

### Mode direct V2 (`REALTIME_MODE=direct`) — LLM Strata hors OWUI

Le serveur appelle l'infra LLM (endpoint OpenAI-compatible) en streaming SSE et streame la réponse phrase par phrase vers OWUI (1er son visé ~1,5-2,5 s). OWUI redevient un simple micro/haut-parleur : ses outils (recherche web, RAG) ne s'appliquent plus sur ce canal — `web_search` est réimplémenté côté serveur (tableau ci-dessous).

Le Whisper sous-jacent est **partagé** avec le mode `pipeline` et la transcription batch via le singleton `MODEL_SIZE` (défaut `large-v3-turbo`) : aucun modèle Whisper additionnel n'est chargé en mode direct V2.

| Variable | Default | Description |
|----------|---------|-------------|
| `REALTIME_LLM_URL` | *(vide)* | Base URL de l'infra LLM Strata (ex. `http://strata:8000/v1`). **Requis si mode=direct** (sinon WARN au démarrage et erreur par tour). |
| `REALTIME_LLM_API_KEY` | *(vide)* | Clé API Strata (en-tête `Authorization: Bearer`). |
| `REALTIME_LLM_MODEL` | `qwen4` | Nom du modèle de chat. |
| `REALTIME_LLM_EXTRA_BODY` | `{}` | Objet JSON fusionné dans CHAQUE requête chat — ex. `{"chat_template_kwargs": {"enable_thinking": false}}` pour désactiver le raisonnement de Qwen4 (ou le champ `reasoning` de Strata). Les tokens de reasoning sont de toute façon **filtrés** côté serveur. |
| `REALTIME_LLM_SYSTEM_PROMPT` | *(prompt vocal intégré)* | Prompt système : réponses courtes, oral, sans markdown, annonce « je regarde » avant recherche. |
| `REALTIME_LLM_MAX_TOKENS` | `512` | `max_tokens` de sortie — **constant** sur tous les appels (signature Strata). |
| `REALTIME_LLM_TEMPERATURE` | `0.7` | Température — constante également. |
| `REALTIME_LLM_TIMEOUT_S` | `60` | Timeout HTTP par appel LLM. |
| `REALTIME_LLM_MAX_TOOL_ROUNDS` | `3` | Nombre maximum de relances LLM après un tool call (anti-boucle). |
| `REALTIME_HISTORY_MAX_TOKENS` | `2000` | Budget de contexte envoyé au LLM (tokens estimés, `len//4`). **FIGÉ** : l'historique ne dépasse jamais ce budget (fenêtre glissante, system prompt préservé). ⚠️ Changer cette valeur = reconfigurer Strata (le modèle n'est pas rechargé si le contexte change). |
| `REALTIME_TOOLS_ENABLED` | `false` | Active le function calling côté serveur (`web_search`). **FIGÉ au démarrage** : le champ `tools` de la requête ne varie jamais en cours de session (sinon changement de template → reload Strata). |
| `REALTIME_WEB_SEARCH_API` | `tavily` | Provider de recherche : `tavily`, `searxng` (auto-hébergé, utiliser `REALTIME_WEB_SEARCH_URL`) ou `brave`. |
| `REALTIME_WEB_SEARCH_API_KEY` | *(vide)* | Clé Tavily/Brave (inutile pour SearxNG). |
| `REALTIME_WEB_SEARCH_URL` | *(vide)* | URL de l'API (SearxNG : `http://searx:8080`). |
| `REALTIME_WEB_SEARCH_MAX_RESULTS` | `5` | Nombre de résultats. |
| `REALTIME_TOOL_TIMEOUT_S` | `5` | Timeout dur par exécution d'outil (l'erreur est retournée au LLM, qui en informe oralement). |
| `REALTIME_TOOL_MAX_RESULT_CHARS` | `2000` | Troncature du résultat d'outil réinjecté au LLM (protège le budget de contexte). |
| `REALTIME_SPLIT_MIN_CHARS` | `60` | Seuil de bufferisation du splitter (évite un TTS par mot). |
| `REALTIME_SPLIT_MAX_CHARS` | `240` | Plafond de phrase (découpage forcé aux espaces). |

**Ce qui est perdu vs mode `pipeline`** : RAG base de connaissances OWUI, sélection d'outils à l'interface, prompt/modèle OWUI (le prompt vocal est `REALTIME_LLM_SYSTEM_PROMPT`). En contrepartie : latence minimale et contexte maîtrisé.

### Basculer entre mode pipeline (OWUI) et direct (Strata)

Le mode est choisi par la variable `REALTIME_MODE` et **figé au démarrage** : toute bascule exige un redémarrage du container.

**La bascule = changer `REALTIME_MODE`, c'est tout.** Le compose (template et déployé) contient les variables des DEUX modes actives simultanément (aucune ligne à commenter/décommenter) : en mode `pipeline`, le bloc « Realtime LLM (mode direct) » est simplement ignoré, et inversement.

| Aspect | `pipeline` (V1) | `direct` (V2) |
|---|---|---|
| Orchestration | Relay tool call `generate_chat_completion` vers OWUI | Appel LLM Strata direct (SSE) |
| Mémoire / connaissances | Mémoire, RAG et tools custom OWUI | Pas de mémoire OWUI |
| Prompt système | Celui d'OWUI (modèle/prompt sélectionnés dans l'interface) | `REALTIME_LLM_SYSTEM_PROMPT` (prompt vocal intégré) |
| Recherche web | Outils OWUI (selon la configuration du chat) | `web_search` serveur (`REALTIME_WEB_SEARCH_API=searxng`…) |
| Latence | Relay supplémentaire (OWUI dans la boucle LLM) | Latence minimale |
| Variables du mode | **Aucune variable OWUI côté serveur** — c'est OWUI qui se connecte en WebSocket à ce serveur (auth = `API_KEY` du `.env`) | `REALTIME_LLM_URL`, `REALTIME_LLM_API_KEY`, `REALTIME_LLM_MODEL` (+ outils : `REALTIME_TOOLS_ENABLED`, `REALTIME_WEB_SEARCH_*`) — toutes déjà présentes et actives dans le compose |

Procédure de bascule (compose + Dockge) :

1. Modifier `REALTIME_MODE` dans la section `environment:` du compose (`pipeline` ↔ `direct`). **Rien d'autre à changer** — toutes les variables des deux modes sont déjà actives.
2. Redémarrer le service (Dockge → Restart, ou `docker compose up -d`). Le mode est relu au démarrage, jamais en cours de session.
3. Côté OWUI : rien à changer — la même connexion WebSocket `/v1/realtime?model=stt-realtime` sert aux deux modes.

> NB : `REALTIME_LLM_API_KEY` et `REALTIME_LLM_EXTRA_BODY` restent dans le `.env` (racine, gitignoré) : la clé peut contenir des caractères spéciaux et le body est du JSON avec guillemets — les deux sont plus propres en dotenv que dans la liste YAML `environment:`. Ils sont lus dans les deux modes, mais n'ont d'effet qu'en mode `direct`.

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
| `MODEL_SIZE` | `large-v3-turbo` | Whisper model size. Shared by batch transcription, realtime `/v1/realtime` V1 (pipeline) and V2 (direct). Default switched to `large-v3-turbo`: French WER is nearly equivalent to `large-v3` while latency is significantly reduced (decoder with fewer layers). Set `MODEL_SIZE=large-v3` to restore the previous model. |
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
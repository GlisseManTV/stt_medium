# Plan - Vocal Réactif Temps Réel (`/v1/realtime`) — v2

> **v2** : réécriture après lecture de la doc officielle OWUI
> (https://docs.openwebui.com/features/voice/realtime-voice).
> L'architecture OWUI Realtime n'est pas celle qu'on supposait : les outils
> d'OWUI sont **conservés** via la fonction `generate_chat_completion`.

## 🎯 Objectif

Faire de cette app le « Realtime provider » d'Open WebUI : un serveur compatible
API Realtime OpenAI qui écoute, transcrit, parle, et délègue les vraies
questions au modèle de chat d'OWUI (avec tous ses outils).

### Ce que dit la doc OWUI (faits établis)

- OWUI ouvre un WebSocket vers `<API Base URL>/realtime?model=<Voice Model>`
  côté serveur (le navigateur ne parle jamais au provider).
- Audio **24 kHz dans les deux sens** (browser ↔ OWUI ↔ provider).
- Auth : clé envoyée en **bearer token** (`Authorization: Bearer`). Un serveur
  local sans check de clé accepte n'importe quel placeholder.
- La base URL ne doit contenir **ni query string, ni user/password**.
- OWUI définit lui-même `format`, `transcription` et `turn_detection` dans la
  config audio de la session : le VAD serveur est **notre** responsabilité.
- Le prompt intégré d'OWUI ordonne au modèle vocal de traiter lui-même le
  small talk et de **déléguer toute vraie question via la fonction
  `generate_chat_completion`**. OWUI exécute cette fonction avec le modèle de
  chat sélectionné : system prompt, connaissances, **outils (recherche web...)**,
  filtres et historique s'appliquent.
- Début d'appel : le modèle vocal reçoit le texte visible des 100 derniers
  messages (~64 000 caractères).
- « Une fois que le modèle de chat a fini, sa réponse est renvoyée au modèle
  vocal, qui la prononce. » → **le résultat d'outil revient d'un bloc, pas en
  streaming** (contrainte clé, voir arbitrage plus bas).
- Champs OWUI obligatoires : Voice Model, Voice, Input Transcription Model.

### Budget latence

| Étape | Aujourd'hui (Standard) | V1 (pipeline OWUI-native) | V2 (Strata direct) |
|---|---|---|---|
| Fin de tour | 2000 ms | ~600 ms (notre VAD) | ~600 ms |
| STT | 1-2 s batch | ~400 ms turbo | ~400 ms |
| Réponse | LLM complet + TTS complet | génération chat complète (2-5 s) puis TTS 1re phrase | 1re phrase LLM streamé (~600 ms) + TTS |
| **1er son** | ~10-20 s | **~4-6 s** (+ « je regarde » à ~1,5 s) | **~1,5-2,5 s** |
| Outils OWUI | oui | **oui (conservés)** | non (à re-coder) |

---

## ⚖️ L'arbitrage central (à trancher avant de coder)

OWUI Realtime impose un aller-retour : notre serveur → `generate_chat_completion`
→ OWUI → modèle de chat (**complet**) → OWUI → notre serveur → TTS.

| | **V1 : pipeline pur OWUI-native** | **V2 : Strata direct** |
|---|---|---|
| Latence 1er son | ~4-6 s (réponse chat complète avant TTS) | ~1,5-2,5 s (phrase par phrase) |
| Outils OWUI (web search, RAG) | **conservés nativement** | à re-coder côté serveur |
| LLM sur notre serveur | **aucun** (zéro VRAM, zéro code LLM) | appel Strata streamé |
| Historique/connaissances | gérés par OWUI | à gérer nous-mêmes |
| Small talk | délégué aussi (aller-retour en plus) | local si petit LLM, sinon délégué |
| Complexité | faible | moyenne |

**Recommandation : V1 d'abord.** Zéro LLM sur le GPU 8 Go, les outils OWUI
survivent, et le « je regarde » du prompt intégré couvre l'attente. Si la
latence V1 agace en usage réel, V2 ajoute un chemin direct Strata en
streaming phrase par phrase (et on re-code alors les outils qui servent).
Les deux partagent le même squelette (protocole, VAD, STT, TTS), donc V2
est un ajout, pas une réécriture.

---

## 🏗️ Architecture V1

```
Navigateur (micro/haut-parleur, 24 kHz, AudioWorklet)
   │ WS /api/...
Open WebUI (serveur) ── WS client ──► notre app : /v1/realtime?model=stt-realtime
                                       Authorization: Bearer <API_KEY>
        ┌────────────────────────────┴────────────────────────────┐
        │  src/realtime/                                          │
        │  routes.py       endpoint WS + auth bearer              │
        │  protocol.py     événements Realtime (subset)           │
        │  session.py      machine à états + orchestration        │
        │  vad.py          Silero VAD (turn_detection serveur)    │
        │  audio_bridge.py resample 24k↔16k + file TTS → WS       │
        │  tools_relay.py  détecte tool_call generate_chat_       │
        │                  completion, renvoie le résultat OWUI    │
        └────────────────────────────┬────────────────────────────┘
                                     │ (c'est OWUI qui appelle le modèle
                                     │  de chat + ses outils, pas nous)
   Whisper turbo (STT)  +  XTTS-v2 (TTS 24 kHz natif)
```

**Notre serveur ne fait aucun appel LLM en V1.** Il est un pipeline audio
intelligent : VAD → STT → « est-ce que j'ai reçu un résultat de chat ? » → TTS.
Le choix small talk / question est fait **par OWUI via le Prompt Template**
(que nous contrôlons aussi : voir config plus bas).

### Machine à états

```
IDLE ─(session.update)─► LISTENING ─(VAD speech)─► CAPTURING
CAPTURING ─(silence 600ms)─► TRANSCRIBING (whisper, event transcription.completed)
TRANSCRIBING ─► GENERATING (on attend : soit un tool_call generate_chat_completion,
                            soit une réponse vocale directe du modèle)
GENERATING ─(résultat OWUI reçu)─► SPEAKING (TTS phrase par phrase → WS 24 kHz)
SPEAKING ─(file vide)─► LISTENING
```

Sous V1, « GENERATING » est principalement : envoyer le transcript à OWUI
(event), recevoir soit `response.output_item.added` avec un tool call, soit
rien de special ; puis recevoir le résultat du tool et le prononcer.

### Flux d'un tour type (question réelle)

1. Utilisateur parle → `speech_started` → OWUI affiche « écoute... »
2. Silence 600 ms → `speech_stopped` + `committed` → whisper →
   `conversation.item.input_audio_transcription.completed` (OWUI ajoute le
   message au chat)
3. Notre « modèle vocal » (règle fixe V1) : **toujours** émettre un
   `response.function_call_arguments.done` avec `generate_chat_completion`
   (args = transcript) + d'abord un court « je regarde » prononcé immédiatement
4. OWUI exécute le tool (modèle de chat + outils + RAG), renvoie le résultat
   via `conversation.item.create`
5. Nous splittons la réponse en phrases → XTTS phrase par phrase →
   `response.audio.delta` (PCM 24 kHz base64) → OWUI joue

---

## 🔌 Protocole Realtime - sous-ensemble

### Client → nous (d'après la doc + capture 2.0 pour valider)

| Événement | Traitement |
|---|---|
| `session.update` | Stocker audio input (format, turn_detection, transcription), instructions, tools. Répondre `session.updated` |
| `input_audio_buffer.append` | base64 → PCM16 **24 kHz** mono (resample 16 kHz pour whisper) |
| `input_audio_buffer.commit` / `clear` | Fin de tour forcée / annulation |
| `conversation.item.create` | Principalement : **résultat de `generate_chat_completion`** → en TTS. Aussi : contexte initial (100 derniers messages) |
| `response.create` | Déclencher un tour (rare en VAD serveur) |

### Nous → client

| Événement | Moment |
|---|---|
| `session.created` / `session.updated` | Ouverture / après session.update |
| `input_audio_buffer.speech_started` / `speech_stopped` | VAD |
| `input_audio_buffer.committed` | Buffer figé |
| `conversation.item.input_audio_transcription.completed` | Transcript whisper |
| `response.created`, `response.output_item.added` | Début de tour |
| `response.function_call_arguments.done` | Tool call `generate_chat_completion` (V1 : systématique pour les questions) |
| `response.audio_transcript.delta` / `.done` | Texte prononcé (OWUI l'affiche) |
| `response.audio.delta` / `.done` | Chunks PCM **24 kHz** base64 (~50-100 ms chacun) |
| `response.done` | Fin de tour |
| `error` | Erreurs (codes alignés sur les messages OWUI : auth refusée, endpoint introuvable) |

### Formats audio

- Entrée et sortie : **PCM 16 bits, 24 kHz, mono, base64** (exigence OWUI).
- Whisper : resample 24k → 16k (ffmpeg/soxr, déjà dans les deps via audio.py).
- XTTS : sort du 24 kHz natif, **aucun resample**. Piper (V2) : 22,05 kHz,
  resample requis.
- ⚠️ Étape 2.0 conservée : capturer le trafic réel pour valider les noms
  d'événements et le contenu exact de `session.update` (turn_detection,
  transcription) que TA version d'OWUI envoie.

---

## ⚙️ Configuration

| Variable | Défaut | Description |
|---|---|---|
| `REALTIME_ENABLED` | `false` | Active l'endpoint WebSocket |
| `REALTIME_STT_MODEL` | `large-v3-turbo` | Whisper (resample 24k→16k interne) |
| `REALTIME_VAD_SILENCE_MS` | `600` | Silence fin de tour (OWUI fixe turn_detection, on l'applique) |
| `REALTIME_VAD_THRESHOLD` | `0.5` | Sensibilité Silero |
| `REALTIME_TTS_VOICE` | `fr_fr_denise` | Voix XTTS (système speakers existant) |
| `REALTIME_TOOL_ACK` | `je regarde` | Phrase TTS immédiate avant d'attendre le chat |
| `REALTIME_MAX_TURNS` | `0` | Garde-fou tours/session |
| `REALTIME_SESSION_TIMEOUT_S` | `300` | Timeout inactivité |
| `REALTIME_MODE` | `pipeline` | `pipeline` (V1) / `direct` (V2, Strata) |
| `REALTIME_LLM_URL` / `_API_KEY` / `_MODEL` | — | V2 seulement |
| `REALTIME_LLM_EXTRA_BODY` | `{}` | V2 : `reasoning: none` Strata |
| `REALTIME_HISTORY_MAX_TOKENS` | `2000` | V2 seulement (contexte Strata figé) |

Dépendances : `silero-vad`, `httpx` (V2), `numpy`. Rien de lourd.

### Côté OWUI (Paramètres → Audio → Temps réel)

- Provider : OpenAI / compatible
- API Base URL : `http://192.168.0.100:9200/v1` (sans query string, OK)
- API Key : **notre `API_KEY`** (OWUI l'envoie en bearer, on valide)
- Voice Model : `stt-realtime` (à ajouter à `/v1/models` de l'app)
- Voice : `fr_fr_denise` (chaîne libre pour nous)
- Input Transcription Model : `whisper-1` (nom libre, on transcrit nous-mêmes)
- Prompt Template : **personnalisé** (voir ci-dessous) pour contrôler le
  comportement small talk / délégation en V1
- Input Parameters : ne pas toucher `format`, `transcription`,
  `turn_detection` (OWUI les pose lui-même)

### Prompt Template (notre levier de comportement)

Le prompt intégré d'OWUI fait déjà : small talk local + délégation via
`generate_chat_completion` + « I'll check ». En V1 sans LLM local, on
personnalise pour : **toujours déléguer** (pas de small talk local, sinon qui
répond ?), annoncer « je regarde », et prononcer la réponse du chat en la
raccourcissant pour l'oral si besoin. À itérer en 2.7.

---

## 🧩 Intégration avec l'existant

### ModelManager

- Session realtime active : **keep-both forcé** + verrou `realtime_lock`
  (suspend le timer swap, bloque l'éviction STT).
- Pas de LLM local en V1 : la VRAM realtime = whisper turbo (~1,5 Go) +
  XTTS (~2,5 Go). Confortable.

### Whisper / XTTS

- Whisper : wrapper existant + resample 24k→16k. Un seul modèle turbo pour
  batch et realtime (décision V1, révisable).
- XTTS : résolution speakers existante ; appel par phrase depuis la file.
  Sortie 24 kHz déjà native.

### Sécurité

- Auth WS : `Authorization: Bearer <clé>` comparée à `API_KEY` (OWUI l'envoie
  en header serveur à serveur, pas de CORS à gérer).
- Une session = un tour à la fois, timeouts durs par tâche.

---

## 🚀 V2 (option latence) : chemin Strata direct

Si V1 est trop lent en usage réel :

1. `REALTIME_MODE=direct` : notre serveur appelle Strata en streaming
   (httpx SSE), splitte phrase par phrase, TTS au fil de l'eau → 1er son
   ~1,5-2,5 s.
2. **Conséquence** : OWUI n'est plus dans la boucle LLM → ses outils
   (web search, RAG) ne se déclenchent plus. Il faut re-coder côté serveur :
   - `src/realtime/tools.py` : registre d'outils (web_search avec le même
     provider/clés qu'OWUI, timeout 5 s, troncature des résultats)
   - `src/realtime/context.py` : historique borné
3. **Contrainte Strata (rapport utilisateur)** : contexte figé, jamais de
   reload. Une seule taille (`REALTIME_HISTORY_MAX_TOKENS`), `max_tokens`
   constant, champ `tools` présent ou absent **pour toute la session** (c'est
   `REALTIME_MODE` qui fige, pas la conversation), résultats d'outils tronqués.
4. Tool ack « je regarde » conservé (latence recherche 1-2 s).

V2 = ~2-3 j de plus, à ne lancer que si la mesure V1 le justifie.

---

## 🧪 Tests

| Fichier | Couverture |
|---|---|
| `tests/test_realtime_protocol.py` | Sérialisation événements (allers-retours JSON) |
| `tests/test_realtime_vad.py` | VAD sur WAV test (silence/parole/silence), 24 kHz |
| `tests/test_realtime_session.py` | Machine à états : tour complet avec OWUI mocké (session.update, tool result) |
| `tests/test_realtime_tools_relay.py` | Tool call generate_chat_completion émis au bon moment, résultat TTS, ack « je regarde » |
| `tests/test_realtime_audio.py` | Resample 24k↔16k, chunks 50-100 ms, XTTS 24 kHz |
| `tests/test_realtime_ws.py` | Endpoint WS bout-en-bout, auth bearer, modèles mockés |
| V2 : `test_realtime_llm_client.py`, `test_realtime_tools.py`, `test_realtime_context.py` | SSE Strata, tools serveur, budget contexte |

---

## 📅 Ordre d'attaque

| Étape | Livrable | Estimation |
|---|---|---|
| 2.0 | Faux serveur WS : capturer le trafic réel OWUI (valider doc : événements, session.update, bearer, 24 kHz) | 0,5 j |
| 2.1 | `protocol.py` + `routes.py` (auth bearer, session.created/updated) | 0,5 j |
| 2.2 | `vad.py` + buffer 24 kHz + speech_started/stopped | 0,5 j |
| 2.3 | STT turbo + resample + event transcription.completed | 0,5 j |
| 2.4 | `tools_relay.py` : tool call systématique + ack + résultat OWUI → TTS | 1 j |
| 2.5 | File TTS + `audio_bridge.py` (split phrases, chunks 24 kHz) | 1 j |
| 2.6 | Assemblage `session.py`, ModelManager lock, tests | 1 j |
| 2.7 | Bout-en-bout OWUI, prompt template, réglages VAD/latence | 0,5-1 j |

**Total V1 : ~5 jours.** Barge-in (Phase 3) : ~1 j. V2 Strata direct : ~2-3 j.

---

## ⚠️ Risques & mitigations

| Risque | Mitigation |
|---|---|
| Doc OWUI ≠ comportement réel de notre version | Capture 2.0 systématique avant tout handler |
| Pas de streaming du résultat de chat (contrôle OWUI) | « je regarde » + mesure V1 ; V2 si insuffisant |
| Small talk : sans LLM local tout passe par le chat (lent pour « salut ») | Accepté V1 ; V2 petit LLM local ou Strata |
| Qwen4/reasoning qui fuit (V2) | `REALTIME_LLM_EXTRA_BODY`, filtrage tokens reasoning |
| VRAM turbo + XTTS | 4 Go, marge confortable ; monitor existant |
| Écho (la voix rejouée par le micro) | OWUI/navigateur gèrent l'écho côté browser normalement ; à vérifier en 2.7 |
| Reverse proxy OWUI : WS sous `/api/` | Déjà supporté par conf Nginx OWUI ; sans proxy, rien à faire |

---

## ✅ Critères d'acceptance

- [ ] Conversation OWUI ↔ app en mode Temps réel fonctionnelle
- [ ] 1er son < 6 s en V1, avec « je regarde » émis < 2 s
- [ ] Un tool OWUI (ex. recherche web) se déclenche via une question vocale
- [ ] VAD : fin de tour détectée en ~600 ms
- [ ] Aucune régression sur les endpoints batch (tests existants verts)
- [ ] VRAM pic < 6 Go pendant une session
- [ ] Télémétrie par tour : `t_speech_end → t_transcript → t_tool_result → t_first_audio`
- [ ] Barge-in : l'utilisateur peut couper la lecture (Phase 3)
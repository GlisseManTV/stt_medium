"""Realtime Voice provider — endpoint WebSocket compatible OpenAI Realtime API.

Package isolé ajouté au projet STT/TTS : le serveur agit comme « Realtime
provider » d'Open WebUI. Deux modes d'orchestration (``REALTIME_MODE``) :

**pipeline (V1)** — délégation à OWUI :

    VAD Silero (serveur) → Whisper partagé (resample 24k→16k)
    → tool call ``generate_chat_completion`` (OWUI exécute chat + outils)
    → résultat OWUI découpé en phrases → XTTS partagé → PCM 24 kHz base64.

**direct (V2)** — LLM Strata hors OWUI (``src.realtime.direct_mode``) :

    VAD → Whisper → StrataLLMClient (SSE streaming, reasoning filtré)
    → SentenceSplitter → XTTS phrase par phrase (1er son ~1,5-2,5 s)
    → tools (web_search) exécutés côté serveur, historique borné
      (``BoundedHistory``, contrainte Strata : signature de contexte figée).

Les modèles sont TOUJOURS partagés via le ``ModelManager`` existant — aucun
modèle n'est instancié dans ce package. L'endpoint n'est monté que si
``REALTIME_ENABLED=true`` (voir :mod:`src.realtime.config`).
"""

"""Realtime Voice provider — endpoint WebSocket compatible OpenAI Realtime API.

Package isolé ajouté au projet STT/TTS : le serveur agit comme « Realtime
provider » d'Open WebUI (pipeline audio V1) :

    VAD Silero (serveur) → Whisper partagé (resample 24k→16k)
    → tool call ``generate_chat_completion`` (délégation à OWUI)
    → résultat OWUI découpé en phrases → XTTS partagé → PCM 24 kHz base64.

Les modèles sont TOUJOURS partagés via le ``ModelManager`` existant — aucun
modèle n'est instancié dans ce package. L'endpoint n'est monté que si
``REALTIME_ENABLED=true`` (voir :mod:`src.realtime.config`).
"""

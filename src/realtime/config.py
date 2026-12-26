"""Configuration du provider Realtime Voice (variables d'env REALTIME_*).

Même style que :mod:`src.stt.config` : dataclass lue au chargement du module,
instance singleton ``realtime_config``. Le endpoint WebSocket n'est monté que
si ``enabled`` est vrai (``REALTIME_ENABLED=true``) — comportement par défaut
``false`` : zéro régression sur l'app existante.
"""

import os
from dataclasses import dataclass


def _env_bool(name: str, default: str = "false") -> bool:
    """Interprète une variable d'env booléenne ("true"/"1"/"yes" → True)."""
    return os.getenv(name, default).strip().lower() in ("true", "1", "yes")


@dataclass
class RealtimeConfig:
    """Configuration Realtime lue depuis les variables d'environnement."""

    # Activation de l'endpoint WS /v1/realtime (désactivé par défaut).
    enabled: bool = _env_bool("REALTIME_ENABLED", "false")

    # Silence (ms) constaté par le VAD serveur pour clôturer un tour.
    vad_silence_ms: int = int(os.getenv("REALTIME_VAD_SILENCE_MS", "600"))
    # Sensibilité du VAD Silero (probabilité de parole).
    vad_threshold: float = float(os.getenv("REALTIME_VAD_THRESHOLD", "0.5"))

    # Voix XTTS utilisée pour la parole (nom de WAV dans voices/ ou speaker_dir).
    tts_voice: str = os.getenv("REALTIME_TTS_VOICE", "fr_fr_denise")
    # Langue de synthèse passante à XTTS.
    tts_language: str = os.getenv("REALTIME_TTS_LANGUAGE", "fr")
    # Phrase TTS prononcée immédiatement ("je regarde") avant l'attente du chat.
    tool_ack: str = os.getenv("REALTIME_TOOL_ACK", "je regarde")

    # Garde-fous de session.
    max_turns: int = int(os.getenv("REALTIME_MAX_TURNS", "0"))  # 0 = illimité
    session_timeout_s: int = int(os.getenv("REALTIME_SESSION_TIMEOUT_S", "300"))

    # Mode d'orchestration : "pipeline" (V1, délégation OWUI) — "direct" (V2)
    # n'est pas encore implémenté.
    mode: str = os.getenv("REALTIME_MODE", "pipeline")

    # Fréquence d'échantillonnage PCM imposée par OWUI (les deux sens).
    sample_rate: int = int(os.getenv("REALTIME_SAMPLE_RATE", "24000"))
    # Fréquence d'entrée native de Whisper (resample 24k → 16k interne).
    stt_sample_rate: int = int(os.getenv("REALTIME_STT_SAMPLE_RATE", "16000"))

    # Modèle déclaré pour l'endpoint (Voice Model côté OWUI).
    realtime_model_id: str = os.getenv("REALTIME_MODEL_ID", "stt-realtime")


realtime_config = RealtimeConfig()

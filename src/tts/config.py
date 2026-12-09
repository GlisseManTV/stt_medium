"""TTS configuration loaded from environment variables."""

import os
from dataclasses import dataclass


@dataclass
class TTSConfig:
    """TTS configuration loaded from environment variables."""

    model_name: str = os.getenv(
        "TTS_MODEL",
        "tts_models/multilingual/multi-dataset/xtts_v2"
    )
    speaker_dir: str = os.getenv("TTS_SPEAKER_DIR", "/app/speakers")
    # Répertoire des voix personnalisées (monté depuis ./voices/ sur l'hôte,
    # cf. Docker/compose.yaml). Prioritaire sur speaker_dir : si un même nom
    # de voix existe dans les deux répertoires, la voix custom gagne.
    custom_speaker_dir: str = os.getenv("TTS_CUSTOM_SPEAKERS_DIR", "/app/voices_custom")
    # Voix de référence par défaut (WAV mono) utilisée quand aucune voix
    # n'est fournie dans la requête. Générée pendant le build Docker via
    # espeak-ng (cf. Docker/dockerfile). Doit exister sur le disque.
    default_speaker: str = os.getenv("TTS_DEFAULT_SPEAKER", "/app/speakers/default_fr.wav")
    output_dir: str = os.getenv("TTS_OUTPUT_DIR", "/output/TTS_output")
    device: str = os.getenv("DEVICE", "cuda")
    default_language: str = os.getenv("TTS_DEFAULT_LANGUAGE", "fr")
    default_speed: float = float(os.getenv("TTS_DEFAULT_SPEED", "1.0"))
    model_dir: str = os.getenv("TTS_MODEL_DIR", "/app/models/tts")


# Set TTS_HOME (coqui-tts model storage) BEFORE any TTS import, so that
# models are downloaded to a deterministic, volume-backed directory instead
# of the default ~/.local/share/tts. This module must be imported before
# `from TTS.api import TTS` (the lazy import in engine.load() satisfies this).
os.environ.setdefault("TTS_HOME", os.getenv("TTS_MODEL_DIR", "/app/models/tts"))

# Accept the CPML non-commercial license non-interactively (idiap fork of coqui-tts).
# The fork checks this env var in TTS/utils/manage.py::tos_agreed() to skip the
# interactive "You must confirm..." prompt, which otherwise raises EOFError when
# stdin is unavailable (headless container). Set to "1" by default; can be
# overridden via the COQUI_TOS_AGREED environment variable if needed.
os.environ.setdefault("COQUI_TOS_AGREED", os.getenv("COQUI_TOS_AGREED", "1"))


config = TTSConfig()
"""Centralized configuration for the STT project."""
import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class STTConfig:
    """STT configuration loaded from environment variables."""

    model_size: str = os.getenv("MODEL_SIZE", "large-v3-turbo")
    device: str = os.getenv("DEVICE", "cuda")
    compute_type: str = os.getenv("COMPUTE_TYPE", "float16")
    compute_type_fallback: str = os.getenv("COMPUTE_TYPE_FALLBACK", "int8")
    output_dir: str = os.getenv("OUTPUT_DIR", "/rootPath/STT_Output")
    batch_size: Optional[int] = int(os.getenv("BATCH_SIZE")) if os.getenv("BATCH_SIZE") else None
    chunk_duration: int = int(os.getenv("CHUNK_DURATION", 300))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", 2))
    fallback_to_cpu: bool = os.getenv("FALLBACK_TO_CPU", "true").lower() == "true"
    max_retries: int = int(os.getenv("MAX_RETRIES", 3))
    api_key: str = os.getenv("API_KEY", "")
    upload_timeout_seconds: int = int(os.getenv("UPLOAD_TIMEOUT_SECONDS", 3600))
    
    # Model manager settings
    default_model: str = os.getenv("DEFAULT_MODEL", "stt")
    swap_timeout_minutes: int = int(os.getenv("SWAP_TIMEOUT_MINUTES", 30))
    # true = charge STT+TTS simultanément (nécessite ~5 Go VRAM libre),
    # false = swap dynamique (un seul modèle chargé à la fois)
    keep_both_models: bool = os.getenv("KEEP_BOTH_MODELS", "false").strip().lower() == "true"
    # Marge VRAM (Go) devant rester libre après le chargement des deux modèles.
    # Défaut sûr : 1.0. Réduire pour tester (ex. 0.3 ou 0.1), mais risque d'OOM.
    keep_both_vram_margin_gb: float = float(os.getenv("KEEP_BOTH_VRAM_MARGIN_GB", "1.0"))
    # Éviction OOM : si une requête oom malgré le chunking, décharger l'autre
    # modèle pour libérer la VRAM puis réessayer la requête une seule fois.
    # Activé par défaut, sans effet en mode swap (un seul modèle chargé).
    oom_eviction: bool = os.getenv("OOM_EVICTION", "true").strip().lower() == "true"
    
    # TTS settings
    tts_model: str = os.getenv("TTS_MODEL", "tts_models/multilingual/multi-dataset/xtts_v2")
    tts_speaker_dir: str = os.getenv("TTS_SPEAKER_DIR", "/app/speakers")
    tts_output_dir: str = os.getenv("TTS_OUTPUT_DIR", "/output/TTS_output")

    # Model storage (persisted via Docker volume)
    whisper_model_dir: str = os.getenv("WHISPER_MODEL_DIR", "/app/models/whisper")
    tts_model_dir: str = os.getenv("TTS_MODEL_DIR", "/app/models/tts")


config = STTConfig()

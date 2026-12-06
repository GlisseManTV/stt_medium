"""Configuration centralisée du projet STT."""
import os
from dataclasses import dataclass
from typing import Optional


@dataclass
class STTConfig:
    """Configuration STT chargée depuis les variables d'environnement."""

    model_size: str = os.getenv("MODEL_SIZE", "large-v3")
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


config = STTConfig()

"""Modèles Pydantic pour l'API STT."""

from typing import List, Optional

from pydantic import BaseModel, Field


class Segment(BaseModel):
    """Segment de transcription avec timestamps."""

    start: float = Field(..., description="Début du segment en secondes")
    end: float = Field(..., description="Fin du segment en secondes")
    text: str = Field(..., description="Texte du segment")


class TranscriptionResponse(BaseModel):
    """Réponse de la route /audio/transcriptions."""

    text: str = Field(..., description="Texte transcrit complet")
    language: str = Field(..., description="Langue détectée (ISO 639-1)")
    duration: float = Field(..., description="Durée de l'audio en secondes")
    processing_time: float = Field(..., description="Temps de traitement en secondes")
    gpu_peak_memory_mb: float = Field(..., description="Pic d'utilisation mémoire GPU en MB")
    gpu_peak_timestamp: Optional[str] = Field(
        None, description="Horodatage du pic mémoire GPU (HH:MM:SS.mmm)"
    )
    segments: List[Segment] = Field(
        default_factory=list, description="Segments de transcription avec timestamps"
    )

    class Config:
        json_schema_extra = {
            "example": {
                "text": "Bonjour le monde.",
                "language": "fr",
                "duration": 12.34,
                "processing_time": 3.21,
                "gpu_peak_memory_mb": 1024.56,
                "gpu_peak_timestamp": "14:32:01.234",
                "segments": [
                    {"start": 0.0, "end": 2.5, "text": "Bonjour"},
                    {"start": 2.5, "end": 5.0, "text": "le monde."},
                ],
            }
        }


class ErrorResponse(BaseModel):
    """Réponse d'erreur standardisée."""

    detail: str = Field(..., description="Description de l'erreur")


# ============================================================================
# TTS Schemas
# ============================================================================


class TTSSynthesizeRequest(BaseModel):
    """Requête de synthèse vocale TTS."""

    text: str = Field(..., min_length=1, max_length=5000, description="Texte à synthétiser")
    language: str = Field(default="fr", description="Code langue (ISO 639-1)")
    speaker_wav: Optional[str] = Field(None, description="Chemin vers fichier WAV de référence du locuteur")
    speed: float = Field(default=1.0, ge=0.5, le=2.0, description="Vitesse de lecture")

    class Config:
        json_schema_extra = {
            "example": {
                "text": "Bonjour le monde.",
                "language": "fr",
                "speaker_wav": None,
                "speed": 1.0,
            }
        }


class TTSSynthesizeResponse(BaseModel):
    """Réponse de la route /tts/synthesize."""

    audio_path: str = Field(..., description="Chemin du fichier audio généré")
    duration: float = Field(..., description="Durée de l'audio en secondes")
    processing_time: float = Field(..., description="Temps de traitement en secondes")
    gpu_peak_memory_mb: float = Field(..., description="Pic d'utilisation mémoire GPU en MB")

    class Config:
        json_schema_extra = {
            "example": {
                "audio_path": "/output/TTS_output/tts_250101_120000.wav",
                "duration": 3.45,
                "processing_time": 1.23,
                "gpu_peak_memory_mb": 1024.56,
            }
        }


class OpenAISpeechRequest(BaseModel):
    """Requête de synthèse vocale au format OpenAI TTS API.

    Utilisée par l'endpoint /v1/audio/speech (compatible OpenAI).
    """

    model: str = Field(default="tts-1", description="Nom du modèle (compatibilité OpenAI, ignoré)")
    input: str = Field(..., min_length=1, max_length=4096, description="Texte à synthétiser")
    voice: str = Field(
        default="default",
        description=(
            "Nom de voix ou chemin WAV de référence. Un nom 'mon_voice' est "
            "résolu vers <TTS_CUSTOM_SPEAKERS_DIR>/mon_voice.wav puis "
            "<TTS_SPEAKER_DIR>/mon_voice.wav (voir GET /v1/audio/voices "
            "pour la liste des voix découvertes). Tout nom inconnu (y compris "
            "les voix OpenAI standard alloy, echo, ... non déposées sur "
            "disque) renvoie une erreur 400 listant les voix disponibles."
        ),
    )
    response_format: str = Field(default="mp3", description="Format audio: mp3|opus|aac|flac|wav|pcm")
    speed: float = Field(default=1.0, ge=0.25, le=4.0, description="Vitesse de lecture")

    class Config:
        json_schema_extra = {
            "example": {
                "model": "tts-1",
                "input": "Bonjour le monde.",
                "voice": "alloy",
                "response_format": "mp3",
                "speed": 1.0,
            }
        }


class ModelStatus(BaseModel):
    """Statut d'un modèle."""

    name: str = Field(..., description="Nom du modèle")
    type: str = Field(..., description="Type de modèle ('stt' ou 'tts')")
    loaded: bool = Field(..., description="Le modèle est-il chargé en mémoire ?")
    vram_usage_mb: Optional[float] = Field(None, description="Utilisation VRAM en MB")


class SystemStatus(BaseModel):
    """Statut complet du système."""

    current_model: Optional[ModelStatus] = Field(None, description="Modèle actuellement chargé")
    available_models: list[ModelStatus] = Field(default_factory=list, description="Modèles disponibles")
    gpu_memory_total_mb: float = Field(..., description="Mémoire GPU totale en MB")
    gpu_memory_used_mb: float = Field(..., description="Mémoire GPU utilisée en MB")
    is_swapping: bool = Field(..., description="Un swap de modèle est-il en cours ?")
    queue_length: int = Field(..., description="Nombre de requêtes en attente")
    keep_both: bool = Field(
        default=False,
        description="Mode keep-both actif : les deux modèles (STT+TTS) restent chargés simultanément",
    )
    loaded_models: list[str] = Field(
        default_factory=list,
        description="Liste des modèles chargés en mémoire (ex. ['stt', 'tts'] en mode keep-both)",
    )
    oom_eviction: bool = Field(
        default=False,
        description="Éviction OOM active : en cas d'OOM CUDA, l'autre modèle est déchargé puis la requête est réessayée une fois",
    )
    evicted_models: list[str] = Field(
        default_factory=list,
        description="Modèles déchargés après un OOM et en attente de rechargement (vide si les deux sont chargés)",
    )

    class Config:
        json_schema_extra = {
            "example": {
                "current_model": {
                    "name": "whisper-large-v3",
                    "type": "stt",
                    "loaded": True,
                    "vram_usage_mb": 2048.0,
                },
                "available_models": [],
                "gpu_memory_total_mb": 4096.0,
                "gpu_memory_used_mb": 2048.0,
                "is_swapping": False,
                "queue_length": 0,
            }
        }


class ModelInfo(BaseModel):
    """Informations sur un modèle disponible."""

    id: str = Field(..., description="Identifiant unique du modèle")
    type: str = Field(..., description="Type de modèle ('stt' ou 'tts')")
    name: str = Field(..., description="Nom du modèle")
    languages: list[str] = Field(default_factory=list, description="Langues supportées")
    vram_requirement_mb: float = Field(..., description="Mémoire VRAM requise en MB")

    class Config:
        json_schema_extra = {
            "example": {
                "id": "whisper-large-v3",
                "type": "stt",
                "name": "Whisper Large v3",
                "languages": ["fr", "en", "es", "de", "it", "pt"],
                "vram_requirement_mb": 2048.0,
            }
        }
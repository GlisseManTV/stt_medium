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
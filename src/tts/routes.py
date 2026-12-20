"""FastAPI routes for TTS endpoints."""

import os
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import FileResponse

from src.core.model_manager import ModelManager, ModelType
from src.stt.api.schemas import TTSSynthesizeRequest
from .config import config
from .engine import SpeakerResolutionError, TTSEngine, resolve_speaker

router = APIRouter(prefix="/tts", tags=["TTS"])


async def verify_api_key(request: Request):
    """Verify the API key from X-API-Key or Authorization Bearer."""
    from src.stt.config import config as stt_config
    import hmac

    if not stt_config.api_key:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="API key not configured",
        )

    api_key = request.headers.get("x-api-key")
    if api_key:
        if hmac.compare_digest(api_key, stt_config.api_key):
            return api_key
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key"
        )

    auth_header = request.headers.get("authorization")
    if auth_header and auth_header.startswith("Bearer "):
        bearer_token = auth_header[7:]
        if hmac.compare_digest(bearer_token, stt_config.api_key):
            return bearer_token
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key"
        )

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Missing API key (X-API-Key or Authorization: Bearer)",
    )


def get_model_manager(request: Request) -> ModelManager:
    """Get the ModelManager from app state."""
    model_manager = getattr(request.app.state, "model_manager", None)
    if model_manager is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="ModelManager not initialized"
        )
    return model_manager


@router.post(
    "/synthesize",
    summary="Synthesize speech from text",
    dependencies=[Depends(verify_api_key)],
)
async def synthesize(
    tts_request: TTSSynthesizeRequest,
    request: Request = None,
):
    """
    Synthesize text to speech using XTTS-v2.

    Args:
        tts_request: Requête de synthèse (text 1-5000 caractères,
            language défaut "fr", speaker_wav optionnel, speed 0.5-2.0)

    Returns:
        Audio file path and metadata
    """
    text = tts_request.text
    language = tts_request.language
    speaker_wav = tts_request.speaker_wav
    speed = tts_request.speed

    if not text or len(text.strip()) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Text cannot be empty"
        )

    if len(text) > 5000:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Text exceeds 5000 characters"
        )

    engine = TTSEngine()
    supported_languages = engine.supported_languages
    if language not in supported_languages:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported language: {language}. Supported: {supported_languages}"
        )

    if not (0.5 <= speed <= 2.0):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Speed must be between 0.5 and 2.0"
        )

    # Résolution de la voix : speaker_wav explicite prioritaire (clonage
    # vocal inchangé), sinon nom de voix (custom puis espeak) ou voix par
    # défaut si aucune voix n'est fournie. Tout nom inconnu (y compris les
    # voix OpenAI standard non déposées sur disque) renvoie une erreur 400
    # actionnable listant les voix disponibles.
    try:
        resolved_speaker = resolve_speaker(speaker_wav)
    except SpeakerResolutionError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )

    model_manager = get_model_manager(request)

    async def _synthesize(model: TTSEngine):
        return await model.synthesize(
            text=text,
            language=language,
            speaker_wav=resolved_speaker,
            speed=speed,
        )

    try:
        # evict_on_oom: en cas d'OOM CUDA, le manager décharge STT pour libérer
        # la VRAM puis réessaie la synthèse une seule fois.
        result = await model_manager.process_request(
            ModelType.TTS, _synthesize, evict_on_oom=True
        )

        return {
            "audio_path": result["audio_path"],
            "duration": result["duration"],
            "processing_time": result["processing_time"],
            "gpu_peak_memory_mb": result["gpu_peak_memory_mb"],
        }

    except SpeakerResolutionError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Synthesis failed: {str(e)}"
        )


@router.get(
    "/languages",
    summary="List supported languages",
    dependencies=[Depends(verify_api_key)],
)
async def get_languages():
    """
    Get list of languages supported by XTTS-v2.

    Returns:
        List of language codes
    """
    supported = TTSEngine().supported_languages
    return {
        "languages": supported,
        "count": len(supported),
    }
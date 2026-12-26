"""FastAPI routes for the STT API."""

import asyncio
import hmac
import logging
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Optional

from fastapi import APIRouter, Body, Depends, File, Form, HTTPException, Request, UploadFile, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from fastapi.exceptions import ResponseValidationError
from faster_whisper import WhisperModel

from ..config import config
from ..core.chunking import AudioChunker
from ..core.memory import GPUMemoryMonitor, clear_gpu_memory
from ..core.transcription import TranscriptionService
from ..utils.audio import get_audio_duration
from .schemas import (
    TranscriptionResponse,
    Segment,
    OpenAISpeechRequest,
    TTSSynthesizeRequest,
    TTSSynthesizeResponse,
    ModelStatus,
    SystemStatus,
    ModelInfo,
)

router = APIRouter()

VERSION_FILE = Path(__file__).resolve().parent.parent.parent.parent / "VERSION"


def get_version() -> str:
    """Reads the version from the VERSION file at the root."""
    try:
        return VERSION_FILE.read_text().strip()
    except Exception:
        return "unknown"


def openai_error(message: str, error_type: str = "invalid_request_error", code: int = 400) -> JSONResponse:
    """Construit une réponse d'erreur au format OpenAI.

    Format : ``{"error": {"message": ..., "type": ..., "code": ...}}`` —
    utilisée par les endpoints ``/v1/*`` pour les erreurs client, à la place du
    corps par défaut FastAPI ``{"detail": ...}``.
    """
    return JSONResponse(
        status_code=code,
        content={"error": {"message": message, "type": error_type, "code": code}},
    )


# Number of bytes read for magic bytes validation (negligible cost)
_MAGIC_BYTES_SAMPLE_SIZE = 64
# Chunk size for upload streaming (bounded RAM)
_UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 Mo

# Formats de réponse acceptés par les endpoints STT (OpenAI response_format)
_STT_RESPONSE_FORMATS = ("json", "text", "verbose_json", "srt", "vtt")

# Nombre maximum de segments SRT/VTT (sécurité mémoire)
_MAX_SRT_VTT_SEGMENTS = 2000


def _seconds_to_srt_timestamp(seconds: float) -> str:
    """Convertit des secondes en timestamp SRT ``HH:MM:SS,mmm``."""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds - int(seconds)) * 1000))
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def _seconds_to_vtt_timestamp(seconds: float) -> str:
    """Convertit des secondes en timestamp WebVTT ``HH:MM:SS.mmm``."""
    return _seconds_to_srt_timestamp(seconds).replace(",", ".")


def _build_srt(segments_list, text: str) -> str:
    """Construit une chaîne SRT à partir des segments de transcription."""
    lines = []
    for index, segment in enumerate(segments_list, start=1):
        lines.append(str(index))
        lines.append(
            f"{_seconds_to_srt_timestamp(segment.start)} --> "
            f"{_seconds_to_srt_timestamp(segment.end)}"
        )
        lines.append(segment.text.strip())
        lines.append("")
        if index >= _MAX_SRT_VTT_SEGMENTS:
            break
    return "\n".join(lines)


def _build_vtt(segments_list, text: str) -> str:
    """Construit une chaîne WebVTT à partir des segments de transcription."""
    lines = ["WEBVTT", ""]
    for index, segment in enumerate(segments_list, start=1):
        lines.append(str(index))
        lines.append(
            f"{_seconds_to_vtt_timestamp(segment.start)} --> "
            f"{_seconds_to_vtt_timestamp(segment.end)}"
        )
        lines.append(segment.text.strip())
        lines.append("")
        if index >= _MAX_SRT_VTT_SEGMENTS:
            break
    return "\n".join(lines)


def _is_supported_audio_format(path: str) -> bool:
    """Verifies the binary signature (magic bytes) of the first bytes of the file.

    Only reads the first bytes of the file (never the entire file).
    """
    with open(path, "rb") as f:
        header = f.read(_MAGIC_BYTES_SAMPLE_SIZE)

    if len(header) < 4:
        return False

    # WAV : RIFF....WAVE
    if header[:4] == b"RIFF" and header[8:12] == b"WAVE":
        return True
    # MP3 : ID3 tag ou trame d'en-tête MPEG (FF FB / FF F3 / FF F2 / FF FA / FF F1)
    if header[:3] == b"ID3":
        return True
    if header[0] == 0xFF and (header[1] & 0xE0) in (0xE0, 0xF0, 0xF2):
        return True
    # FLAC : fLaC
    if header[:4] == b"fLaC":
        return True
    # OGG : OggS
    if header[:4] == b"OggS":
        return True
    # M4A/MP4 : ....ftyp
    if header[4:8] == b"ftyp":
        return True
    # WMA/ASF : 30 26 B2 75 8E 66 CF 11
    if header[:4] == b"\x30\x26\xb2\x75":
        return True
    # AIFF : FORM....AIF/F (AIFF/AIFF-C)
    if header[:4] == b"FORM" and header[8:12] in (b"AIF ", b"AIFC"):
        return True

    return False


async def verify_api_key(request: Request):
    """Verifies the API key from X-API-Key or Authorization Bearer."""
    # Safeguard: an empty key would disable all verification
    if not config.api_key:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="API key not configured",
        )

    # Try X-API-Key first
    api_key = request.headers.get("x-api-key")
    if api_key:
        if hmac.compare_digest(api_key, config.api_key):
            return api_key
        else:
            print(f"[ERROR] API key mismatch!")
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid API key"
            )
    
    # Then try Authorization: Bearer
    auth_header = request.headers.get("authorization")
    if auth_header and auth_header.startswith("Bearer "):
        bearer_token = auth_header[7:]  # Remove "Bearer "
        if hmac.compare_digest(bearer_token, config.api_key):
            return bearer_token
        else:
            print(f"[ERROR] Bearer token mismatch!")
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid API key"
            )
    
    # No authentication header found
    print(f"[ERROR] Missing API key (X-API-Key or Authorization: Bearer)")
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Missing API key (X-API-Key or Authorization: Bearer)",
    )

# Lazy-loaded model singleton (loaded on first request or via main.py)
_model: Optional[WhisperModel] = None
_service: Optional[TranscriptionService] = None

# Logger for the STT load actions (root level configured to INFO in src.stt.main)
_logger = logging.getLogger(__name__)


def get_model() -> WhisperModel:
    """Return the cached Whisper model, loading it on first use."""
    global _model
    if _model is None:
        start = perf_counter()
        try:
            _model = WhisperModel(
                config.model_size,
                device=config.device,
                compute_type=config.compute_type,
                download_root=config.whisper_model_dir,
            )
            elapsed = perf_counter() - start
            _logger.info(
                "[STT] Whisper chargé: model_size=%s, compute_type=%s, device=%s (%.1fs)",
                config.model_size,
                config.compute_type,
                config.device,
                elapsed,
            )
        except Exception as e:
            _logger.error("[STT] Échec du chargement GPU: %s", e)
            if config.device == "cuda" and config.fallback_to_cpu:
                # Explicit (loud) fallback — previously this silently switched to
                # CPU int8, making the model appear "loaded" with a degraded VRAM
                # footprint (~1.2 Go instead of ~2 Go) while actually running on CPU.
                _logger.warning(
                    "[STT] FALLBACK CPU int8 demandé (FALLBACK_TO_CPU=true) — "
                    "le modèle ne sera PAS en VRAM GPU"
                )
                try:
                    _model = WhisperModel(
                        config.model_size,
                        device="cpu",
                        compute_type="int8",
                        download_root=config.whisper_model_dir,
                    )
                    elapsed = perf_counter() - start
                    _logger.warning(
                        "[STT] Whisper chargé sur CPU int8 en %.1fs — VRAM GPU non utilisée",
                        elapsed,
                    )
                except Exception as e2:
                    _logger.error("[STT] Échec du fallback CPU: %s", e2)
                    raise
            else:
                raise
    return _model


def get_transcription_service(chunk_size_manager=None) -> TranscriptionService:
    """Return the cached TranscriptionService, creating it on first use.

    Args:
        chunk_size_manager: optional ChunkSizeManager shared with the
            AudioChunker so OOM chunk-size reduction is wired to the service
            retry loop (previously always None — dead code path).
    """
    global _service
    if _service is None:
        _service = TranscriptionService(get_model(), chunk_size_manager=chunk_size_manager)
    return _service


def make_evict_callback(model_manager, model_type):
    """Return a SYNCHRONOUS OOM eviction callback for the chunker cascade.

    Unlike the previous fire-and-forget version (which used asyncio
    ``run_coroutine_threadsafe`` on a potentially *blocked* event loop —
    the loop is blocked by ``run_in_executor`` waiting for the chunker to
    finish, so the scheduled coroutine never runs), this callback directly
    unloads the OTHER model from the worker thread, **blocking until VRAM
    is freed**.  This guarantees the chunker retry executes on a clean
    CUDA context.

    The model to evict is determined at **creation** time from the
    *model_type* argument (the model currently in use for the request),
    so there is no dependence on the mutable ``model_manager.current_model``
    which may change concurrently (e.g. by a TTS request in keep-both mode).

    Args:
        model_manager: the active ModelManager (from ``app.state``)
        model_type: the ``ModelType`` being used by this request (e.g. STT),
            so the callback knows to evict the **other** model (e.g. TTS).

    Returns None when the eviction is not applicable (swap mode, eviction
    disabled, or no ModelManager): the chunker then skips the eviction step.
    """
    from src.core.model_manager import ModelType, _other_model, _vram_gb

    if model_manager is None:
        return None
    if not model_manager.oom_eviction or not model_manager.keep_both:
        return None

    # Determine the model to evict NOW (at creation time), not at invocation
    # time.  _other_model(STT) → TTS; _other_model(TTS) → STT.
    other = _other_model(model_type)

    def evict_callback() -> float:
        """Synchronously evict the other model from the worker thread.

        Blocks until VRAM is freed, so the chunker retry sees the freed
        memory.  Returns the VRAM freed (GB).
        """
        _logger.warning(
            "[EVICT] Début éviction modèle %s depuis worker thread",
            other.value,
        )
        try:
            free_before, _ = _vram_gb()

            engine = model_manager._get_engine(other)
            if engine is not None and hasattr(engine, "unload_sync"):
                try:
                    # Call the synchronous unload directly — no event loop
                    # needed, safe from ThreadPoolExecutor worker threads.
                    engine.unload_sync()
                except Exception as e:
                    _logger.warning(
                        "[EVICT] Échec engine.unload_sync() %s: %s",
                        other.value,
                        e,
                    )

            # Update model manager state so the engine is marked unloaded.
            model_manager.loaded_models.discard(other)
            if model_manager.current_model == other:
                model_manager.current_model = None
                model_manager.loaded_model = None

            # Force CUDA cleanup (belt-and-suspenders beyond engine.unload()).
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
            except Exception:
                pass

            free_after, _ = _vram_gb()
            # RC4 : une mesure None (indisponible) ne doit pas planter le
            # callback — on retourne la dernière mesure connue ou 0.0.
            _fb = free_before if free_before is not None else 0.0
            _fa = free_after if free_after is not None else 0.0
            freed = _fa - _fb
            _logger.warning(
                "[EVICT] Modèle %s déchargé — VRAM libérée: %.2f Go "
                "(libre avant: %.2f, libre après: %.2f)",
                other.value,
                freed,
                _fb,
                _fa,
            )
            return freed
        except Exception as e:
            _logger.error(
                "[EVICT] Échec éviction %s: %s(%s) — cause: %r",
                other.value,
                type(e).__name__,
                e,
                e.__cause__,
            )
            raise

    return evict_callback


def make_evict_both_callback(model_manager):
    """Return a SYNCHRONOUS swap-complet callback for the chunker cascade.

    Contrairement à :func:`make_evict_callback` (qui n'évince que l'AUTRE
    modèle, ~2.5 Go libérés), ce callback décharge **STT ET TTS** pour
    maximiser la VRAM libre (~5 Go libérés). Il est déclenché par la cascade
    OOM du chunker quand les chunks restent en OOM après réduction de chunk
    size : Whisper large-v3 peut avoir besoin de plus de VRAM que disponible
    pour les gros fichiers, ou la fragmentation mémoire CUDA peut bloquer les
    allocations. La transcription continue alors en **mode swap** (Whisper
    seul, rechargé depuis zéro par la cascade avec ~5 Go disponibles), puis
    TTS est rechargé en arrière-plan après la réponse.

    Le callback est SYNCHRONE (appelé depuis le worker thread du chunker) :
    il utilise ``unload_sync()`` sur les engines quand disponible, sans
    event loop — comme :func:`make_evict_callback`.

    Args:
        model_manager: the active ModelManager (from ``app.state``)

    Returns None when the strategy is not applicable (swap mode, eviction
    disabled, or no ModelManager): the chunker then skips the swap step.
    """
    if model_manager is None:
        return None
    if not model_manager.oom_eviction or not model_manager.keep_both:
        return None

    from src.core.model_manager import ModelType, _vram_gb

    def evict_both_callback() -> float:
        """Synchronously unload BOTH models from the worker thread.

        Blocks until VRAM is freed. Returns the free VRAM (GB) after the
        unload (device-wide), so the caller can log it.
        """
        _logger.warning(
            "[OOM Cascade] VRAM insuffisante — décharge des 2 modèles "
            "pour maximiser VRAM"
        )
        try:
            free_before, _ = _vram_gb()

            for model_type in (ModelType.STT, ModelType.TTS):
                engine = model_manager._get_engine(model_type)
                if engine is None:
                    continue
                if hasattr(engine, "unload_sync"):
                    try:
                        # Call the synchronous unload directly — no event
                        # loop needed, safe from ThreadPoolExecutor threads.
                        engine.unload_sync()
                    except Exception as e:
                        _logger.warning(
                            "[OOM Cascade] Échec engine.unload_sync() %s: %s",
                            model_type.value,
                            e,
                        )

                # Update model manager state so the engine is marked unloaded.
                model_manager.loaded_models.discard(model_type)
                if model_manager.current_model == model_type:
                    model_manager.current_model = None
                    model_manager.loaded_model = None
                if model_type not in model_manager.evicted_models:
                    model_manager.evicted_models.append(model_type)

            # Force CUDA cleanup (belt-and-suspenders beyond engine.unload()).
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
            except Exception:
                pass

            free_after, _ = _vram_gb()
            # RC4 : tolérer une mesure None (information indisponible).
            _fb = free_before if free_before is not None else 0.0
            _fa = free_after if free_after is not None else 0.0
            _logger.warning(
                "[OOM Cascade] STT déchargé, TTS déchargé — VRAM libre: "
                "%.2f Go (libre avant: %.2f, libéré: %.2f Go)",
                _fa,
                _fb,
                _fa - _fb,
            )
            return _fa
        except Exception as e:
            _logger.error(
                "[OOM Cascade] Échec de la décharge des 2 modèles: "
                "%s(%s) — cause: %r",
                type(e).__name__,
                e,
                e.__cause__,
            )
            raise

    return evict_both_callback


def _schedule_tts_reload(model_manager) -> None:
    """Planifie le rechargement TTS en arrière-plan après une transcription.

    Appelé après ``transcribe_chunked()`` quand le swap complet a eu lieu
    (les 2 modèles déchargés). Fire-and-forget : ne bloque pas la réponse.
    Silencieux si le TTS n'est pas actif ou si le rechargement échoue.

    FIX Bug #2 : ``ModelManager.reload_tts_background()`` est une coroutine
    ``async def`` — l'appeler sans ``await`` (comme le faisait l'ancien code)
    laissait la coroutine non-awaitée (RuntimeWarning: coroutine
    '...reload_tts_background' was never awaited) et le rechargement ne
    partait jamais. On gère désormais explicitement les deux contextes :

    - Boucle d'event loop présente (endpoint async) : la coroutine est
      schedulée via ``asyncio.create_task`` sur la boucle en cours.
    - Pas de boucle (contexte sync) : la coroutine est exécutée dans un
      thread dédié via ``asyncio.run``.
    """
    if model_manager is None:
        return
    try:
        # Récupérer la coroutine (ne lance rien tant qu'elle n'est pas awaitée)
        coro = model_manager.reload_tts_background()
    except Exception as e:
        _logger.warning(
            "[MANAGER] Impossible de planifier le rechargement TTS: %s", e
        )
        return

    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        loop = None

    if loop is not None:
        # Contexte async (endpoint FastAPI) : scheduler la coroutine sur la
        # boucle en cours (fire-and-forget, ne bloque pas la réponse).
        task = loop.create_task(coro)
        # Empêcher le ramassage (GC) de la tâche avant sa fin.
        model_manager._background_tasks.add(task)
        task.add_done_callback(model_manager._background_tasks.discard)
    else:
        # Contexte sync : exécuter la coroutine dans un thread dédié.
        import threading

        def _run():
            try:
                asyncio.run(coro)
            except Exception as e:
                _logger.warning(
                    "[MANAGER] Échec du rechargement TTS en arrière-plan: %s", e
                )

        threading.Thread(
            target=_run, name="tts-reload-bg", daemon=True
        ).start()

    _logger.info(
        "[MANAGER] Rechargement TTS en arrière-plan planifié "
        "(swap complet OOM)"
    )


def reset_model() -> None:
    """Drop the module-level Whisper singleton so VRAM can actually be freed.

    The Whisper model is cached in the module-level globals ``_model`` and
    ``_service``. Without resetting them, a call to ``STTEngineWrapper.unload()``
    would leave the model referenced here (and inside ``_service``) and the GPU
    memory would never be released — breaking the single-model swap guarantee.
    """
    global _model, _service
    _model = None
    _service = None


@router.post(
    "/audio/transcriptions",
    response_model=TranscriptionResponse,
    summary="Transcribe an audio file (legacy alias)",
    dependencies=[Depends(verify_api_key)],
    include_in_schema=False,
)
@router.post(
    "/v1/audio/transcriptions",
    response_model=TranscriptionResponse,
    summary="Transcribe an audio file (OpenAI-compatible)",
    dependencies=[Depends(verify_api_key)],
)
async def transcribe(
    request: Request,
    file: UploadFile = File(...),
    model: str = Form("whisper-1"),
    language: Optional[str] = Form(None),
    prompt: Optional[str] = Form(None),
    response_format: str = Form("json"),
    temperature: float = Form(0.0),
    # Rétro-compatibilité : ancien nom de champ utilisé par les clients existants
    model_name: Optional[str] = Form(None),
):
    """
    Transcribe an uploaded audio file (OpenAI ``/v1/audio/transcriptions`` compatible).

    Accepts the standard OpenAI multipart fields: ``file``, ``model``,
    ``language``, ``prompt``, ``response_format`` (json, text, verbose_json,
    srt, vtt) and ``temperature``. The legacy ``model_name`` field is still
    accepted for backward compatibility.

    Uses chunked transcription for files longer than CHUNK_DURATION seconds.

    The model is acquired through the ModelManager (stored in ``app.state``) so
    that if the TTS model is currently loaded on the GPU, it is unloaded (swap)
    before Whisper is used — guaranteeing a single model in VRAM at a time
    (anti-OOM). This mirrors the access pattern of the TTS endpoints.
    """
    from src.core.model_manager import ModelManager, ModelType

    # Rétro-compat : model_name remplace model si fourni
    if model_name is not None and model == "whisper-1":
        model = model_name

    # Validation response_format (erreur OpenAI-style)
    if response_format not in _STT_RESPONSE_FORMATS:
        return openai_error(
            f"Unsupported response_format: {response_format}. "
            f"Supported: {list(_STT_RESPONSE_FORMATS)}",
            code=400,
        )

    # Validation extension du fichier uploadé (erreur OpenAI-style)
    if not _is_valid_stt_upload(file.filename):
        return openai_error(
            f"Unsupported file type: {file.filename}",
            code=400,
        )

    model_manager: ModelManager = getattr(request.app.state, "model_manager", None)
    if model_manager is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="ModelManager not initialized",
        )

    # Save uploaded file to a temporary path (streaming, bounded RAM)
    fd, filename = tempfile.mkstemp(prefix=f"temp_{uuid.uuid4()}_", suffix=".wav")
    os.close(fd)

    async def _process_request():
        """Upload streaming + transcription + result writing."""
        # Streaming by chunks (1 MB): no full load in RAM,
        # no size limit (long meetings supported).
        # The counter is only used for logs/metrics (no rejection).
        total_size = 0
        with open(filename, "wb") as f:
            while True:
                chunk = await file.read(_UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                f.write(chunk)
                total_size += len(chunk)
        print(f"[INFO] Upload received: {total_size / (1024 * 1024):.2f} MB")

        # Magic bytes validation: read first bytes only
        if not _is_supported_audio_format(filename):
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Unsupported audio format",
            )

        # Options OpenAI (language, prompt, temperature) passées à Whisper.
        # language=None -> détection automatique (comportement historique).
        stt_options = {
            "language": language if language else None,
            "prompt": prompt if prompt else None,
            "temperature": temperature,
        }

        # Initialize GPU memory monitor for this request
        gpu_monitor = GPUMemoryMonitor()
        chunker = AudioChunker()

        # Callback de swap complet pour la cascade chunk-level (mode keep-both
        # uniquement ; None en mode swap ou si l'éviction est désactivée).
        # Décharge STT ET TTS pour maximiser la VRAM libre (~5 Go) quand les
        # chunks restent en OOM après réduction de chunk size.
        evict_both_callback = make_evict_both_callback(model_manager)
        # Drapeau : le swap complet a été déclenché pendant la transcription →
        # recharger TTS en arrière-plan après la réponse (voir plus bas).
        evicted_both = {"value": False}

        def _evict_both_wrapper() -> float:
            """Wrapper qui marque le swap complet puis délègue au callback."""
            evicted_both["value"] = True
            return evict_both_callback()

        try:
            start_time = perf_counter()

            # Start GPU monitoring
            gpu_monitor.start()
            print("[INFO] GPU memory monitoring started")

            # Get audio duration
            duration = get_audio_duration(filename)
            print(f"[INFO] Audio duration: {duration:.2f} seconds")

            # Run the transcription through the ModelManager so the STT model is
            # loaded (and the TTS model, if any, unloaded) before use. The
            # dynamic VRAM chunking keeps running exactly as before, inside the
            # callback passed to process_request.
            async def _transcribe_with_model(engine):
                # Le service partage le chunk_size_manager du chunker : la
                # réduction de chunk size en cas d'OOM est désormais câblée
                # (auparavant toujours None — chemin de code mort).
                service = get_transcription_service(
                    chunk_size_manager=chunker.chunk_size_manager
                )

                # Determine if chunking is needed
                if duration > config.chunk_duration:
                    print(
                        f"[INFO] Audio exceeds {config.chunk_duration}s, "
                        "using chunked transcription"
                    )
                    # Réserver la VRAM des autres modèles chargés (mode keep-both,
                    # ex. XTTS) — 0.0 en mode swap ou si le manager est absent.
                    reserved_vram = 0.0
                    if model_manager is not None:
                        reserved_vram = model_manager.get_other_models_vram_gb(ModelType.STT)
                    return chunker.transcribe_chunked(
                        service,
                        filename,
                        duration,
                        options=stt_options,
                        reserved_vram_gb=reserved_vram,
                        evict_both_callback=_evict_both_wrapper,
                    )

                print("[INFO] Audio within limits, using direct transcription")
                return service.transcribe(filename, **stt_options)

            # evict_on_oom: si un OOM survient malgré le chunking, le ModelManager
            # décharge l'autre modèle (ex. XTTS) puis réessaie la requête une fois.
            segments, info = await model_manager.process_request(
                ModelType.STT, _transcribe_with_model, evict_on_oom=True
            )

            # Recharger TTS en arrière-plan si le swap complet a eu lieu
            # (fire-and-forget : ne bloque pas la réponse).
            if evicted_both["value"]:
                _schedule_tts_reload(model_manager)

            # Build text from segments
            text = "".join([segment.text for segment in segments])
            processing_time = perf_counter() - start_time

            # Stop GPU monitoring and get peak
            peak_memory_mb, peak_timestamp = gpu_monitor.stop()
            print(
                f"[INFO] GPU memory peak: {peak_memory_mb:.2f} MB at {peak_timestamp}"
            )

            # Clear GPU memory after transcription
            clear_gpu_memory()

            # Write output file with metadata header
            header = (
                f"Used model      : {config.model_size}\n"
                f"Device          : {config.device}\n"
                f"Compute type    : {config.compute_type}\n"
                f"Audio duration  : {info.duration:.2f} sec\n"
                f"Nr of char      : {len(text)}\n"
                f"Treatment duration: {processing_time:.2f} sec\n"
                f"GPU peak memory : {peak_memory_mb:.2f} MB\n"
                f"Peak timestamp  : {peak_timestamp}\n"
                f"{'-' * 40}\n\n"
            )

            output_dir = os.path.join(config.output_dir, "STT_output")
            os.makedirs(output_dir, exist_ok=True)

            current_datetime = datetime.now().strftime("%y%m%d_%H%M")
            # Sanitize filename (anti path traversal)
            safe_name = Path(file.filename or "").name
            safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", safe_name)[:255]
            original_basename = os.path.splitext(safe_name)[0]
            output_filename = f"{current_datetime}_{original_basename}.txt"
            output_path = os.path.join(output_dir, output_filename)

            # Verify that the final path remains in the output directory
            if not os.path.realpath(output_path).startswith(
                os.path.realpath(output_dir) + os.sep
            ):
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Invalid filename",
                )

            with open(output_path, "w", encoding="utf-8") as f:
                f.write(header)
                f.write(text)

            return {
                "segments": segments,
                "info": info,
                "text": text,
                "processing_time": processing_time,
                "peak_memory_mb": peak_memory_mb,
                "peak_timestamp": peak_timestamp,
            }

        except HTTPException:
            # Stop monitoring even on error
            gpu_monitor.stop()
            raise
        except Exception as e:
            print(f"[ERROR] Transcription failed: {e}")
            # Stop monitoring even on error
            gpu_monitor.stop()
            raise HTTPException(status_code=500, detail=f"Transcription failed: {str(e)}")

    try:
        # Configurable timeout on upload + processing (anti-DoS by slow connection)
        result = await asyncio.wait_for(
            _process_request(), timeout=config.upload_timeout_seconds
        )
    except asyncio.TimeoutError:
        print(f"[ERROR] Request timed out after {config.upload_timeout_seconds}s")
        raise HTTPException(
            status_code=status.HTTP_408_REQUEST_TIMEOUT,
            detail="Request timed out",
        )
    finally:
        # Clean up temporary file
        if os.path.exists(filename):
            os.remove(filename)

    segments = result["segments"]
    info = result["info"]
    text = result["text"]
    processing_time = result["processing_time"]
    peak_memory_mb = result["peak_memory_mb"]
    peak_timestamp = result["peak_timestamp"]

    # Build segments list with timestamps
    segments_list = [
        Segment(start=segment.start, end=segment.end, text=segment.text)
        for segment in segments
    ]

    # Réponse selon response_format (OpenAI)
    if response_format == "text":
        return Response(content=text, media_type="text/plain")

    if response_format == "srt":
        return Response(
            content=_build_srt(segments_list, text), media_type="text/plain"
        )

    if response_format == "vtt":
        return Response(
            content=_build_vtt(segments_list, text), media_type="text/plain"
        )

    # json / verbose_json : le JSON inclut toujours text/language/duration.
    # verbose_json ajoute les segments et les métriques serveur.
    content = {
        "task": "transcribe",
        "language": info.language,
        "duration": info.duration,
        "text": text,
    }
    if response_format == "verbose_json":
        content.update({
            "processing_time": processing_time,
            "gpu_peak_memory_mb": round(peak_memory_mb, 2),
            "gpu_peak_timestamp": peak_timestamp,
            "segments": [segment.model_dump() for segment in segments_list],
        })

    return JSONResponse(content=content)


@router.post(
    "/v1/audio/translations",
    summary="Translate an audio file to English (OpenAI-compatible)",
    dependencies=[Depends(verify_api_key)],
)
async def translate(
    request: Request,
    file: UploadFile = File(...),
    model: str = Form("whisper-1"),
    prompt: Optional[str] = Form(None),
    response_format: str = Form("json"),
    temperature: float = Form(0.0),
    # Rétro-compatibilité : ancien nom de champ utilisé par les clients existants
    model_name: Optional[str] = Form(None),
):
    """
    Translate an uploaded audio file to English (OpenAI ``/v1/audio/translations``).

    Uses the Whisper ``task="translate"`` mode. Accepts the standard OpenAI
    multipart fields (``file``, ``model``, ``prompt``, ``response_format``,
    ``temperature``). Files longer than CHUNK_DURATION seconds are chunked and
    each chunk translated independently.
    """
    from src.core.model_manager import ModelManager, ModelType

    if model_name is not None and model == "whisper-1":
        model = model_name

    if response_format not in _STT_RESPONSE_FORMATS:
        return openai_error(
            f"Unsupported response_format: {response_format}. "
            f"Supported: {list(_STT_RESPONSE_FORMATS)}",
            code=400,
        )

    if not _is_valid_stt_upload(file.filename):
        return openai_error(
            f"Unsupported file type: {file.filename}",
            code=400,
        )

    model_manager: ModelManager = getattr(request.app.state, "model_manager", None)
    if model_manager is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="ModelManager not initialized",
        )

    # Save uploaded file to a temporary path (streaming, bounded RAM)
    fd, filename = tempfile.mkstemp(prefix=f"temp_{uuid.uuid4()}_", suffix=".wav")
    os.close(fd)

    async def _process_request():
        """Upload streaming + translation."""
        total_size = 0
        with open(filename, "wb") as f:
            while True:
                chunk = await file.read(_UPLOAD_CHUNK_SIZE)
                if not chunk:
                    break
                f.write(chunk)
                total_size += len(chunk)
        print(f"[STT] Upload received: {total_size / (1024 * 1024):.2f} MB")

        if not _is_supported_audio_format(filename):
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail="Unsupported audio format",
            )

        gpu_monitor = GPUMemoryMonitor()
        chunker = AudioChunker()

        # Callback de swap complet pour la cascade chunk-level (mode keep-both
        # uniquement ; None en mode swap ou si l'éviction est désactivée).
        evict_both_callback = make_evict_both_callback(model_manager)
        # Drapeau : le swap complet a été déclenché → recharger TTS après la
        # réponse (fire-and-forget).
        evicted_both = {"value": False}

        def _evict_both_wrapper() -> float:
            """Wrapper qui marque le swap complet puis délègue au callback."""
            evicted_both["value"] = True
            return evict_both_callback()

        try:
            start_time = perf_counter()
            gpu_monitor.start()

            duration = get_audio_duration(filename)
            print(f"[STT] Audio duration: {duration:.2f} seconds")

            async def _translate_with_model(engine):
                # Le service partage le chunk_size_manager du chunker (cascade
                # de réduction de chunk size câblée).
                service = get_transcription_service(
                    chunk_size_manager=chunker.chunk_size_manager
                )

                # Determine if chunking is needed
                if duration > config.chunk_duration:
                    print(
                        f"[STT] Audio exceeds {config.chunk_duration}s, "
                        "using chunked translation"
                    )
                    # Réserver la VRAM des autres modèles chargés (mode keep-both,
                    # ex. XTTS) — 0.0 en mode swap ou si le manager est absent.
                    reserved_vram = 0.0
                    if model_manager is not None:
                        reserved_vram = model_manager.get_other_models_vram_gb(ModelType.STT)
                    return chunker.transcribe_chunked(
                        service,
                        filename,
                        duration,
                        options={
                            "task": "translate",
                            "temperature": temperature,
                            "prompt": prompt or None,
                        },
                        reserved_vram_gb=reserved_vram,
                        evict_both_callback=_evict_both_wrapper,
                    )

                print("[STT] Audio within limits, using direct translation")
                return service.transcribe(filename, task="translate", temperature=temperature, prompt=prompt or None)

            segments, info = await model_manager.process_request(
                ModelType.STT, _translate_with_model, evict_on_oom=True
            )

            # Recharger TTS en arrière-plan si le swap complet a eu lieu.
            if evicted_both["value"]:
                _schedule_tts_reload(model_manager)

            text = "".join([segment.text for segment in segments])
            processing_time = perf_counter() - start_time

            peak_memory_mb, peak_timestamp = gpu_monitor.stop()
            print(
                f"[STT] GPU memory peak: {peak_memory_mb:.2f} MB at {peak_timestamp}"
            )
            clear_gpu_memory()

            return {
                "segments": segments,
                "info": info,
                "text": text,
                "processing_time": processing_time,
                "peak_memory_mb": peak_memory_mb,
                "peak_timestamp": peak_timestamp,
            }

        except HTTPException:
            gpu_monitor.stop()
            raise
        except Exception as e:
            print(f"[STT] Translation failed: {e}")
            gpu_monitor.stop()
            raise HTTPException(status_code=500, detail=f"Translation failed: {str(e)}")

    try:
        result = await asyncio.wait_for(
            _process_request(), timeout=config.upload_timeout_seconds
        )
    except asyncio.TimeoutError:
        print(f"[STT] Request timed out after {config.upload_timeout_seconds}s")
        raise HTTPException(
            status_code=status.HTTP_408_REQUEST_TIMEOUT,
            detail="Request timed out",
        )
    finally:
        if os.path.exists(filename):
            os.remove(filename)

    segments_list = [
        Segment(start=segment.start, end=segment.end, text=segment.text)
        for segment in result["segments"]
    ]
    info = result["info"]
    text = result["text"]

    if response_format == "text":
        return Response(content=text, media_type="text/plain")

    if response_format == "srt":
        return Response(
            content=_build_srt(segments_list, text), media_type="text/plain"
        )

    if response_format == "vtt":
        return Response(
            content=_build_vtt(segments_list, text), media_type="text/plain"
        )

    content = {
        "task": "translate",
        "language": "en",
        "duration": info.duration,
        "text": text,
    }
    if response_format == "verbose_json":
        content.update({
            "processing_time": result["processing_time"],
            "gpu_peak_memory_mb": round(result["peak_memory_mb"], 2),
            "gpu_peak_timestamp": result["peak_timestamp"],
            "segments": [segment.model_dump() for segment in segments_list],
        })

    return JSONResponse(content=content)


@router.get("/version", summary="Application version")
async def version_endpoint():
    """Returns the application version read from the VERSION file."""
    version_file = Path(__file__).resolve().parent.parent.parent.parent / "VERSION"
    try:
        version = version_file.read_text().strip()
    except Exception:
        version = "unknown"
    return {"version": version}


# ============================================================================
# TTS Endpoints
# ============================================================================


@router.post(
    "/tts/synthesize",
    response_model=TTSSynthesizeResponse,
    summary="Synthesize speech from text",
    dependencies=[Depends(verify_api_key)],
)
async def tts_synthesize(request: Request, tts_request: TTSSynthesizeRequest):
    """
    Synthesize speech from text using XTTS-v2.

    Uses the ModelManager to handle GPU model swapping automatically.
    """
    from src.core.model_manager import ModelManager, ModelType
    from src.tts.engine import TTSEngine

    model_manager: ModelManager = getattr(request.app.state, "model_manager", None)
    if model_manager is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="ModelManager not initialized"
        )

    # Validate language
    supported_languages = TTSEngine().supported_languages
    if tts_request.language not in supported_languages:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported language: {tts_request.language}. Supported: {supported_languages}"
        )

    # Résolution de la voix : même logique que /v1/audio/speech —
    # speaker_wav explicite prioritaire (clonage vocal inchangé), sinon nom
    # de voix (custom puis espeak) ou voix par défaut si aucune voix n'est
    # fournie. Tout nom inconnu (y compris les voix OpenAI standard non
    # déposées sur disque) renvoie une erreur 400 actionnable listant les
    # voix disponibles — jamais un 500 nu.
    from src.tts.engine import SpeakerResolutionError, resolve_speaker

    try:
        resolved_speaker = resolve_speaker(tts_request.speaker_wav)
    except SpeakerResolutionError as e:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(e),
        )

    async def _synthesize(model: TTSEngine):
        return await model.synthesize(
            text=tts_request.text,
            language=tts_request.language,
            speaker_wav=resolved_speaker,
            speed=tts_request.speed,
        )

    try:
        result = await model_manager.process_request(
            ModelType.TTS, _synthesize, evict_on_oom=True
        )
        return TTSSynthesizeResponse(
            audio_path=result["audio_path"],
            duration=result["duration"],
            processing_time=result["processing_time"],
            gpu_peak_memory_mb=result["gpu_peak_memory_mb"],
        )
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


# Mapping des formats OpenAI -> extension / codec ffmpeg
_OPENAI_AUDIO_FORMATS = {
    "mp3": {"ext": ".mp3", "mime": "audio/mpeg", "codec": "libmp3lame", "args": ["-q:a", "2"]},
    "opus": {"ext": ".opus", "mime": "audio/opus", "codec": "libopus", "args": []},
    "aac": {"ext": ".m4a", "mime": "audio/aac", "codec": "aac", "args": []},
    "flac": {"ext": ".flac", "mime": "audio/flac", "codec": "flac", "args": []},
    "wav": {"ext": ".wav", "mime": "audio/wav", "codec": None, "args": []},
    "pcm": {"ext": ".pcm", "mime": "audio/L16", "codec": None, "args": []},
}

# Formats d'entrée acceptés par Whisper (validation par extension)
_STT_INPUT_EXTENSIONS = (".wav", ".mp3", ".mp4", ".m4a", ".flac", ".ogg", ".opus", ".wma", ".aiff", ".aac")


def _is_valid_stt_upload(filename: Optional[str]) -> bool:
    """Vérifie que l'extension du fichier uploadé est supportée par Whisper.

    Si aucune extension n'est fournie, on accepte par défaut (la validation
    par magic bytes reste appliquée en aval).
    """
    if not filename:
        return True
    ext = Path(filename).suffix.lower()
    return ext in _STT_INPUT_EXTENSIONS


def _get_tts_engine(request: Request):
    """Récupère le ModelManager depuis l'app et retourne (model_manager, erreur)."""
    from src.core.model_manager import ModelManager

    model_manager: ModelManager = getattr(request.app.state, "model_manager", None)
    if model_manager is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="ModelManager not initialized",
        )
    return model_manager


def _convert_audio(input_path: str, output_path: str, fmt: str) -> bool:
    """Convertit un fichier WAV en format cible via ffmpeg.

    Returns:
        True si la conversion a réussi, False sinon.
    """
    fmt_info = _OPENAI_AUDIO_FORMATS.get(fmt)
    if fmt_info is None or fmt_info["codec"] is None:
        return False

    if shutil.which("ffmpeg") is None:
        return False

    cmd = ["ffmpeg", "-y", "-i", input_path]
    cmd.extend(fmt_info["args"])
    cmd.extend(["-acodec", fmt_info["codec"], output_path])

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            timeout=60,
        )
        return result.returncode == 0
    except Exception:
        return False


@router.post(
    "/v1/audio/speech",
    summary="Synthesize speech (OpenAI TTS API compatible)",
    dependencies=[Depends(verify_api_key)],
    responses={
        200: {
            "content": {"audio/mpeg": {}, "audio/wav": {}, "audio/opus": {}, "audio/flac": {}},
            "description": "Audio binary data",
        }
    },
)
async def openai_audio_speech(request: Request, speech_request: OpenAISpeechRequest):
    """
    Endpoint compatible avec l'API TTS d'OpenAI.

    Accepte le format de requête OpenAI et retourne l'audio en binaire.
    """
    from src.core.model_manager import ModelManager, ModelType
    from src.tts.engine import TTSEngine

    model_manager = _get_tts_engine(request)

    # Valider response_format (erreur OpenAI-style)
    fmt = speech_request.response_format.lower()
    if fmt not in _OPENAI_AUDIO_FORMATS:
        return openai_error(
            f"Unsupported response_format: {speech_request.response_format}. "
            f"Supported: {list(_OPENAI_AUDIO_FORMATS.keys())}",
            code=400,
        )

    # Résolution de la voix (avant le swap GPU pour échouer vite) :
    #   1. voice = chemin WAV existant (clonage vocal) ;
    #   2. voice = nom de voix existant → <TTS_CUSTOM_SPEAKERS_DIR>/ puis
    #      <TTS_SPEAKER_DIR>/<voice>.wav ;
    #   3. voice inconnu (y compris voix OpenAI standard "alloy", "echo",
    #      ... non déposées sur disque) ou nom arbitraire → erreur 400
    #      OpenAI-style actionnable listant les voix disponibles (GET
    #      /tts/voices). Pas de fallback silencieux : les voix sont
    #      découvertes via GET /v1/audio/voices.
    from src.tts.engine import SpeakerResolutionError, resolve_speaker

    try:
        resolved_speaker = resolve_speaker(speech_request.voice)
    except SpeakerResolutionError as e:
        return openai_error(str(e), code=400)

    # XTTS accepte des vitesses de 0.5 à 2.0, on clamp si nécessaire
    speed = min(max(speech_request.speed, 0.5), 2.0)

    async def _synthesize(model):
        return await model.synthesize(
            text=speech_request.input,
            language="fr",
            speaker_wav=resolved_speaker,
            speed=speed,
        )

    try:
        result = await model_manager.process_request(
            ModelType.TTS, _synthesize, evict_on_oom=True
        )
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Synthesis failed: {str(e)}"
        )

    audio_path = result.get("audio_path")
    if not audio_path or not os.path.exists(audio_path):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Synthesis succeeded but audio file not found",
        )

    fmt_info = _OPENAI_AUDIO_FORMATS[fmt]

    # WAV : retourner directement le fichier
    if fmt == "wav":
        with open(audio_path, "rb") as f:
            audio_data = f.read()
        return Response(content=audio_data, media_type="audio/wav")

    # PCM : raw s16le, pas de conteneur
    if fmt == "pcm":
        # Utiliser ffmpeg pour extraire le PCM brut
        pcm_path = audio_path + ".pcm"
        if shutil.which("ffmpeg") is None:
            # Fallback WAV si ffmpeg absent
            with open(audio_path, "rb") as f:
                return Response(content=f.read(), media_type="audio/wav")
        try:
            proc = subprocess.run(
                ["ffmpeg", "-y", "-i", audio_path, "-f", "s16le", "-ar", "24000", "-ac", "1", pcm_path],
                capture_output=True,
                timeout=60,
            )
            if proc.returncode != 0:
                raise RuntimeError("PCM conversion failed")
            with open(pcm_path, "rb") as f:
                audio_data = f.read()
            return Response(content=audio_data, media_type="audio/L16")
        except Exception:
            # Fallback WAV
            with open(audio_path, "rb") as f:
                return Response(content=f.read(), media_type="audio/wav")
        finally:
            if os.path.exists(pcm_path):
                os.remove(pcm_path)

    # Autres formats (mp3, opus, aac, flac) : conversion via ffmpeg
    output_ext = fmt_info["ext"]
    output_path = audio_path.rsplit(".", 1)[0] + output_ext

    if _convert_audio(audio_path, output_path, fmt):
        try:
            with open(output_path, "rb") as f:
                audio_data = f.read()
            return Response(content=audio_data, media_type=fmt_info["mime"])
        finally:
            if os.path.exists(output_path):
                os.remove(output_path)

    # Fallback WAV si conversion impossible
    with open(audio_path, "rb") as f:
        return Response(content=f.read(), media_type="audio/wav")


def _get_tts_voices() -> dict:
    """
    Returns the list of TTS voices available in the speaker directories.

    Scans ``TTS_CUSTOM_SPEAKERS_DIR`` (default ``/app/voices_custom``,
    voix personnalisées montées depuis ./voices/ sur l'hôte) puis
    ``TTS_SPEAKER_DIR`` (default ``/app/speakers``, voix espeak du build)
    for ``*.wav`` files. The custom directory is scanned first; when the
    same voice name exists in both directories, the custom one wins (the
    duplicate from the espeak directory is dropped). The voice matching
    ``TTS_DEFAULT_SPEAKER`` is flagged as the default. A missing or empty
    directory simply contributes no voices (no crash).

    Returns:
        {"voices": [{"name": ..., "id": ..., "file": ..., "default": bool}], "count": int}

    NB : la clé ``name`` (nom de la voix sans extension .wav) est requise par
    Open WebUI (routers.audio:get_available_voices) — son absence provoque
    une KeyError 'name' côté client.
    """
    # NB : config importé via src.tts.engine (objet patché dans les tests)
    from src.tts.engine import config as tts_engine_config

    # Ordre : custom d'abord (prioritaire), puis espeak. getattr avec
    # fallback pour les tests qui patchent un objet config sans l'attribut.
    dirs = [
        getattr(tts_engine_config, "custom_speaker_dir", None) or "",
        tts_engine_config.speaker_dir,
    ]
    default_speaker = os.path.abspath(tts_engine_config.default_speaker)

    voices = []
    seen_ids: set = set()
    for speaker_dir in dirs:
        if not speaker_dir:
            continue
        try:
            entries = sorted(os.listdir(speaker_dir))
        except OSError:
            # Répertoire inexistant ou illisible → pas de voix pour ce dossier
            continue

        for name in entries:
            if not name.lower().endswith(".wav"):
                continue
            path = os.path.join(speaker_dir, name)
            if not os.path.isfile(path):
                continue
            voice_id = name[:-4]  # retirer l'extension .wav
            if voice_id in seen_ids:
                # Doublon : le premier répertoire scanné (custom) gagne
                continue
            seen_ids.add(voice_id)
            voices.append({
                "name": voice_id,
                "id": voice_id,
                "file": os.path.abspath(path),
                "default": os.path.abspath(path) == default_speaker,
            })

    return {
        "voices": voices,
        "count": len(voices),
    }


# NOTE — endpoints de découverte publics : Open WebUI ping /v1/models,
# /v1/audio/models et /v1/audio/voices SANS clé API pour la découverte des
# modèles/voix. Ces endpoints n'exposent aucune donnée sensible (noms de
# modèles, noms de fichiers WAV), ils sont donc volontairement publics pour
# rester compatible avec Open WebUI. Les endpoints qui consomment des
# ressources GPU (speech/transcribe/synthesize) restent protégés.
@router.get(
    "/tts/voices",
    summary="List available TTS voices",
)
async def tts_voices():
    """
    Returns the list of TTS voices available in the speakers directory.

    Scans ``TTS_SPEAKER_DIR`` (default ``/app/speakers``) for ``*.wav``
    files. The voice matching ``TTS_DEFAULT_SPEAKER`` is flagged as the
    default. A missing or empty directory simply returns an empty list.

    Returns:
        {"voices": [{"id": ..., "file": ..., "default": bool}], "count": int}
    """
    return _get_tts_voices()


@router.get(
    "/v1/audio/voices",
    summary="List available TTS voices (OpenAI audio-compatible alias)",
)
async def openai_audio_voices():
    """
    Alias of ``GET /tts/voices`` for Open WebUI and OpenAI audio-compatible
    clients. Returns the same voices list.
    """
    return _get_tts_voices()


@router.get(
    "/tts/languages",
    summary="List supported TTS languages",
)
async def tts_languages():
    """
    Returns the list of languages supported by XTTS-v2.
    """
    from src.tts.engine import TTSEngine

    languages = TTSEngine().supported_languages
    return {
        "languages": languages,
        "count": len(languages),
    }


@router.get(
    "/status",
    response_model=SystemStatus,
    summary="System status (loaded model, VRAM, queue)",
    dependencies=[Depends(verify_api_key)],
)
async def system_status(request: Request):
    """
    Returns the current system status including:
    - Currently loaded model
    - GPU memory usage
    - Swap status
    - Queue length
    """
    from src.core.model_manager import ModelManager

    model_manager: ModelManager = getattr(request.app.state, "model_manager", None)
    if model_manager is None:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="ModelManager not initialized"
        )

    status_dict = model_manager.get_status()

    # Build current model status
    current_model = None
    if status_dict["current_model"]:
        current_model = ModelStatus(
            name=status_dict["current_model"],
            type=status_dict["current_model"],
            loaded=status_dict["loaded"],
            vram_usage_mb=status_dict["vram_used_mb"],
        )

    # Modèles chargés en mode keep-both (compat : absent du dict → mode swap)
    loaded_models = status_dict.get("loaded_models") or []

    def _is_loaded(model_type: str) -> bool:
        return model_type in loaded_models or status_dict["current_model"] == model_type

    # Build available models list
    available_models = []
    # STT model
    available_models.append(
        ModelStatus(
            name=config.model_size,
            type="stt",
            loaded=_is_loaded("stt"),
            vram_usage_mb=status_dict["vram_used_mb"] if _is_loaded("stt") else None,
        )
    )
    # TTS model
    available_models.append(
        ModelStatus(
            name=config.tts_model,
            type="tts",
            loaded=_is_loaded("tts"),
            vram_usage_mb=status_dict["vram_used_mb"] if _is_loaded("tts") else None,
        )
    )

    return SystemStatus(
        current_model=current_model,
        available_models=available_models,
        gpu_memory_total_mb=status_dict["vram_total_mb"] if "vram_total_mb" in status_dict else 0.0,
        gpu_memory_used_mb=status_dict["vram_used_mb"],
        is_swapping=status_dict["is_swapping"],
        queue_length=status_dict["queue_length"],
        keep_both=status_dict.get("keep_both", False),
        loaded_models=loaded_models,
        # Éviction OOM : activation + modèles en attente de rechargement
        oom_eviction=status_dict.get("oom_eviction", False),
        evicted_models=status_dict.get("evicted_models") or [],
    )


def _supported_models() -> list[dict]:
    """Retourne la liste des modèles réellement supportés par ce serveur.

    Les identifiants reflètent les modèles configurés : Whisper selon
    ``MODEL_SIZE`` (config) et XTTS-v2 pour le TTS.
    """
    return [
        {
            "id": f"whisper-{config.model_size}",
            "object": "model",
            "created": 1677610602,
            "owned_by": "stt-tts-server",
        },
        {
            # Voice Model du provider Realtime (OWUI → Paramètres Audio →
            # Temps réel → Voice Model). Servie même si REALTIME_ENABLED=false
            # (le modèle est listé, l'endpoint WS reste désactivé).
            "id": "stt-realtime",
            "object": "model",
            "created": 1709678400,
            "owned_by": "stt-tts-server",
        },
        {
            "id": "tts-1",
            "object": "model",
            "created": 1686647400,
            "owned_by": "stt-tts-server",
        },
        {
            "id": "tts-1-hd",
            "object": "model",
            "created": 1686647401,
            "owned_by": "stt-tts-server",
        },
        {
            "id": "whisper-1",
            "object": "model",
            "created": 1677610603,
            "owned_by": "stt-tts-server",
        },
    ]


@router.get(
    "/v1/models",
    summary="List available models (OpenAI-compatible)",
)
async def openai_list_models():
    """
    Returns the list of models available on the server, in the OpenAI
    ``/v1/models`` format: ``{"object": "list", "data": [...]}``.
    """
    return {"object": "list", "data": _supported_models()}


@router.get(
    "/models",
    summary="List available models",
)
async def list_models():
    """
    Returns the list of available models (STT and TTS) — legacy custom format.

    For the OpenAI-compatible listing, use ``GET /v1/models``.
    """
    from src.tts.engine import XTTS_V2_LANGUAGES

    models = [
        ModelInfo(
            id=f"whisper-{config.model_size}",
            type="stt",
            name=f"Whisper {config.model_size}",
            languages=["fr", "en", "es", "de", "it", "pt", "nl", "ru", "zh", "ja"],  # Whisper supports many languages
            vram_requirement_mb=2048.0,  # Approximate VRAM for large-v3
        ),
        ModelInfo(
            id="xtts-v2",
            type="tts",
            name="XTTS-v2",
            languages=XTTS_V2_LANGUAGES,
            vram_requirement_mb=2048.0,  # Approximate VRAM for XTTS-v2
        ),
    ]

    return {"models": models}


@router.get(
    "/v1/audio/models",
    summary="List available models (OpenAI audio-compatible alias)",
)
async def openai_audio_models():
    """
    Alias of ``GET /v1/models`` for Open WebUI and OpenAI audio-compatible
    clients. Returns the same models list.
    """
    return {"object": "list", "data": _supported_models()}


@router.get(
    "/health",
    summary="Health check",
)
async def health_check(request: Request):
    """
    Enhanced health check that indicates which model is currently loaded.
    """
    from src.core.model_manager import ModelManager

    model_manager: ModelManager = getattr(request.app.state, "model_manager", None)
    
    status_dict = model_manager.get_status() if model_manager else {}

    return {
        "status": "healthy",
        "version": get_version(),
        "current_model": status_dict.get("current_model"),
        "loaded": status_dict.get("loaded", False),
        "is_swapping": status_dict.get("is_swapping", False),
        "queue_length": status_dict.get("queue_length", 0),
        "keep_both": status_dict.get("keep_both", False),
        "loaded_models": status_dict.get("loaded_models", []),
        "oom_eviction": status_dict.get("oom_eviction", False),
        "evicted_models": status_dict.get("evicted_models") or [],
    }


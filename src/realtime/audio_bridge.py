"""Pont audio entre les mondes 24 kHz (OWUI) et 16 kHz (Whisper/Silero).

Fonctions de resample PCM 16 bits mono :
- ``resample_pcm16`` : 24 kHz ↔ 16 kHz via ``soxr`` si disponible, sinon
  interpolation linéaire numpy (fallback sans dépendance).

Transcription :
- ``transcribe_pcm16_24k`` : resample 24k→16k puis transcription via le
  modèle Whisper PARTAGÉ (``ModelManager.process_request(ModelType.STT, ...)``
  — jamais d'instanciation locale ; le singleton ``get_model()`` est derrière
  le wrapper STT enregistré dans le manager).

La file TTS XTTS est branchée à l'étape suivante (mêmes principes de partage).
"""

import asyncio
import logging
import os
import tempfile
import wave
from typing import Any, Optional

import numpy as np

logger = logging.getLogger(__name__)

# Rate flag soxr : qualité haute (default), sans changement de tempo.
_SOXR_QUALITY = "very_high"


def _has_soxr() -> bool:
    """True si la librairie ``soxr`` est importable."""
    try:
        import soxr  # noqa: F401

        return True
    except ImportError:
        return False


def _pcm16_to_float(pcm: bytes) -> np.ndarray:
    """Decode PCM 16 bits little-endian mono → float32 normalisé [-1, 1]."""
    samples = np.frombuffer(pcm, dtype="<i2")
    return samples.astype(np.float32) / 32768.0


def _float_to_pcm16(floats: np.ndarray) -> bytes:
    """Encode float32 [-1, 1] → PCM 16 bits little-endian mono."""
    clipped = np.clip(floats, -1.0, 1.0)
    return (clipped * 32767.0).astype("<i2").tobytes()


def _linear_resample(floats: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Interpolation linéaire numpy — fallback quand ``soxr`` est absent."""
    if len(floats) == 0:
        return floats
    if src_rate == dst_rate:
        return floats
    n_src = len(floats)
    n_dst = max(1, int(round(n_src * dst_rate / src_rate)))
    # Positions source correspondantes aux positions destination.
    x_src = np.linspace(0.0, n_src - 1, num=n_dst, dtype=np.float64)
    x_dst = np.interp(x_src, np.arange(n_src, dtype=np.float64), floats.astype(np.float64))
    return x_dst.astype(np.float32)


def resample_pcm16(pcm: bytes, src_rate: int, dst_rate: int) -> bytes:
    """Resample du PCM 16 bits mono entre deux fréquences.

    Args:
        pcm: échantillons PCM 16 bits little-endian mono.
        src_rate: fréquence source en Hz (ex. 24000).
        dst_rate: fréquence cible en Hz (ex. 16000).

    Returns:
        PCM 16 bits resamplé. Utilise ``soxr`` (qualité ``very_high``) quand
        disponible, sinon interpolation linéaire numpy.
    """
    if src_rate == dst_rate or not pcm:
        return pcm

    floats = _pcm16_to_float(pcm)

    if _has_soxr():
        try:
            import soxr

            floats = soxr.resample(floats, src_rate, dst_rate, quality=_SOXR_QUALITY)
            return _float_to_pcm16(floats)
        except Exception as e:  # soxr présent mais en échec : fallback numpy
            logger.warning("[REALTIME] soxr en échec (%s) — fallback linéaire numpy", e)

    return _float_to_pcm16(_linear_resample(floats, src_rate, dst_rate))


def resample_24k_to_16k(pcm: bytes) -> bytes:
    """Raccourci 24 kHz → 16 kHz (besoin Whisper et Silero)."""
    return resample_pcm16(pcm, 24000, 16000)


# ---------------------------------------------------------------------------
# Transcription Whisper (modèle partagé via le ModelManager)
# ---------------------------------------------------------------------------

def _resolve_whisper(engine: Any):
    """Extrait le ``WhisperModel`` d'un engine du ModelManager.

    Le manager enregistre un ``STTEngineWrapper`` (attribut ``.model`` pointant
    vers le singleton ``get_model()`` de ``src.stt.api.routes``). Si l'engine
    EST déjà un modèle Whisper (cas des tests / usages directs), il est retourné
    tel quel.
    """
    model = getattr(engine, "model", None)
    return model if model is not None else engine


def _write_wav16k(pcm16: bytes, path: str) -> None:
    """Écrit du PCM 16 bits mono 16 kHz dans un fichier WAV (format Whisper)."""
    with wave.open(path, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)  # PCM 16 bits
        wav_file.setframerate(16000)
        wav_file.writeframes(pcm16)


def _transcribe_sync(whisper: Any, wav_path: str, language: Optional[str]) -> str:
    """Appel bloquant de ``whisper.transcribe`` (exécuté hors event loop)."""
    segments, _info = whisper.transcribe(wav_path, language=language)
    return " ".join(segment.text for segment in segments).strip()


async def transcribe_pcm16_24k(
    pcm24: bytes,
    model_manager: Any,
    language: Optional[str] = None,
) -> str:
    """Transcrit une utérance PCM 24 kHz via le Whisper PARTAGÉ.

    Pipeline : resample 24k→16k (soxr ou fallback numpy) → WAV temp →
    ``model_manager.process_request(ModelType.STT, ...)`` → texte.

    Args:
        pcm24: utérance PCM 16 bits / 24 kHz / mono (format OWUI).
        model_manager: instance de ``ModelManager`` (app.state.model_manager).
        language: code langue ISO pour Whisper ; ``None`` = détection auto.

    Returns:
        Le transcript (chaîne, possiblement vide si audio silencieux).

    Raises:
        RuntimeError: si aucun ModelManager n'est fourni.
        Exception: propagée de la transcription (gérée par l'appelant).
    """
    if model_manager is None:
        raise RuntimeError("ModelManager indisponible pour la transcription")
    if not pcm24:
        return ""

    from src.core.model_manager import ModelType

    # 1) Resample 24 kHz → 16 kHz (fréquence native de Whisper).
    pcm16 = resample_24k_to_16k(pcm24)

    # 2) WAV temporaire (faster-whisper attend un chemin fichier).
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        _write_wav16k(pcm16, tmp_path)

        # 3) Transcription via le modèle partagé (swap/gestion de file délégués
        #    au ModelManager — le Whisper du singleton get_model() est utilisé).
        async def _request(engine: Any) -> str:
            whisper = _resolve_whisper(engine)
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, _transcribe_sync, whisper, tmp_path, language)

        transcript = await model_manager.process_request(ModelType.STT, _request)
        logger.info(
            "[REALTIME] Transcription: %d octets PCM 24k → %.0f caractères",
            len(pcm24), len(transcript or ""),
        )
        return transcript or ""
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

"""Pont audio entre les mondes 24 kHz (OWUI) et 16 kHz (Whisper/Silero).

Fonctions de resample PCM 16 bits mono :
- ``resample_pcm16`` : 24 kHz ↔ 16 kHz via ``soxr`` si disponible, sinon
  interpolation linéaire numpy (fallback sans dépendance).

La transcription Whisper et la file TTS XTTS sont branchées dans les étapes
suivantes (models partagés via le ``ModelManager`` — jamais d'instanciation
locale).
"""

import logging
from typing import Optional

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

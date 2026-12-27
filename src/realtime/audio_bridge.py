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
import base64
import logging
import os
import re
import tempfile
import wave
from typing import Any, Callable, List, Optional

import numpy as np

from . import protocol

logger = logging.getLogger(__name__)

# Rate flag soxr : VHQ (very high quality), sans changement de tempo.
# IMPORTANT : soxr-python n'accepte QUE "QQ", "LQ", "MQ", "HQ", "VHQ"
# (ou les constantes entières correspondantes). Toute autre chaîne
# (ex. "very_high") lève une exception à CHAQUE appel.
_SOXR_QUALITY = "VHQ"

# Un seul warning de fallback est journalisé par processus (pas un par
# chunk audio — sinon des centaines de warnings identiques en prod).
_soxr_failure_logged = False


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
        global _soxr_failure_logged
        try:
            import soxr

            floats = soxr.resample(floats, src_rate, dst_rate, quality=_SOXR_QUALITY)
            return _float_to_pcm16(floats)
        except Exception as e:  # soxr présent mais en échec : fallback numpy
            if not _soxr_failure_logged:
                _soxr_failure_logged = True
                logger.warning(
                    "[REALTIME] soxr en échec (%s) — fallback linéaire numpy "
                    "(avertissement journalisé une seule fois)", e,
                )
            else:
                logger.debug("[REALTIME] soxr en échec (%s) — fallback numpy", e)

    return _float_to_pcm16(_linear_resample(floats, src_rate, dst_rate))


def resample_24k_to_16k(pcm: bytes) -> bytes:
    """Raccourci 24 kHz → 16 kHz (besoin Whisper et Silero)."""
    return resample_pcm16(pcm, 24000, 16000)


# ---------------------------------------------------------------------------
# Streaming audio vers le client (chunks PCM 24 kHz base64)
# ---------------------------------------------------------------------------

# Taille de chunk envoyée à OWUI : 100 ms de PCM 24 kHz mono 16 bits
# (4800 octets) — dans la fourchette recommandée 50-100 ms.
AUDIO_CHUNK_MS = 100
AUDIO_CHUNK_BYTES_24K = 24000 * AUDIO_CHUNK_MS // 1000 * 2  # 4800 octets


def iter_pcm_chunks(pcm: bytes, chunk_bytes: int = AUDIO_CHUNK_BYTES_24K):
    """Découpe du PCM en chunks de ``chunk_bytes`` (dernier chunk inclus)."""
    for offset in range(0, len(pcm), chunk_bytes):
        yield pcm[offset:offset + chunk_bytes]


def read_wav_as_pcm16(path: str, target_rate: int = 24000) -> bytes:
    """Lit un fichier WAV en PCM 16 bits mono à ``target_rate`` Hz.

    XTTS-v2 sort nativement du 24 kHz (aucun resample attendu) ; si le WAV a
    une autre fréquence (cas limite), un resample est appliqué.
    """
    with wave.open(path, "rb") as wav_file:
        n_channels = wav_file.getnchannels()
        sampwidth = wav_file.getsampwidth()
        framerate = wav_file.getframerate()
        pcm = wav_file.readframes(wav_file.getnframes())

    if sampwidth != 2:
        raise ValueError(f"WAV attendu en PCM 16 bits, reçu {sampwidth * 8} bits")

    # Mono attendu ; si stéréo, on prend le canal gauche.
    if n_channels > 1:
        samples = np.frombuffer(pcm, dtype="<i2").reshape(-1, n_channels)
        pcm = samples[:, 0].tobytes()

    if framerate != target_rate:
        pcm = resample_pcm16(pcm, framerate, target_rate)
    return pcm


async def synthesize_text_pcm16(
    text: str,
    model_manager: Any,
    voice: Optional[str] = None,
    language: str = "fr",
    speed: float = 1.0,
) -> bytes:
    """Synthétise un texte via le XTTS PARTAGÉ → PCM 24 kHz mono.

    Passe par ``model_manager.process_request(ModelType.TTS, ...)`` : le swap,
    la file et l'éviction OOM sont gérés par le manager — le modèle n'est jamais
    instancié ici. La résolution de la voix (``fr_fr_denise`` par défaut) suit
    la logique existante de ``TTSEngine.synthesize(voice=...)``.

    Returns:
        PCM 16 bits / 24 kHz / mono (bytes).
    """
    if model_manager is None:
        raise RuntimeError("ModelManager indisponible pour la synthèse")
    text = (text or "").strip()
    if not text:
        return b""

    from src.core.model_manager import ModelType

    async def _request(engine: Any) -> dict:
        return await engine.synthesize(
            text=text,
            language=language,
            speed=speed,
            voice=voice,
        )

    # evict_on_oom : en cas d'OOM CUDA, le manager décharge STT puis réessaie
    # (même stratégie que l'endpoint TTS batch existant).
    result = await model_manager.process_request(ModelType.TTS, _request, evict_on_oom=True)
    audio_path = result.get("audio_path") if isinstance(result, dict) else None
    if not audio_path or not os.path.exists(audio_path):
        raise RuntimeError(f"Synthèse TTS sans fichier audio produit: {result!r}")

    pcm = read_wav_as_pcm16(audio_path, target_rate=24000)
    logger.info("[REALTIME] Synthèse TTS: %.40s → %d octets PCM 24k", text, len(pcm))
    return pcm


# ---------------------------------------------------------------------------
# File TTS phrase par phrase (streaming 24 kHz vers OWUI)
# ---------------------------------------------------------------------------

# Découpage en phrases : ponctuation forte suivie d'un espace, ou saut de ligne.
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?…])\s+|\n+")
# Longueur maximale d'une phrase synthétisée d'un bloc (XTTS tolère 5000
# caractères, mais des blocs plus courts latencyment meilleurs).
_MAX_SENTENCE_CHARS = 400


def split_sentences(text: str) -> List[str]:
    """Découpe un texte en phrases pour la synthèse unitaire XTTS.

    - Coupe sur ``. ! ? …`` suivis d'un espace, ou sur saut de ligne ;
    - les blocs trop longs (> ``_MAX_SENTENCE_CHARS``) sont découpés aux
      espaces les plus proches pour rester synthétisables rapidement ;
    - les phrases vides sont éliminées.
    """
    if not text or not text.strip():
        return []

    raw_sentences = [s.strip() for s in _SENTENCE_BOUNDARY_RE.split(text) if s and s.strip()]

    sentences: List[str] = []
    for sentence in raw_sentences:
        if len(sentence) <= _MAX_SENTENCE_CHARS:
            sentences.append(sentence)
            continue
        # Bloc long : découpe aux espaces (gap maximal <= _MAX_SENTENCE_CHARS).
        while len(sentence) > _MAX_SENTENCE_CHARS:
            cut = sentence.rfind(" ", 0, _MAX_SENTENCE_CHARS)
            if cut <= 0:
                cut = _MAX_SENTENCE_CHARS
            sentences.append(sentence[:cut].strip())
            sentence = sentence[cut:].strip()
        if sentence:
            sentences.append(sentence)
    return sentences


async def speak_text_over_ws(
    send_text: Callable,
    text: str,
    model_manager: Any,
    item_id: str,
    response_id: str,
    voice: Optional[str] = None,
    language: str = "fr",
) -> int:
    """Synthétise un texte phrase par phrase et le streame en PCM 24 kHz.

    Pour chaque phrase : ``response.output_audio_transcript.delta`` (OWUI affiche le
    texte) puis XTTS partagé → WAV → PCM 24 kHz → chunks ``response.output_audio.delta``
    en base64 (100 ms). En fin de file : ``response.output_audio.done`` puis
    ``response.output_audio_transcript.done``.

    Args:
        send_text: coroutine d'envoi d'un événement JSON sérialisé.
        text: réponse du chat OWUI à prononcer.
        model_manager: ModelManager (XTTS partagé — jamais d'instanciation).
        item_id / response_id: identifiants du tour de réponse.
        voice / language: voix XTTS (ex. ``fr_fr_denise``) et langue.

    Returns:
        Le nombre de phrases synthétisées.

    Raises:
        Exception: propagée de la synthèse (gérée par l'appelant qui émet un
        événement ``error``).
    """
    sentences = split_sentences(text)
    if not sentences:
        return 0

    spoken_count = 0
    for sentence in sentences:
        # Texte prononcé avant l'audio (OWUI l'affiche en stream).
        await send_text(protocol.audio_transcript_delta_event(
            sentence, item_id=item_id, response_id=response_id,
        ).to_json())
        pcm = await synthesize_text_pcm16(
            sentence, model_manager, voice=voice, language=language,
        )
        for chunk in iter_pcm_chunks(pcm):
            await send_text(protocol.audio_delta_event(
                base64.b64encode(chunk).decode("ascii"),
                item_id=item_id, response_id=response_id,
            ).to_json())
        spoken_count += 1

    await send_text(protocol.audio_done_event(
        item_id=item_id, response_id=response_id,
    ).to_json())
    await send_text(protocol.audio_transcript_done_event(
        text.strip(), item_id=item_id, response_id=response_id,
    ).to_json())
    logger.info("[REALTIME] File TTS terminée: %d phrases prononcées", spoken_count)
    return spoken_count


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


def _transcribe_sync(whisper: Any, wav_path: str, language: Optional[str]):
    """Appel bloquant de ``whisper.transcribe`` (exécuté hors event loop).

    Returns:
        ``(texte, probabilité_de_langue)`` — la probabilité est ``None`` si le
        modèle ne la fournit pas (utilisée pour rejeter les hallucinations
        d'écho : probabilité faible vs vraie parole > 0,95).
    """
    segments, info = whisper.transcribe(wav_path, language=language)
    text = " ".join(segment.text for segment in segments).strip()
    probability = getattr(info, "language_probability", None)
    return text, (float(probability) if probability is not None else None)


async def transcribe_pcm16_24k(
    pcm24: bytes,
    model_manager: Any,
    language: Optional[str] = None,
) -> str:
    """Transcrit une utérance PCM 24 kHz — texte seul.

    Variante simple de :func:`transcribe_pcm16_24k_with_confidence` (qui
    retourne aussi la probabilité de langue pour le filtrage anti-écho).
    """
    text, _probability = await transcribe_pcm16_24k_with_confidence(
        pcm24, model_manager, language
    )
    return text


async def transcribe_pcm16_24k_with_confidence(
    pcm24: bytes,
    model_manager: Any,
    language: Optional[str] = None,
):
    """Transcrit une utérance PCM 24 kHz via le Whisper PARTAGÉ.

    Pipeline : resample 24k→16k (soxr ou fallback numpy) → WAV temp →
    ``model_manager.process_request(ModelType.STT, ...)`` → texte + confiance.

    Args:
        pcm24: utérance PCM 16 bits / 24 kHz / mono (format OWUI).
        model_manager: instance de ``ModelManager`` (app.state.model_manager).
        language: code langue ISO pour Whisper ; ``None`` = détection auto.

    Returns:
        ``(transcript, probabilité_de_langue)`` — transcript chaîne (possiblement
        vide si audio silencieux), probabilité ``float`` ou ``None`` si le
        modèle ne la fournit pas.

    Raises:
        RuntimeError: si aucun ModelManager n'est fourni.
        Exception: propagée de la transcription (gérée par l'appelant).
    """
    if model_manager is None:
        raise RuntimeError("ModelManager indisponible pour la transcription")
    if not pcm24:
        return "", None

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
        async def _request(engine: Any):
            whisper = _resolve_whisper(engine)
            loop = asyncio.get_event_loop()
            return await loop.run_in_executor(None, _transcribe_sync, whisper, tmp_path, language)

        transcript, probability = await model_manager.process_request(ModelType.STT, _request)
        logger.info(
            "[REALTIME] Transcription: %d octets PCM 24k → %.0f caractères "
            "(probabilité langue=%s)",
            len(pcm24), len(transcript or ""),
            f"{probability:.2f}" if probability is not None else "n/d",
        )
        return transcript or "", probability
    finally:
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

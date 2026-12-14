"""XTTS-v2 wrapper via the idiap fork (coqui-tts)."""

import logging
import os
import tempfile
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Optional

from .config import config

logger = logging.getLogger(__name__)

# XTTS-v2 supported languages (17 languages)
XTTS_V2_LANGUAGES = [
    "en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru", "nl",
    "cs", "ar", "zh-cn", "ja", "hu", "ko", "hi"
]


class SpeakerResolutionError(Exception):
    """Erreur levée quand la résolution de la voix échoue.

    Levée par :func:`resolve_speaker` quand aucun WAV de référence
    exploitable n'est trouvé (voix nommée inexistante ET voix par défaut
    absente du disque). Les routes TTS la traduisent en erreur 400
    actionnable (jamais un 500 nu).
    """


# Voix standard de l'API TTS OpenAI — n'ont pas d'équivalent XTTS.
# Envoyées par défaut par certains clients (libs openai, Open WebUI) :
# elles retombent sur la voix par défaut du container (log INFO dédié).
_OPENAI_STANDARD_VOICES = frozenset(
    {"alloy", "echo", "fable", "onyx", "nova", "shimmer"}
)


def resolve_speaker(voice: Optional[str] = None) -> str:
    """Résout le WAV de référence à passer à XTTS-v2 (synthèse zero-shot).

    Ordre de résolution :
      1. ``voice`` existe déjà comme chemin de fichier (WAV) → utilisé tel quel.
      2. ``voice`` est un nom de voix existant (ex. "fr_homme") →
         ``<TTS_CUSTOM_SPEAKERS_DIR>/<voice>.wav`` puis
         ``<TTS_SPEAKER_DIR>/<voice>.wav`` (voix personnalisées montées
         depuis ./voices/ sur l'hôte, puis voix embarquées espeak du build,
         cf. Docker/dockerfile et GET /tts/voices). Le répertoire custom
         est prioritaire : si les deux contiennent le même nom, la voix
         custom gagne.
      3. Tout ``voice`` inconnu (nom absent des deux répertoires, voix
         OpenAI standard comme "alloy", ou aucun voice fourni) → voix par
         défaut ``config.default_speaker`` avec un log WARN (INFO pour les
         voix OpenAI standard, envoi attendu de la part des clients OpenAI).
         Choix volontairement permissif : aucun client ne casse sur un 400.

    Args:
        voice: Nom de voix ou chemin WAV fourni par le client (optionnel).

    Returns:
        Chemin absolu du WAV de référence existant.

    Raises:
        SpeakerResolutionError: voix par défaut absente du disque
            (seul cas d'échec — le fallback couvre tout le reste).
    """
    speaker_dir = config.speaker_dir
    custom_speaker_dir = config.custom_speaker_dir

    if voice:
        # Cas 1 : chemin explicite vers un WAV existant
        if os.path.isfile(voice):
            logger.debug("[TTS] Voix fournie par chemin: %s", voice)
            return os.path.abspath(voice)

        # Cas 2 : nom de voix → custom d'abord, puis speaker_dir (espeak)
        candidate = os.path.join(custom_speaker_dir, f"{voice}.wav")
        if os.path.isfile(candidate):
            logger.debug("[TTS] Voix résolue depuis le nom '%s' (custom): %s", voice, candidate)
            return os.path.abspath(candidate)

        candidate = os.path.join(speaker_dir, f"{voice}.wav")
        if os.path.isfile(candidate):
            logger.debug("[TTS] Voix résolue depuis le nom '%s': %s", voice, candidate)
            return os.path.abspath(candidate)

        # Cas 3 : voice inconnu → fallback voix par défaut (jamais de 400).
        # Voix OpenAI standard (alloy, echo, ...) : INFO ; tout autre nom :
        # WARN (probablement une erreur de configuration côté client).
        default_speaker = config.default_speaker
        if voice.lower() in _OPENAI_STANDARD_VOICES:
            logger.info(
                "[TTS] Voix OpenAI '%s' non native (pas d'équivalent XTTS), "
                "utilisation de la voix par défaut: %s",
                voice,
                default_speaker,
            )
        else:
            logger.warning(
                "[TTS] Voix '%s' inconnue (recherché '%s.wav' dans %s puis %s), "
                "fallback vers la voix par défaut: %s. Consultez GET /tts/voices "
                "pour la liste des voix disponibles, ou déposez un '%s.wav' "
                "dans %s (voix custom) ou %s (voix espeak).",
                voice,
                voice,
                custom_speaker_dir,
                speaker_dir,
                default_speaker,
                voice,
                custom_speaker_dir,
                speaker_dir,
            )

    # Voix par défaut (baked into the image at build time)
    default_speaker = config.default_speaker
    if not os.path.isfile(default_speaker):
        raise SpeakerResolutionError(
            f"Default voice not found at '{default_speaker}'. "
            f"The reference WAV is generated during the Docker build "
            f"(espeak-ng, cf. Docker/dockerfile). Rebuild the image or set "
            f"TTS_DEFAULT_SPEAKER to an existing WAV file."
        )
    if not voice:
        logger.info(
            "[TTS] Voix par défaut utilisée (aucun speaker fourni dans la requête): %s",
            default_speaker,
        )
    return os.path.abspath(default_speaker)


class TTSEngine:
    """Wrapper for XTTS-v2 via the idiap/coqui-ai-TTS fork.

    Manages loading, synthesis and unloading of the TTS model.
    """

    def __init__(self, model_name: Optional[str] = None):
        """Initialize the TTS engine.

        Args:
            model_name: XTTS-v2 model name (defaults to config.model_name)
        """
        self.model_name = model_name or config.model_name
        self.model = None
        self._loaded = False

    async def load(self):
        """Load the XTTS-v2 model on GPU."""
        if self._loaded:
            logger.info("[TTS] Modèle déjà chargé")
            return

        # Importing .config sets TTS_HOME before the coqui-tts package is
        # imported below, so models are downloaded into the volume-backed
        # model directory (TTS_MODEL_DIR) instead of ~/.local/share/tts.
        from .config import config as _config  # noqa: F401

        logger.info(
            "[TTS] Chargement XTTS-v2 (%s, device=%s)...",
            self.model_name,
            config.device,
        )

        start_time = perf_counter()
        try:
            from TTS.api import TTS

            self.model = TTS(self.model_name).to(config.device)
            self._loaded = True

            elapsed = perf_counter() - start_time
            logger.info(
                "[TTS] XTTS-v2 chargé en %.1fs — VRAM GPU: libre=%.2f Go",
                elapsed,
                self._vram_free_gb(),
            )
        except Exception as e:
            elapsed = perf_counter() - start_time
            self._loaded = False
            if self._is_missing_torch_error(e):
                logger.error(
                    "[TTS] Échec du chargement après %.1fs — PyTorch/Torchaudio "
                    "manquants dans l'environnement (torch ou torchaudio). "
                    "Ces libs sont épinglées (torch==2.5.1+cu121, "
                    "torchaudio==2.5.1+cu121) dans Docker/dockerfile "
                    "(installation depuis l'index CUDA cu121) et vérifiées en "
                    "fin de build. Vérifiez que l'image a été reconstruite après "
                    "la mise à jour des dépendances (docker compose build --no-cache) "
                    "et consultez docs/DEPLOYMENT.md (encart versions torch). "
                    "Erreur d'origine: %s",
                    elapsed,
                    e,
                )
            elif self._is_license_error(e):
                logger.error(
                    "[TTS] Échec du chargement après %.1fs — Licence CPML non acceptée. "
                    "Le fork idiap de coqui-tts nécessite l'acceptation de la licence "
                    "non-commerciale CPML au premier téléchargement du modèle XTTS-v2. "
                    "En environnement headless (container sans stdin), l'invite interactive "
                    "échoue avec 'EOF when reading a line'. "
                    "Solution : définir la variable d'environnement COQUI_TOS_AGREED=1 "
                    "dans le compose.yaml ou le .env (cf. docs/ENV_CONFIG.md), ou accepter "
                    "la licence manuellement via 'docker exec -it stt-container python -c \"from TTS.utils.manage import TTSManager; TTSManager().download_model(\\\"tts_models/multilingual/multi-dataset/xtts_v2\\\")\"'. "
                    "Erreur d'origine: %s",
                    elapsed,
                    e,
                )
            else:
                logger.error("[TTS] Échec du chargement après %.1fs: %s", elapsed, e)
            raise

    @staticmethod
    def _is_missing_torch_error(exc: BaseException) -> bool:
        """True if the exception indicates torch/torchaudio is missing.

        coqui-tts raises this at ``from TTS.api import TTS`` time when either
        library is absent; it may surface as ModuleNotFoundError (torchaudio)
        or as an ImportError whose message mentions PyTorch/Torchaudio.
        """
        if isinstance(exc, ModuleNotFoundError):
            name = (exc.name or "")
            return name == "torch" or name.startswith("torch.") or name == "torchaudio" or name.startswith("torchaudio.")
        msg = str(exc).lower()
        return "pytorch" in msg or "torchaudio" in msg

    @staticmethod
    def _is_license_error(exc: BaseException) -> bool:
        """True if the exception indicates a license agreement failure.

        The idiap fork of coqui-tts requires accepting the CPML non-commercial
        license. If the env var COQUI_TOS_AGREED is not set, the library tries
        to read from stdin, which fails in headless containers with EOFError.
        """
        if isinstance(exc, EOFError):
            return True
        msg = str(exc).lower()
        return "license" in msg or "cpml" in msg or "terms of service" in msg

    def unload_sync(self):
        """Unload the model and free VRAM (synchronous — callable from worker threads).

        Unlike :meth:`unload`, this method is a plain synchronous function that
        can be called from a ``ThreadPoolExecutor`` worker thread without
        needing an event loop.  All operations (model deletion, CUDA cache
        release) are already synchronous internally.
        """
        if not self._loaded:
            return

        logger.info("[TTS] Déchargement XTTS-v2 (sync)...")

        try:
            del self.model
            self.model = None
            self._loaded = False

            # Clear GPU memory
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()

            logger.info(
                "[TTS] XTTS-v2 déchargé (sync) — VRAM GPU: libre=%.2f Go",
                self._vram_free_gb(),
            )
        except Exception as e:
            logger.warning("[TTS] Erreur pendant le déchargement (sync): %s", e)
            self.model = None
            self._loaded = False

    async def unload(self):
        """Unload the model and free VRAM (async wrapper for compatibility).

        Delegates to :meth:`unload_sync` — the actual work is fully
        synchronous; this thin async wrapper exists for callers that
        ``await engine.unload()`` from the event loop.
        """
        self.unload_sync()

    @staticmethod
    def _vram_free_gb() -> float:
        """Free GPU VRAM in GB (device-wide). Returns 0 if unavailable."""
        try:
            import torch
            if torch.cuda.is_available():
                free, _total = torch.cuda.mem_get_info(0)
                return round(free / (1024 ** 3), 2)
        except Exception:
            pass
        return 0.0

    async def synthesize(
        self,
        text: str,
        language: str = "fr",
        speaker_wav: Optional[str] = None,
        speed: float = 1.0,
        voice: Optional[str] = None,
    ) -> dict:
        """Synthesize text to audio.

        Args:
            text: Text to synthesize
            language: Language code (ISO 639-1)
            speaker_wav: Path to speaker reference WAV file (optional,
                prioritaire — clonage vocal explicite, inchangé)
            speed: Playback speed (0.5 to 2.0)
            voice: Voice name or path (optional). Used only when
                ``speaker_wav`` is not provided. See
                :func:`resolve_speaker` for the resolution order and
                :exc:`SpeakerResolutionError` semantics.

        Returns:
            dict with: audio_path, duration, processing_time, gpu_peak_memory_mb

        Raises:
            SpeakerResolutionError: only when the default voice itself is
                missing from disk (unknown voice names fall back to the
                default voice with a WARN log — see resolve_speaker).
        """
        if not self._loaded:
            raise RuntimeError("TTS model not loaded. Call load() first.")

        # Résolution de la voix : speaker_wav explicite > voice > défaut.
        # XTTS-v2 exige TOUJOURS un WAV de référence pour le zero-shot ;
        # sans lui la synthèse échoue avec "Neither speaker_wav nor
        # speaker_id was specified".
        resolved_speaker = speaker_wav or resolve_speaker(voice)

        logger.info(
            "[TTS] Synthèse: texte='%.50s' (len=%d), langue=%s, speed=%s",
            text,
            len(text),
            language,
            speed,
        )

        start_time = perf_counter()

        try:
            # Prepare output path
            output_dir = config.output_dir
            os.makedirs(output_dir, exist_ok=True)

            current_datetime = datetime.now().strftime("%y%m%d_%H%M%S")
            output_filename = f"tts_{current_datetime}.wav"
            audio_path = os.path.join(output_dir, output_filename)

            # Synthesize
            self.model.tts_to_file(
                text=text,
                language=language,
                speaker_wav=resolved_speaker,
                speed=speed,
                file_path=audio_path,
            )

            processing_time = perf_counter() - start_time

            # Get audio duration
            duration = self._get_audio_duration(audio_path)

            # Get GPU peak memory
            gpu_peak_memory_mb = self._get_gpu_peak_memory()

            logger.info(
                "[TTS] Synthèse terminée en %.1fs — audio=%.2fs, GPU peak=%.0f MB",
                processing_time,
                duration,
                gpu_peak_memory_mb,
            )

            return {
                "audio_path": audio_path,
                "duration": duration,
                "processing_time": processing_time,
                "gpu_peak_memory_mb": gpu_peak_memory_mb,
            }

        except Exception as e:
            logger.error(f"[TTS] Synthesis failed: {e}")
            raise

    def _get_audio_duration(self, filepath: str) -> float:
        """Get audio duration in seconds."""
        try:
            import wave
            with wave.open(filepath, 'rb') as wf:
                frames = wf.getnframes()
                rate = wf.getframerate()
                return frames / rate
        except Exception:
            # Fallback: use ffprobe
            try:
                import subprocess
                result = subprocess.run(
                    [
                        "ffprobe", "-v", "error",
                        "-show_entries", "format=duration",
                        "-of", "default=noprint_wrappers=1:nokey=1",
                        filepath
                    ],
                    capture_output=True,
                    text=True,
                    timeout=5
                )
                if result.returncode == 0:
                    return float(result.stdout.strip())
            except Exception:
                pass
            return 0.0

    def _get_gpu_peak_memory(self) -> float:
        """Get GPU peak memory usage in MB."""
        try:
            import torch
            if torch.cuda.is_available():
                # Reset peak stats if possible
                if hasattr(torch.cuda, 'reset_peak_memory_stats'):
                    torch.cuda.reset_peak_memory_stats()
                return torch.cuda.max_memory_allocated(0) / (1024 ** 2)
        except Exception:
            pass
        return 0.0

    @property
    def is_loaded(self) -> bool:
        """Check if the model is loaded."""
        return self._loaded

    @property
    def supported_languages(self) -> list:
        """List of languages supported by XTTS-v2.

        Accessible depuis une instance : engine.supported_languages
        (utilisé notamment pour la validation dans les routes).
        """
        return XTTS_V2_LANGUAGES.copy()
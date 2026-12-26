"""VAD serveur (Silero) — détection des tours de parole côté provider.

OWUI impose ``turn_detection`` dans sa config de session : le VAD serveur est
notre responsabilité. Ce wrapper Silero :

- reçoit du PCM 16 bits / 24 kHz / mono (format OWUI) ;
- resample en interne vers 16 kHz (fréquence native de Silero v5, fenêtres de
  512 échantillons ≈ 32 ms) ;
- émet ``speech_started`` dès que la probabilité dépasse le seuil, et
  ``speech_stopped`` (avec l'uttersance complète en PCM 24 kHz) après
  ``silence_ms`` de silence consécutif (défaut 600 ms — REALTIME_VAD_SILENCE_MS).

Le modèle Silero est chargé paresseusement (import dans :func:`_default_model_loader`)
pour que les tests puissent injecter un faux modèle via ``model_loader``.
"""

import logging
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from .audio_bridge import _linear_resample, _pcm16_to_float, resample_pcm16

logger = logging.getLogger(__name__)

# Fenêtre Silero v5 à 16 kHz : 512 échantillons ≈ 32 ms.
WINDOW_SAMPLES_16K = 512
SAMPLE_RATE_16K = 16000
MS_PER_WINDOW_16K = WINDOW_SAMPLES_16K / SAMPLE_RATE_16K * 1000.0  # ≈ 32 ms
# Échantillons 24 kHz correspondant à une fenêtre 16 kHz (ratio 3/2).
SAMPLES_24K_PER_WINDOW = int(WINDOW_SAMPLES_16K * 24000 / SAMPLE_RATE_16K)  # 768

# Types d'événements VAD émis vers la couche session.
VAD_SPEECH_STARTED = "speech_started"
VAD_SPEECH_STOPPED = "speech_stopped"


@dataclass
class VadTurnEvent:
    """Événement de tour de parole émis par le VAD.

    Attributes:
        kind: ``speech_started`` ou ``speech_stopped``.
        audio_pcm24: utérance complète en PCM 24 kHz mono — rempli uniquement
            sur ``speech_stopped``.
    """

    kind: str
    audio_pcm24: bytes = b""


def _default_model_loader() -> Callable[[np.ndarray, int], float]:
    """Charge le modèle Silero VAD et retourne un callable testable.

    Retourne : ``(frame_float32_512, sample_rate) -> probabilité de parole``.
    L'import ``silero_vad`` / ``torch`` est paresseux : le paquet n'est requis
    qu'au premier appel (les tests injectent un faux modèle).
    """
    from silero_vad import load_silero_vad
    import torch

    model = load_silero_vad()

    def _call(frame: np.ndarray, sample_rate: int) -> float:
        tensor = torch.from_numpy(np.ascontiguousarray(frame, dtype=np.float32))
        return float(model(tensor, sample_rate))

    return _call


class SileroRealtimeVAD:
    """Machine à états VAD : silence → parole → silence (fin de tour).

    Usage::

        vad = SileroRealtimeVAD(threshold=0.5, silence_ms=600)
        vad.push(pcm24_bytes)                 # trame OWUI (append)
        for event in vad.process():           # speech_started / speech_stopped
            ...
    """

    def __init__(
        self,
        sample_rate: int = 24000,
        threshold: float = 0.5,
        silence_ms: float = 600.0,
        model_loader: Optional[Callable[[], Callable[[np.ndarray, int], float]]] = None,
    ):
        self.sample_rate = sample_rate
        self.threshold = threshold
        self.silence_ms = silence_ms
        self._model_loader = model_loader or _default_model_loader
        self._model: Optional[Callable[[np.ndarray, int], float]] = None

        # Files d'attente : PCM 24 kHz brut (uttersance) et 16 kHz (fenêtres).
        self._pending_24k = bytearray()
        self._pending_16k = np.empty(0, dtype=np.float32)

        # État de la machine à états.
        self._speech_active = False
        self._silence_ms = 0.0
        self._speech_buffer = bytearray()

    # ------------------------------------------------------------------
    # Chargement du modèle
    # ------------------------------------------------------------------

    def _ensure_model(self) -> None:
        """Charge Silero au premier usage (échec propagé à l'appelant)."""
        if self._model is None:
            logger.info("[REALTIME] Chargement du modèle Silero VAD...")
            self._model = self._model_loader()
            logger.info("[REALTIME] Silero VAD prêt (seuil=%.2f, silence=%dms)",
                        self.threshold, int(self.silence_ms))

    # ------------------------------------------------------------------
    # API publique
    # ------------------------------------------------------------------

    @property
    def speech_active(self) -> bool:
        """True si une utérance est en cours (état CAPTURING côté session)."""
        return self._speech_active

    def push(self, pcm24_bytes: bytes) -> None:
        """Ajoute une trame PCM 24 kHz (``input_audio_buffer.append``)."""
        if not pcm24_bytes:
            return
        self._pending_24k.extend(pcm24_bytes)
        # Resample 24k → 16k pour Silero (fréquence native du modèle v5).
        pcm16 = resample_pcm16(pcm24_bytes, self.sample_rate, SAMPLE_RATE_16K)
        self._pending_16k = np.concatenate(
            [self._pending_16k, _pcm16_to_float(pcm16)]
        )

    def process(self) -> List[VadTurnEvent]:
        """Traite les fenêtres disponibles et retourne les événements VAD.

        Lève l'exception du chargement Silero si le modèle n'est pas chargeable
        (l'appelant décide de remonter ou non l'erreur au client).
        """
        self._ensure_model()
        events: List[VadTurnEvent] = []

        while len(self._pending_16k) >= WINDOW_SAMPLES_16K:
            frame = self._pending_16k[:WINDOW_SAMPLES_16K]
            self._pending_16k = self._pending_16k[WINDOW_SAMPLES_16K:]

            # Trame 24 kHz associée (même durée : 32 ms).
            n_bytes = SAMPLES_24K_PER_WINDOW * 2
            chunk24 = bytes(self._pending_24k[:n_bytes])
            del self._pending_24k[:n_bytes]

            probability = float(self._model(frame, SAMPLE_RATE_16K))
            event = self._update_state(probability, chunk24)
            if event is not None:
                events.append(event)

        return events

    def force_stop(self) -> Optional[VadTurnEvent]:
        """Clôture de tour forcée (``input_audio_buffer.commit``).

        Retourne l'événement ``speech_stopped`` avec l'uttersance courante si
        une parole était en cours, sinon ``None``.
        """
        if not self._speech_active:
            return None
        audio = bytes(self._speech_buffer)
        self._speech_active = False
        self._speech_buffer = bytearray()
        self._silence_ms = 0.0
        return VadTurnEvent(VAD_SPEECH_STOPPED, audio)

    def reset(self) -> None:
        """Vide tous les buffers (``input_audio_buffer.clear`` / annulation)."""
        self._pending_24k = bytearray()
        self._pending_16k = np.empty(0, dtype=np.float32)
        self._speech_active = False
        self._silence_ms = 0.0
        self._speech_buffer = bytearray()

    # ------------------------------------------------------------------
    # Machine à états interne
    # ------------------------------------------------------------------

    def _update_state(self, probability: float, chunk24: bytes) -> Optional[VadTurnEvent]:
        """Met à jour l'états parole/silence pour une fenêtre Silero."""
        if probability >= self.threshold:
            if not self._speech_active:
                # Début de parole : démarre un nouvel utérance.
                self._speech_active = True
                self._speech_buffer = bytearray()
                self._silence_ms = 0.0
                self._speech_buffer.extend(chunk24)
                return VadTurnEvent(VAD_SPEECH_STARTED)
            # Parole en cours : on accumule et on remet le compteur de silence.
            self._silence_ms = 0.0
            self._speech_buffer.extend(chunk24)
            return None

        if self._speech_active:
            self._silence_ms += MS_PER_WINDOW_16K
            self._speech_buffer.extend(chunk24)
            if self._silence_ms >= self.silence_ms:
                # Fin de tour : silence consécutif >= seuil configuré.
                audio = bytes(self._speech_buffer)
                self._speech_active = False
                self._speech_buffer = bytearray()
                self._silence_ms = 0.0
                logger.debug("[REALTIME] Fin de tour détectée (%d octets PCM 24k)", len(audio))
                return VadTurnEvent(VAD_SPEECH_STOPPED, audio)
        return None

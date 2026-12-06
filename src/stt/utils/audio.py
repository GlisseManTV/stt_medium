"""Utilitaires audio."""

import subprocess
import wave


def get_audio_duration(filepath: str) -> float:
    """Get audio duration in seconds using wave module."""
    try:
        with wave.open(filepath, 'rb') as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return frames / rate
    except Exception:
        # Fallback: try with faster-whisper's internal decoder
        try:
            from faster_whisper.audio import decode_audio
            audio = decode_audio(filepath, sampling_rate=16000)
            return len(audio) / 16000
        except Exception:
            return 0.0


def split_audio_chunk(input_path: str, start_sec: float, duration_sec: float, output_path: str):
    """Split audio file into a chunk using ffmpeg via subprocess.
    
    Optimisations:
    - -threads 0: Utilise tous les cœurs CPU disponibles
    - -preset ultrafast: Optimise pour la vitesse (décodage/encodage plus rapide)
    - Format WAV: Optimal pour Whisper (non compressé, pas de perte, décodage rapide)
    """
    cmd = [
        "ffmpeg", "-y",
        "-i", input_path,
        "-ss", str(start_sec),
        "-t", str(duration_sec),
        "-ar", "16000",
        "-ac", "1",
        "-threads", "0",
        "-preset", "ultrafast",
        output_path
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr}")

"""Tests pour les utilitaires audio."""

import pytest
from unittest.mock import Mock, patch, MagicMock, mock_open
import subprocess

from src.stt.utils.audio import get_audio_duration, split_audio_chunk


class TestGetAudioDuration:
    """Tests pour get_audio_duration()."""

    @patch("src.stt.utils.audio.wave.open")
    def test_get_audio_duration_success(self, mock_wave_open):
        """Test récupération durée avec succès."""
        # Mock du fichier wave
        mock_wf = Mock()
        mock_wf.getnframes.return_value = 160000  # 10 secondes à 16kHz
        mock_wf.getframerate.return_value = 16000
        mock_wave_open.return_value.__enter__.return_value = mock_wf

        duration = get_audio_duration("audio.wav")

        assert duration == 10.0
        mock_wave_open.assert_called_once_with("audio.wav", 'rb')

    @patch("src.stt.utils.audio.wave.open")
    def test_get_audio_duration_different_rates(self, mock_wave_open):
        """Test avec différents sample rates."""
        # 44.1kHz, 5 secondes
        mock_wf = Mock()
        mock_wf.getnframes.return_value = 220500
        mock_wf.getframerate.return_value = 44100
        mock_wave_open.return_value.__enter__.return_value = mock_wf

        duration = get_audio_duration("audio.wav")

        assert duration == 5.0

    @patch("src.stt.utils.audio.wave.open")
    def test_get_audio_duration_wave_fails_fallback_success(self, mock_wave_open):
        """Test fallback vers faster-whisper quand wave échoue."""
        # Mock wave.open qui lève une exception
        mock_wave_open.side_effect = Exception("Invalid WAV file")

        # Mock l'import de faster_whisper.audio dans la fonction
        mock_faster_whisper = Mock()
        mock_audio = Mock()
        mock_audio.__len__ = Mock(return_value=80000)
        mock_faster_whisper.audio.decode_audio.return_value = mock_audio

        with patch.dict('sys.modules', {'faster_whisper': mock_faster_whisper, 'faster_whisper.audio': mock_faster_whisper.audio}):
            duration = get_audio_duration("audio.mp3")

            assert duration == 5.0
            mock_faster_whisper.audio.decode_audio.assert_called_once_with("audio.mp3", sampling_rate=16000)

    @patch("src.stt.utils.audio.wave.open")
    def test_get_audio_duration_both_fail_returns_zero(self, mock_wave_open):
        """Test que retourne 0.0 quand les deux méthodes échouent."""
        # Mock wave.open qui lève une exception
        mock_wave_open.side_effect = Exception("Invalid WAV file")

        # Mock l'import de faster_whisper.audio dans la fonction
        mock_faster_whisper = Mock()
        mock_faster_whisper.audio.decode_audio.side_effect = Exception("Decode failed")

        with patch.dict('sys.modules', {'faster_whisper': mock_faster_whisper, 'faster_whisper.audio': mock_faster_whisper.audio}):
            duration = get_audio_duration("audio.xyz")

            assert duration == 0.0

    @patch("src.stt.utils.audio.wave.open")
    def test_get_audio_duration_nonexistent_file(self, mock_wave_open):
        """Test avec fichier inexistant."""
        # Mock wave.open qui lève FileNotFoundError
        mock_wave_open.side_effect = FileNotFoundError("File not found")

        # Mock l'import de faster_whisper.audio dans la fonction
        mock_faster_whisper = Mock()
        mock_faster_whisper.audio.decode_audio.side_effect = FileNotFoundError("File not found")

        with patch.dict('sys.modules', {'faster_whisper': mock_faster_whisper, 'faster_whisper.audio': mock_faster_whisper.audio}):
            duration = get_audio_duration("nonexistent.wav")

            assert duration == 0.0

    @patch("src.stt.utils.audio.wave.open")
    def test_get_audio_duration_zero_frames(self, mock_wave_open):
        """Test avec fichier audio vide (0 frames)."""
        mock_wf = Mock()
        mock_wf.getnframes.return_value = 0
        mock_wf.getframerate.return_value = 16000
        mock_wave_open.return_value.__enter__.return_value = mock_wf

        duration = get_audio_duration("empty.wav")

        assert duration == 0.0


class TestSplitAudioChunk:
    """Tests pour split_audio_chunk()."""

    @patch("src.stt.utils.audio.subprocess.run")
    def test_split_audio_chunk_success(self, mock_subprocess_run):
        """Test découpage audio avec succès."""
        # Mock subprocess.run qui réussit
        mock_result = Mock()
        mock_result.returncode = 0
        mock_subprocess_run.return_value = mock_result

        split_audio_chunk("input.wav", 10.0, 30.0, "output.wav")

        # Vérifier la commande ffmpeg
        mock_subprocess_run.assert_called_once()
        call_args = mock_subprocess_run.call_args[0][0]

        assert call_args[0] == "ffmpeg"
        assert "-y" in call_args
        assert "input.wav" in call_args
        assert "-ss" in call_args
        assert "10.0" in call_args
        assert "-t" in call_args
        assert "30.0" in call_args
        assert "output.wav" in call_args
        # Vérifier les optimisations
        assert "-threads" in call_args
        assert "0" in call_args
        assert "-preset" in call_args
        assert "ultrafast" in call_args

    @patch("src.stt.utils.audio.subprocess.run")
    def test_split_audio_chunk_ffmpeg_fails(self, mock_subprocess_run):
        """Test que lève une exception quand ffmpeg échoue."""
        # Mock subprocess.run qui échoue
        mock_result = Mock()
        mock_result.returncode = 1
        mock_result.stderr = "ffmpeg error: invalid format"
        mock_subprocess_run.return_value = mock_result

        # Devrait lever une exception
        with pytest.raises(RuntimeError) as exc_info:
            split_audio_chunk("input.wav", 0.0, 60.0, "output.wav")

        assert "ffmpeg failed" in str(exc_info.value)
        assert "invalid format" in str(exc_info.value)

    @patch("src.stt.utils.audio.subprocess.run")
    def test_split_audio_chunk_different_params(self, mock_subprocess_run):
        """Test avec différents paramètres."""
        mock_result = Mock()
        mock_result.returncode = 0
        mock_subprocess_run.return_value = mock_result

        split_audio_chunk("test.mp3", 125.5, 45.2, "chunk_5.wav")

        call_args = mock_subprocess_run.call_args[0][0]

        assert "test.mp3" in call_args
        assert "125.5" in call_args
        assert "45.2" in call_args
        assert "chunk_5.wav" in call_args

    @patch("src.stt.utils.audio.subprocess.run")
    def test_split_audio_chunk_checks_audio_format(self, mock_subprocess_run):
        """Test que la commande convertit en 16kHz mono."""
        mock_result = Mock()
        mock_result.returncode = 0
        mock_subprocess_run.return_value = mock_result

        split_audio_chunk("input.wav", 0.0, 30.0, "output.wav")

        call_args = mock_subprocess_run.call_args[0][0]

        # Vérifier les paramètres de format
        assert "-ar" in call_args
        assert "16000" in call_args
        assert "-ac" in call_args
        assert "1" in call_args

    @patch("src.stt.utils.audio.subprocess.run")
    def test_split_audio_chunk_captures_output(self, mock_subprocess_run):
        """Test que subprocess.run capture la sortie."""
        mock_result = Mock()
        mock_result.returncode = 0
        mock_subprocess_run.return_value = mock_result

        split_audio_chunk("input.wav", 0.0, 30.0, "output.wav")

        # Vérifier les kwargs
        kwargs = mock_subprocess_run.call_args[1]
        assert kwargs["capture_output"] is True
        assert kwargs["text"] is True

    @patch("src.stt.utils.audio.subprocess.run")
    def test_split_audio_chunk_zero_duration(self, mock_subprocess_run):
        """Test avec durée zéro."""
        mock_result = Mock()
        mock_result.returncode = 0
        mock_subprocess_run.return_value = mock_result

        split_audio_chunk("input.wav", 0.0, 0.0, "output.wav")

        call_args = mock_subprocess_run.call_args[0][0]
        assert "0.0" in call_args

    @patch("src.stt.utils.audio.subprocess.run")
    def test_split_audio_chunk_large_values(self, mock_subprocess_run):
        """Test avec des valeurs larges."""
        mock_result = Mock()
        mock_result.returncode = 0
        mock_subprocess_run.return_value = mock_result

        split_audio_chunk("input.wav", 3600.0, 600.0, "output.wav")

        call_args = mock_subprocess_run.call_args[0][0]
        assert "3600.0" in call_args
        assert "600.0" in call_args
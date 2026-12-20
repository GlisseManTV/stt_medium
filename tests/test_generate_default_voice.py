"""Tests du script de génération de voix par défaut XTTS-v2.

Couvre :
- Le script produit un WAV valide quand XTTS est mocké.
- resolve_speaker() utilise toujours TTS_DEFAULT_SPEAKER après remplacement
  du fichier par le script ; une voix inconnue lève désormais une erreur
  explicite (plus de fallback silencieux).
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Mock torch avant d'importer les modules (pas de GPU dans les tests).
mock_torch = sys.modules.get('torch')
if not isinstance(mock_torch, MagicMock):
    mock_torch = MagicMock()
mock_torch.cuda.is_available.return_value = False
sys.modules['torch'] = mock_torch

# Mock TTS.api avant d'importer les modules (pas de coqui-tts dans les tests).
mock_tts_module = MagicMock()
mock_tts_api = MagicMock()
mock_tts_class = MagicMock()
mock_tts_api.TTS = mock_tts_class
sys.modules['TTS'] = mock_tts_module
sys.modules['TTS.api'] = mock_tts_api

from src.tts.config import config as tts_config


@pytest.fixture
def isolated_speaker_dir(tmp_path, monkeypatch):
    """Répertoire speakers isolé avec TTS_DEFAULT_SPEAKER patché."""
    speaker_dir = tmp_path / "speakers"
    speaker_dir.mkdir()
    default_wav = speaker_dir / "default_fr.wav"
    # WAV espeak factice (en-tête RIFF minimal)
    default_wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

    # Patch directement l'objet config (pas via variables d'environnement)
    import src.tts.engine as tts_engine
    original_dir = tts_engine.config.speaker_dir
    original_default = tts_engine.config.default_speaker

    tts_engine.config.speaker_dir = str(speaker_dir)
    tts_engine.config.default_speaker = str(default_wav)

    yield speaker_dir

    # Restaurer la config
    tts_engine.config.speaker_dir = original_dir
    tts_engine.config.default_speaker = original_default


class TestGenerateDefaultVoiceScript:
    """Tests du script scripts/generate_default_voice.py."""

    @pytest.fixture(autouse=True)
    def setup_script_module(self):
        """Importe le script une seule fois avec TTS mocké."""
        import scripts.generate_default_voice as gen_script
        self.gen_script = gen_script

    def test_script_produces_valid_wav_with_mocked_xtts(self, isolated_speaker_dir, tmp_path):
        """Le script produit un WAV valide quand XTTS est mocké."""
        # Créer un speaker WAV de référence factice
        speaker_wav = tmp_path / "mon_speaker.wav"
        speaker_wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

        output_path = tmp_path / "output_default_fr.wav"

        # Mock de TTS.api.TTS
        mock_tts_instance = MagicMock()

        def fake_tts_to_file(**kwargs):
            """Simule la synthèse XTTS : écrit un WAV factice."""
            file_path = kwargs["file_path"]
            Path(file_path).write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

        mock_tts_instance.tts_to_file.side_effect = fake_tts_to_file

        # Mock TTS(config.model_name).to(device) → renvoie mock_tts_instance
        mock_tts_class = MagicMock()
        mock_tts_class.return_value.to.return_value = mock_tts_instance

        test_args = [
            "generate_default_voice.py",
            "--speaker-wav", str(speaker_wav),
            "--output", str(output_path),
            "--yes",  # Pas de confirmation interactive
        ]

        # Patch TTS dans le module sys.modules['TTS.api'] (déjà un MagicMock)
        import sys
        tts_api_module = sys.modules['TTS.api']
        original_tts = tts_api_module.TTS
        tts_api_module.TTS = mock_tts_class

        try:
            with patch.object(sys, "argv", test_args):
                exit_code = self.gen_script.main()
        finally:
            tts_api_module.TTS = original_tts

        assert exit_code == 0
        assert output_path.is_file()
        assert output_path.stat().st_size > 0
        # Vérifier que tts_to_file a été appelé avec les bons arguments
        mock_tts_instance.tts_to_file.assert_called_once()
        call_kwargs = mock_tts_instance.tts_to_file.call_args.kwargs
        assert call_kwargs["speaker_wav"] == str(speaker_wav)
        assert call_kwargs["language"] == "fr"
        assert call_kwargs["file_path"] == str(output_path)

    def test_script_uses_fallback_speaker(self, isolated_speaker_dir, tmp_path):
        """Le script utilise le WAV espeak de fallback comme speaker de référence."""
        output_path = tmp_path / "output_default_fr.wav"

        mock_tts_instance = MagicMock()

        def fake_tts_to_file(**kwargs):
            file_path = kwargs["file_path"]
            Path(file_path).write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

        mock_tts_instance.tts_to_file.side_effect = fake_tts_to_file

        # Mock TTS(config.model_name).to(device) → renvoie mock_tts_instance
        mock_tts_class = MagicMock()
        mock_tts_class.return_value.to.return_value = mock_tts_instance

        test_args = [
            "generate_default_voice.py",
            "--use-fallback-speaker",
            "--output", str(output_path),
            "--yes",
        ]

        # Patch TTS dans le module sys.modules['TTS.api'] (déjà un MagicMock)
        import sys
        tts_api_module = sys.modules['TTS.api']
        original_tts = tts_api_module.TTS
        tts_api_module.TTS = mock_tts_class

        try:
            with patch.object(sys, "argv", test_args):
                exit_code = self.gen_script.main()
        finally:
            tts_api_module.TTS = original_tts

        assert exit_code == 0
        assert output_path.is_file()
        # Vérifier que le speaker_wav utilisé est bien le fallback espeak
        call_kwargs = mock_tts_instance.tts_to_file.call_args.kwargs
        assert call_kwargs["speaker_wav"] == str(tts_config.default_speaker)

    def test_script_fails_without_speaker_argument(self, isolated_speaker_dir):
        """Le script échoue si ni --speaker-wav ni --use-fallback-speaker n'est fourni."""
        test_args = ["generate_default_voice.py"]

        with patch.object(sys, "argv", test_args):
            with pytest.raises(SystemExit) as exc_info:
                self.gen_script.main()

        # argparse appelle sys.exit(2) sur erreur
        assert exc_info.value.code == 2


class TestResolveSpeakerAfterReplacement:
    """Vérifie que resolve_speaker() fonctionne après remplacement du fichier."""

    def test_resolve_speaker_uses_default_after_file_replacement(self, isolated_speaker_dir):
        """resolve_speaker() utilise toujours TTS_DEFAULT_SPEAKER après remplacement."""
        from src.tts.engine import resolve_speaker

        default_wav = isolated_speaker_dir / "default_fr.wav"

        # Remplacer le fichier espeak par un "sample XTTS" factice
        default_wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt XTTS_SAMPLE")

        # resolve_speaker doit toujours retourner le chemin du fichier par défaut
        result = resolve_speaker()
        assert result == str(default_wav)

        # Vérifier que le contenu du fichier a bien été remplacé
        assert default_wav.read_bytes().startswith(b"RIFF")
        assert b"XTTS_SAMPLE" in default_wav.read_bytes()

    def test_resolve_speaker_with_named_voice_after_default_replacement(self, isolated_speaker_dir):
        """resolve_speaker() fonctionne pour les voix nommées après remplacement du défaut."""
        from src.tts.engine import resolve_speaker

        # Créer une voix nommée
        named_wav = isolated_speaker_dir / "alice.wav"
        named_wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt ")

        # Remplacer le défaut
        default_wav = isolated_speaker_dir / "default_fr.wav"
        default_wav.write_bytes(b"RIFF\x24\x00\x00\x00WAVEfmt XTTS_SAMPLE")

        # La voix nommée doit toujours fonctionner
        result = resolve_speaker("alice")
        assert result == str(named_wav)

        # Une voix inconnue lève désormais une erreur explicite (plus de
        # fallback silencieux vers le défaut — cf. resolve_speaker).
        from src.tts.engine import SpeakerResolutionError
        with pytest.raises(SpeakerResolutionError):
            resolve_speaker("voix_inconnue")

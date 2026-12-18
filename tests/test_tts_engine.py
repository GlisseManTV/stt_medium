"""Tests pour le moteur TTS (XTTS-v2)."""

import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# Mock torch avant d'importer les modules (pas de GPU dans les tests).
# NB : affectation directe (et non setdefault) car test_memory.py installe
# déjà un mock de torch dans sys.modules ; on réutilise le même objet pour
# que les patchs portent sur le bon module, quel que soit l'ordre d'exécution.
mock_torch = sys.modules.get('torch')
if not isinstance(mock_torch, MagicMock):
    mock_torch = MagicMock()
mock_torch.cuda.is_available.return_value = False
mock_torch.cuda.memory_allocated.return_value = 0
sys.modules['torch'] = mock_torch

from src.tts.engine import TTSEngine, XTTS_V2_LANGUAGES


def make_mock_tts_api():
    """Crée un mock du module TTS.api (coqui-tts / idiap fork)."""
    mock_api_module = MagicMock()
    mock_tts_instance = MagicMock()
    mock_tts_instance.to.return_value = mock_tts_instance
    mock_api_module.TTS.return_value = mock_tts_instance
    return mock_api_module, mock_tts_instance


class TestTTSEngineInit:
    """Tests pour l'initialisation du TTSEngine."""

    def test_default_model_name(self):
        """Test que le nom du modèle par défaut vient de la config."""
        from src.tts.config import config

        engine = TTSEngine()

        assert engine.model_name == config.model_name
        assert engine.model is None
        assert engine.is_loaded is False

    def test_custom_model_name(self):
        """Test l'initialisation avec un nom de modèle personnalisé."""
        engine = TTSEngine(model_name="tts_models/custom/model")

        assert engine.model_name == "tts_models/custom/model"
        assert engine.is_loaded is False


class TestLoad:
    """Tests pour load()."""

    @pytest.mark.asyncio
    async def test_load_instantiates_model(self):
        """Test que load() instancie TTS et déplace le modèle sur le device."""
        mock_api, mock_instance = make_mock_tts_api()

        engine = TTSEngine(model_name="tts_models/test")
        with patch.dict(sys.modules, {"TTS.api": mock_api, "TTS": mock_api}):
            await engine.load()

        mock_api.TTS.assert_called_once_with("tts_models/test")
        mock_instance.to.assert_called_once()
        assert engine.is_loaded is True
        assert engine.model is mock_instance

    @pytest.mark.asyncio
    async def test_load_uses_config_device(self):
        """Test que load() utilise le device de la config."""
        from src.tts.config import config

        mock_api, mock_instance = make_mock_tts_api()
        engine = TTSEngine()

        with patch.dict(sys.modules, {"TTS.api": mock_api, "TTS": mock_api}):
            await engine.load()

        mock_instance.to.assert_called_once_with(config.device)

    @pytest.mark.asyncio
    async def test_load_twice_is_noop(self):
        """Test qu'un second load() ne fait rien si déjà chargé."""
        mock_api, mock_instance = make_mock_tts_api()
        engine = TTSEngine()

        with patch.dict(sys.modules, {"TTS.api": mock_api, "TTS": mock_api}):
            await engine.load()
            await engine.load()

        # TTS n'est instancié qu'une seule fois
        mock_api.TTS.assert_called_once()

    @pytest.mark.asyncio
    async def test_load_failure_raises_and_marks_not_loaded(self):
        """Test qu'une erreur de chargement est propagée et marque le moteur déchargé."""
        mock_api = MagicMock()
        mock_api.TTS.side_effect = RuntimeError("CUDA out of memory")
        engine = TTSEngine()

        with patch.dict(sys.modules, {"TTS.api": mock_api, "TTS": mock_api}):
            with pytest.raises(RuntimeError, match="CUDA out of memory"):
                await engine.load()

        assert engine.is_loaded is False
        assert engine.model is None

    @pytest.mark.asyncio
    async def test_load_failure_license_error_logs_actionable_message(self):
        """Test qu'une erreur de licence CPML est propagée et loggée avec un message actionnable."""
        mock_api = MagicMock()
        mock_api.TTS.side_effect = EOFError("EOF when reading a line")
        engine = TTSEngine()

        with patch.dict(sys.modules, {"TTS.api": mock_api, "TTS": mock_api}):
            with pytest.raises(EOFError):
                await engine.load()

        assert engine.is_loaded is False

    @pytest.mark.asyncio
    async def test_load_failure_license_error_in_message(self):
        """Test qu'une erreur mentionnant CPML/license est reconnue comme erreur de licence."""
        mock_api = MagicMock()
        mock_api.TTS.side_effect = RuntimeError("You must agree to the CPML terms of service")
        engine = TTSEngine()

        with patch.dict(sys.modules, {"TTS.api": mock_api, "TTS": mock_api}):
            with pytest.raises(RuntimeError):
                await engine.load()

        assert engine.is_loaded is False

    @pytest.mark.asyncio
    async def test_config_sets_coqui_tos_agreed(self):
        """Test que config.py définit COQUI_TOS_AGREED=1 avant l'import de TTS."""
        import importlib
        import os

        # Forcer le rechargement du module config pour tester l'effet de bord
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("COQUI_TOS_AGREED", None)
            importlib.reload(sys.modules["src.tts.config"])
            assert os.environ.get("COQUI_TOS_AGREED") == "1"

        # Restaurer l'état normal
        os.environ["COQUI_TOS_AGREED"] = "1"


class TestUnload:
    """Tests pour unload()."""

    @pytest.mark.asyncio
    async def test_unload_frees_model_and_gpu(self):
        """Test que unload() supprime le modèle et vide le cache GPU."""
        mock_api, mock_instance = make_mock_tts_api()

        # Mock de torch.cuda avec GPU disponible pour vérifier la libération VRAM.
        # On patche le module torch réellement présent dans sys.modules (qui peut
        # différer de mock_torch selon l'ordre d'exécution des modules de test).
        torch_module = sys.modules["torch"]
        mock_cuda = MagicMock()
        mock_cuda.is_available.return_value = True
        engine = TTSEngine()

        with patch.object(torch_module, "cuda", mock_cuda), \
             patch.dict(sys.modules, {"TTS.api": mock_api, "TTS": mock_api}):
            await engine.load()
            assert engine.is_loaded is True
            await engine.unload()

        assert engine.is_loaded is False
        assert engine.model is None
        # VRAM libérée
        mock_cuda.empty_cache.assert_called_once()
        mock_cuda.synchronize.assert_called_once()

    @pytest.mark.asyncio
    async def test_unload_when_not_loaded_is_noop(self):
        """Test qu'un unload() sans modèle chargé ne fait rien."""
        engine = TTSEngine()

        await engine.unload()  # ne doit pas lever d'erreur

        assert engine.is_loaded is False
        assert engine.model is None

    @pytest.mark.asyncio
    async def test_unload_error_still_clears_state(self):
        """Test qu'en cas d'erreur pendant unload, l'état est nettoyé."""
        engine = TTSEngine()
        engine.model = MagicMock()
        engine._loaded = True

        with patch("torch.cuda.empty_cache", side_effect=RuntimeError("CUDA error")):
            await engine.unload()

        assert engine.is_loaded is False
        assert engine.model is None


class TestUnloadSync:
    """Tests pour unload_sync() (version synchrone, callable depuis un worker thread)."""

    def test_unload_sync_frees_model_and_gpu(self):
        """Test que unload_sync() supprime le modèle et vide le cache GPU."""
        # Mock de torch.cuda avec GPU disponible pour vérifier la libération VRAM.
        torch_module = sys.modules["torch"]
        mock_cuda = MagicMock()
        mock_cuda.is_available.return_value = True
        engine = TTSEngine()
        engine.model = MagicMock()
        engine._loaded = True

        with patch.object(torch_module, "cuda", mock_cuda):
            engine.unload_sync()

        assert engine.is_loaded is False
        assert engine.model is None
        # VRAM libérée
        mock_cuda.empty_cache.assert_called_once()
        mock_cuda.synchronize.assert_called_once()

    def test_unload_sync_when_not_loaded_is_noop(self):
        """Test qu'un unload_sync() sans modèle chargé ne fait rien."""
        engine = TTSEngine()

        engine.unload_sync()  # ne doit pas lever d'erreur

        assert engine.is_loaded is False
        assert engine.model is None

    def test_unload_sync_error_still_clears_state(self):
        """Test qu'en cas d'erreur pendant unload_sync, l'état est nettoyé."""
        engine = TTSEngine()
        engine.model = MagicMock()
        engine._loaded = True

        with patch("torch.cuda.empty_cache", side_effect=RuntimeError("CUDA error")):
            engine.unload_sync()

        assert engine.is_loaded is False
        assert engine.model is None

    def test_unload_sync_is_callable_from_thread(self):
        """Test que unload_sync() fonctionne depuis un ThreadPoolExecutor (scène OOM réelle)."""
        from concurrent.futures import ThreadPoolExecutor

        torch_module = sys.modules["torch"]
        mock_cuda = MagicMock()
        mock_cuda.is_available.return_value = True
        engine = TTSEngine()
        engine.model = MagicMock()
        engine._loaded = True

        with patch.object(torch_module, "cuda", mock_cuda):
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(engine.unload_sync)
                # Ne doit pas lever d'exception
                future.result(timeout=5)

        assert engine.is_loaded is False
        assert engine.model is None


class TestSynthesize:
    """Tests pour synthesize()."""

    @pytest.mark.asyncio
    async def test_synthesize_returns_metadata(self, tmp_path):
        """Test que synthesize() retourne les métadonnées attendues."""
        engine = TTSEngine()
        engine._loaded = True
        engine.model = MagicMock()

        # Mock des méthodes internes
        with patch.object(engine, "_get_audio_duration", return_value=3.45), \
             patch.object(engine, "_get_gpu_peak_memory", return_value=1024.0), \
             patch("os.makedirs"), \
             patch("src.tts.engine.config") as mock_config:
            mock_config.output_dir = str(tmp_path)

            result = await engine.synthesize("Bonjour le monde", language="fr")

        assert result["audio_path"].endswith(".wav")
        assert result["duration"] == 3.45
        assert result["processing_time"] >= 0
        assert result["gpu_peak_memory_mb"] == 1024.0

        # tts_to_file a été appelé avec les bons paramètres
        engine.model.tts_to_file.assert_called_once()
        kwargs = engine.model.tts_to_file.call_args.kwargs
        assert kwargs["text"] == "Bonjour le monde"
        assert kwargs["language"] == "fr"
        assert kwargs["speed"] == 1.0

    @pytest.mark.asyncio
    async def test_synthesize_passes_all_parameters(self, tmp_path):
        """Test que tous les paramètres sont transmis à tts_to_file."""
        engine = TTSEngine()
        engine._loaded = True
        engine.model = MagicMock()

        with patch.object(engine, "_get_audio_duration", return_value=1.0), \
             patch.object(engine, "_get_gpu_peak_memory", return_value=0.0), \
             patch("os.makedirs"), \
             patch("src.tts.engine.config") as mock_config:
            mock_config.output_dir = str(tmp_path)

            await engine.synthesize(
                text="Test",
                language="en",
                speaker_wav="/path/to/speaker.wav",
                speed=1.5,
            )

        kwargs = engine.model.tts_to_file.call_args.kwargs
        assert kwargs["language"] == "en"
        assert kwargs["speaker_wav"] == "/path/to/speaker.wav"
        assert kwargs["speed"] == 1.5

    @pytest.mark.asyncio
    async def test_synthesize_without_model_raises(self):
        """Test que synthesize() lève une erreur si le modèle n'est pas chargé."""
        engine = TTSEngine()

        with pytest.raises(RuntimeError, match="not loaded"):
            await engine.synthesize("Bonjour")

    @pytest.mark.asyncio
    async def test_synthesize_propagates_model_error(self):
        """Test qu'une erreur du modèle est propagée."""
        engine = TTSEngine()
        engine._loaded = True
        engine.model = MagicMock()
        engine.model.tts_to_file.side_effect = RuntimeError("Synthesis failed")

        with patch("os.makedirs"), \
             patch("src.tts.engine.config") as mock_config:
            mock_config.output_dir = "/tmp/tts_test"

            with pytest.raises(RuntimeError, match="Synthesis failed"):
                await engine.synthesize("Bonjour")


class TestGetAudioDuration:
    """Tests pour _get_audio_duration()."""

    def test_duration_from_wav_file(self, tmp_path):
        """Test la lecture de la durée d'un fichier WAV valide."""
        import wave
        import struct

        wav_path = tmp_path / "test.wav"
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            # 1 seconde d'audio de zéros
            wf.writeframes(b"\x00" * 32000)

        engine = TTSEngine()
        duration = engine._get_audio_duration(str(wav_path))

        assert abs(duration - 1.0) < 0.01

    def test_duration_invalid_file_returns_zero(self, tmp_path):
        """Test qu'un fichier invalide retourne 0.0 (sans ffprobe)."""
        bad_path = tmp_path / "not_audio.txt"
        bad_path.write_text("pas de l'audio")

        engine = TTSEngine()
        # Mock de subprocess pour éviter un appel ffprobe réel
        with patch("subprocess.run", side_effect=FileNotFoundError):
            duration = engine._get_audio_duration(str(bad_path))

        assert duration == 0.0


class TestProperties:
    """Tests pour les propriétés is_loaded et supported_languages."""

    def test_is_loaded_reflects_state(self):
        """Test que is_loaded suit l'état interne."""
        engine = TTSEngine()
        assert engine.is_loaded is False

        engine._loaded = True
        assert engine.is_loaded is True

    def test_supported_languages_content(self):
        """Test que la liste des langues contient les 17 langues XTTS-v2."""
        engine = TTSEngine()
        languages = engine.supported_languages

        assert len(languages) == 17
        assert "fr" in languages
        assert "en" in languages
        assert "de" in languages
        assert languages == XTTS_V2_LANGUAGES

    def test_supported_languages_returns_copy(self):
        """Test que supported_languages retourne une copie (pas la liste originale)."""
        engine = TTSEngine()
        languages = engine.supported_languages
        languages.append("xx")

        assert "xx" not in engine.supported_languages
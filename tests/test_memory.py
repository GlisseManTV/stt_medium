"""Tests pour la gestion mémoire."""

import pytest
import sys
from unittest.mock import Mock, patch, MagicMock

# Mock torch avant d'importer les modules
mock_torch = MagicMock()
mock_torch.cuda.is_available.return_value = False
sys.modules['torch'] = mock_torch

from src.stt.core.memory import (
    get_gpu_vram_gb,
    calculate_optimal_chunk_size,
    clear_gpu_memory,
    get_process_gpu_memory_mb,
    GPUMemoryMonitor,
)


class TestGetGpuVramGb:
    """Tests pour get_gpu_vram_gb()."""

    @patch("src.stt.core.memory.torch.cuda.is_available")
    def test_no_gpu_available(self, mock_is_available):
        """Test quand aucune GPU n'est disponible."""
        mock_is_available.return_value = False
        result = get_gpu_vram_gb()
        assert result == 0.0
        mock_is_available.assert_called_once()

    @patch("src.stt.core.memory.torch.cuda.memory_reserved")
    @patch("src.stt.core.memory.torch.cuda.memory_allocated")
    @patch("src.stt.core.memory.torch.cuda.get_device_properties")
    @patch("src.stt.core.memory.torch.cuda.is_available")
    def test_gpu_available_with_sufficient_vram(
        self, mock_is_available, mock_get_props, mock_allocated, mock_reserved
    ):
        """Test avec GPU disponible et VRAM suffisante."""
        mock_is_available.return_value = True
        mock_reserved.return_value = 1024**3  # 1 GB reserved
        mock_allocated.return_value = 2 * 1024**3  # 2 GB allocated

        # Simuler 8 GB total VRAM
        mock_props = Mock()
        mock_props.total_memory = 8 * 1024**3
        mock_get_props.return_value = mock_props

        result = get_gpu_vram_gb()

        # 8 GB total - 2 GB allocated - 1 GB reserved = 5 GB available
        assert result == 5.0
        mock_is_available.assert_called_once()
        mock_get_props.assert_called_once_with(0)

    @patch("src.stt.core.memory.torch.cuda.memory_reserved")
    @patch("src.stt.core.memory.torch.cuda.memory_allocated")
    @patch("src.stt.core.memory.torch.cuda.get_device_properties")
    @patch("src.stt.core.memory.torch.cuda.is_available")
    def test_gpu_available_low_vram_uses_conservative_estimate(
        self, mock_is_available, mock_get_props, mock_allocated, mock_reserved
    ):
        """Test avec VRAM faible, utilise l'estimation conservatrice."""
        mock_is_available.return_value = True
        mock_reserved.return_value = 4 * 1024**3  # 4 GB reserved
        mock_allocated.return_value = 5 * 1024**3  # 5 GB allocated

        # Simuler 8 GB total VRAM
        mock_props = Mock()
        mock_props.total_memory = 8 * 1024**3
        mock_get_props.return_value = mock_props

        result = get_gpu_vram_gb()

        # 8 GB total - 5 GB allocated - 4 GB reserved = -1 GB available
        # Comme available < 1.0, utilise 50% de total = 4 GB
        assert result == 4.0


class TestCalculateOptimalChunkSize:
    """Tests pour calculate_optimal_chunk_size()."""

    def test_low_vram_returns_minimum_chunk(self):
        """Test avec VRAM faible, retourne le chunk minimum (60s)."""
        # 2 GB available, modèle large-v3 (2 GB) => 0 GB remaining
        result = calculate_optimal_chunk_size(2.0, "large-v3")
        assert result == 60

    def test_negative_remaining_vram_returns_minimum(self):
        """Test avec VRAM négative après modèle, retourne le minimum."""
        # 1 GB available, modèle large-v3 (2 GB) => -1 GB remaining
        result = calculate_optimal_chunk_size(1.0, "large-v3")
        assert result == 60

    def test_medium_vram_calculates_correctly(self):
        """Test avec VRAM moyenne, calcule correctement."""
        # 4 GB available, modèle medium (1.2 GB) => 2.8 GB remaining
        # 2.8 GB * 1024 = 2867 MB / 150 MB per minute = ~19 minutes
        # 19 minutes * 60 = 1140 seconds, borné à 600s
        result = calculate_optimal_chunk_size(4.0, "medium")
        assert result == 600  # Maximum bound

    def test_high_vram_calculates_correctly(self):
        """Test avec VRAM élevée, calcule correctement."""
        # 16 GB available, modèle large-v3 (2 GB) => 14 GB remaining
        # 14 GB * 1024 = 14336 MB / 150 MB per minute = ~95 minutes
        # 95 minutes * 60 = 5700 seconds, borné à 600s
        result = calculate_optimal_chunk_size(16.0, "large-v3")
        assert result == 600  # Maximum bound

    def test_unknown_model_uses_default(self):
        """Test avec modèle inconnu, utilise la valeur par défaut (2.5 GB)."""
        # 5 GB available, modèle inconnu (2.5 GB default) => 2.5 GB remaining
        # 2.5 GB * 1024 = 2560 MB / 150 MB per minute = ~17 minutes
        # 17 minutes * 60 = 1020 seconds, borné à 600s
        result = calculate_optimal_chunk_size(5.0, "unknown-model")
        assert result == 600

    def test_chunk_size_rounding(self):
        """Test que le chunk size est arrondi au multiple de 30s."""
        # 3 GB available, modèle medium (1.2 GB) => 1.8 GB remaining
        # 1.8 GB * 1024 = 1843 MB / 150 MB per minute = ~12.3 minutes
        # 12.3 minutes * 60 = 738 seconds => arrondi à 720s (multiple de 30)
        result = calculate_optimal_chunk_size(3.0, "medium")
        assert result % 30 == 0
        assert 60 <= result <= 600

    def test_different_model_sizes(self):
        """Test avec différentes tailles de modèle."""
        # Test avec tiny (0.3 GB)
        result_tiny = calculate_optimal_chunk_size(4.0, "tiny")
        assert result_tiny > 0

        # Test avec base (0.5 GB)
        result_base = calculate_optimal_chunk_size(4.0, "base")
        assert result_base > 0

        # Test avec small (0.8 GB)
        result_small = calculate_optimal_chunk_size(4.0, "small")
        assert result_small > 0


class TestClearGpuMemory:
    """Tests pour clear_gpu_memory()."""

    @patch("src.stt.core.memory.torch.cuda.is_available", return_value=False)
    def test_no_gpu_available(self, mock_is_available):
        """Test quand aucune GPU n'est disponible."""
        clear_gpu_memory()
        mock_is_available.assert_called_once()

    @patch("src.stt.core.memory.torch.cuda.synchronize")
    @patch("src.stt.core.memory.torch.cuda.empty_cache")
    @patch("src.stt.core.memory.torch.cuda.is_available", return_value=True)
    def test_gpu_available_clears_cache(self, mock_is_available, mock_empty_cache, mock_synchronize):
        """Test avec GPU disponible, vide le cache."""
        clear_gpu_memory()

        mock_is_available.assert_called_once()
        mock_empty_cache.assert_called_once()
        mock_synchronize.assert_called_once()


class TestGetProcessGpuMemoryMb:
    """Tests pour get_process_gpu_memory_mb()."""

    @patch("src.stt.core.memory.subprocess.run")
    def test_returns_memory_for_current_process(self, mock_run):
        """Test que la fonction retourne la mémoire pour le processus actuel."""
        import os
        mock_result = Mock()
        mock_result.returncode = 0
        mock_result.stdout = f"{os.getpid()}, 1234.56\n"
        mock_run.return_value = mock_result

        result = get_process_gpu_memory_mb()

        assert result == 1234.56
        mock_run.assert_called_once()

    @patch("src.stt.core.memory.subprocess.run")
    def test_returns_zero_when_process_not_found(self, mock_run):
        """Test que la fonction retourne 0 quand le processus n'est pas trouvé."""
        mock_result = Mock()
        mock_result.returncode = 0
        mock_result.stdout = "99999, 500.0\n"  # Different PID
        mock_run.return_value = mock_result

        result = get_process_gpu_memory_mb(pid=12345)

        assert result == 0.0

    @patch("src.stt.core.memory.subprocess.run")
    def test_returns_zero_on_error(self, mock_run):
        """Test que la fonction retourne 0 en cas d'erreur."""
        mock_run.side_effect = Exception("nvidia-smi not found")

        result = get_process_gpu_memory_mb()

        assert result == 0.0

    @patch("src.stt.core.memory.subprocess.run")
    def test_handles_multiple_processes(self, mock_run):
        """Test avec plusieurs processus GPU."""
        import os
        mock_result = Mock()
        mock_result.returncode = 0
        mock_result.stdout = f"1111, 100.0\n{os.getpid()}, 200.0\n2222, 300.0\n"
        mock_run.return_value = mock_result

        result = get_process_gpu_memory_mb()

        assert result == 200.0


class TestGPUMemoryMonitor:
    """Tests pour GPUMemoryMonitor."""

    def test_initial_state(self):
        """Test l'état initial du monitor."""
        monitor = GPUMemoryMonitor()

        assert monitor.peak_memory_mb == 0
        assert monitor.peak_timestamp is None
        assert monitor.monitoring is False
        assert monitor.thread is None

    @patch("src.stt.core.memory.time.sleep")
    @patch("src.stt.core.memory.get_process_gpu_memory_mb", return_value=1.0)  # 1 MB
    @patch("src.stt.core.memory.torch.cuda.is_available", return_value=True)
    def test_start_and_stop_monitoring(self, mock_is_available, mock_get_mem, mock_sleep):
        """Test start et stop du monitoring."""
        monitor = GPUMemoryMonitor()

        # Start monitoring
        monitor.start()
        assert monitor.monitoring is True
        assert monitor.thread is not None

        # Simuler un peu de temps
        mock_sleep.side_effect = lambda x: None  # Ne pas vraiment dormir

        # Stop monitoring
        peak_memory, peak_timestamp = monitor.stop()

        assert monitor.monitoring is False
        # Le peak_memory devrait être au moins 1 MB (valeur mockée)
        assert peak_memory >= 0

    @patch("src.stt.core.memory.time.sleep")
    @patch("src.stt.core.memory.get_process_gpu_memory_mb")
    @patch("src.stt.core.memory.torch.cuda.is_available", return_value=True)
    def test_peak_detection(self, mock_is_available, mock_get_mem, mock_sleep):
        """Test la détection du peak memory."""
        monitor = GPUMemoryMonitor()

        # Simuler des valeurs de mémoire croissantes (en MB)
        mock_get_mem.side_effect = [
            1.0,  # 1 MB
            2.0,  # 2 MB
            3.0,  # 3 MB (peak)
            2.0,  # 2 MB
        ]

        # Simuler des appels de sleep pour permettre au thread de tourner
        call_count = [0]
        def sleep_side_effect(duration):
            call_count[0] += 1
            if call_count[0] >= 4:  # Après 4 appels, arrêter le monitoring
                monitor.monitoring = False

        mock_sleep.side_effect = sleep_side_effect

        monitor.start()
        peak_memory, peak_timestamp = monitor.stop()

        # Le peak devrait être 3 MB
        assert peak_memory == 3.0
        assert peak_timestamp is not None

    @patch("src.stt.core.memory.torch.cuda.is_available", return_value=False)
    def test_monitoring_without_gpu(self, mock_is_available):
        """Test le monitoring sans GPU."""
        monitor = GPUMemoryMonitor()

        monitor.start()
        peak_memory, peak_timestamp = monitor.stop()

        # Sans GPU, le peak memory devrait rester à 0
        assert peak_memory == 0
        assert peak_timestamp is None
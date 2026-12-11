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

    @patch("src.stt.core.memory.torch.cuda.mem_get_info")
    @patch("src.stt.core.memory.torch.cuda.is_available")
    def test_get_gpu_vram_gb_uses_mem_get_info(
        self, mock_is_available, mock_mem_get_info
    ):
        """Test que get_gpu_vram_gb() utilise mem_get_info (VRAM libre driver)."""
        mock_is_available.return_value = True
        # 3 GB libres sur 8 GB totaux (mesure driver, tous processus inclus)
        mock_mem_get_info.return_value = (3 * 1024**3, 8 * 1024**3)

        result = get_gpu_vram_gb()

        assert result == 3.0
        mock_mem_get_info.assert_called_once_with(0)
        mock_is_available.assert_called_once()

    @patch("src.stt.core.memory.torch.cuda.mem_get_info")
    @patch("src.stt.core.memory.torch.cuda.is_available")
    def test_low_free_vram_returns_actual_free(self, mock_is_available, mock_mem_get_info):
        """Test que la VRAM libre réellement faible est retournée sans surestimation."""
        mock_is_available.return_value = True
        # 0.3 GB libres — l'ancienne implémentation retournait 50% du total.
        mock_mem_get_info.return_value = (0.3 * 1024**3, 8 * 1024**3)

        result = get_gpu_vram_gb()

        assert abs(result - 0.3) < 1e-9

    @patch("src.stt.core.memory.torch.cuda.memory_allocated")
    @patch("src.stt.core.memory.torch.cuda.memory_reserved")
    @patch("src.stt.core.memory.torch.cuda.get_device_properties")
    @patch("src.stt.core.memory.torch.cuda.mem_get_info")
    @patch("src.stt.core.memory.torch.cuda.is_available")
    def test_mem_get_info_failure_falls_back_to_counters(
        self,
        mock_is_available,
        mock_mem_get_info,
        mock_get_props,
        mock_reserved,
        mock_allocated,
    ):
        """Test que mem_get_info en échec retombe sur les compteurs PyTorch."""
        mock_is_available.return_value = True
        mock_mem_get_info.side_effect = RuntimeError("driver error")
        mock_reserved.return_value = 1024**3  # 1 GB reserved
        mock_allocated.return_value = 2 * 1024**3  # 2 GB allocated

        # Simuler 8 GB total VRAM
        mock_props = Mock()
        mock_props.total_memory = 8 * 1024**3
        mock_get_props.return_value = mock_props

        result = get_gpu_vram_gb()

        # Fallback: 8 GB total - 2 GB allocated - 1 GB reserved = 5 GB
        assert result == 5.0

    @patch("src.stt.core.memory.torch.cuda.mem_get_info")
    @patch("src.stt.core.memory.torch.cuda.is_available")
    def test_mem_get_info_and_counters_failure_returns_zero(
        self, mock_is_available, mock_mem_get_info
    ):
        """Test que mem_get_info + fallback en échec retourne 0.0."""
        mock_is_available.return_value = True
        mock_mem_get_info.side_effect = RuntimeError("driver error")

        with patch(
            "src.stt.core.memory.torch.cuda.get_device_properties",
            side_effect=RuntimeError("no props"),
        ):
            result = get_gpu_vram_gb()

        assert result == 0.0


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
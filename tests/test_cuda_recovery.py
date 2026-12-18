"""Tests du "recovery CUDA automatique" (corrections P1 à P5).

Couvre :
- P1 : ``_recreate_gpu_model()`` libère l'ANCIEN modèle avant recréation
       (transcription.py)
- P2 : Circuit breaker CUDA ``GPUCircuitBreaker`` (memory.py)
- P3 : ``transcribe_chunks_parallel()`` anti-tempête (chunking.py)
- P4 : Mesure VRAM fiable ``(None, None)`` (model_manager.py + routes.py)
- P5 : Retry du rechargement TTS avec backoff (model_manager.py)

Aucun GPU réel requis : tout tourne sur CPU avec des mocks.
"""

import asyncio
import sys
import threading
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import pytest

# Mock torch avant d'importer les modules (pas de GPU dans les tests).
mock_torch = sys.modules.get('torch')
if not isinstance(mock_torch, MagicMock):
    mock_torch = MagicMock()
mock_torch.cuda.is_available.return_value = False
sys.modules['torch'] = mock_torch

# Mock faster_whisper (WhisperModel) avant d'importer les modules STT.
if 'faster_whisper' not in sys.modules:
    mock_faster_whisper = MagicMock()
    mock_faster_whisper.WhisperModel = MagicMock()
    sys.modules['faster_whisper'] = mock_faster_whisper

import src.core.model_manager as mm
from src.core.model_manager import ModelManager, ModelType, _vram_gb, _free_vram_after_release
from src.stt.core.chunking import AudioChunker, Chunk
from src.stt.core.memory import (
    GPUCircuitBreaker,
    get_cuda_circuit_breaker,
)
from src.stt.core.transcription import ChunkOOMError, TranscriptionService


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class MockWhisperModel:
    """Modèle Whisper factice pour les tests de transcription."""

    def transcribe(self, *args, **kwargs):
        pass


def make_mock_engine(name="engine"):
    """Crée un moteur mock avec load/unload async + unload_sync."""
    engine = MagicMock()
    engine.load = AsyncMock()
    engine.unload = AsyncMock()
    engine.unload_sync = MagicMock()
    engine.name = name
    return engine


def make_manager(**kwargs):
    """Crée un ModelManager keep-both avec les engines mockés."""
    kwargs.setdefault("keep_both", True)
    manager = ModelManager(**kwargs)
    manager.register_engine(ModelType.STT, make_mock_engine("stt"))
    manager.register_engine(ModelType.TTS, make_mock_engine("tts"))
    return manager


class FakeClock:
    """Horloge monotinique factice pour rendre le backoff déterministe."""

    def __init__(self, start: float = 1000.0):
        self.now = start

    def monotonic(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def reset_global_breaker():
    """Réinitialise le breaker global entre les tests."""
    get_cuda_circuit_breaker().reset()


@pytest.fixture(autouse=True)
def _reset_breaker():
    """Remet le circuit breaker global à zéro avant/après chaque test."""
    reset_global_breaker()
    yield
    reset_global_breaker()


# ---------------------------------------------------------------------------
# P1 — Libération de l'ancien modèle Whisper avant recréation
# ---------------------------------------------------------------------------

class TestRecreateGpuModelReleaseOrder:
    """P1 : l'ancien modèle doit être détaché AVANT la création du nouveau."""

    @patch("src.stt.core.transcription.get_gpu_vram_gb", return_value=3.0)
    @patch("src.stt.core.transcription.WhisperModel")
    @patch("src.stt.core.transcription.gc.collect")
    @patch("src.stt.core.transcription.reset_cuda_context")
    def test_old_model_detached_before_new_creation(
        self, mock_reset, mock_gc, mock_whisper_class, mock_vram
    ):
        """self.model passe à None puis à la nouvelle instance."""
        old_model = Mock(spec=MockWhisperModel)
        new_model = Mock(spec=MockWhisperModel)
        mock_whisper_class.return_value = new_model

        service = TranscriptionService(old_model)
        service._recreate_gpu_model()

        assert service.model is new_model
        assert service.model is not old_model
        mock_whisper_class.assert_called_once()

    @patch("src.stt.core.transcription.get_gpu_vram_gb", return_value=3.0)
    @patch("src.stt.core.transcription.WhisperModel")
    @patch("src.stt.core.transcription.gc.collect")
    @patch("src.stt.core.transcription.reset_cuda_context")
    def test_reset_and_gc_before_new_model_creation(
        self, mock_reset, mock_gc, mock_whisper_class, mock_vram
    ):
        """Ordre des opérations : gc.collect() + reset_cuda_context() AVANT
        WhisperModel(...) — la VRAM est rendue au driver avant la nouvelle
        allocation (évite la double VRAM ~1,8 Go sur GPU saturé)."""
        service = TranscriptionService(Mock(spec=MockWhisperModel))
        events = []

        def fake_gc():
            events.append("gc")

        def fake_reset():
            events.append("reset")

        def fake_whisper(*args, **kwargs):
            # À ce moment précis, l'ancien modèle doit être détaché.
            events.append("whisper_create")
            assert service.model is None
            return Mock(spec=MockWhisperModel)

        mock_gc.side_effect = fake_gc
        mock_reset.side_effect = fake_reset
        mock_whisper_class.side_effect = fake_whisper

        service._recreate_gpu_model()

        assert events.index("gc") < events.index("whisper_create")
        assert events.index("reset") < events.index("whisper_create")
        assert events == ["gc", "reset", "whisper_create"]

    @patch("src.stt.core.transcription.get_gpu_vram_gb", return_value=3.0)
    @patch("src.stt.core.transcription.WhisperModel")
    @patch("src.stt.core.transcription.gc.collect")
    @patch("src.stt.core.transcription.reset_cuda_context")
    def test_recreate_failure_leaves_model_none(
        self, mock_reset, mock_gc, mock_whisper_class, mock_vram
    ):
        """Si la recréation échoue, self.model reste None (propre) et une
        ChunkOOMError typée est levée — jamais un AttributeError."""
        old_model = Mock(spec=MockWhisperModel)
        service = TranscriptionService(old_model)
        mock_whisper_class.side_effect = RuntimeError("CUDA init failed")

        with pytest.raises(ChunkOOMError):
            service._recreate_gpu_model()

        assert service.model is None

    @patch("src.stt.core.transcription.get_gpu_vram_gb", return_value=3.0)
    @patch("src.stt.core.transcription.WhisperModel")
    @patch("src.stt.core.transcription.gc.collect")
    @patch("src.stt.core.transcription.reset_cuda_context")
    def test_successful_recreation_resets_circuit_breaker(
        self, mock_reset, mock_gc, mock_whisper_class, mock_vram
    ):
        """Rechargement réussi → le breaker global est remis à zéro."""
        breaker = get_cuda_circuit_breaker()
        breaker.record_failure()
        breaker.record_failure()
        assert breaker.consecutive_failures == 2

        mock_whisper_class.return_value = Mock(spec=MockWhisperModel)
        service = TranscriptionService(Mock(spec=MockWhisperModel))
        service._recreate_gpu_model()

        assert breaker.consecutive_failures == 0
        assert breaker.is_degraded is False


# ---------------------------------------------------------------------------
# P2 — Circuit breaker CUDA
# ---------------------------------------------------------------------------

class TestGPUCircuitBreaker:
    """P2 : GPUCircuitBreaker — seuil, backoff exponentiel, reset."""

    def test_opens_after_threshold_failures(self):
        """Le breaker s'ouvre (GPU dégradé) après le seuil d'échecs."""
        breaker = GPUCircuitBreaker(max_failures=3, backoff_base=10.0, backoff_max=300.0)
        assert breaker.allow_recreation() is True

        breaker.record_failure()
        breaker.record_failure()
        assert breaker.allow_recreation() is True  # pas encore au seuil

        backoff = breaker.record_failure()  # 3e échec → ouverture
        assert backoff == 10.0
        assert breaker.is_degraded is True
        assert breaker.allow_recreation() is False

    def test_exponential_backoff_and_cap(self):
        """Backoff exponentiel sur échecs CONSÉCUTIFS, plafonné à backoff_max.

        Sémantique du circuit breaker : ``_backoff_step`` est incrémenté à
        chaque échec mais remis à 0 quand ``allow_recreation()`` relâche
        l'état dégradé (backoff écoulé). Le backoff ne croît donc que si les
        échecs se succèdent SANS qu'une recréation n'ait été autorisée entre
        les deux (cas d'un contexte CUDA qui reste corrompu d'échec en échec).
        """
        import src.stt.core.memory as memory_module

        # Croissance exponentielle sur échecs consécutifs : 10, 20, 40, 80...
        breaker = GPUCircuitBreaker(max_failures=1, backoff_base=10.0, backoff_max=10000.0)
        clock = FakeClock()
        with patch.object(memory_module.time, "monotonic", clock.monotonic):
            assert breaker.record_failure() == 10.0   # 10 * 2**0
            # Pas d'avance du temps : le backoff est encore en cours, mais on
            # force un nouvel échec SANS laisser allow_recreation relâcher
            # l'état (on appelle directement record_failure, step non remis).
            assert breaker.record_failure() == 20.0   # 10 * 2**1
            assert breaker.record_failure() == 40.0   # 10 * 2**2
            assert breaker.record_failure() == 80.0   # 10 * 2**3

        # Plafond : le backoff ne dépasse jamais backoff_max.
        breaker2 = GPUCircuitBreaker(max_failures=1, backoff_base=10.0, backoff_max=25.0)
        clock2 = FakeClock()
        with patch.object(memory_module.time, "monotonic", clock2.monotonic):
            assert breaker2.record_failure() == 10.0   # 10 * 2**0
            assert breaker2.record_failure() == 20.0   # 10 * 2**1
            assert breaker2.record_failure() == 25.0   # min(40, 25) = 25 (plafond)
            assert breaker2.record_failure() == 25.0   # min(80, 25) = 25 (plafond)

    def test_backoff_step_resets_after_allowed_recreation(self):
        """Quand le backoff est écoulé et qu'une recréation est autorisée,
        le step est remis à 0 : le prochain échec repart de la base."""
        import src.stt.core.memory as memory_module

        breaker = GPUCircuitBreaker(max_failures=1, backoff_base=10.0, backoff_max=10000.0)
        clock = FakeClock()
        with patch.object(memory_module.time, "monotonic", clock.monotonic):
            assert breaker.record_failure() == 10.0
            assert breaker.record_failure() == 20.0   # step monté à 1
            clock.advance(20.0)
            # Backoff écoulé → recréation autorisée → step remis à 0.
            assert breaker.allow_recreation() is True
            # Le prochain échec repart de la base (10 s), pas de 40 s.
            assert breaker.record_failure() == 10.0

    def test_allow_recreation_false_during_backoff(self):
        """Pendant le backoff, la recréation est refusée (échec rapide)."""
        breaker = GPUCircuitBreaker(max_failures=1, backoff_base=100.0)
        breaker.record_failure()
        assert breaker.allow_recreation() is False
        assert breaker.is_degraded is True

    def test_allow_recreation_true_after_backoff_expires(self):
        """Après expiration du backoff, une tentative est de nouveau permise."""
        breaker = GPUCircuitBreaker(max_failures=1, backoff_base=10.0)
        clock = FakeClock()
        with patch.object(mm.time, "monotonic", clock.monotonic):
            breaker.record_failure()
            assert breaker.allow_recreation() is False
            clock.advance(11.0)
            assert breaker.allow_recreation() is True
            assert breaker.is_degraded is False

    def test_reset_after_successful_recreation(self):
        """record_success() remet à zéro après le nombre configuré de réussites.

        ``success_reset=2`` : il faut 2 réussites consécutives (alors que le
        breaker est encore dégradé) pour que ``reset()`` soit déclenché.
        """
        breaker = GPUCircuitBreaker(max_failures=3, success_reset=2)
        breaker.record_failure()
        breaker.record_failure()
        breaker.record_failure()  # seuil atteint → dégradé
        assert breaker.is_degraded is True
        assert breaker.consecutive_failures == 3

        # 1re réussite : le compteur de réussites monte mais le seuil n'est
        # pas atteint → les échecs sont conservés.
        breaker.record_success()
        assert breaker._consecutive_successes == 1
        assert breaker.consecutive_failures == 3

        # 2e réussite : seuil atteint + état dégradé → reset() automatique.
        breaker.record_success()
        assert breaker.consecutive_failures == 0
        assert breaker._consecutive_successes == 0
        assert breaker.is_degraded is False
        assert breaker.allow_recreation() is True

    def test_explicit_reset_restores_healthy_state(self):
        """reset() explicite (rechargement réussi) rend le breaker sain."""
        breaker = GPUCircuitBreaker(max_failures=2)
        breaker.record_failure()
        breaker.record_failure()
        assert breaker.is_degraded is True

        breaker.reset()
        assert breaker.consecutive_failures == 0
        assert breaker.is_degraded is False
        assert breaker.allow_recreation() is True

    def test_thread_safety_basic(self):
        """Comportement thread-safe basique : pas de perte d'incrémentation
        sous concurrence (4 threads × 50 échecs)."""
        breaker = GPUCircuitBreaker(max_failures=10000)
        failures_per_thread = 50
        threads = [
            threading.Thread(target=lambda: [breaker.record_failure() for _ in range(failures_per_thread)])
            for _ in range(4)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        # Toutes les incréments sont comptées (verrou interne effectif).
        assert breaker.consecutive_failures == failures_per_thread * len(threads)
        # Sous le seuil : la recréation reste autorisée.
        assert breaker.allow_recreation() is True

    def test_global_singleton_reset_between_tests(self):
        """Le breaker global du processus est réinitialisable (fixture)."""
        breaker = get_cuda_circuit_breaker()
        assert breaker is get_cuda_circuit_breaker()  # singleton
        breaker.record_failure()
        breaker.record_failure()
        breaker.record_failure()
        assert breaker.is_degraded is True
        # La fixture autouse reset le breaker après ce test.

    @patch("src.stt.core.transcription.get_gpu_vram_gb", return_value=1.0)
    @patch("src.stt.core.transcription.WhisperModel")
    def test_recreate_refused_fast_while_breaker_open(
        self, mock_whisper_class, mock_vram
    ):
        """GPU dégradé → _recreate_gpu_model échoue rapidement (ChunkOOMError)
        sans tenter WhisperModel (pas de boucle sur contexte corrompu)."""
        breaker = get_cuda_circuit_breaker()
        breaker.record_failure()
        breaker.record_failure()
        breaker.record_failure()  # seuil atteint → backoff

        service = TranscriptionService(Mock(spec=MockWhisperModel))
        with pytest.raises(ChunkOOMError) as excinfo:
            service._recreate_gpu_model()

        assert "dégradé" in str(excinfo.value).lower() or "refus" in str(excinfo.value).lower()
        mock_whisper_class.assert_not_called()


# ---------------------------------------------------------------------------
# P3 — Anti-tempête parallèle (transcribe_chunks_parallel)
# ---------------------------------------------------------------------------

class TestParallelStormProtection:
    """P3 : dès qu'un chunk lève une erreur de contexte corrompu, les
    chunks suivants ne déclenchent pas N recréations en parallèle."""

    @patch("src.stt.core.chunking.clear_gpu_memory")
    def test_corrupted_first_chunk_skips_parallel_submissions(
        self, mock_clear
    ):
        """Le premier chunk lève "contexte corrompu" : le chemin de
        recréation n'est déclenché qu'UNE fois (pas N fois en parallèle),
        et les chunks restants sont délégués à la cascade OOM."""
        chunks = [_make_chunk(i) for i in range(4)]
        chunker = AudioChunker()
        recreate_calls = []
        recreate_lock = threading.Lock()

        def fake_recreate(self):
            with recreate_lock:
                recreate_calls.append(threading.current_thread().name)

        service = MagicMock(spec=TranscriptionService)

        def fake_transcribe(path, **kwargs):
            # Contexte CUDA corrompu sur TOUS les chunks (comme après un OOM dur).
            raise RuntimeError(
                "parallel_for failed: cudaErrorInvalidDevice: invalid device ordinal"
            )

        service.transcribe_with_retry.side_effect = fake_transcribe
        service._recreate_gpu_model.side_effect = fake_recreate

        segments, language, oom_map = chunker.transcribe_chunks_parallel(
            service, chunks, max_workers=2
        )

        # La recréation (chemin déclenché par l'erreur corrompue via le
        # service) n'a PAS été appelée en parallèle : le batch a cessé de
        # soumettre dès la détection.
        assert len(recreate_calls) <= 1
        # Les chunks en erreur sont remontés à la cascade OOM du chunker.
        assert len(oom_map) >= 1
        assert segments == []

    @patch("src.stt.core.chunking.clear_gpu_memory")
    def test_nominal_path_processes_all_chunks(self, mock_clear):
        """Sans détection de corruption, tous les chunks sont traités
        (comportement nominal préservé)."""
        chunks = [_make_chunk(i) for i in range(4)]
        chunker = AudioChunker()

        service = MagicMock(spec=TranscriptionService)

        def _segment(start):
            segment = Mock()
            segment.start = start
            segment.end = start
            return segment

        info = Mock()
        info.language = "fr"
        service.transcribe_with_retry.return_value = ([_segment(0.0)], info)

        segments, language, oom_map = chunker.transcribe_chunks_parallel(
            service, chunks, max_workers=2
        )

        assert service.transcribe_with_retry.call_count == 4
        assert len(segments) == 4
        assert language == "fr"
        assert oom_map == {}

    @patch("src.stt.core.chunking.clear_gpu_memory")
    def test_corruption_detected_mid_batch_stops_further_workers(self, mock_clear):
        """Corruption détectée pendant le traitement → les chunks restants
        ne sont pas tous soumis (pas de tempête de recréations en parallèle)."""
        chunks = [_make_chunk(i) for i in range(6)]
        chunker = AudioChunker()

        service = MagicMock(spec=TranscriptionService)
        info = Mock()
        info.language = "fr"

        # Le 1er chunk (index 0) réussit, tous les autres lèvent une erreur
        # de contexte corrompu (avec "cuda" dans le message, comme un vrai
        # cudaErrorInvalidDevice) → détection → plus de soumissions parallèles.
        def fake_transcribe(path, **kwargs):
            if path.endswith("chunk_0.wav"):
                segment = Mock()
                segment.start = 0.0
                segment.end = 0.0
                return [segment], info
            raise RuntimeError(
                "cudaErrorInvalidDevice: invalid device ordinal"
            )

        service.transcribe_with_retry.side_effect = fake_transcribe

        segments, language, oom_map = chunker.transcribe_chunks_parallel(
            service, chunks, max_workers=2
        )

        # Le chunk réussi est remonté ; la corruption a stoppé la soumission
        # des chunks suivants (pas les 6 soumis en parallèle).
        assert service.transcribe_with_retry.call_count < len(chunks)
        assert len(segments) == 1
        assert 0 not in oom_map  # le chunk réussi n'est pas en erreur
        # Au moins un chunk corrompu a été consommé avant l'arrêt.
        assert len(oom_map) >= 1


def _make_chunk(index, duration=60.0, start=None):
    return Chunk(
        index=index,
        start_time=start if start is not None else index * duration,
        duration=duration,
        path=f"chunk_{index}.wav",
    )


# ---------------------------------------------------------------------------
# P4 — Mesure VRAM fiable (None-safe)
# ---------------------------------------------------------------------------

class TestVramGbNoneSafe:
    """P4 : _vram_gb() → (None, None) sur exception ; le None ne bloque
   jamais un rechargement ; les callbacks d'éviction tolèrent None."""

    def test_vram_gb_returns_none_on_exception(self):
        """mem_get_info en erreur → (None, None) (pas (0.0, 0.0) ambigu)."""
        fake_torch = MagicMock()
        fake_torch.cuda.is_available.return_value = True
        fake_torch.cuda.mem_get_info.side_effect = RuntimeError("driver error")
        with patch.dict(sys.modules, {"torch": fake_torch}):
            free, total = _vram_gb()
        assert free is None
        assert total is None

    def test_vram_gb_no_cuda_returns_none(self):
        """Pas de CUDA → (None, None) et WARNING loggé."""
        fake_torch = MagicMock()
        fake_torch.cuda.is_available.return_value = False
        with patch.dict(sys.modules, {"torch": fake_torch}):
            free, total = _vram_gb()
        assert free is None
        assert total is None

    def test_vram_gb_success_returns_rounded_values(self):
        """Mesure valide → (libre, total) arrondis au centième."""
        fake_torch = MagicMock()
        fake_torch.cuda.is_available.return_value = True
        fake_torch.cuda.mem_get_info.return_value = (3 * 1024**3, 8 * 1024**3)
        with patch.dict(sys.modules, {"torch": fake_torch}):
            free, total = _vram_gb()
        assert free == 3.0
        assert total == 8.0

    @pytest.mark.asyncio
    async def test_reload_not_blocked_when_vram_none(self):
        """_reload_evicted_model : VRAM indisponible (None) → le chargement
        est tenté quand même (le None ne bloque jamais)."""
        manager = make_manager()
        manager.loaded_models = {ModelType.STT}
        manager.evicted_models = [ModelType.TTS]

        with patch.object(mm, "_vram_gb", return_value=(None, None)):
            result = await manager._reload_evicted_model(ModelType.TTS)

        assert result is True
        assert ModelType.TTS in manager.loaded_models
        assert ModelType.TTS not in manager.evicted_models
        manager._cancel_timer()

    def test_check_vram_for_keep_both_none_does_not_block(self):
        """_check_vram_for_keep_both : None → chargement autorisé (True)."""
        manager = make_manager()
        with patch.object(mm, "_vram_gb", return_value=(None, None)):
            ok, msg = manager._check_vram_for_keep_both(ModelType.TTS)
        assert ok is True

    def test_free_vram_after_release_returns_none(self):
        """_free_vram_after_release : mesure indisponible → None."""
        with patch.object(mm, "_vram_gb", return_value=(None, None)):
            assert _free_vram_after_release() is None

    def test_evict_callback_tolerates_none_vram(self):
        """make_evict_callback : _vram_gb → (None, None) nève pas de TypeError ;
        le callback retourne un float (0.0 - 0.0)."""
        from src.stt.api.routes import make_evict_callback

        manager = make_manager()
        manager.current_model = ModelType.STT
        manager.loaded_models = {ModelType.STT, ModelType.TTS}

        with patch.object(mm, "_vram_gb", return_value=(None, None)):
            callback = make_evict_callback(manager, ModelType.STT)
            assert callback is not None
            freed = callback()  # ne doit pas lever TypeError

        assert isinstance(freed, float)
        manager._cancel_timer()

    def test_evict_both_callback_tolerates_none_vram(self):
        """make_evict_both_callback : mesure None tolérée, retour float."""
        from src.stt.api.routes import make_evict_both_callback

        manager = make_manager()
        manager.current_model = ModelType.STT
        manager.loaded_models = {ModelType.STT, ModelType.TTS}

        with patch.object(mm, "_vram_gb", return_value=(None, None)):
            callback = make_evict_both_callback(manager)
            assert callback is not None
            result = callback()

        assert isinstance(result, float)
        manager._cancel_timer()


# ---------------------------------------------------------------------------
# P5 — Retry du rechargement TTS
# ---------------------------------------------------------------------------

class TestTTSReloadRetry:
    """P5 : échec → reprogrammation ; succès → retrait de evicted_models ;
    échec après retry → remise dans evicted_models. Délais mockés."""

    @pytest.mark.asyncio
    async def test_success_removes_from_evicted_models(self):
        """Rechargement réussi → TTS retiré de evicted_models, compteur reset."""
        manager = make_manager()
        manager.loaded_models = {ModelType.STT}
        manager.evicted_models = [ModelType.TTS]

        with patch.object(mm, "_vram_gb", return_value=(5.0, 8.0)):
            await manager._reload_tts_task()

        assert ModelType.TTS in manager.loaded_models
        assert ModelType.TTS not in manager.evicted_models
        assert manager._tts_reload_attempt == 0
        manager._cancel_timer()

    @pytest.mark.asyncio
    async def test_failure_reschedules_retry(self):
        """Échec du rechargement → nouvelle tentative planifiée (call_later),
        le modèle reste dans evicted_models."""
        manager = make_manager()
        manager.loaded_models = {ModelType.STT}
        manager.evicted_models = [ModelType.TTS]

        scheduled = []

        def fake_call_later(delay, callback):
            scheduled.append(delay)
            return MagicMock()

        loop = asyncio.get_running_loop()
        manager.engines[ModelType.TTS].load.side_effect = RuntimeError("GPU saturé")

        with patch.object(mm, "_vram_gb", return_value=(5.0, 8.0)), \
                patch.object(loop, "call_later", fake_call_later):
            await manager._reload_tts_task()

        assert manager._tts_reload_attempt == 1
        assert ModelType.TTS in manager.evicted_models
        # Première reprogrammation : délai 30 s (défaut TTS_RELOAD_RETRY_DELAYS).
        assert scheduled == [30.0]
        manager._cancel_timer()

    @pytest.mark.asyncio
    async def test_failure_after_all_retries_keeps_model_evicted(self):
        """Après épuisement des retries, le modèle reste dans evicted_models
        et plus aucune tentative n'est planifiée."""
        manager = make_manager()
        manager.loaded_models = {ModelType.STT}
        manager.evicted_models = [ModelType.TTS]
        manager.engines[ModelType.TTS].load.side_effect = RuntimeError("GPU saturé")

        scheduled = []
        loop = asyncio.get_running_loop()

        def fake_call_later(delay, callback):
            scheduled.append(delay)
            return MagicMock()

        # Délais raccourcis pour le test (même mécanisme, valeurs mockées).
        manager.TTS_RELOAD_RETRY_DELAYS = [0.0, 0.0]

        with patch.object(mm, "_vram_gb", return_value=(5.0, 8.0)), \
                patch.object(loop, "call_later", fake_call_later):
            # 3 tentatives : les 2 premières reprogramment, la 3e épuise le backoff.
            await manager._reload_tts_task()  # tentative 1
            await manager._reload_tts_task()  # tentative 2
            await manager._reload_tts_task()  # tentative 3 → épuisement

        assert scheduled == [0.0, 0.0]  # uniquement 2 reprogrammations
        assert manager._tts_reload_attempt == 0  # compteur remis à zéro
        assert ModelType.TTS in manager.evicted_models
        assert ModelType.TTS not in manager.loaded_models
        manager._cancel_timer()

    @pytest.mark.asyncio
    async def test_retry_delays_configurable(self, monkeypatch):
        """Les délais sont configurables via TTS_RELOAD_RETRY_DELAYS."""
        manager = make_manager()
        manager.TTS_RELOAD_RETRY_DELAYS = [1.0, 2.0]
        manager._tts_reload_attempt = 1
        manager.loaded_models = {ModelType.STT}
        manager.evicted_models = [ModelType.TTS]

        scheduled = []
        loop = asyncio.get_running_loop()

        def fake_call_later(delay, callback):
            scheduled.append(delay)
            return MagicMock()

        with patch.object(loop, "call_later", fake_call_later):
            manager._schedule_tts_reload_retry()

        # attempt=1 → delays[attempt - 1] = delays[0] = 1.0
        assert scheduled == [1.0]
        manager._cancel_timer()

    @pytest.mark.asyncio
    async def test_retry_state_reconciliation(self):
        """Chaque transition réconcilie evicted_models / loaded_models."""
        manager = make_manager()
        manager.loaded_models = {ModelType.STT}
        manager.evicted_models = [ModelType.TTS]

        # Échec (VRAM insuffisante mesurée) → TTS reste évacué.
        with patch.object(mm, "_vram_gb", return_value=(0.5, 8.0)):
            result = await manager._reload_evicted_model(ModelType.TTS, attempt=1)

        assert result is False
        assert ModelType.TTS in manager.evicted_models
        assert ModelType.TTS not in manager.loaded_models
        manager._cancel_timer()

    @pytest.mark.asyncio
    async def test_vram_none_attempts_reload_anyway(self):
        """VRAM None (indisponible) → tentative de chargement lancée quand même."""
        manager = make_manager()
        manager.loaded_models = {ModelType.STT}
        manager.evicted_models = [ModelType.TTS]

        with patch.object(mm, "_vram_gb", return_value=(None, None)):
            result = await manager._reload_evicted_model(ModelType.TTS, attempt=1)

        assert result is True
        assert ModelType.TTS in manager.loaded_models
        assert ModelType.TTS not in manager.evicted_models
        manager._cancel_timer()
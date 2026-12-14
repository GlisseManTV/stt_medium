"""Audio chunking with OOM recovery cascade."""

import os
import tempfile
import threading
import time
import logging
from typing import List, Tuple, Optional, NamedTuple, Callable, Dict
from concurrent.futures import ThreadPoolExecutor, as_completed, wait

from ..config import config
from ..utils.audio import split_audio_chunk
from .memory import clear_gpu_memory, get_gpu_vram_gb, is_cuda_context_corrupted
from .transcription import ChunkOOMError, TranscriptionService

# Logger configuration
logger = logging.getLogger(__name__)


class Chunk(NamedTuple):
    """Represents an audio chunk with its metadata."""
    index: int
    start_time: float
    duration: float
    path: str


class BatchSizeManager:
    """Manages batch size based on available VRAM."""

    # Estimation of VRAM needed per chunk (in GB)
    # Based on experience with Whisper models
    VRAM_PER_CHUNK_GB = 0.5  # ~500 MB per chunk in parallel

    def __init__(self, min_batch_size: int = 1, max_batch_size: int = 4):
        """
        Initializes the batch size manager.

        Args:
            min_batch_size: Minimum batch size
            max_batch_size: Maximum batch size
        """
        self.min_batch_size = min_batch_size
        self.max_batch_size = max_batch_size
        self.current_batch_size = max_batch_size

    def calculate_batch_size(self, available_vram_gb: float) -> int:
        """
        Calculates the optimal batch size based on available VRAM.

        Also updates ``current_batch_size`` so the batch actually executed
        matches the calculated/logged value (fixes the stale-batch bug where
        the [Chunking] log showed 1 but the executed batch stayed at the
        initial max of 4).

        Args:
            available_vram_gb: Available VRAM in GB

        Returns:
            Recommended batch size
        """
        # Reserve 1 GB for model and system
        usable_vram = max(0, available_vram_gb - 1.0)
        
        # Calculate how many chunks can be processed in parallel
        max_parallel_chunks = int(usable_vram / self.VRAM_PER_CHUNK_GB)
        
        # Limit between min and max
        batch_size = max(self.min_batch_size, min(self.max_batch_size, max_parallel_chunks))
        
        # Align the executed batch size with the calculated one (BUG 2 fix:
        # previously current_batch_size kept its initial max value, so the
        # [Chunking] log (calculated) and the executed batch diverged).
        self.current_batch_size = batch_size

        logger.info(
            f"[BatchSize] Available VRAM: {available_vram_gb:.2f} GB, "
            f"VRAM per chunk: {self.VRAM_PER_CHUNK_GB} GB, "
            f"Calculated batch size: {batch_size}"
        )
        
        return batch_size

    def reduce_on_oom(self) -> int:
        """
        Reduces batch size in case of OOM.

        Returns:
            New batch size
        """
        if self.current_batch_size > self.min_batch_size:
            self.current_batch_size = max(self.min_batch_size, self.current_batch_size - 1)
            logger.warning(f"[BatchSize] OOM detected, reducing batch size to {self.current_batch_size}")
        return self.current_batch_size

    def can_reduce(self) -> bool:
        """
        Checks if batch size can still be reduced.

        Returns:
            True if batch size can be reduced, False otherwise
        """
        return self.current_batch_size > self.min_batch_size


class ChunkSizeManager:
    """Manages dynamic chunk size reduction in case of OOM."""

    def __init__(self, initial_chunk_size: int, min_chunk_size: int = 30, reduction_step: int = 30):
        """
        Initializes the chunk size manager.

        Args:
            initial_chunk_size: Initial chunk size in seconds
            min_chunk_size: Minimum chunk size in seconds
            reduction_step: Reduction step in case of OOM in seconds
        """
        self.current_chunk_size = initial_chunk_size
        self.min_chunk_size = min_chunk_size
        self.reduction_step = reduction_step

    def reduce_on_oom(self) -> int:
        """
        Reduces chunk size in case of OOM.

        Returns:
            New chunk size in seconds
        """
        if self.current_chunk_size > self.min_chunk_size:
            self.current_chunk_size = max(self.min_chunk_size, self.current_chunk_size - self.reduction_step)
        return self.current_chunk_size

    def can_reduce(self) -> bool:
        """
        Checks if chunk size can still be reduced.

        Returns:
            True if chunk size can be reduced, False otherwise
        """
        return self.current_chunk_size > self.min_chunk_size


class AudioChunker:
    """Audio splitter with ffmpeg and batch processing support."""

    def __init__(self, chunk_duration: Optional[int] = None, overlap: Optional[int] = None):
        self.chunk_duration = chunk_duration if chunk_duration is not None else config.chunk_duration
        self.overlap = overlap if overlap is not None else config.chunk_overlap
        self.chunk_size_manager = ChunkSizeManager(self.chunk_duration)
        self.batch_size_manager = BatchSizeManager()
        logger.info(f"[INFO] Initial chunk size: {self.chunk_size_manager.current_chunk_size} seconds")

    def split_audio(self, input_path: str, start_sec: float, duration_sec: float, output_path: str):
        """Splits an audio file."""
        split_audio_chunk(input_path, start_sec, duration_sec, output_path)

    def _create_chunks(self, audio_path: str, total_duration: float, temp_dir: str) -> List[Chunk]:
        """
        Creates the list of chunks to process.

        Args:
            audio_path: Path to the source audio file
            total_duration: Total audio duration in seconds
            temp_dir: Temporary directory for chunks

        Returns:
            List of created chunks
        """
        chunks = []
        chunk_start = 0.0
        chunk_idx = 0

        while chunk_start < total_duration:
            # Calculate chunk boundaries using current chunk size from manager
            remaining = total_duration - chunk_start
            current_chunk_duration = min(self.chunk_size_manager.current_chunk_size, remaining)

            # Add overlap for previous chunk (except first)
            if chunk_idx > 0:
                chunk_start_with_overlap = max(0, chunk_start - self.overlap)
                current_chunk_duration += self.overlap
            else:
                chunk_start_with_overlap = chunk_start

            chunk_path = os.path.join(temp_dir, f"chunk_{chunk_idx}.wav")

            # Split audio chunk
            self.split_audio(audio_path, chunk_start_with_overlap, current_chunk_duration, chunk_path)

            chunks.append(Chunk(
                index=chunk_idx,
                start_time=chunk_start_with_overlap,
                duration=current_chunk_duration,
                path=chunk_path
            ))

            logger.info(
                f"[INFO] Created chunk {chunk_idx + 1}: "
                f"{chunk_start_with_overlap:.1f}s - {chunk_start_with_overlap + current_chunk_duration:.1f}s"
            )

            # Move to next chunk using current chunk size
            chunk_start += self.chunk_size_manager.current_chunk_size
            chunk_idx += 1

        return chunks

    def _transcribe_single_chunk(
        self,
        service: TranscriptionService,
        chunk: Chunk,
        options: Optional[dict] = None,
    ) -> Tuple[List, object, Optional[BaseException]]:
        """
        Transcribes a single chunk.

        Args:
            service: Transcription service
            chunk: The chunk to transcribe
            options: Optional Whisper options (task, language, prompt, temperature)

        Returns:
            Tuple (segments, info, error):
                - error is None on success;
                - error is a ChunkOOMError when the chunk failed with OOM
                  (the caller cascade decides: re-split, evict, CPU fallback);
                - error is any other exception for non-OOM failures.

        Note:
            The chunk file is NOT deleted here on failure: the caller may need
            to re-split the region from the source file or apply a CPU fallback.
            Deletion happens in ``transcribe_chunks_parallel`` / ``transcribe_chunked``.
        """
        try:
            segments, chunk_info = service.transcribe_with_retry(
                chunk.path, **(options or {})
            )
            
            # Adjust segment timestamps to account for chunk offset
            for segment in segments:
                segment.start += chunk.start_time
                segment.end += chunk.start_time

            logger.info(f"[INFO] Chunk {chunk.index + 1} completed: {len(segments)} segments")
            # Success: clean up the chunk file
            if os.path.exists(chunk.path):
                try:
                    os.remove(chunk.path)
                except OSError as cleanup_error:
                    logger.debug("[Chunking] Impossible de supprimer %s: %s", chunk.path, cleanup_error)
            return segments, chunk_info, None

        except ChunkOOMError as oom_error:
            logger.warning(f"[WARNING] OOM detected on chunk {chunk.index + 1}")
            # On OOM, do NOT delete the chunk file yet — the caller may apply
            # a CPU fallback using the same file. The chunker cascade will clean
            # up once the fallback is attempted.
            return [], None, oom_error

        except Exception as e:
            logger.error(f"[ERROR] Chunk {chunk.index + 1} failed: {e}")
            # On non-OOM errors, clean up the chunk file
            if os.path.exists(chunk.path):
                try:
                    os.remove(chunk.path)
                except OSError as cleanup_error:
                    logger.debug("[Chunking] Impossible de supprimer %s: %s", chunk.path, cleanup_error)
            return [], None, e

    def transcribe_chunks_parallel(
        self,
        service: TranscriptionService,
        chunks: List[Chunk],
        max_workers: int = 2,
        options: Optional[dict] = None,
    ) -> Tuple[List, str, Dict[int, ChunkOOMError]]:
        """
        Transcribes multiple chunks in parallel.

        Args:
            service: Transcription service
            chunks: List of chunks to process
            max_workers: Maximum number of parallel workers
            options: Optional Whisper options (task, language, prompt, temperature)

        Returns:
            Tuple (all_segments, detected_language, oom_by_chunk_index):
                ``oom_by_chunk_index`` maps the index of each chunk that failed
                with OOM to its error, so the caller (transcribe_chunked
                cascade) can react at chunk level instead of silently losing
                the segment.
        """
        all_segments = []
        detected_language = "unknown"
        oom_by_chunk_index: Dict[int, ChunkOOMError] = {}

        logger.info(f"[Batch] Starting parallel transcription with {max_workers} workers for {len(chunks)} chunks")

        # RC3 fix (anti-tempête) : dès qu'un chunk lève une erreur de contexte
        # CUDA corrompu, on cesse de soumettre les chunks suivants en parallèle
        # (N workers recréant le modèle en boucle = tempête de recréations) et
        # les chunks restants sont traités en séquentiel (max_workers=1).
        corrupted_detected = threading.Event()
        corrupted_logged = False

        def _consume_result(future, chunk) -> None:
            """Traite le résultat d'un future et alimente les accumulateurs."""
            nonlocal detected_language
            segments, chunk_info, error = future.result()

            if error is None:
                # Store language from first chunk
                if chunk.index == 0 and chunk_info:
                    detected_language = chunk_info.language

                all_segments.extend(segments)
            else:
                if is_cuda_context_corrupted(error):
                    corrupted_detected.set()

                error_text = str(error).lower()
                is_oom_like = (
                    "out of memory" in error_text
                    or "cuda" in error_text
                    or "oom" in error_text
                )
                if isinstance(error, ChunkOOMError) or is_oom_like:
                    oom_by_chunk_index[chunk.index] = error
                    # Reduce batch size for future batches (kept for
                    # backward compatibility: any OOM-like error reduces
                    # the batch size, not just typed ChunkOOMError).
                    self.batch_size_manager.reduce_on_oom()
                else:
                    logger.error(f"[ERROR] Chunk {chunk.index + 1} failed with error: {error}")

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Soumission progressive : au départ uniquement le premier lot
            # (max_workers chunks) pour laisser la détection du contexte
            # corrompu précéder la soumission des chunks suivants.
            future_to_chunk = {}
            chunks_iter = iter(chunks)
            for chunk in chunks_iter:
                future = executor.submit(
                    self._transcribe_single_chunk, service, chunk, options
                )
                future_to_chunk[future] = chunk
                if len(future_to_chunk) >= max_workers:
                    break

            # Attendre que des futures se terminent, en consommant les
            # résultats au fur et à mesure.
            while future_to_chunk:
                done, _ = wait(list(future_to_chunk.keys()), return_when="FIRST_COMPLETED")
                for future in done:
                    _consume_result(future, future_to_chunk[future])
                    future_to_chunk.pop(future)

                if corrupted_detected.is_set():
                    if not corrupted_logged:
                        logger.warning(
                            "[Batch] Contexte CUDA corrompu détecté — passage en "
                            "traitement séquentiel (max_workers=1) pour éviter "
                            "la tempête de recréations du modèle"
                        )
                        corrupted_logged = True
                    break

            # Phase séquentielle : chunks restants soumis un par un.
            for chunk in chunks_iter:
                if corrupted_detected.is_set():
                    # Contexte toujours corrompu : les chunks suivants
                    # échoueraient en boucle. On les laisse à la cascade OOM
                    # (le chunker ré-essaiera après récupération du contexte).
                    remaining = sum(1 for _ in chunks_iter) + 1
                    logger.warning(
                        "[Batch] Contexte CUDA corrompu persistant — %d chunk(s) "
                        "restant(s) délégué(s) à la cascade OOM",
                        remaining,
                    )
                    break
                future = executor.submit(
                    self._transcribe_single_chunk, service, chunk, options
                )
                _consume_result(future, chunk)
                if corrupted_detected.is_set():
                    logger.warning(
                        "[Batch] Contexte CUDA corrompu détecté en mode "
                        "séquentiel — chunks restants délégués à la cascade OOM"
                    )
                    break

        # Clear GPU memory after batch processing
        clear_gpu_memory()

        if oom_by_chunk_index:
            logger.warning(
                f"[Batch] {len(oom_by_chunk_index)} chunk(s) en OOM — "
                f"nouveau batch size: {self.batch_size_manager.current_batch_size}"
            )

        return all_segments, detected_language, oom_by_chunk_index

    def _resplit_region(
        self,
        audio_path: str,
        temp_dir: str,
        start_sec: float,
        duration_sec: float,
        base_index: int,
    ) -> List[Chunk]:
        """Re-split a region of the source file with the current chunk size.

        Used by the OOM cascade: the failed chunk is replaced by smaller
        chunks covering the same region (created with
        ``chunk_size_manager.current_chunk_size`` after reduction).
        """
        chunks: List[Chunk] = []
        region_start = start_sec
        region_end = start_sec + duration_sec
        chunk_idx = base_index

        while region_start < region_end:
            remaining = region_end - region_start
            current_duration = min(
                self.chunk_size_manager.current_chunk_size, remaining
            )
            chunk_path = os.path.join(temp_dir, f"chunk_{chunk_idx}.wav")
            self.split_audio(audio_path, region_start, current_duration, chunk_path)
            chunks.append(
                Chunk(
                    index=chunk_idx,
                    start_time=region_start,
                    duration=current_duration,
                    path=chunk_path,
                )
            )
            logger.info(
                "[OOM Cascade] Re-découpage: région %.1fs-%.1fs → %d sous-chunk(s)",
                start_sec,
                region_end,
                len(chunks) + 1,
            )
            region_start += self.chunk_size_manager.current_chunk_size
            chunk_idx += 1

        return chunks

    def _recover_chunk_oom(
        self,
        audio_path: str,
        temp_dir: str,
        failed_chunk: Chunk,
        evict_both_callback: Optional[Callable[[], float]],
        evicted: bool,
        service: Optional["TranscriptionService"] = None,
    ) -> Tuple[List[Chunk], bool]:
        """Chunk-level OOM recovery cascade (synchronous).

        Order (cheapest first):
        1. **Reduce chunk size** and re-split the failed region from the
           source file (cheaper than unloading a model);
        2. **Swap complet** (keep-both mode) : appeler le callback
           ``evict_both_callback`` qui décharge STT ET TTS (~5 Go libérés),
           puis **recrée le modèle Whisper depuis zéro** (contexte CUDA neuf —
           la fragmentation mémoire CUDA peut bloquer les allocations même
           quand la VRAM libre suffit). La transcription continue ensuite avec
           Whisper SEUL (mode swap), avec ~5 Go disponibles.
        3. Otherwise the region is unrecoverable at chunk level.

        Args:
            failed_chunk: the chunk that failed with OOM
            evict_both_callback: optional synchronous callable that unloads
                BOTH models and returns the freed VRAM (GB). None in swap mode.
            evicted: whether the swap-complet already happened (avoid
                triggering it twice)
            service: optional TranscriptionService — used to re-create the
                Whisper model from scratch after the swap (fresh CUDA context)

        Returns:
            (retry_chunks, evicted) — ``retry_chunks`` are the chunks to retry
            (empty if unrecoverable), ``evicted`` is updated.
        """
        # --- Step 1: reduce chunk size, re-split the region ---
        if self.chunk_size_manager.can_reduce():
            old_size = self.chunk_size_manager.current_chunk_size
            new_size = self.chunk_size_manager.reduce_on_oom()
            logger.warning(
                "[OOM Cascade] Chunk %d en OOM — réduction chunk %ds → %ds "
                "et re-découpage de la région",
                failed_chunk.index + 1,
                old_size,
                new_size,
            )
            retry_chunks = self._resplit_region(
                audio_path,
                temp_dir,
                start_sec=failed_chunk.start_time,
                duration_sec=failed_chunk.duration,
                base_index=failed_chunk.index * 1000,  # unique indices
            )
            if retry_chunks:
                return retry_chunks, evicted
            logger.warning("[OOM Cascade] Re-découpage impossible")

        # --- Step 2: swap complet — décharge des DEUX modèles (keep-both) ---
        # Le swap est déclenché quand la réduction de chunk size est épuisée
        # (ou inapplicable) — c'est le moment où le retry après réduction
        # échoue encore en OOM. Au lieu d'évincer seulement l'autre modèle
        # (~2.5 Go libérés, insuffisants pour les gros chunks 300s ou bloqués
        # par la fragmentation CUDA), on décharge STT ET TTS (~5 Go libérés),
        # puis on recrée Whisper depuis zéro et on transcrit en mode swap.
        #
        # NOTE : en cas d'ÉCHEC du swap, on retourne [] immédiatement (pas de
        # retry GPU inutile) — le fallback CPU est déclenché plus haut dans
        # transcribe_chunked (Step 4) via le dictionnaire retry_ooms.
        if evict_both_callback is not None and not evicted:
            logger.warning(
                "[OOM Cascade] VRAM insuffisante — chunk %d en OOM après "
                "réduction chunk (%ds) → décharge des 2 modèles pour "
                "maximiser VRAM (~5 Go libérés) puis retry en swap",
                failed_chunk.index + 1,
                self.chunk_size_manager.current_chunk_size,
            )
            try:
                evict_both_callback()
            except Exception as evict_error:
                # FIX : afficher le TYPE et la CAUSE de l'exception. Un
                # message vide (ex. TimeoutError(), CancelledError()) est
                # inutilement silencieux — le type seul diagnostique.
                logger.error(
                    "[OOM Cascade] Échec de la décharge des 2 modèles: "
                    "%s(%s) — cause: %r — le chunk passera au fallback CPU",
                    type(evict_error).__name__,
                    evict_error,
                    evict_error.__cause__,
                )
                # NB : le %r manquait pour evict_error.__cause__ — corrigé.
                # Swap échoué : pas de retry GPU, retour direct.
                # Le fallback CPU est géré dans transcribe_chunked (Step 4).
                return [], evicted
            else:
                evicted = True
                # Recréer Whisper depuis zéro : contexte CUDA neuf + modèle
                # rechargé seul (la fragmentation mémoire CUDA et les
                # références mortes du contexte corrompu sont éliminées).
                if service is not None:
                    try:
                        logger.warning(
                            "[OOM Cascade] Rechargement Whisper seul — "
                            "contexte CUDA recréé depuis zéro"
                        )
                        service._recreate_gpu_model()
                    except Exception as recreate_error:
                        logger.error(
                            "[OOM Cascade] Échec de la recréation Whisper: "
                            "%s(%s) — cause: %r — le chunk passera au fallback CPU",
                            type(recreate_error).__name__,
                            recreate_error,
                            recreate_error.__cause__,
                        )
                        # NB : le %r manquait pour recreate_error.__cause__ —
                        # corrigé (3 arguments pour 3 placeholders).
                        return [], evicted
                # Swap done: retry the same region with the current chunk size
                # (Whisper seul, ~5 Go disponibles, pas de re-découpage).
                return [failed_chunk], True

        # --- Step 3: unrecoverable at chunk level ---
        return [], evicted

    def transcribe_chunked(
        self,
        service: TranscriptionService,
        audio_path: str,
        total_duration: float,
        options: Optional[dict] = None,
        reserved_vram_gb: float = 0.0,
        evict_both_callback: Optional[Callable[[], float]] = None,
        evict_callback: Optional[Callable[[], None]] = None,
    ) -> Tuple[List, object]:
        """
        Transcribe long audio in chunks with batch processing support.

        Chunk-level OOM cascade (cheapest first):
        1. Reduce batch size (managed by ``BatchSizeManager``, re-read after
           each batch);
        2. Reduce chunk size and re-split the failed region, then retry;
        3. **Swap complet** (keep-both mode) : décharger STT ET TTS
           (``evict_both_callback``), recréer Whisper depuis zéro et retenter
           la région avec Whisper SEUL (~5 Go disponibles) ;
        4. Otherwise the region is lost (logged as error, never silent).

        Args:
            service: TranscriptionService instance
            audio_path: Path to audio file
            total_duration: Total audio duration in seconds
            options: Optional Whisper options (task, language, prompt, temperature)
            reserved_vram_gb: VRAM (GB) reserved by other co-loaded models
                (e.g. XTTS in keep-both mode). Subtracted from the free VRAM
                before computing the batch size. Defaults to 0.0 (no reservation,
                swap mode behavior unchanged).
            evict_both_callback: Optional synchronous callable invoked when a
                chunk fails with OOM and the chunk-size reduction is exhausted.
                It must unload BOTH models (STT + TTS) to maximize free VRAM
                and return the freed VRAM (GB). Only meaningful in keep-both
                mode; None in swap mode (behavior unchanged).
            evict_callback: Deprecated legacy parameter (éviction du seul autre
                modèle). Conservé pour compatibilité ascendante : si
                ``evict_both_callback`` est absent, il est utilisé comme
                repli (comportement historique).

        Returns: (all_segments, info)
        """
        # Rétro-compatibilité : l'ancien paramètre evict_callback (éviction du
        # seul modèle co-chargé) est conservé comme repli quand aucun callback
        # swap-complet n'est fourni.
        if evict_both_callback is None and evict_callback is not None:
            evict_both_callback = evict_callback
            logger.warning(
                "[OOM Cascade] Paramètre legacy evict_callback utilisé — "
                "préférez evict_both_callback (décharge des 2 modèles)"
            )
        # Check available VRAM and determine batch size
        start_time = time.perf_counter()
        available_vram = get_gpu_vram_gb()
        effective_vram = max(0.0, available_vram - reserved_vram_gb)
        batch_size = self.batch_size_manager.calculate_batch_size(effective_vram)

        logger.info(
            f"[Chunking] VRAM libre GPU: {available_vram:.2f} GB | "
            f"VRAM réservée (autres modèles): {reserved_vram_gb:.2f} GB | "
            f"VRAM effective: {effective_vram:.2f} GB | "
            f"Batch: {batch_size} | "
            f"Chunk: {self.chunk_size_manager.current_chunk_size}s | "
            f"Durée: {total_duration:.1f}s"
        )

        all_segments = []
        detected_language = "unknown"

        # Use temporary directory for chunks
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create all chunks
            chunks = self._create_chunks(audio_path, total_duration, temp_dir)

            # Process chunks in batches; batch size is RE-READ before each
            # batch so a reduction on OOM takes effect for the next batch.
            current_batch_size = batch_size
            batch_start = 0

            while batch_start < len(chunks):
                # Re-read the (possibly reduced) batch size from the manager
                # before each batch — fixes the stale-batch-size bug.
                current_batch_size = max(
                    1, self.batch_size_manager.current_batch_size
                )
                batch_end = min(batch_start + current_batch_size, len(chunks))
                batch_chunks = chunks[batch_start:batch_end]

                logger.info(
                    f"[Batch] Processing batch {batch_start // current_batch_size + 1}: "
                    f"chunks {batch_start + 1}-{batch_end} (batch_size={current_batch_size})"
                )

                # Transcribe batch in parallel
                batch_segments, batch_language, oom_by_chunk = (
                    self.transcribe_chunks_parallel(
                        service, batch_chunks, max_workers=current_batch_size, options=options
                    )
                )

                # Update language if detected
                if batch_language != "unknown":
                    detected_language = batch_language

                all_segments.extend(batch_segments)

                # --- Chunk-level OOM cascade (loop until stable) ---
                evicted = False
                retry_queue: List[Chunk] = []
                # Regions that could not be recovered at chunk level (swap
                # failed or unavailable). They go through the CPU fallback
                # (Step 4) below instead of being silently lost.
                unrecoverable_oom_chunks: List[Chunk] = []
                for chunk_index, oom_error in oom_by_chunk.items():
                    failed_chunk = next(
                        c for c in batch_chunks if c.index == chunk_index
                    )
                    retry_chunks, evicted = self._recover_chunk_oom(
                        audio_path=audio_path,
                        temp_dir=temp_dir,
                        failed_chunk=failed_chunk,
                        evict_both_callback=evict_both_callback,
                        evicted=evicted,
                        service=service,
                    )
                    if retry_chunks:
                        retry_queue.extend(retry_chunks)
                    else:
                        unrecoverable_oom_chunks.append(failed_chunk)

                # Initialize retry_ooms so the CPU fallback below works even
                # when retry_queue is empty (eviction failed directly in
                # _recover_chunk_oom, no retry was possible).
                retry_ooms: Dict[int, ChunkOOMError] = {}

                # Retry the recovered regions (one retry per region; a second
                # failure is logged and the region is lost — no infinite loop).
                if retry_queue:
                    logger.info(
                        "[OOM Cascade] Retry de %d chunk(s) récupéré(s)",
                        len(retry_queue),
                    )
                    retry_segments, retry_language, retry_ooms = (
                        self.transcribe_chunks_parallel(
                            service, retry_queue, max_workers=1, options=options
                        )
                    )
                    if retry_language != "unknown":
                        detected_language = retry_language
                    all_segments.extend(retry_segments)

                    # Si le retry après réduction de chunk est encore en OOM
                    # et que le swap complet n'a pas eu lieu, on déclenche
                    # maintenant la décharge des 2 modèles (swap complet) puis
                    # on re-tente les régions en OOM avec Whisper seul.
                    if retry_ooms and not evicted and evict_both_callback is not None:
                        logger.warning(
                            "[OOM Cascade] Retry toujours en OOM après "
                            "réduction chunk → décharge des 2 modèles "
                            "(swap complet) puis retry avec Whisper seul"
                        )
                        # Décharger une seule fois (pas par chunk) : la VRAM
                        # libérée profite à toutes les régions en OOM.
                        try:
                            evict_both_callback()
                        except Exception as evict_error:
                            # FIX : afficher le TYPE et la CAUSE. Un message
                            # vide (ex. TimeoutError()) est silencieux et
                            # inutile pour diagnostiquer.
                            logger.error(
                                "[OOM Cascade] Échec de la décharge des 2 "
                                "modèles: %s(%s) — cause: %r",
                                type(evict_error).__name__,
                                evict_error,
                                evict_error.__cause__,
                            )
                            # NB : le %r manquait pour evict_error.__cause__ —
                            # corrigé (3 arguments pour 3 placeholders).
                        else:
                            evicted = True
                            # Recréer Whisper depuis zéro (contexte CUDA neuf)
                            # avant de retenter les régions en OOM.
                            try:
                                service._recreate_gpu_model()
                            except Exception as recreate_error:
                                logger.error(
                                    "[OOM Cascade] Échec de la recréation "
                                    "Whisper après swap: %s(%s) — cause: %r — "
                                    "les régions passent au fallback CPU",
                                    type(recreate_error).__name__,
                                    recreate_error,
                                    recreate_error.__cause__,
                                )
                                # NB : le %r manquait pour recreate_error.__cause__
                                # — 3 arguments pour 3 placeholders (corrigé).
                            else:
                                # Retry post-swap des régions toujours en OOM,
                                # avec la taille de chunk courante (Whisper seul).
                                final_queue = [
                                    c
                                    for c in retry_queue
                                    if c.index in retry_ooms
                                ]
                                if final_queue:
                                    logger.info(
                                        "[OOM Cascade] Transcription en cours "
                                        "avec Whisper seul — retry post-swap de "
                                        "%d chunk(s)",
                                        len(final_queue),
                                    )
                                    evict_segments, evict_language, evict_ooms = (
                                        self.transcribe_chunks_parallel(
                                            service, final_queue, max_workers=1, options=options
                                        )
                                    )
                                    if evict_language != "unknown":
                                        detected_language = evict_language
                                    all_segments.extend(evict_segments)
                                    if evict_ooms:
                                        for chunk_index in evict_ooms:
                                            logger.error(
                                                "[OOM Cascade] Chunk %d toujours en OOM "
                                                "après swap complet — région perdue",
                                                chunk_index,
                                            )

                # --- Step 4: CPU fallback quand l'éviction échoue ou n'existe pas ---
                # FIX : si des régions sont encore en OOM après que
                # l'éviction a échoué (ou a été tentée sans succès), on
                # tente un fallback CPU au lieu de déclarer la région
                # perdue. C'est le dernier recours avant de perdre les
                # segments.
                #
                # Deux sources de chunks en OOM non récupérés :
                # - retry_ooms : les chunks du retry post-réduction qui
                #   échouent encore en OOM après l'échec de l'éviction ;
                # - unrecoverable_oom_chunks : les chunks dont l'éviction
                #   a échoué directement dans _recover_chunk_oom.
                cpu_fallback_queue: List[Chunk] = []
                if retry_ooms and not evicted:
                    cpu_fallback_queue.extend(
                        c for c in retry_queue if c.index in retry_ooms
                    )
                if not evicted:
                    cpu_fallback_queue.extend(unrecoverable_oom_chunks)
                if cpu_fallback_queue:
                        logger.warning(
                            "[OOM Cascade] Éviction impossible ou en échec — "
                            "tentative de fallback CPU pour %d région(s) en OOM",
                            len(cpu_fallback_queue),
                        )
                        for chunk in cpu_fallback_queue:
                            try:
                                # Appel direct du service en mode CPU : on
                                # contourne le retry GPU (le modèle a déjà
                                # échoué en OOM sur ce chunk). Le service
                                # TranscriptionService gère déjà le fallback
                                # CPU en interne quand fallback_to_cpu=True,
                                # mais on force ici pour être explicite.
                                if config.fallback_to_cpu:
                                    logger.info(
                                        "[OOM Cascade] Fallback CPU forcé pour "
                                        "chunk %d (%.1fs-%.1fs)",
                                        chunk.index + 1,
                                        chunk.start_time,
                                        chunk.start_time + chunk.duration,
                                    )
                                    cpu_segments, cpu_info = (
                                        service._transcribe_on_cpu(
                                            chunk.path,
                                            service._transcribe_options(
                                                task="transcribe",
                                                language=None,
                                                prompt=None,
                                                temperature=0.0,
                                            ),
                                        )
                                    )
                                    # Ajuster les timestamps
                                    for segment in cpu_segments:
                                        segment.start += chunk.start_time
                                        segment.end += chunk.start_time
                                    all_segments.extend(cpu_segments)
                                    logger.info(
                                        "[OOM Cascade] Fallback CPU réussi pour "
                                        "chunk %d: %d segments",
                                        chunk.index + 1,
                                        len(cpu_segments),
                                    )
                                else:
                                    logger.error(
                                        "[OOM Cascade] Fallback CPU désactivé "
                                        "(FALLBACK_TO_CPU=false) — chunk %d perdu",
                                        chunk.index + 1,
                                    )
                            except Exception as cpu_error:
                                logger.error(
                                    "[OOM Cascade] Fallback CPU échoué pour "
                                    "chunk %d: %s(%s) — région perdue",
                                    chunk.index + 1,
                                    type(cpu_error).__name__,
                                    cpu_error,
                                )
                            finally:
                                # Nettoyage du fichier chunk après fallback CPU
                                # (ou échec) — le fichier n'est plus nécessaire.
                                if os.path.exists(chunk.path):
                                    try:
                                        os.remove(chunk.path)
                                    except OSError as cleanup_error:
                                        logger.debug(
                                            "[Chunking] Impossible de supprimer %s: %s",
                                            chunk.path,
                                            cleanup_error,
                                        )

                batch_start = batch_end

        elapsed = time.perf_counter() - start_time
        logger.info(f"[Chunking] Transcription terminée en {elapsed:.1f}s")

        # Create a mock info object with aggregated data
        class AggregatedInfo:
            def __init__(self, duration: float, language: str):
                self.duration = duration
                self.language = language

        info = AggregatedInfo(total_duration, detected_language)

        return all_segments, info

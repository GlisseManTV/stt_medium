# Plan — Cascade de secours OOM : réordonnancement des mécanismes de récupération

## Objectif

Ordonner correctement les mécanismes de récupération OOM existants (batch size,
chunk size, éviction ModelManager, fallback CPU) pour qu'un chunk en OOM dans un
gros fichier chunké (mode `KEEP_BOTH_MODELS=true`) puisse récupérer au lieu
d'échouer sur 5/5 chunks avec "All transcription attempts failed".

Aucun mécanisme n'est remplacé : ils sont réordonnés du moins coûteux au plus
coûteux, avec un niveau d'orchestration par chunk.

---

## 1. Diagnostic — ce qui casse aujourd'hui

### 1.1 Chemin d'exécution actuel (fichier 24 min, 5 chunks de 300 s, keep-both)

```mermaid
flowchart TD
    A[POST /v1/audio/transcriptions] --> B[process_request STT, evict_on_oom=True]
    B --> C[get_model STT + callback]
    C --> D[transcribe_chunked]
    D --> E[batch = VRAM effective 1.14 minus 1.0 = 0.14 => 1]
    E --> F[5 chunks sequentiels, max_workers=1]
    F --> G[transcribe_with_retry par chunk]
    G --> H{essai 1 GPU}
    H -->|OOM| I[clear_gpu_memory + reduction chunk_size_manager]
    I --> J{essai 2 GPU}
    J -->|cudaErrorInvalidDevice contexte corrompu| K[clear_gpu_memory]
    K --> L{essai 3 fallback CPU}
    L -->|FALLBACK_TO_CPU=false| M[raise All transcription attempts failed]
    M --> N[chunk 1 perdu]
    N --> O[chunks 2 a 5 meme sort, jamais redecoupes]
    O --> P[_transcribe_single_chunk retourne [], None, OOM]
    P --> Q[transcribe_chunks_parallel: segments perdus, pas d'exception]
    Q --> R[ModelManager jamais au courant de l'OOM]
    R --> S[eviction XTTS jamais declenchee]
```

### 1.2 Les 8 incohérences identifiées

| # | Incohérence | Emplacement |
|---|-------------|-------------|
| 1 | L'éviction ModelManager n'est jamais déclenchée : `_transcribe_single_chunk` avale l'exception OOM (retourne `[], None, "OOM"`) et `transcribe_chunks_parallel` agrège sans lever. `process_request`/`_run_with_oom_eviction` ne voient donc qu'un succès avec des segments manquants. | [`chunking.py`](src/stt/core/chunking.py:227) + [`chunking.py`](src/stt/core/chunking.py:296) vs [`model_manager.py`](src/core/model_manager.py:619) |
| 2 | `batch_size` est calculé une seule fois, au démarrage. La réduction `batch_size_manager.reduce_on_oom()` est une impuissance : après la boucle, `transcribe_chunked` utilise sa propre variable locale `current_batch_size` (figée) et ne relit jamais le manager. | [`chunking.py`](src/stt/core/chunking.py:328) vs [`chunking.py`](src/stt/core/chunking.py:348) et [`chunking.py`](src/stt/core/chunking.py:372) |
| 3 | `chunk_size_manager` est réduit dans `transcribe_with_retry`, mais les chunks sont découpés AVANT (`_create_chunks`) et `_transcribe_single_chunk` ne passe ni `chunk_start` ni `chunk_duration` (paramètres ignorés). La réduction ne change donc rien pour les chunks déjà découpés, ni pour les chunks suivants. | [`transcription.py`](src/stt/core/transcription.py:113) vs [`chunking.py`](src/stt/core/chunking.py:165) et [`chunking.py`](src/stt/core/chunking.py:215) |
| 4 | `chunk_size_manager` est `None` côté service : `TranscriptionService(get_model())` n'est jamais instancié avec le manager du chunker. La branche de réduction du chunk est du code mort. | [`routes.py`](src/stt/api/routes.py:264) vs [`transcription.py`](src/stt/core/transcription.py:17) |
| 5 | `cudaErrorInvalidDevice` après un OOM : le contexte CUDA est corrompu après une erreur d'allocation. `clear_gpu_memory()` ne suffit pas ; la détection est trop large (`"cuda" in msg`) et le retry rejoue dans le contexte corrompu. | [`memory.py`](src/stt/core/memory.py:80) + [`transcription.py`](src/stt/core/transcription.py:102) |
| 6 | Ordre d'attaque sous-optimal : l'éviction (gain de 2,5 Go, la vraie solution en keep-both) est en fin de cascade côté chunker, et le retry CPU (le plus coûteux) arrive avant. En pratique, avec 5 chunks séquentiels sur un contexte déjà saturé, le fallback CPU est la seule porte de sortie — et il est désactivé. | [`transcription.py`](src/stt/core/transcription.py:56) |
| 7 | `batch_size` de `transcribe_with_retry` est un nombre de batches séquentiels (divisé par 2 à chaque OOM), jamais passed à `model.transcribe()` (qui n'a pas de `batch_size`) — du code mort. | [`transcription.py`](src/stt/core/transcription.py:54) et [`transcription.py`](src/stt/core/transcription.py:108) |
| 8 | Le `finally` de `_transcribe_single_chunk` supprime le fichier WAV du chunk dès qu'il est traité : impossible de re-chunker le segment d'origine après une OOM. | [`chunking.py`](src/stt/core/chunking.py:236) |

---

## 2. Ordre des opérations RECOMMANDÉ (la cascade de secours)

Principe : du moins coûteux au plus coûteux. Chaque niveau ne s'active que si le
précédent a épuisé ses retries. L'orchestrateur (chunker) pilote, le retry
rapide reste dans le service.

```mermaid
flowchart TD
    A[Chunk OOM detecte] --> B{Niveau 1: batch size > 1 ?}
    B -->|oui| C[batch -1, clear cache, retry chunk]
    B -->|non ou retry OOM| D{Niveau 2: chunk reducible ?}
    D -->|oui| E[re-decouper la region d'origine, retry le sous-chunk]
    D -->|non ou retry OOM| F{Niveau 3: eviction possible ?}
    F -->|oui keep-both| G[decharger l'autre modele, vider CUDA, recharger le contexte Whisper, retry]
    F -->|non| H{Niveau 4: fallback CPU active ?}
    H -->|oui| I[recreation du modele CPU int8, retry]
    H -->|non| J[Echec final: erreur 500 sur le chunk]
```

Justifications de l'ordre :

1. **Batch size** : coût nul (aucun rechargement), réduit la pression mémoire.
   Pertinent si `batch_size > 1` (GPU ≥ ~2 Go effective après réservation).
2. **Taille de chunk** : coût modéré (re-découpage ffmpeg de la région), mais
   réduit la mémoire de transcription proportionnellement (fenêtre 30 s d'attention
   au lieu de 300 s). Le re-découpage est possible tant que le fichier source
   existe (voir incohérence 8 : corriger le `finally`).
3. **Éviction** : coûteuse (déchargement + rechargement ~10-30 s du modèle TTS)
   mais libère ~2,5 Go — c'est LE correctif structurel du mode keep-both.
   Doit précéder le fallback CPU car elle garde le traitement sur GPU.
4. **Fallback CPU** : très coûteux (chargement du modèle CPU, ~x10-100 lent),
   dernière chance. Reste optionnel (`FALLBACK_TO_CPU`).

Points de conception :
- L'éviction est levée jusqu'à l'orchestrateur via une exception dédiée
  (`ChunkOOMError`) portée par `transcribe_with_retry`/`transcribe_chunked`,
  puis appelée par un callback de récupération fourni par `routes.py`
  (`async evict_and_retry()` → `_evict_model(TTS)` + reload du contexte Whisper
  + rechargement TTS différé). Le chunker reste découplé (callback optionnel).
- La réduction de chunk size se fait ENTRE les chunks pour les chunks restants,
  et par re-découpage pour le chunk courant.
- Les retries CPU sont bornés à 1 (`max_retries` conservé mais CPU tenté une
  seule fois) pour éviter les boucles coûteuses.
- En mode swap : l'éviction n'a pas de sens (un seul modèle chargé), la cascade
  se réduit à batch → chunk → CPU. Le comportement existant est préservé.

---

## 3. Plan d'implémentation

### Sous-tâche 1 — Câbler le `chunk_size_manager` au service (`routes.py`)
- [`routes.py`](src/stt/api/routes.py:264) : `get_transcription_service()` accepte
  un `chunk_size_manager` optionnel (le service du chunker est créé par requête
  dans `_process_request` ; le service global reste sans manager, le chunker
  passe son manager).
- [`chunking.py`](src/stt/core/chunking.py:215) : `_transcribe_single_chunk`
  instancie/utilise le service du chunker (qui possède déjà le manager).

### Sous-tâche 2 — Correction du contexte CUDA corrompu (`transcription.py`, `memory.py`)
- [`memory.py`](src/stt/core/memory.py:80) : ajouter `reset_cuda_context()`
  (tentative `torch.cuda.reset_peak_memory_stats` + `torch.cuda.empty_cache` +
  `torch.cuda.synchronize` ; détection explicite de `cudaErrorInvalidDevice` /
  `invalid device ordinal` / `CUBLAS_STATUS_*`).
- [`transcription.py`](src/stt/core/transcription.py:56) : restructurer la boucle
  de retry :
  - détection OOM stricte (`out of memory`, `alloc`, `OutOfMemoryError`) et
    détection corrompu (`invalid device ordinal`, `CUBLAS_STATUS`, `cudaError*`
    autre qu'OOM) ;
  - après corrompu : reset du contexte + recreation du `WhisperModel`
    (`self.model = WhisperModel(...)`) avant le retry ;
  - après OOM : clear + reset + retry ;
  - CPU (dernier niveau) : recreation CPU + clear, une seule tentative.

### Sous-tâche 3 — Orchestrateur chunk par chunk avec cascade (`chunking.py`)
- [`chunking.py`](src/stt/core/chunking.py:241) `transcribe_chunks_parallel` :
  remplacer la détection `"OOM"` par une exception typée `ChunkOOMError`
  (nouvelle classe dans `chunking.py`) portée par `transcribe_with_retry`.
- [`chunking.py`](src/stt/core/chunking.py:301) `transcribe_chunked` :
  - nouveau paramètre optionnel `evict_callback: Optional[Callable]`
    (callback async `() -> None` fourni par les routes) ;
  - boucle par chunk séquentiel (batch_size=1 en keep-both avec VRAM faible) :
    niveau 1 batch → niveau 2 re-découpage (re-faire `_create_chunks` sur la
    région avec `chunk_size_manager` réduit, à partir du fichier source, avant
    suppression) → niveau 3 `evict_callback` → niveau 4 (déjà dans le service) ;
  - réduire `chunk_size_manager` pour les chunks suivants dès la première OOM ;
  - relire `batch_size_manager.current_batch_size` à chaque batch (corrige
    l'incohérence 2).
- [`chunking.py`](src/stt/core/chunking.py:236) : ne supprimer le WAV du chunk
  qu'après traitement complet du segment (fin de requête ou après re-découpage).

### Sous-tâche 4 — Câblage du callback d'éviction (`routes.py`, `main.py`)
- [`routes.py`](src/stt/api/routes.py:428) : construire `evict_callback` depuis
  `model_manager` : vérifier `model_manager.oom_eviction` et keep-both, puis
  `_evict_model(ModelType.TTS)` + reset du contexte Whisper (recréer le modèle
  via `get_model()` / `reset_model()`), rechargement TTS best-effort après la
  requête (réutiliser `_reload_evicted_model`).
- [`main.py`](src/stt/main.py:38) `STTEngineWrapper` : exposer une méthode
  `reload_context()` (reset singleton + recréation) pour que le callback puisse
  reconstruire le modèle après `cudaErrorInvalidDevice`.

### Sous-tâche 5 — Tests
- `tests/test_chunking.py` : tests de la cascade chunk-level (mock d'un service
  qui lève `ChunkOOMError` ; vérifier l'appel du callback d'éviction, la
  réduction de chunk entre chunks, la relecture du batch size) ; adapter les
  tests existants `test_transcribe_chunks_parallel_with_oom` et
  `test_transcribe_chunked_first_chunk_fails` (comportement désormais typé).
- `tests/test_transcription.py` : adapter `test_transcription_with_oom_retry`
  (contexte corrompu → reset + recreate), `test_transcription_fallback_to_cpu`
  (CPU tenté une seule fois), `test_oom_reduces_chunk_size_with_manager`
  (manager désormais câblé).
- `tests/test_oom_eviction.py` : vérifier la non-régression (l'éviction
  `process_request` reste intacte ; le nouveau chemin passe par le callback).
- Nouveau fichier `tests/test_oom_cascade.py` : scénario de bout en bout simulé
  (keep-both, 5 chunks, OOM au chunk 1 → eviction TTS → succès, TTS rechargé).

### Sous-tâche 6 — Validation
- `pytest` complet, non-régression des deux modes (swap + keep-both).
- Vérification du log de cascade (une ligne par niveau franchi) pour le debug
  future.

---

## 4. Fichiers impactés

| Fichier | Type de changement |
|---------|--------------------|
| `src/stt/core/transcription.py` | Restructuration retry (contexte corrompu, exception typée) |
| `src/stt/core/chunking.py` | `ChunkOOMError`, cascade chunk-level, re-découpage, relecture batch |
| `src/stt/core/memory.py` | `reset_cuda_context()` + détection corrompu |
| `src/stt/api/routes.py` | Callback `evict_callback`, câblage manager du service |
| `src/stt/main.py` | `STTEngineWrapper.reload_context()` |
| `tests/test_chunking.py`, `tests/test_transcription.py`, `tests/test_oom_eviction.py` | Adaptation |
| `tests/test_oom_cascade.py` | Nouveau |

## 5. Risques / points d'attention
- La re-découpe exige que le fichier source existe pendant toute la requête
  (il est dans `tempfile` de la requête, supprimé en `finally` des routes —
  OK, le re-découpage se fait avant).
- Le callback d'éviction est async et s'exécute depuis un thread (chunker
  synchrone via ThreadPoolExecutor) : l'appeler via `asyncio.run_coroutine_threadsafe`
  sur la boucle d'événements, ou rendre `transcribe_chunked` async.
- Le rechargement TTS après éviction doit rester best-effort (déjà le cas dans
  `_reload_evicted_model`).
- En mode swap, `evict_callback` est `None` : cascade réduite à batch → chunk →
  CPU, comportement existant préservé.
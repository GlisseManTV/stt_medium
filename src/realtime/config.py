"""Configuration du provider Realtime Voice (variables d'env REALTIME_*).

Même style que :mod:`src.stt.config` : dataclass lue au chargement du module,
instance singleton ``realtime_config``. Le endpoint WebSocket n'est monté que
si ``enabled`` est vrai (``REALTIME_ENABLED=true``) — comportement par défaut
``false`` : zéro régression sur l'app existante.
"""

import json
import os
from dataclasses import dataclass, field
from typing import Any, Optional


def _env_bool(name: str, default: str = "false") -> bool:
    """Interprète une variable d'env booléenne ("true"/"1"/"yes" → True)."""
    return os.getenv(name, default).strip().lower() in ("true", "1", "yes")


def _env_json(name: str, default: str) -> Any:
    """Interprète une variable d'env JSON (défaut si absente/invalide)."""
    raw = os.getenv(name)
    if not raw:
        return json.loads(default)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return json.loads(default)


@dataclass
class RealtimeConfig:
    """Configuration Realtime lue depuis les variables d'environnement."""

    # Activation de l'endpoint WS /v1/realtime (désactivé par défaut).
    enabled: bool = _env_bool("REALTIME_ENABLED", "false")

    # Silence (ms) constaté par le VAD serveur pour clôturer un tour.
    vad_silence_ms: int = int(os.getenv("REALTIME_VAD_SILENCE_MS", "600"))
    # Sensibilité du VAD Silero (probabilité de parole).
    vad_threshold: float = float(os.getenv("REALTIME_VAD_THRESHOLD", "0.5"))

    # ------------------------------------------------------------------
    # Anti-auto-écho (half-duplex strict)
    # ------------------------------------------------------------------

    # Half-duplex strict : les trames micro OWUI sont ignorées pendant que
    # l'assistant génère ou parle (GENERATING/SPEAKING) — sinon le micro
    # capte la voix du TTS, le VAD la détecte comme parole et Whisper
    # hallucine ("Продолжение следует...", "Obrigado."...) → boucle d'écho.
    # Mettre à "false" pour autoriser le barge-in (non géré en V2).
    half_duplex: bool = _env_bool("REALTIME_HALF_DUPLEX", "true")
    # Fenêtre de "vidage d'écho" (ms) : le backlog de trames bufferisées
    # pendant la synthèse TTS/LLM est jeté à leur lecture (retour LISTENING).
    # IMPORTANT : deadline FIXE posée en fin de tour — la fenêtre n'est
    # JAMAIS repoussée trame par trame. Le client OWUI streame ses trames
    # micro en continu (une toutes les 40 ms) : un report à chaque trame
    # jetée garderait le micro muet indéfiniment (bug prod « mute
    # permanente après le 1er tour »). 0 désactive le garde post-tour.
    echo_guard_ms: int = int(os.getenv("REALTIME_ECHO_GUARD_MS", "1000"))
    # Probabilité de langue minimale pour accepter un transcript Whisper.
    # Filet de sécurité : les hallucinations d'écho ont une probabilité
    # faible (0,17-0,38 observés en prod) alors que la vraie parole dépasse
    # 0,95. 0 désactive le contrôle.
    min_language_probability: float = float(os.getenv("REALTIME_MIN_LANGUAGE_PROB", "0.5"))

    # Voix XTTS utilisée pour la parole (nom de WAV dans voices/ ou speaker_dir).
    tts_voice: str = os.getenv("REALTIME_TTS_VOICE", "fr_fr_denise")
    # Langue de synthèse passante à XTTS.
    tts_language: str = os.getenv("REALTIME_TTS_LANGUAGE", "fr")
    # Override statique OPTIONNEL de l'ack TTS prononcé avant l'attente du chat :
    # - variable NON définie → mode contextuel (sélection heuristique selon le
    #   transcript via src/realtime/ack_phrases.py, défaut) ;
    # - variable définie non vide → phrase statique (rétrocompat « je regarde ») ;
    # - variable définie vide → ack désactivé (comportement historique).
    tool_ack: Optional[str] = os.getenv("REALTIME_TOOL_ACK")
    # Phrase de remplissage émise si l'attente du résultat OWUI dure trop
    # longtemps (REALTIME_FILLER_DELAY_S). Indépendante de l'ack.
    realtime_filler_enabled: bool = _env_bool("REALTIME_FILLER_ENABLED", "true")
    realtime_filler_delay_s: float = float(os.getenv("REALTIME_FILLER_DELAY_S", "10.0"))
    # Timeout d'attente du résultat OWUI (mode pipeline) : si aucun
    # ``function_call_output`` correspondant au tool call en attente n'est reçu
    # dans ce délai, l'attente est abandonnée (response.done status=failed,
    # session débloquée). 0 ou négatif = pas de timeout.
    tool_result_timeout_s: float = float(
        os.getenv("REALTIME_TOOL_RESULT_TIMEOUT_S", "120"))

    # Garde-fous de session.
    max_turns: int = int(os.getenv("REALTIME_MAX_TURNS", "0"))  # 0 = illimité
    session_timeout_s: int = int(os.getenv("REALTIME_SESSION_TIMEOUT_S", "300"))

    # Mode d'orchestration : "pipeline" (V1, délégation OWUI) ou "direct"
    # (V2, appel LLM Strata direct depuis le serveur — OWUI hors de la boucle
    # LLM). Le mode est FIGÉ au démarrage : il ne varie jamais en cours de
    # session (contrainte Strata : signature de requête constante).
    mode: str = os.getenv("REALTIME_MODE", "pipeline")

    # ------------------------------------------------------------------
    # Mode "direct" (V2) — LLM Strata (endpoint OpenAI-compatible)
    # ------------------------------------------------------------------

    # Base URL de l'infra LLM (ex. http://strata:8000/v1). Requis si mode=direct.
    llm_url: str = os.getenv("REALTIME_LLM_URL", "").rstrip("/")
    # Clé API Strata (en-tête Authorization: Bearer).
    llm_api_key: str = os.getenv("REALTIME_LLM_API_KEY", "")
    # Nom du modèle de chat (ex. "qwen4").
    llm_model: str = os.getenv("REALTIME_LLM_MODEL", "qwen4")
    # Corps JSON fusionné dans CHAQUE requête chat (raisonnement désactivé,
    # etc.) : ex. {"chat_template_kwargs": {"enable_thinking": false}} ou
    # {"reasoning": {"enabled": false}} selon l'API de Strata.
    llm_extra_body: Any = field(default_factory=lambda: _env_json(
        "REALTIME_LLM_EXTRA_BODY", "{}"))
    # Prompt système vocal (réponses courtes, oral, sans markdown).
    llm_system_prompt: str = os.getenv(
        "REALTIME_LLM_SYSTEM_PROMPT",
        "Tu es un assistant vocal. Réponds en 1 à 3 phrases courtes, à l'oral,"
        " sans markdown ni liste. Réponds dans la langue de l'utilisateur."
        " Si tu lances une recherche web, commence par dire : je regarde.",
    )
    # max_tokens de sortie : CONSTANT sur tous les appels (signature Strata).
    llm_max_tokens: int = int(os.getenv("REALTIME_LLM_MAX_TOKENS", "512"))
    # Température : constante également (signature Strata).
    llm_temperature: float = float(os.getenv("REALTIME_LLM_TEMPERATURE", "0.7"))
    # Timeout HTTP par appel LLM (secondes).
    llm_timeout_s: float = float(os.getenv("REALTIME_LLM_TIMEOUT_S", "60"))

    # Budget de contexte envoyé au LLM (tokens estimés). FIGÉ : ne jamais
    # varier entre les tours (Strata ne recharge pas le modèle si le contexte
    # change). Changer cette valeur = reconfigurer Strata.
    history_max_tokens: int = int(os.getenv("REALTIME_HISTORY_MAX_TOKENS", "2000"))

    # Function calling côté serveur (V2) : FIGÉ au démarrage, jamais variable
    # d'un tour à l'autre (le champ "tools" change le template → reload Strata).
    tools_enabled: bool = _env_bool("REALTIME_TOOLS_ENABLED", "false")
    # Provider de recherche web : "tavily" | "searxng" | "brave".
    web_search_api: str = os.getenv("REALTIME_WEB_SEARCH_API", "tavily")
    web_search_api_key: str = os.getenv("REALTIME_WEB_SEARCH_API_KEY", "")
    # URL de l'API de recherche (SearxNG auto-hébergé : http://searx:8080).
    web_search_url: str = os.getenv("REALTIME_WEB_SEARCH_URL", "")
    web_search_max_results: int = int(os.getenv("REALTIME_WEB_SEARCH_MAX_RESULTS", "5"))
    # Timeout dur d'exécution d'un outil (secondes).
    tool_timeout_s: float = float(os.getenv("REALTIME_TOOL_TIMEOUT_S", "5"))
    # Troncature du résultat d'outil réinjecté au LLM (caractères).
    tool_max_result_chars: int = int(os.getenv("REALTIME_TOOL_MAX_RESULT_CHARS", "2000"))

    # Splitter : longueur minimale de tokens avant de chercher une fin de
    # phrase (réduit le nombre d'allers-retours TTS sur les micro-réponses).
    split_min_chars: int = int(os.getenv("REALTIME_SPLIT_MIN_CHARS", "60"))
    # Longueur maximale d'une phrase avant découpage forcé aux espaces.
    split_max_chars: int = int(os.getenv("REALTIME_SPLIT_MAX_CHARS", "240"))

    # Fréquence d'échantillonnage PCM imposée par OWUI (les deux sens).
    sample_rate: int = int(os.getenv("REALTIME_SAMPLE_RATE", "24000"))
    # Fréquence d'entrée native de Whisper (resample 24k → 16k interne).
    stt_sample_rate: int = int(os.getenv("REALTIME_STT_SAMPLE_RATE", "16000"))

    # Modèle déclaré pour l'endpoint (Voice Model côté OWUI).
    realtime_model_id: str = os.getenv("REALTIME_MODEL_ID", "stt-realtime")

    # ------------------------------------------------------------------
    # Mode diagnostic protocole (tests terrain)
    # ------------------------------------------------------------------

    # Journalise chaque événement émis (→) et reçu (←) vers/depuis le client :
    # type, ids (item_id, response_id, output_index, content_index), taille du
    # payload en octets et prévisualisation tronquée à 32 caractères — le
    # base64 audio complet n'est JAMAIS journalisé. Permet de recoller les
    # logs serveur exacts avec l'état du client OWUI lors des prochains tests
    # (bug « un seul flux audio par ouverture de call »).
    protocol_debug: bool = _env_bool("REALTIME_PROTOCOL_DEBUG", "false")


realtime_config = RealtimeConfig()

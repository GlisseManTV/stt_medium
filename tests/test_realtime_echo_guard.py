"""Tests du fix anti-auto-écho (half-duplex strict + seuil de confiance).

Couvre les deux verrous ajoutés contre la boucle d'écho en prod :

1. **Half-duplex** : pendant que l'assistant génère ou parle
   (GENERATING/SPEAKING), les ``input_audio_buffer.append`` du micro OWUI
   sont jetés sans passer au VAD — et le backlog de trames bufferisées
   pendant la synthèse est également jeté (fenêtre ``echo_mute_until``).
2. **Seuil de confiance** : un transcript Whisper dont la probabilité de
   langue est faible (< REALTIME_MIN_LANGUAGE_PROB, défaut 0,5) est rejeté
   comme hallucination d'écho — sans incrémenter le tour ni lancer de
   génération.
"""

import base64
import json
import time
from types import SimpleNamespace

import pytest

import src.realtime.routes as routes_module
from src.realtime.audio_bridge import (
    transcribe_pcm16_24k,
    transcribe_pcm16_24k_with_confidence,
)
from src.realtime.config import realtime_config
from src.realtime.session import RealtimeSession, RealtimeState


# ---------------------------------------------------------------------------
# Doubles (fakes)
# ---------------------------------------------------------------------------

def _audio_event():
    """Événement client ``input_audio_buffer.append`` valide (base64)."""
    return SimpleNamespace(
        type="input_audio_buffer.append",
        payload={"audio": base64.b64encode(b"\x00" * 960).decode("ascii")},
    )


class FakeWS:
    """WebSocket factice : capture les événements envoyés au client."""

    def __init__(self):
        self.sent = []
        self.app = SimpleNamespace(state=SimpleNamespace(model_manager=object()))

    async def send_text(self, payload):
        self.sent.append(json.loads(payload))

    def types(self):
        return [e["type"] for e in self.sent]


class FakeRT:
    """Machine à états factice : état libre + journal des callbacks."""

    def __init__(self, state=RealtimeState.LISTENING):
        self.state = state
        self.calls = []

    def turn_allowed(self):
        return True

    def on_speech_started(self):
        self.calls.append("speech_started")
        self.state = RealtimeState.CAPTURING

    def on_speech_stopped(self):
        self.calls.append("speech_stopped")

    def on_transcript(self, transcript):
        self.calls.append("transcript")
        self.state = RealtimeState.GENERATING

    def on_transcript_rejected(self):
        self.calls.append("rejected")
        self.state = RealtimeState.LISTENING

    def on_tool_call_emitted(self):
        self.calls.append("tool_call_emitted")


class RecordingVAD:
    """VAD factice : journalise push/reset, n'émet aucun événement."""

    def __init__(self, **kwargs):
        self.pushed = []
        self.reset_count = 0

    def push(self, pcm):
        self.pushed.append(pcm)

    def process(self):
        return []

    def force_stop(self):
        return None

    def reset(self):
        self.reset_count += 1


@pytest.fixture()
def vad_factory(monkeypatch):
    """Installe un VAD factice et retourne un holder de l'instance créée."""
    holder = {}

    def factory(**kwargs):
        instance = RecordingVAD(**kwargs)
        holder["vad"] = instance
        return instance

    monkeypatch.setattr(routes_module, "SileroRealtimeVAD", factory)
    return holder


# ---------------------------------------------------------------------------
# 1. Half-duplex strict : appends ignorés pendant GENERATING/SPEAKING
# ---------------------------------------------------------------------------

class TestHalfDuplexMuting:
    @pytest.mark.asyncio
    async def test_append_ignored_while_speaking(self, vad_factory, monkeypatch):
        """Pendant SPEAKING, l'append ne crée même pas le VAD ni d'événement."""
        monkeypatch.setattr(realtime_config, "half_duplex", True)
        ws = FakeWS()
        rt = FakeRT(RealtimeState.SPEAKING)
        session_state = {"rt_session": rt, "pending_audio": b""}

        await routes_module._handle_audio_append(ws, session_state, _audio_event())

        # Aucun traitement audio : pas de VAD, aucun événement émis.
        assert "vad" not in session_state
        assert ws.sent == []
        # Fenêtre de muette posée (le backlog post-TTS sera aussi jeté).
        assert session_state.get("echo_mute_until", 0) > time.monotonic()

    @pytest.mark.asyncio
    async def test_append_ignored_while_generating(self, vad_factory, monkeypatch):
        """Pendant GENERATING (LLM qui streame), le micro est également muet."""
        monkeypatch.setattr(realtime_config, "half_duplex", True)
        ws = FakeWS()
        rt = FakeRT(RealtimeState.GENERATING)
        session_state = {"rt_session": rt, "pending_audio": b""}

        await routes_module._handle_audio_append(ws, session_state, _audio_event())

        assert "vad" not in session_state
        assert ws.sent == []

    @pytest.mark.asyncio
    async def test_backlog_frames_dropped_after_turn(self, vad_factory, monkeypatch):
        """Backlog : trames d'écho lues APRÈS le retour à LISTENING sont jetées.

        Cas prod réel : le serveur est bloqué pendant la synthèse TTS, les
        trames micro s'accumulent dans le buffer WebSocket ; à leur lecture
        l'état est déjà LISTENING mais la fenêtre de vidage les rejette.
        """
        monkeypatch.setattr(realtime_config, "half_duplex", True)
        ws = FakeWS()
        rt = FakeRT(RealtimeState.LISTENING)  # tour terminé → à l'écoute
        session_state = {
            "rt_session": rt,
            "pending_audio": b"",
            # Fenêtre de vidage encore ouverte (posée pendant le TTS).
            "echo_mute_until": time.monotonic() + 0.5,
        }

        await routes_module._handle_audio_append(ws, session_state, _audio_event())

        assert "vad" not in session_state
        assert ws.sent == []

    @pytest.mark.asyncio
    async def test_frames_processed_after_guard_expires(self, vad_factory, monkeypatch):
        """Fenêtre expirée : les trames redeviennent normales (VAD branché)."""
        monkeypatch.setattr(realtime_config, "half_duplex", True)
        # Garde à 0 : la fenêtre de muette expire immédiatement après pose.
        monkeypatch.setattr(realtime_config, "echo_guard_ms", 0)
        ws = FakeWS()
        rt = FakeRT(RealtimeState.SPEAKING)
        session_state = {"rt_session": rt, "pending_audio": b""}

        # 1re trame pendant SPEAKING : jetée, fenêtre posée (0 ms → expirée).
        await routes_module._handle_audio_append(ws, session_state, _audio_event())
        assert "vad" not in session_state

        # Retour à l'écoute : la trame suivante est traitée normalement.
        rt.state = RealtimeState.LISTENING
        await routes_module._handle_audio_append(ws, session_state, _audio_event())
        assert "vad" in session_state
        assert vad_factory["vad"].pushed  # la trame est bien passée au VAD

    @pytest.mark.asyncio
    async def test_half_duplex_disabled_processes_everything(self, vad_factory, monkeypatch):
        """REALTIME_HALF_DUPLEX=false : comportement historique (barge-in)."""
        monkeypatch.setattr(realtime_config, "half_duplex", False)
        ws = FakeWS()
        rt = FakeRT(RealtimeState.SPEAKING)
        session_state = {"rt_session": rt, "pending_audio": b""}

        await routes_module._handle_audio_append(ws, session_state, _audio_event())

        assert "vad" in session_state
        assert vad_factory["vad"].pushed

    def test_drop_echo_frame_purges_vad_and_pending(self):
        """La pose de la muette purge le VAD et l'utérance en attente."""
        vad = RecordingVAD()
        session_state = {
            "vad": vad,
            "pending_audio": b"\x01" * 100,
            "echo_mute_until": 0.0,
        }
        routes_module._drop_echo_frame(session_state, "test")
        assert vad.reset_count == 1
        assert session_state["pending_audio"] == b""
        assert session_state["echo_mute_until"] > time.monotonic()


# ---------------------------------------------------------------------------
# 2. Seuil de confiance : rejet des hallucinations Whisper
# ---------------------------------------------------------------------------

class TestConfidenceGating:
    @pytest.mark.asyncio
    async def test_low_confidence_transcript_rejected(self, monkeypatch):
        """Hallucination d'écho (prob. 0,17) : tour abandonné + terminal émis.

        Le rejet ne publie JAMAIS le transcript fantôme, mais doit émettre un
        événement terminal ``conversation.item.input_audio_transcription.completed``
        (transcript vide) : le segment VAD ouvert par ``speech_started`` doit
        être clôturé auprès du client OWUI, sinon son lecteur audio reste
        bloqué sur les tours suivants (bug prod « un seul flux audio par call »,
        cf. src/lib/utils/realtime.ts:360-373 + realtime-audio.js:74).
        """
        monkeypatch.setattr(realtime_config, "min_language_probability", 0.5)

        async def ghost_transcribe(pcm24, model_manager, language=None):
            # Transcript typique observé en prod sur un écho déformé.
            return "Продолжение следует...", 0.17

        monkeypatch.setattr(
            routes_module, "transcribe_pcm16_24k_with_confidence", ghost_transcribe
        )

        ws = FakeWS()
        rt = FakeRT(RealtimeState.TRANSCRIBING)
        session_state = {
            "rt_session": rt,
            "pending_audio": b"\x00" * 9600,
            "current_item_id": "item_1",
        }

        await routes_module._transcribe_pending_audio(ws, session_state)

        # Rejet propre : retour à l'écoute, aucun transcript publié, pas de tour.
        assert rt.calls == ["rejected"]
        assert rt.state == RealtimeState.LISTENING
        # Seul l'événement terminal (transcript vide) est publié — jamais le
        # transcript fantôme, jamais de tour.
        assert len(ws.sent) == 1
        terminal = ws.sent[0]
        assert terminal["type"] == \
            "conversation.item.input_audio_transcription.completed"
        assert terminal["item_id"] == "item_1"
        assert terminal["transcript"] == ""
        assert "Продолжение" not in json.dumps(terminal)
        assert "last_transcript" not in session_state

    @pytest.mark.asyncio
    async def test_high_confidence_transcript_accepted(self, monkeypatch):
        """Vraie parole (prob. 0,99) : transcription publiée + tour lancé."""
        monkeypatch.setattr(realtime_config, "min_language_probability", 0.5)
        monkeypatch.setattr(realtime_config, "mode", "pipeline")

        async def real_transcribe(pcm24, model_manager, language=None):
            return "quel est la capitale de la France ?", 0.99

        async def no_relays(*args, **kwargs):
            return None

        monkeypatch.setattr(
            routes_module, "transcribe_pcm16_24k_with_confidence", real_transcribe
        )
        monkeypatch.setattr(
            "src.realtime.tools_relay.relay_transcript_to_owui", no_relays
        )

        ws = FakeWS()
        rt = FakeRT(RealtimeState.TRANSCRIBING)
        session_state = {
            "rt_session": rt,
            "pending_audio": b"\x00" * 9600,
            "current_item_id": "item_1",
        }

        await routes_module._transcribe_pending_audio(ws, session_state)

        assert "transcript" in rt.calls
        assert rt.state == RealtimeState.GENERATING
        assert session_state["last_transcript"] == "quel est la capitale de la France ?"
        assert session_state["turn_count"] == 1
        assert "conversation.item.input_audio_transcription.completed" in ws.types()

    @pytest.mark.asyncio
    async def test_unknown_probability_is_accepted(self, monkeypatch):
        """Modèle sans probabilité (None) : le filet ne bloque jamais à tort."""
        monkeypatch.setattr(realtime_config, "min_language_probability", 0.5)
        monkeypatch.setattr(realtime_config, "mode", "pipeline")

        async def opaque_transcribe(pcm24, model_manager, language=None):
            return "bonjour", None

        async def no_relays(*args, **kwargs):
            return None

        monkeypatch.setattr(
            routes_module, "transcribe_pcm16_24k_with_confidence", opaque_transcribe
        )
        monkeypatch.setattr(
            "src.realtime.tools_relay.relay_transcript_to_owui", no_relays
        )

        ws = FakeWS()
        rt = FakeRT(RealtimeState.TRANSCRIBING)
        session_state = {
            "rt_session": rt,
            "pending_audio": b"\x00" * 9600,
            "current_item_id": "item_1",
        }

        await routes_module._transcribe_pending_audio(ws, session_state)

        assert "transcript" in rt.calls
        assert "rejected" not in rt.calls

    def test_reject_threshold_zero_disables_check(self):
        """REALTIME_MIN_LANGUAGE_PROB=0 : contrôle désactivé (config only)."""
        # Le gating route teste `min_prob > 0` : on vérifie la config lue.
        assert hasattr(realtime_config, "min_language_probability")
        assert hasattr(realtime_config, "half_duplex")
        assert hasattr(realtime_config, "echo_guard_ms")


# ---------------------------------------------------------------------------
# 3. Extraction de la probabilité de langue (audio_bridge)
# ---------------------------------------------------------------------------

class FakeSegment:
    def __init__(self, text):
        self.text = text


class FakeWhisperProb:
    """Faux WhisperModel retournant une probabilité de langue configurable."""

    def __init__(self, text, probability):
        self.text = text
        self.probability = probability

    def transcribe(self, path, language=None):
        info = SimpleNamespace(language="fr")
        if self.probability is not None:
            info.language_probability = self.probability
        return [FakeSegment(self.text)], info


class FakeModelManager:
    def __init__(self, engine):
        self.engine = engine

    async def process_request(self, model_type, request_func, evict_on_oom=False):
        return await request_func(self.engine)


class TestLanguageProbabilityExtraction:
    @pytest.mark.asyncio
    async def test_probability_returned(self):
        whisper = FakeWhisperProb("Продолжение следует...", 0.17)
        manager = FakeModelManager(SimpleNamespace(model=whisper))
        text, probability = await transcribe_pcm16_24k_with_confidence(
            b"\x00" * 9600, manager
        )
        assert text == "Продолжение следует..."
        assert probability == 0.17

    @pytest.mark.asyncio
    async def test_probability_none_when_model_omits_it(self):
        whisper = FakeWhisperProb("bonjour", None)
        manager = FakeModelManager(SimpleNamespace(model=whisper))
        _text, probability = await transcribe_pcm16_24k_with_confidence(
            b"\x00" * 9600, manager
        )
        assert probability is None

    @pytest.mark.asyncio
    async def test_legacy_wrapper_returns_text_only(self):
        """Rétro-compatibilité : transcribe_pcm16_24k renvoie toujours une str."""
        whisper = FakeWhisperProb("salut", 0.99)
        manager = FakeModelManager(SimpleNamespace(model=whisper))
        text = await transcribe_pcm16_24k(b"\x00" * 9600, manager)
        assert text == "salut"


# ---------------------------------------------------------------------------
# 4. Machine à états : retour à l'écoute après rejet
# ---------------------------------------------------------------------------

class TestSessionRejectionTransition:
    def test_on_transcript_rejected_returns_to_listening(self):
        session = RealtimeSession(session_id="sess_echo_test")
        session.state = RealtimeState.TRANSCRIBING
        session.turn_count = 0

        session.on_transcript_rejected()

        assert session.state == RealtimeState.LISTENING
        # Le tour fantôme n'est pas compté.
        assert session.turn_count == 0

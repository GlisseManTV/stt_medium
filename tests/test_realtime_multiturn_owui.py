"""Régression bug prod « tour 2+ muet » — séquence OWUI Bridge complète.

Diagnostic prouvé dans le code Open WebUI (re-cloné) :

- Le Bridge configure ``turn_detection: {type: server_vad,
  create_response: False}`` et le frontend demande chaque réponse via
  ``bridge.respond`` → ``response.create`` (backend
  ``open_webui/routers/audio/realtime.py`` ``CallProtocol.command`` ;
  frontend ``src/lib/utils/realtime.ts`` ``flush()``). Son drapeau
  ``responseRequested`` n'est libéré que par ``response.created`` /
  ``response.done`` : un dead-end côté serveur (tour jamais lancé, cycle de
  vie non clos, ``error`` non relaissé) gèle ``flush()`` → session sourde.
- Le frontend met le lecteur audio en pause à chaque
  ``input_audio_buffer.speech_started`` et ne le dépause que sur un
  événement terminal de transcription (``realtime.ts`` +
  ``realtime-audio.js``) : tout ``speech_started`` sans terminal = plus
  jamais d'audio.
- Chaque transcription utilisateur non vide déclenche ``stopSpeaking()``
  (``realtime.ts``) qui annule la réponse active et la marque « interrupted »
  (deltas audio jetés) : un écho transcrit pendant un tour tue l'audio du
  tour en cours.

Couverture ici :

1. Garde anti-écho armée en FIN de tour (backlog bloqué pendant LLM/TTS)
   avec fenêtre FIXE — jamais repoussée trame par trame (mute permanente).
2. ``response.create`` : ignoré si tour en cours / déjà répondu, honoré si
   transcription en attente sans tour.
3. ``response.cancel`` post-``response.done`` : ignoré (jamais « interrompu »,
   aucun impact sur les tours suivants — ids uniques).
4. Échec Whisper : événement terminal de transcript VIDE (le Bridge ne
   relaie PAS les ``error`` au client) + retour à l'écoute.
5. ``conversation.item.delete`` / ``truncate`` : reconnus sans action.
6. Séquence WS de bout en bout reproduisant la prod : tour 1 → snapshots de
   contexte → ``response.create`` intermédiaire → tour 2 → ``response.cancel``
   post-completion → survie de la session.
"""

import base64
import json
import logging
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import src.realtime.routes as routes_module
from src.realtime import protocol
from src.realtime.config import RealtimeConfig, realtime_config
from src.realtime.session import RealtimeState
from src.stt.config import config as stt_config


# ---------------------------------------------------------------------------
# Doubles (fakes)
# ---------------------------------------------------------------------------

def _audio_event(pcm: bytes = b"\x00" * 960):
    return protocol.RealtimeEvent(protocol.EV_INPUT_AUDIO_APPEND, {
        "audio": base64.b64encode(pcm).decode("ascii"),
    })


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

    def on_transcript_empty(self):
        self.calls.append("empty")
        self.state = RealtimeState.LISTENING

    def on_transcript_failed(self):
        self.calls.append("transcript_failed")
        self.state = RealtimeState.LISTENING

    def on_response_requested(self):
        self.calls.append("response_requested")
        self.state = RealtimeState.GENERATING

    def on_tool_call_emitted(self):
        self.calls.append("tool_call_emitted")

    def on_tool_result(self):
        self.calls.append("tool_result")
        self.state = RealtimeState.SPEAKING

    def on_tool_result_timeout(self):
        self.calls.append("tool_result_timeout")
        self.state = RealtimeState.LISTENING

    def on_generation_abandoned(self, reason):
        self.calls.append("generation_abandoned")
        self.state = RealtimeState.LISTENING

    def on_first_audio(self):
        self.calls.append("first_audio")

    def on_turn_complete(self):
        self.calls.append("turn_complete")
        self.state = RealtimeState.LISTENING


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
    holder = {}

    def factory(**kwargs):
        instance = RecordingVAD(**kwargs)
        holder["vad"] = instance
        return instance

    monkeypatch.setattr(routes_module, "SileroRealtimeVAD", factory)
    return holder


# ---------------------------------------------------------------------------
# 1. Garde anti-écho : armement en fin de tour, fenêtre FIXE
# ---------------------------------------------------------------------------

class TestEchoGuardArming:

    @pytest.mark.asyncio
    async def test_arm_puis_backlog_jete(self, vad_factory, monkeypatch):
        """Après armement (fin de tour), les trames backlog sont jetées."""
        monkeypatch.setattr(realtime_config, "half_duplex", True)
        monkeypatch.setattr(realtime_config, "echo_guard_ms", 1000)
        ws = FakeWS()
        vad = RecordingVAD()
        session_state = {"rt_session": FakeRT(), "vad": vad,
                         "pending_audio": b""}

        routes_module._arm_echo_guard(session_state, "fin de tour (test)")
        assert session_state["echo_mute_until"] > time.monotonic()

        # Backlog : trames lues juste après le tour → jetées (pas au VAD).
        await routes_module._handle_audio_append(ws, session_state, _audio_event())
        assert vad.pushed == []
        assert ws.sent == []

    @pytest.mark.asyncio
    async def test_fenêtre_fixe_pas_de_mute_permanente(self, vad_factory,
                                                       monkeypatch):
        """La fenêtre n'est JAMAIS repoussée trame par trame.

        Bug potentiel : le client OWUI streame une trame toutes les 40 ms en
        continu — un report à chaque trame jetée garderait le micro muet
        indéfiniment (« mute permanente après le 1er tour »). Après
        expiration, la parole redevient audible par le VAD.
        """
        monkeypatch.setattr(realtime_config, "half_duplex", True)
        monkeypatch.setattr(realtime_config, "echo_guard_ms", 30)
        ws = FakeWS()
        vad = RecordingVAD()
        session_state = {"rt_session": FakeRT(), "vad": vad,
                         "pending_audio": b""}

        routes_module._arm_echo_guard(session_state, "fin de tour (test)")
        armed = session_state["echo_mute_until"]

        # 5 trames pendant la fenêtre : jetées SANS repousser la deadline.
        for _ in range(5):
            await routes_module._handle_audio_append(ws, session_state,
                                                     _audio_event())
        assert vad.pushed == []
        assert session_state["echo_mute_until"] == armed  # inchangée

        # Fenêtre expirée : la trame suivante passe au VAD.
        import asyncio
        await asyncio.sleep(0.05)
        await routes_module._handle_audio_append(ws, session_state, _audio_event())
        assert vad.pushed, "la parole après la fenêtre doit atteindre le VAD"

    @pytest.mark.asyncio
    async def test_arm_purge_vad_et_pending(self, vad_factory):
        vad = RecordingVAD()
        session_state = {"rt_session": FakeRT(), "vad": vad,
                         "pending_audio": b"\x01" * 100}
        routes_module._arm_echo_guard(session_state, "test")
        assert vad.reset_count == 1
        assert session_state["pending_audio"] == b""


# ---------------------------------------------------------------------------
# 2. response.create du Bridge OWUI
# ---------------------------------------------------------------------------

def _response_create_event(input_item_id=None):
    response = {}
    if input_item_id is not None:
        response["metadata"] = {"input_item_id": input_item_id}
    return protocol.RealtimeEvent(protocol.EV_RESPONSE_CREATE, {
        "response": response,
    })


class TestResponseCreateHandling:

    @pytest.mark.asyncio
    async def test_ignoré_si_tour_en_cours(self, monkeypatch):
        """Tour GENERATING : le response.create du client est redondant.

        La lifecycle du tour en cours (response.created → response.done)
        libérera le drapeau responseRequested du client.
        """
        monkeypatch.setattr(realtime_config, "mode", "direct")
        ws = FakeWS()
        rt = FakeRT(RealtimeState.GENERATING)
        session_state = {"rt_session": rt}

        called = []

        async def boom(*args, **kwargs):
            called.append(True)

        monkeypatch.setattr("src.realtime.direct_mode.run_direct_turn", boom)

        await routes_module._handle_client_event(
            ws, session_state, _response_create_event("item_1"))

        assert called == []
        assert ws.sent == []

    @pytest.mark.asyncio
    async def test_ignoré_si_input_deja_repondu(self, monkeypatch):
        """Cas nominal prod : notre VAD a déjà traité l'input → pas de 2e tour."""
        monkeypatch.setattr(realtime_config, "mode", "direct")
        ws = FakeWS()
        session_state = {
            "rt_session": FakeRT(),
            "last_transcript": "salut ça va ?",
            "last_transcript_item_id": "item_1",
            "answered_input_item_ids": {"item_1"},
        }

        called = []

        async def boom(*args, **kwargs):
            called.append(True)

        monkeypatch.setattr("src.realtime.direct_mode.run_direct_turn", boom)

        await routes_module._handle_client_event(
            ws, session_state, _response_create_event("item_1"))

        assert called == []
        assert ws.sent == []

    @pytest.mark.asyncio
    async def test_honoré_si_transcription_en_attente(self, monkeypatch):
        """Cas limite : le client a la transcription mais aucun tour lancé.

        Sans réponse, le client OWUI reste bloqué (responseRequested jamais
        libéré → flush() gelé → session sourde). On honour la demande.
        """
        monkeypatch.setattr(realtime_config, "mode", "direct")
        monkeypatch.setattr(realtime_config, "echo_guard_ms", 0)
        ws = FakeWS()
        rt = FakeRT(RealtimeState.LISTENING)
        session_state = {
            "rt_session": rt,
            "last_transcript": "salut ça va ?",
            "last_transcript_item_id": "item_1",
            "answered_input_item_ids": set(),
        }

        seen = []

        async def fake_turn(websocket, state, transcript):
            seen.append(transcript)

        monkeypatch.setattr("src.realtime.direct_mode.run_direct_turn", fake_turn)

        await routes_module._handle_client_event(
            ws, session_state, _response_create_event("item_1"))

        assert seen == ["salut ça va ?"]
        assert "response_requested" in rt.calls
        # L'input est marqué répondu : un second response.create ne relancera pas.
        assert "item_1" in session_state["answered_input_item_ids"]

    @pytest.mark.asyncio
    async def test_absorbé_en_mode_pipeline(self, monkeypatch):
        """Mode pipeline : le response.create du Bridge n'est pas honoré (le
        tour VAD/relais est en charge) MAIS il est absorbé par un cycle de vie
        minimal (response.created → response.done) : sans ça, les drapeaux
        client responseRequested/activeResponse ne sont jamais libérés et la
        file de commandes ``bridge.*`` du frontend OWUI reste gelée."""
        monkeypatch.setattr(realtime_config, "mode", "pipeline")
        ws = FakeWS()
        session_state = {
            "rt_session": FakeRT(),
            "last_transcript": "salut",
            "last_transcript_item_id": "item_1",
            "answered_input_item_ids": set(),
        }

        called = []

        async def boom(*args, **kwargs):
            called.append(True)

        monkeypatch.setattr(
            "src.realtime.tools_relay.relay_transcript_to_owui", boom)

        await routes_module._handle_client_event(
            ws, session_state, _response_create_event("item_1"))

        # Aucun second tour relais ; cycle minimal émis pour débloquer le client.
        assert called == []
        assert ws.types() == ["response.created", "response.done"]
        assert ws.sent[-1]["response"]["status"] == "completed"


# ---------------------------------------------------------------------------
# 3. response.cancel : post-completion vs tour en cours
# ---------------------------------------------------------------------------

class TestResponseCancelHandling:

    @pytest.mark.asyncio
    async def test_cancel_post_completion_ignoré(self, caplog):
        """Cancel reçu APRÈS response.done : rien n'est marqué.

        Le client OWUI envoie ce cancel quand son état interne est
        désynchronisé (stopSpeaking sur une réponse déjà terminée). Le
        marquer dans cancelled_response_ids serait sans effet (ids uniques)
        mais le journaliser « interrompu » serait trompeur en prod.
        """
        caplog.set_level(logging.INFO, logger="src.realtime.routes")
        ws = FakeWS()
        session_state = {
            "rt_session": FakeRT(),
            "completed_response_ids": {"resp_finie"},
        }

        await routes_module._handle_client_event(
            ws, session_state,
            protocol.RealtimeEvent(protocol.EV_RESPONSE_CANCEL,
                                   {"response_id": "resp_finie"}))

        assert "cancelled_response_ids" not in session_state
        assert any("déjà terminée" in r.message for r in caplog.records)

    @pytest.mark.asyncio
    async def test_cancel_tour_en_cours_marqué(self):
        ws = FakeWS()
        session_state = {"rt_session": FakeRT()}

        await routes_module._handle_client_event(
            ws, session_state,
            protocol.RealtimeEvent(protocol.EV_RESPONSE_CANCEL,
                                   {"response_id": "resp_encours"}))

        assert session_state.get("cancelled_response_ids") == {"resp_encours"}

    @pytest.mark.asyncio
    async def test_cancel_apres_done_ne_tue_pas_les_tours_suivants(
            self, vad_factory, monkeypatch):
        """Un cancel post-completion ne doit JAMAIS perturber le tour suivant :
        la parole utilisateur atteint toujours le VAD."""
        monkeypatch.setattr(realtime_config, "half_duplex", True)
        monkeypatch.setattr(realtime_config, "echo_guard_ms", 0)
        ws = FakeWS()
        vad_holder = {}

        def factory(**kwargs):
            vad = RecordingVAD(**kwargs)
            vad_holder["vad"] = vad
            return vad

        monkeypatch.setattr(routes_module, "SileroRealtimeVAD", factory)
        session_state = {
            "rt_session": FakeRT(),
            "completed_response_ids": {"resp_avant"},
            "pending_audio": b"",
        }

        await routes_module._handle_client_event(
            ws, session_state,
            protocol.RealtimeEvent(protocol.EV_RESPONSE_CANCEL,
                                   {"response_id": "resp_avant"}))
        await routes_module._handle_audio_append(ws, session_state,
                                                 _audio_event())

        assert vad_holder["vad"].pushed


# ---------------------------------------------------------------------------
# 4. Échec Whisper : terminal obligatoire (le Bridge ne relaie pas error)
# ---------------------------------------------------------------------------

class TestWhisperFailureTerminal:

    @pytest.mark.asyncio
    async def test_echec_transcription_emet_terminal_vide(self, monkeypatch):
        async def broken_transcribe(pcm24, model_manager, language=None):
            raise RuntimeError("whisper KO")

        monkeypatch.setattr(routes_module, "transcribe_pcm16_24k_with_confidence",
                            broken_transcribe)
        ws = FakeWS()
        rt = FakeRT(RealtimeState.TRANSCRIBING)
        session_state = {
            "rt_session": rt,
            "pending_audio": b"\x00" * 9600,
            "current_item_id": "item_9",
        }

        await routes_module._transcribe_pending_audio(ws, session_state)

        types = ws.types()
        assert "conversation.item.input_audio_transcription.completed" in types
        terminal = next(e for e in ws.sent if e["type"] ==
                        "conversation.item.input_audio_transcription.completed")
        assert terminal["item_id"] == "item_9"
        assert terminal["transcript"] == ""
        assert "error" in types
        # Retour à l'écoute (sinon la machine à états reste bloquée).
        assert "transcript_failed" in rt.calls
        assert rt.state == RealtimeState.LISTENING


# ---------------------------------------------------------------------------
# 5. Événements cycle de vie client (snapshots Bridge) : reconnus sans action
# ---------------------------------------------------------------------------

class TestClientLifecycleEvents:

    @pytest.mark.asyncio
    async def test_item_delete_et_truncate_ignorés(self, monkeypatch):
        monkeypatch.setattr(realtime_config, "mode", "direct")
        ws = FakeWS()
        session_state = {"rt_session": FakeRT()}

        await routes_module._handle_client_event(
            ws, session_state,
            protocol.RealtimeEvent(protocol.EV_CONVERSATION_ITEM_DELETE,
                                   {"item_id": "chat_context_1"}))
        await routes_module._handle_client_event(
            ws, session_state,
            protocol.RealtimeEvent(protocol.EV_CONVERSATION_ITEM_TRUNCATE, {
                "item_id": "item_x", "content_index": 0, "audio_end_ms": 0,
            }))

        # Aucun événement émis, aucune exception : ces événements sont des
        # signaux internes du client OWUI (remplacement de snapshot, position
        # de lecture réelle) — rien à faire côté serveur.
        assert ws.sent == []


# ---------------------------------------------------------------------------
# 6. Séquence WS de bout en bout — reproduction fidèle de la prod
# ---------------------------------------------------------------------------

class TestProdSequenceEndToEnd:
    """Rejoue la séquence logguée en prod (REALTIME_PROTOCOL_DEBUG) :

    tour 1 → snapshots contexte (delete/create) → response.create (ignoré,
    tour VAD déjà en charge) → tour 2 (ids neufs, audio complet) →
    response.cancel post-response.done (ignoré) → response.create →
    la session survit et la parole est toujours détectée.
    """

    @staticmethod
    def _content(text):
        from src.realtime.llm_client import LLMChunk
        return LLMChunk(kind="content", text=text)

    @staticmethod
    def _done():
        from src.realtime.llm_client import LLMChunk
        return LLMChunk(kind="done", finish_reason="stop")

    @staticmethod
    def _read_until(ws, stop_type, limit=80):
        events = []
        for _ in range(limit):
            event = json.loads(ws.receive_text())
            events.append(event)
            if event["type"] == stop_type:
                break
        return events

    def test_sequence_prod_complete(self, monkeypatch, caplog):
        import numpy as np

        import src.realtime.routes as rt_routes
        from src.realtime import direct_mode, vad as vad_module
        from src.realtime.routes import realtime_router

        transcripts = [
            ("question un", 0.99),
            ("question deux", 0.99),
        ]
        scenarios = [
            [self._content("Première réponse."), self._done()],
            [self._content("Deuxième réponse."), self._done()],
        ]

        pcm = np.zeros(4800, dtype="<i2").tobytes()

        class ScriptedVAD:
            def __init__(self, **kwargs):
                # 3 segments : tour 1, tour 2, survie finale.
                self.script = []
                for _ in range(3):
                    self.script.append(
                        vad_module.VadTurnEvent(vad_module.VAD_SPEECH_STARTED))
                    self.script.append(
                        vad_module.VadTurnEvent(vad_module.VAD_SPEECH_STOPPED, pcm))

            def push(self, _pcm):
                pass

            def process(self):
                return [self.script.pop(0)] if self.script else []

            def force_stop(self):
                return None

            def reset(self):
                pass

        async def fake_transcribe(_pcm24, _manager, language=None):
            return transcripts.pop(0)

        async def fake_synth(text, model_manager, voice=None, language="fr",
                             speed=1.0):
            return b"\x00" * 4800

        remaining = list(scenarios)

        class _FakeLLM:
            def __init__(self, config):
                pass

            async def stream_chat(self, messages):
                scenario = remaining.pop(0) if remaining else []
                for chunk in scenario:
                    yield chunk

        cfg = RealtimeConfig(mode="direct", split_min_chars=5,
                             protocol_debug=True, echo_guard_ms=0)
        monkeypatch.setattr(rt_routes, "realtime_config", cfg)
        monkeypatch.setattr(direct_mode, "realtime_config", cfg)
        monkeypatch.setattr(rt_routes, "SileroRealtimeVAD",
                            lambda **kwargs: ScriptedVAD())
        monkeypatch.setattr(rt_routes, "transcribe_pcm16_24k_with_confidence",
                            fake_transcribe)
        monkeypatch.setattr(direct_mode, "StrataLLMClient", _FakeLLM)
        monkeypatch.setattr(direct_mode, "synthesize_text_pcm16", fake_synth)

        app = FastAPI()
        app.include_router(realtime_router)
        app.state.model_manager = MagicMock()

        original_key = stt_config.api_key
        stt_config.api_key = "prod-seq-key"
        caplog.set_level(logging.INFO, logger="src.realtime.routes")
        try:
            with TestClient(app) as client:
                with client.websocket_connect(
                    "/v1/realtime?model=stt-realtime",
                    headers={"Authorization": "Bearer prod-seq-key"},
                ) as ws:
                    json.loads(ws.receive_text())  # session.created

                    # --- Tour 1 : cycle de vie complet avec audio.
                    ws.send_text(json.dumps(
                        {"type": "input_audio_buffer.append", "audio": "AAA="}))
                    assert json.loads(ws.receive_text())["type"] == \
                        "input_audio_buffer.speech_started"
                    ws.send_text(json.dumps(
                        {"type": "input_audio_buffer.append", "audio": "AAA="}))
                    turn1 = self._read_until(ws, "response.done")
                    turn1_types = [e["type"] for e in turn1]
                    assert turn1_types[0] == "input_audio_buffer.speech_stopped"
                    assert "response.output_audio.delta" in turn1_types
                    assert turn1[-1]["response"]["status"] == "completed"
                    resp1 = next(e["response"]["id"] for e in turn1
                                 if e["type"] == "response.created")

                    # --- Snapshots de contexte (bridge.context du client).
                    ws.send_text(json.dumps(
                        {"type": "conversation.item.delete",
                         "item_id": "chat_context_1"}))
                    ws.send_text(json.dumps({
                        "type": "conversation.item.create",
                        "item": {
                            "id": "chat_context_2", "type": "message",
                            "role": "system",
                            "content": [{"type": "input_text",
                                         "text": "snapshot contexte"}],
                        },
                    }))
                    # Ces événements ne produisent AUCUN événement serveur.

                    # --- response.create intermédiaire (prod 15:11:13) :
                    # ignoré proprement — le tour VAD a déjà l'input.
                    ws.send_text(json.dumps({
                        "type": "response.create",
                        "response": {"metadata": {"input_item_id": "item_inconnu"}},
                    }))

                    # --- Tour 2 : même séquence complète, ids neufs.
                    ws.send_text(json.dumps(
                        {"type": "input_audio_buffer.append", "audio": "AAA="}))
                    assert json.loads(ws.receive_text())["type"] == \
                        "input_audio_buffer.speech_started"
                    ws.send_text(json.dumps(
                        {"type": "input_audio_buffer.append", "audio": "AAA="}))
                    turn2 = self._read_until(ws, "response.done")
                    turn2_types = [e["type"] for e in turn2]
                    assert "response.output_audio.delta" in turn2_types
                    assert turn2[-1]["response"]["status"] == "completed"
                    resp2 = next(e["response"]["id"] for e in turn2
                                 if e["type"] == "response.created")
                    assert resp1 != resp2

                    # Le response.create intermédiaire n'a déclenché AUCUN
                    # second tour : pas de response.created entre les deux.
                    assert len([t for t in turn1_types + turn2_types
                                if t == "response.created"]) == 2

                    # --- response.cancel post-response.done (prod 15:11:23).
                    ws.send_text(json.dumps({
                        "type": "response.cancel", "response_id": resp2,
                    }))

                    # --- Session toujours vivante : parole détectée.
                    ws.send_text(json.dumps({
                        "type": "response.create",
                        "response": {},
                    }))
                    ws.send_text(json.dumps(
                        {"type": "input_audio_buffer.append", "audio": "AAA="}))
                    started = json.loads(ws.receive_text())
                    assert started["type"] == "input_audio_buffer.speech_started"

                    # Le cancel post-completion est journalisé « déjà terminée »
                    # (jamais « interrompu »).
                    logs = [r.message for r in caplog.records]
                    assert any("déjà terminée" in m for m in logs)
                    assert not any("audio du tour interrompu" in m for m in logs)
        finally:
            stt_config.api_key = original_key


# ---------------------------------------------------------------------------
# 7. Correctifs V2 portés au chemin V1 pipeline (bascule OWUI relay)
# ---------------------------------------------------------------------------

class TestPipelineV1Parity:
    """Les correctifs « tour 2+ muet » (3104f52 / ded7890 / 2fe5e17) doivent
    aussi s'appliquer au chemin pipeline (relay OWUI), pas seulement au mode
    direct : response.done systématique, completed_response_ids, garde
    anti-écho armée après le relais et après la synthèse du résultat."""

    @staticmethod
    def _tool_result_event(call_id="call_1", answer="Paris.", status="completed"):
        """``conversation.item.create`` au format Bridge OWUI (bridge.result)."""
        return protocol.RealtimeEvent(protocol.EV_CONVERSATION_ITEM_CREATE, {
            "item": {
                "type": "function_call_output",
                "call_id": call_id,
                "output": json.dumps({"status": status, "answer": answer}),
            },
        })

    @pytest.mark.asyncio
    async def test_dispatch_turn_pipeline_arme_garde(self, monkeypatch):
        """Après relais tool call, la garde anti-écho est armée (fenêtre fixe)."""
        monkeypatch.setattr(realtime_config, "mode", "pipeline")
        monkeypatch.setattr(realtime_config, "echo_guard_ms", 500)
        ws = FakeWS()
        session_state = {"rt_session": FakeRT(), "pending_audio": b""}

        async def fake_relay(websocket, state, transcript):
            state["pending_tool_call"] = {"call_id": "call_1", "watchdog": None}

        monkeypatch.setattr(
            "src.realtime.tools_relay.relay_transcript_to_owui", fake_relay)

        await routes_module._dispatch_turn(ws, session_state, "salut", "VAD")

        assert session_state.get("echo_mute_until", 0) > time.monotonic()
        assert session_state["pending_tool_call"]["call_id"] == "call_1"

    @pytest.mark.asyncio
    async def test_resultat_pipeline_done_systematique_et_ids(self, monkeypatch):
        """Résultat OWUI prononcé → cycle de vie COMPLET (parity direct) +
        response.done enrichi + id marqué complété + garde anti-écho armée."""
        monkeypatch.setattr(realtime_config, "mode", "pipeline")
        monkeypatch.setattr(realtime_config, "echo_guard_ms", 200)
        ws = FakeWS()
        rt = FakeRT(RealtimeState.SPEAKING)
        session_state = {
            "rt_session": rt,
            "pending_tool_call": {"call_id": "call_1", "watchdog": None},
            "pending_audio": b"",
        }

        # Synthèse mockée : un seul chunk PCM par phrase.
        async def fake_speak(send_text, text, model_manager, item_id,
                             response_id, voice=None, language="fr"):
            await send_text(json.dumps({
                "type": "response.output_audio.delta", "delta": "AAAA",
                "item_id": item_id, "response_id": response_id,
            }))
            return 1

        monkeypatch.setattr(routes_module, "speak_text_over_ws", fake_speak)

        await routes_module._handle_conversation_item_create(
            ws, session_state, self._tool_result_event())

        types = ws.types()
        # Cycle de vie complet dans l'ordre (bug 2 : parity chemin direct).
        assert types[0] == "response.created"
        assert ws.sent[0]["response"]["metadata"] == {"call_id": "call_1"}
        assert types[1] == "response.output_item.added"
        assert types[2] == "response.content_part.added"
        assert "response.output_audio.delta" in types
        assert types[-3:] == [
            "response.content_part.done",
            "response.output_item.done",
            "response.done",
        ]
        # response.done systématiquement émis (terminal) et enrichi.
        done = ws.sent[-1]
        assert done["response"]["status"] == "completed"
        assert done["response"]["output"][0]["content"][0]["transcript"] == "Paris."
        # Le response_id de la réponse est marqué complété (cancel post-done ignoré).
        resp_id = done["response"]["id"]
        assert resp_id in session_state["completed_response_ids"]
        # L'attente du tool call est consommée (watchdog annulé).
        assert session_state["pending_tool_call"] is None
        # Garde anti-écho armée en fin de synthèse.
        assert session_state.get("echo_mute_until", 0) > time.monotonic()
        assert "tool_result" in rt.calls
        assert "turn_complete" in rt.calls

    @pytest.mark.asyncio
    async def test_resultat_pipeline_synthese_vide_clos_quand_meme(self, monkeypatch):
        """Texte OWUI sans phrase exploitable (spoken=0) → response.done émis
        quand même (sinon client bloqué — session sourde)."""
        monkeypatch.setattr(realtime_config, "mode", "pipeline")
        monkeypatch.setattr(realtime_config, "echo_guard_ms", 0)
        ws = FakeWS()
        session_state = {
            "rt_session": FakeRT(RealtimeState.SPEAKING),
            "pending_tool_call": {"call_id": "call_1", "watchdog": None},
        }

        async def fake_speak(send_text, text, model_manager, item_id,
                             response_id, voice=None, language="fr"):
            return 0  # aucune phrase synthétisée

        monkeypatch.setattr(routes_module, "speak_text_over_ws", fake_speak)

        await routes_module._handle_conversation_item_create(
            ws, session_state, self._tool_result_event(answer="…"))

        types = ws.types()
        assert "response.done" in types

    @pytest.mark.asyncio
    async def test_resultat_pipeline_echec_tts_response_done_failed(self, monkeypatch):
        """Échec XTTS sur le résultat OWUI → error + response.done status=failed
        (le Bridge ne relaie PAS error : sans terminal, session sourde)."""
        monkeypatch.setattr(realtime_config, "mode", "pipeline")
        monkeypatch.setattr(realtime_config, "echo_guard_ms", 0)
        ws = FakeWS()
        session_state = {
            "rt_session": FakeRT(RealtimeState.SPEAKING),
            "pending_tool_call": {"call_id": "call_1", "watchdog": None},
        }

        async def broken_speak(*args, **kwargs):
            raise RuntimeError("XTTS KO")

        monkeypatch.setattr(routes_module, "speak_text_over_ws", broken_speak)

        await routes_module._handle_conversation_item_create(
            ws, session_state, self._tool_result_event(answer="Bonjour."))

        types = ws.types()
        assert "error" in types
        assert "response.done" in types
        done = next(e for e in ws.sent if e["type"] == "response.done")
        assert done["response"]["status"] == "failed"

    @pytest.mark.asyncio
    async def test_snapshot_pendant_attente_tool_call_stocké(self, monkeypatch):
        """Bug 1 (prod) : snapshot de contexte OWUI (chat_context_N) reçu
        PENDANT l'attente du tool call → stocké silencieusement, JAMAIS
        synthétisé (l'ancien drapeau pending_tool_result le consommait)."""
        monkeypatch.setattr(realtime_config, "mode", "pipeline")
        monkeypatch.setattr(realtime_config, "echo_guard_ms", 0)
        ws = FakeWS()
        rt = FakeRT(RealtimeState.GENERATING)
        session_state = {
            "rt_session": rt,
            "pending_tool_call": {"call_id": "call_1", "watchdog": None},
        }

        async def fail_speak(*args, **kwargs):
            raise AssertionError("Un snapshot ne doit JAMAIS être synthétisé")

        monkeypatch.setattr(routes_module, "speak_text_over_ws", fail_speak)

        snapshot = protocol.RealtimeEvent(protocol.EV_CONVERSATION_ITEM_CREATE, {
            "item": {
                "id": "chat_context_2", "type": "message", "role": "system",
                "content": [{"type": "input_text",
                             "text": "Current chat snapshot (replaces the previous snapshot)."}],
            },
        })
        await routes_module._handle_conversation_item_create(ws, session_state, snapshot)

        # Aucun événement émis, aucune synthèse, tool call toujours en attente.
        assert ws.sent == []
        assert session_state["pending_tool_call"]["call_id"] == "call_1"
        assert "Current chat snapshot" in session_state["chat_context_snapshot"]
        assert "tool_result" not in rt.calls

    @pytest.mark.asyncio
    async def test_tool_result_call_id_inconnu_ignoré(self, monkeypatch):
        """Un function_call_output dont le call_id ne correspond pas au tool
        call en attente (résultat périmé) est ignoré — pas de synthèse."""
        monkeypatch.setattr(realtime_config, "mode", "pipeline")
        ws = FakeWS()
        session_state = {
            "rt_session": FakeRT(RealtimeState.GENERATING),
            "pending_tool_call": {"call_id": "call_1", "watchdog": None},
        }

        async def fail_speak(*args, **kwargs):
            raise AssertionError("Un résultat au call_id inconnu ne doit pas être prononcé")

        monkeypatch.setattr(routes_module, "speak_text_over_ws", fail_speak)

        await routes_module._handle_conversation_item_create(
            ws, session_state, self._tool_result_event(call_id="call_AUTRE"))

        assert ws.sent == []
        assert session_state["pending_tool_call"]["call_id"] == "call_1"

    @pytest.mark.asyncio
    async def test_tool_result_status_failed_sans_synthese(self, monkeypatch):
        """Résultat OWUI status=failed (chat en échec) : rien à prononcer,
        tour clos proprement (retour à l'écoute)."""
        monkeypatch.setattr(realtime_config, "mode", "pipeline")
        ws = FakeWS()
        rt = FakeRT(RealtimeState.GENERATING)
        session_state = {
            "rt_session": rt,
            "pending_tool_call": {"call_id": "call_1", "watchdog": None},
        }

        async def fail_speak(*args, **kwargs):
            raise AssertionError("Un résultat failed ne doit pas être synthétisé")

        monkeypatch.setattr(routes_module, "speak_text_over_ws", fail_speak)

        await routes_module._handle_conversation_item_create(
            ws, session_state,
            self._tool_result_event(status="failed", answer=""))

        assert ws.sent == []
        assert session_state["pending_tool_call"] is None
        assert "generation_abandoned" in rt.calls

    @pytest.mark.asyncio
    async def test_cancel_post_done_pipeline_ignoré(self):
        """Un response.cancel ciblant une réponse V1 déjà complétée (marquée
        dans completed_response_ids) n'est jamais « interrompu »."""
        ws = FakeWS()
        session_state = {
            "rt_session": FakeRT(),
            "completed_response_ids": {"resp_v1_finie"},
        }

        await routes_module._handle_client_event(
            ws, session_state,
            protocol.RealtimeEvent(protocol.EV_RESPONSE_CANCEL,
                                   {"response_id": "resp_v1_finie"}))

        assert "cancelled_response_ids" not in session_state
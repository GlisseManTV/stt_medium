"""Tests du mode direct V2 (src/realtime/ : splitter, context, llm_client,
tools, direct_mode).

Couvre :
- SentenceSplitter : découpage incrémental, min/max chars, abréviations,
  décimaux, flush final ;
- BoundedHistory : budget de tokens FIGÉ (contrainte Strata), fenêtre
  glissante, préservation du system prompt ;
- StrataLLMClient : signature de requête constante, parsing SSE (content,
  filtrage reasoning, accumulation tool_calls, done) ;
- tools.execute_tool : web_search (provider mocké), timeout, troncature,
  outil inconnu ;
- direct_mode.run_direct_turn : tour bout-en-bout avec LLM et TTS mockés,
  aller-retour tool call (flush « je regarde » + réinjection + relance).
"""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.realtime import protocol
from src.realtime.config import RealtimeConfig
from src.realtime.context import BoundedHistory, estimate_tokens, message_tokens
from src.realtime.llm_client import LLMChunk, StrataLLMClient, StrataLLMError
from src.realtime.splitter import SentenceSplitter


# ---------------------------------------------------------------------------
# Aides
# ---------------------------------------------------------------------------

def _make_config(**overrides) -> RealtimeConfig:
    """RealtimeConfig de test (tous les champs sont des kwargs)."""
    defaults = dict(
        enabled=True,
        mode="direct",
        llm_url="http://strata.test/v1",
        llm_api_key="sk-test",
        llm_model="qwen4",
        llm_max_tokens=512,
        llm_temperature=0.7,
        history_max_tokens=2000,
        tools_enabled=False,
        split_min_chars=60,
        split_max_chars=240,
        tool_timeout_s=5,
        tool_max_result_chars=2000,
    )
    defaults.update(overrides)
    return RealtimeConfig(**defaults)


class FakeWebSocket:
    """Faux WebSocket capturant les événements envoyés."""

    def __init__(self, model_manager=None):
        self.sent = []
        self.app = SimpleNamespace(
            state=SimpleNamespace(model_manager=model_manager or MagicMock())
        )

    async def send_text(self, text):
        self.sent.append(json.loads(text))

    def types(self):
        return [event["type"] for event in self.sent]


# ---------------------------------------------------------------------------
# SentenceSplitter
# ---------------------------------------------------------------------------

class TestSentenceSplitter:

    def test_coupe_sur_ponctuation_apres_min_chars(self):
        splitter = SentenceSplitter(min_chars=10, max_chars=240)
        assert splitter.feed("Bonjour ça va") == []
        sentences = splitter.feed(" bien et toi ? Merci de demander.")
        # La 1re phrase coupe au "?" (au-delà de min_chars=10).
        assert any(s.startswith("Bonjour ça va bien et toi ?") for s in sentences)

    def test_pas_de_coupe_avant_min_chars(self):
        splitter = SentenceSplitter(min_chars=60, max_chars=240)
        assert splitter.feed("Oui. Non. Peut-être.") == []
        # Tout part au flush (3 phrases courtes).
        assert len(splitter.flush()) == 3

    def test_flush_final_emet_le_reste(self):
        splitter = SentenceSplitter(min_chars=60)
        splitter.feed("Dernière phrase sans point")
        assert splitter.flush() == ["Dernière phrase sans point"]
        assert splitter.flush() == []

    def test_abreviations_non_coupees(self):
        splitter = SentenceSplitter(min_chars=5, max_chars=240)
        sentences = splitter.feed("etc. et M. Truc etc. la suite est ici.")
        # "etc. " et "M. " ne doivent pas couper : une seule phrase émise.
        assert len(sentences) == 1
        assert sentences[0].startswith("etc. et M. Truc")

    def test_decimal_non_coupe(self):
        splitter = SentenceSplitter(min_chars=5, max_chars=240)
        sentences = splitter.feed("La valeur est 1.5 environ, pas une fin.")
        assert not any(s.rstrip().endswith("1") for s in sentences)

    def test_plafond_max_chars_coupe_aux_espaces(self):
        splitter = SentenceSplitter(min_chars=10, max_chars=50)
        long_text = "mot " * 40  # 200 caractères sans ponctuation
        sentences = splitter.feed(long_text)
        assert sentences, "le plafond doit découper"
        assert all(len(s) <= 50 for s in sentences)
        # Le reste stay dans le buffer (une seule coupe par feed).
        assert splitter.pending

    def test_reset_vid_le_buffer(self):
        splitter = SentenceSplitter(min_chars=60)
        splitter.feed("text en attente")
        splitter.reset()
        assert splitter.pending == ""
        assert splitter.flush() == []


# ---------------------------------------------------------------------------
# BoundedHistory (contrainte Strata)
# ---------------------------------------------------------------------------

class TestBoundedHistory:

    def test_budget_jamais_depassé(self):
        history = BoundedHistory(max_tokens=200)
        history.add_system("Tu es un assistant vocal.")
        for i in range(50):
            history.add_user(f"Message numéro {i} " + "x" * 100)
            history.add_assistant("Réponse " + "y" * 100)
        messages = history.build()
        total = sum(message_tokens(m) for m in messages)
        assert total <= 200

    def test_system_prompt_toujours_présent(self):
        history = BoundedHistory(max_tokens=100)
        history.add_system("System prompt.")
        for i in range(30):
            history.add_user("x" * 200)
        messages = history.build()
        assert messages[0]["role"] == "system"

    def test_fenêtre_glissante_garde_les_récents(self):
        history = BoundedHistory(max_tokens=300)
        history.add_system("S")
        history.add_user("premier message ancien")
        history.add_user("dernier message récent")
        messages = history.build()
        contents = [m.get("content", "") for m in messages]
        # Le message récent est conservé ; l'ancien peut sauter si budget serré.
        assert any("récent" in c for c in contents)

    def test_tool_result_inclus(self):
        history = BoundedHistory(max_tokens=500)
        history.add_system("S")
        history.add_user("Q")
        history.add_assistant("", tool_calls=[{
            "id": "call_1", "type": "function",
            "function": {"name": "web_search", "arguments": "{}"},
        }])
        history.add_tool_result("call_1", "Résultat de recherche.")
        messages = history.build()
        roles = [m["role"] for m in messages]
        assert roles == ["system", "user", "assistant", "tool"]

    def test_estimate_tokens(self):
        assert estimate_tokens("") == 0
        assert estimate_tokens("abcd") == 1
        assert estimate_tokens("x" * 400) == 100


# ---------------------------------------------------------------------------
# StrataLLMClient
# ---------------------------------------------------------------------------

class _FakeStreamResponse:
    """Réponse httpx factice : status 200 + lignes SSE."""

    def __init__(self, lines, status_code=200):
        self._lines = lines
        self.status_code = status_code

    async def aiter_lines(self):
        for line in self._lines:
            yield line

    async def aread(self):
        return b""

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False


class _FakeHTTP:
    def __init__(self, lines, status_code=200):
        self._lines = lines
        self._status = status_code
        self.requests = []

    def stream(self, method, url, **kwargs):
        self.requests.append((method, url, kwargs))
        return _FakeStreamResponse(self._lines, self._status)


def _sse(content=None, reasoning=None, tool_call=None, finish=None):
    """Construit une ligne SSE OpenAI factice."""
    delta = {}
    if content is not None:
        delta["content"] = content
    if reasoning is not None:
        delta["reasoning_content"] = reasoning
    if tool_call is not None:
        delta["tool_calls"] = [tool_call]
    choice = {"delta": delta}
    if finish is not None:
        choice["finish_reason"] = finish
    return "data: " + json.dumps({"choices": [choice]})


class TestStrataLLMClient:

    @pytest.mark.asyncio
    async def test_signature_requête_constante(self):
        """max_tokens/temperature figés ; tools absent si disabled."""
        config = _make_config(tools_enabled=False)
        client = StrataLLMClient(config)
        body1 = client.build_request_body([{"role": "user", "content": "a"}])
        body2 = client.build_request_body([{"role": "user", "content": "b"}])
        assert body1["max_tokens"] == body2["max_tokens"] == 512
        assert body1["temperature"] == body2["temperature"] == 0.7
        assert "tools" not in body1
        assert body1["stream"] is True

    @pytest.mark.asyncio
    async def test_tools_présents_si_activés(self, monkeypatch):
        # get_tool_definitions lit le singleton tools.realtime_config.
        from src.realtime import tools
        monkeypatch.setattr(tools.realtime_config, "tools_enabled", True)
        config = _make_config(tools_enabled=True)
        client = StrataLLMClient(config)
        body = client.build_request_body([])
        assert body["tools"][0]["function"]["name"] == "web_search"
        assert body["tool_choice"] == "auto"

    @pytest.mark.asyncio
    async def test_extra_body_fusé(self):
        config = _make_config(llm_extra_body={
            "chat_template_kwargs": {"enable_thinking": False}})
        client = StrataLLMClient(config)
        body = client.build_request_body([])
        assert body["chat_template_kwargs"] == {"enable_thinking": False}

    @pytest.mark.asyncio
    async def test_parsing_sse_content_et_reasoning_filtré(self):
        lines = [
            _sse(reasoning="Je réfléchis..."),
            _sse(content="Bonjour "),
            _sse(content="le monde !"),
            "data: [DONE]",
        ]
        client = StrataLLMClient(_make_config(), http_client=_FakeHTTP(lines))
        chunks = [c async for c in client.stream_chat([{"role": "user", "content": "hi"}])]
        texts = "".join(c.text for c in chunks if c.kind == "content")
        assert texts == "Bonjour le monde !"
        # Aucun chunk reasoning émis.
        assert all(c.kind != "reasoning" for c in chunks)
        assert chunks[-1].kind == "done"

    @pytest.mark.asyncio
    async def test_parsing_sse_tool_calls_accumulation(self):
        lines = [
            _sse(tool_call={"index": 0, "id": "call_1",
                            "function": {"name": "web_search", "arguments": ""}}),
            _sse(tool_call={"index": 0, "function": {"arguments": '{"que'}}),
            _sse(tool_call={"index": 0, "function": {"arguments": 'ry":"météo"}'}}),
            _sse(finish="tool_calls"),
        ]
        client = StrataLLMClient(_make_config(tools_enabled=True),
                                 http_client=_FakeHTTP(lines))
        chunks = [c async for c in client.stream_chat([])]
        done = chunks[-1]
        assert done.kind == "done"
        assert done.finish_reason == "tool_calls"
        tc = done.tool_calls[0]
        assert tc.id == "call_1"
        assert tc.name == "web_search"
        assert json.loads(tc.arguments) == {"query": "météo"}

    @pytest.mark.asyncio
    async def test_erreur_http(self):
        client = StrataLLMClient(_make_config(),
                                 http_client=_FakeHTTP([], status_code=500))
        with pytest.raises(StrataLLMError):
            [c async for c in client.stream_chat([])]

    @pytest.mark.asyncio
    async def test_url_manquante(self):
        config = _make_config(llm_url="")
        client = StrataLLMClient(config)
        with pytest.raises(StrataLLMError):
            [c async for c in client.stream_chat([])]


# ---------------------------------------------------------------------------
# tools.execute_tool
# ---------------------------------------------------------------------------

class TestTools:

    @pytest.mark.asyncio
    async def test_web_search_provider_mocké(self, monkeypatch):
        from src.realtime import tools

        async def fake_search(query):
            return "1. Résultat Un\n   https://a.test\n   Contenu A"

        monkeypatch.setattr(tools, "_web_search", fake_search)
        result = await tools.execute_tool("web_search", '{"query": "météo"}')
        assert "Résultat Un" in result

    @pytest.mark.asyncio
    async def test_query_manquante(self):
        from src.realtime import tools
        result = await tools.execute_tool("web_search", "{}")
        assert "Erreur" in result

    @pytest.mark.asyncio
    async def test_timeout_retourne_erreur(self, monkeypatch):
        from src.realtime import tools

        async def slow_search(query):
            await asyncio.sleep(10)
            return "jamais"

        monkeypatch.setattr(tools, "_web_search", slow_search)
        monkeypatch.setattr(tools.realtime_config, "tool_timeout_s", 0.1)
        result = await tools.execute_tool("web_search", '{"query": "x"}')
        assert "expiré" in result

    @pytest.mark.asyncio
    async def test_troncature_résultat(self, monkeypatch):
        from src.realtime import tools

        async def big_search(query):
            return "z" * 5000

        monkeypatch.setattr(tools, "_web_search", big_search)
        monkeypatch.setattr(tools.realtime_config, "tool_max_result_chars", 100)
        result = await tools.execute_tool("web_search", '{"query": "x"}')
        assert len(result) <= 120
        assert result.endswith("[...tronqué]")

    @pytest.mark.asyncio
    async def test_outil_inconnu(self):
        from src.realtime import tools
        with pytest.raises(tools.ToolError):
            await tools.execute_tool("outil_inexistant", "{}")

    def test_definitions_figées(self, monkeypatch):
        from src.realtime import tools
        monkeypatch.setattr(tools.realtime_config, "tools_enabled", False)
        assert tools.get_tool_definitions() == []
        monkeypatch.setattr(tools.realtime_config, "tools_enabled", True)
        defs = tools.get_tool_definitions()
        assert defs[0]["function"]["name"] == "web_search"


# ---------------------------------------------------------------------------
# direct_mode.run_direct_turn (bout-en-bout mocké)
# ---------------------------------------------------------------------------

class _FakeLLMClient:
    """Remplace StrataLLMClient : streame des scénarios prédéfinis."""

    scenarios = []

    def __init__(self, config):
        self.calls = []

    async def stream_chat(self, messages):
        self.calls.append(messages)
        scenario = self.scenarios.pop(0) if self.scenarios else []
        for chunk in scenario:
            yield chunk


def _content_chunk(text):
    return LLMChunk(kind="content", text=text)


def _done_chunk(finish="stop"):
    return LLMChunk(kind="done", finish_reason=finish)


@pytest.fixture
def fake_llm(monkeypatch):
    """Installe _FakeLLMClient à la place de StrataLLMClient dans direct_mode.

    La liste de scénarios est partagée par référence (closure) : le test
    remplit ``fake_llm.scenarios`` AVANT l'appel, le factory la consomme.
    """
    from src.realtime import direct_mode

    scenarios: list = []
    instances = []

    class _ScopedFakeLLM(_FakeLLMClient):
        async def stream_chat(self, messages):
            self.calls.append(messages)
            scenario = scenarios.pop(0) if scenarios else []
            for chunk in scenario:
                yield chunk

    def factory(config):
        client = _ScopedFakeLLM(config)
        instances.append(client)
        return client

    monkeypatch.setattr(direct_mode, "StrataLLMClient", factory)
    return SimpleNamespace(scenarios=scenarios, instances=instances)


@pytest.fixture
def fake_tts(monkeypatch):
    """Mock la synthèse XTTS : PCM factice (100 ms de silence 24 kHz)."""
    from src.realtime import direct_mode

    pcm = b"\x00\x00" * 2400  # 100 ms @ 24 kHz mono 16 bits
    calls = []

    async def fake_synthesize(text, model_manager, voice=None, language="fr",
                              speed=1.0):
        calls.append(text)
        return pcm

    monkeypatch.setattr(direct_mode, "synthesize_text_pcm16", fake_synthesize)
    return calls


@pytest.fixture
def direct_config(monkeypatch):
    """Force la config singleton du module direct_mode en mode direct."""
    from src.realtime import config as config_module

    cfg = _make_config()
    monkeypatch.setattr(config_module, "realtime_config", cfg)
    # direct_mode et tools importent le singleton : on le remplace aussi chez EUX.
    from src.realtime import direct_mode, tools
    monkeypatch.setattr(direct_mode, "realtime_config", cfg)
    monkeypatch.setattr(tools, "realtime_config", cfg)
    return cfg


class TestDirectModeTurn:

    @pytest.mark.asyncio
    async def test_tour_simple_streamé(self, fake_llm, fake_tts, direct_config):
        from src.realtime import direct_mode

        # Réponse en 2 phrases (min_chars=10 pour tester le streaming).
        direct_config.split_min_chars = 10
        fake_llm.scenarios[:] = [[
            _content_chunk("Bonjour, comment ça va ? "),
            _content_chunk("Tout bien ici, merci !"),
            _done_chunk(),
        ]]

        ws = FakeWebSocket()
        session_state = {}
        await direct_mode.run_direct_turn(ws, session_state, "Salut ça va ?")

        types = ws.types()
        assert "response.created" in types
        assert "response.output_audio_transcript.delta" in types
        assert "response.output_audio.delta" in types
        assert types[-1] == "response.done"

        # Les 2 phrases ont été synthétisées (TTS mocké).
        assert len(fake_tts) == 2

        # Historique : user + assistant ajoutés.
        history = session_state["llm_history"]
        roles = [m["role"] for m in history._messages]
        assert roles == ["user", "assistant"]

    @pytest.mark.asyncio
    async def test_evenements_audio_noms_canoniques_owui(self, fake_llm, fake_tts,
                                                         direct_config):
        """Bug prod : OWUI (Bridge >= 0.12) ignore les anciens noms beta.

        Le client OWUI ne traite QUE les noms canoniques OpenAI
        ``response.output_audio.delta`` / ``response.output_audio_transcript.*``
        (src/lib/utils/realtime.ts). Un tour complet doit les émettre avec une
        charge utile valide — et jamais les anciens noms beta
        ``response.audio.*`` (silencieusement ignorés côté client).
        """
        import base64

        from src.realtime import direct_mode

        direct_config.split_min_chars = 5
        fake_llm.scenarios[:] = [[
            _content_chunk("Salut ! Ça va très bien."),
            _done_chunk(),
        ]]

        ws = FakeWebSocket()
        session_state = {}
        await direct_mode.run_direct_turn(ws, session_state, "Salut, ça va ?")

        types = ws.types()
        assert protocol.EV_AUDIO_DELTA in types
        assert protocol.EV_AUDIO_TRANSCRIPT_DELTA in types
        # Anciens noms beta : ne doivent PLUS être émis.
        assert "response.audio.delta" not in types
        assert "response.audio_transcript.delta" not in types
        assert "response.audio.done" not in types
        assert "response.audio_transcript.done" not in types

        # Chunks audio : base64 valide, PCM 16 bits aligné, ids présents.
        audio_events = [e for e in ws.sent if e["type"] == protocol.EV_AUDIO_DELTA]
        assert audio_events, "au moins un chunk audio attendu"
        for event in audio_events:
            pcm = base64.b64decode(event["delta"], validate=True)
            assert pcm and len(pcm) % 2 == 0
            assert event["response_id"] and event["item_id"]
            assert event["content_index"] == 0
            assert event["output_index"] == 0

        # Transcript : la concaténation des deltas reconstitue la phrase.
        transcript_events = [e for e in ws.sent
                             if e["type"] == protocol.EV_AUDIO_TRANSCRIPT_DELTA]
        texte = "".join(e["delta"] for e in transcript_events)
        assert "Salut" in texte and "bien." in texte

        # Accusés de fin canoniques puis response.done en dernier.
        assert protocol.EV_AUDIO_TRANSCRIPT_DONE in types
        assert protocol.EV_AUDIO_DONE in types
        assert types[-1] == "response.done"

    @pytest.mark.asyncio
    async def test_tour_avec_tool_call(self, fake_llm, fake_tts, direct_config,
                                       monkeypatch):
        from src.realtime import direct_mode, tools

        direct_config.split_min_chars = 5
        direct_config.tools_enabled = True

        # Scénario 1 : "Je regarde" + tool call web_search.
        tool_chunk = LLMChunk(
            kind="tool_calls",
            tool_calls={0: SimpleNamespace(
                id="call_1", name="web_search",
                arguments='{"query": "météo paris"}',
                as_openai_tool_call=lambda: {
                    "id": "call_1", "type": "function",
                    "function": {"name": "web_search",
                                 "arguments": '{"query": "météo paris"}'},
                },
            )},
        )
        # Scénario 2 : réponse finale après le résultat de l'outil.
        fake_llm.scenarios[:] = [
            [
                _content_chunk("Je regarde."),
                tool_chunk,
                _done_chunk(finish="tool_calls"),
            ],
            [
                _content_chunk("Il fait 15 degrés à Paris."),
                _done_chunk(),
            ],
        ]

        executed = []

        async def fake_execute(name, arguments):
            executed.append((name, arguments))
            return "1. Météo Paris\n   15 degrés"

        monkeypatch.setattr(tools, "execute_tool", fake_execute)
        monkeypatch.setattr(direct_mode.tools, "execute_tool", fake_execute)

        ws = FakeWebSocket()
        session_state = {}
        await direct_mode.run_direct_turn(ws, session_state, "Il fait quel temps à Paris ?")

        # L'outil a été exécuté avec les bons arguments.
        assert executed == [("web_search", '{"query": "météo paris"}')]

        # Le LLM a été appelé 2 fois (2e avec le résultat d'outil).
        assert len(fake_llm.instances[0].calls) == 2
        second_call = fake_llm.instances[0].calls[1]
        assert any(m["role"] == "tool" for m in second_call)

        # Le texte pré-tool ("Je regarde") a été flushé et prononcé.
        assert any("Je regarde" in t for t in fake_tts)
        # Et la réponse finale aussi.
        assert any("15 degrés" in t for t in fake_tts)

        types = ws.types()
        assert types[-1] == "response.done"

    @pytest.mark.asyncio
    async def test_erreur_llm_session_continue(self, fake_llm, fake_tts,
                                               direct_config, monkeypatch):
        from src.realtime import direct_mode
        from src.realtime.llm_client import StrataLLMError

        class BrokenClient:
            def __init__(self, config):
                pass

            async def stream_chat(self, messages):
                raise StrataLLMError("Strata HS")
                yield  # pragma: no cover

        direct_config.split_min_chars = 10
        monkeypatch.setattr(direct_mode, "StrataLLMClient", BrokenClient)

        ws = FakeWebSocket()
        session_state = {}
        await direct_mode.run_direct_turn(ws, session_state, "Question")

        assert "error" in ws.types()
        # Bug prod « session sourde » : response.created avait déjà été émis —
        # sans response.done terminal, le client OWUI reste bloqué (activeResponse
        # / responseRequested jamais libérés → flush() gelé → plus aucune
        # réponse demandée). Le Bridge OWUI ne relaissant PAS les ``error`` au
        # client, le cycle de vie DOIT se clore sur response.done status=failed.
        assert "response.done" in ws.types()
        done = next(e for e in ws.sent if e["type"] == "response.done")
        assert done["response"]["status"] == "failed"
        # La réponse est marquée close côté serveur (cancel post-failed ignoré).
        assert done["response"]["id"] in session_state["completed_response_ids"]

    @pytest.mark.asyncio
    async def test_history_system_prompt_injecté(self, fake_llm, fake_tts,
                                                 direct_config):
        from src.realtime import direct_mode

        direct_config.split_min_chars = 5
        fake_llm.scenarios[:] = [[_content_chunk("Réponse."), _done_chunk()]]

        ws = FakeWebSocket()
        session_state = {}
        await direct_mode.run_direct_turn(ws, session_state, "Question")

        first_call = fake_llm.instances[0].calls[0]
        assert first_call[0]["role"] == "system"
        assert direct_config.llm_system_prompt[:20] in first_call[0]["content"]


# ---------------------------------------------------------------------------
# Cycle de vie complet des événements (bug prod : 2e tour sans audio côté OWUI)
# ---------------------------------------------------------------------------

class TestDirectModeEventLifecycle:
    """Vérifie la séquence complète d'événements par tour (spec OpenAI Realtime).

    Bug prod : OWUI (Bridge >= 0.12) n'allouait un buffer audio qu'à recevoir
    ``response.output_item.added`` + ``response.content_part.added``. Sans ces
    événements, le 1er tour passait (état frais) mais les suivants étaient
    silencieusement ignorés côté client.
    """

    @pytest.mark.asyncio
    async def test_sequence_cycle_vie_complet_tour_unique(self, fake_llm, fake_tts,
                                                           direct_config):
        """Un tour complet émet la séquence lifecycle dans l'ordre requis."""
        from src.realtime import direct_mode

        direct_config.split_min_chars = 5
        fake_llm.scenarios[:] = [[
            _content_chunk("Bonjour, comment ça va ?"),
            _done_chunk(),
        ]]

        ws = FakeWebSocket()
        session_state = {}
        await direct_mode.run_direct_turn(ws, session_state, "Salut")

        types = ws.types()
        # Séquence attendue (ordre strict des événements de structure) :
        assert types[0] == "response.created"
        assert types[1] == "response.output_item.added"
        assert types[2] == "response.content_part.added"
        # Les deltas sont entre content_part.added et content_part.done
        assert protocol.EV_AUDIO_TRANSCRIPT_DELTA in types
        assert protocol.EV_AUDIO_DELTA in types
        # Fermeture du cycle de vie
        assert protocol.EV_AUDIO_TRANSCRIPT_DONE in types
        assert protocol.EV_AUDIO_DONE in types
        assert "response.content_part.done" in types
        assert "response.output_item.done" in types
        assert types[-1] == "response.done"

        # Ordre exact des événements de structure (hors deltas)
        structure = [t for t in types if t in (
            "response.created",
            "response.output_item.added",
            "response.content_part.added",
            protocol.EV_AUDIO_TRANSCRIPT_DONE,
            protocol.EV_AUDIO_DONE,
            "response.content_part.done",
            "response.output_item.done",
            "response.done",
        )]
        assert structure == [
            "response.created",
            "response.output_item.added",
            "response.content_part.added",
            protocol.EV_AUDIO_TRANSCRIPT_DONE,
            protocol.EV_AUDIO_DONE,
            "response.content_part.done",
            "response.output_item.done",
            "response.done",
        ]

    @pytest.mark.asyncio
    async def test_response_done_inclut_output_array(self, fake_llm, fake_tts,
                                                      direct_config):
        """``response.done`` contient le tableau ``output`` avec le transcript."""
        from src.realtime import direct_mode

        direct_config.split_min_chars = 5
        fake_llm.scenarios[:] = [[
            _content_chunk("Tout va bien merci."),
            _done_chunk(),
        ]]

        ws = FakeWebSocket()
        session_state = {}
        await direct_mode.run_direct_turn(ws, session_state, "Ça va ?")

        done_event = ws.sent[-1]
        assert done_event["type"] == "response.done"
        response = done_event["response"]
        assert response["status"] == "completed"
        assert "output" in response
        output = response["output"]
        assert len(output) == 1
        item = output[0]
        assert item["type"] == "message"
        assert item["role"] == "assistant"
        assert len(item["content"]) == 1
        assert item["content"][0]["type"] == "audio"
        assert "Tout va bien" in item["content"][0]["transcript"]

    @pytest.mark.asyncio
    async def test_tours_successifs_ids_uniques(self, fake_llm, fake_tts,
                                                 direct_config):
        """Chaque tour a des response_id et item_id uniques (pas de réutilisation)."""
        from src.realtime import direct_mode

        direct_config.split_min_chars = 5

        # Tour 1
        fake_llm.scenarios[:] = [[
            _content_chunk("Première réponse."),
            _done_chunk(),
        ]]
        ws = FakeWebSocket()
        session_state = {}
        await direct_mode.run_direct_turn(ws, session_state, "Question 1")

        turn1_events = list(ws.sent)
        turn1_response_ids = {e["response_id"] for e in turn1_events
                              if "response_id" in e}
        turn1_item_ids = {e["item_id"] for e in turn1_events
                          if "item_id" in e}
        # Le response.created contient l'id dans response.id
        turn1_resp_created = turn1_events[0]
        turn1_resp_id = turn1_resp_created["response"]["id"]

        # Tour 2 (même session, même websocket)
        ws2 = FakeWebSocket()
        fake_llm.scenarios[:] = [[
            _content_chunk("Deuxième réponse."),
            _done_chunk(),
        ]]
        await direct_mode.run_direct_turn(ws2, session_state, "Question 2")

        turn2_events = list(ws2.sent)
        turn2_response_ids = {e["response_id"] for e in turn2_events
                              if "response_id" in e}
        turn2_item_ids = {e["item_id"] for e in turn2_events
                          if "item_id" in e}
        turn2_resp_created = turn2_events[0]
        turn2_resp_id = turn2_resp_created["response"]["id"]

        # Les IDs doivent être différents entre les tours
        assert turn1_resp_id != turn2_resp_id
        assert turn1_item_ids.isdisjoint(turn2_item_ids)
        assert turn1_response_ids.isdisjoint(turn2_response_ids)

    @pytest.mark.asyncio
    async def test_tour2_sequence_complete(self, fake_llm, fake_tts, direct_config):
        """Le 2e tour émet exactement la même séquence que le 1er (bug prod fix)."""
        from src.realtime import direct_mode

        direct_config.split_min_chars = 5

        # Tour 1
        fake_llm.scenarios[:] = [[
            _content_chunk("Réponse un."),
            _done_chunk(),
        ]]
        ws1 = FakeWebSocket()
        session_state = {}
        await direct_mode.run_direct_turn(ws1, session_state, "Q1")

        # Tour 2
        fake_llm.scenarios[:] = [[
            _content_chunk("Réponse deux."),
            _done_chunk(),
        ]]
        ws2 = FakeWebSocket()
        await direct_mode.run_direct_turn(ws2, session_state, "Q2")

        # Le 2e tour doit avoir la même structure d'événements
        types2 = ws2.types()
        assert types2[0] == "response.created"
        assert types2[1] == "response.output_item.added"
        assert types2[2] == "response.content_part.added"
        assert protocol.EV_AUDIO_DELTA in types2
        assert "response.content_part.done" in types2
        assert "response.output_item.done" in types2
        assert types2[-1] == "response.done"

        # Le response.done du tour 2 doit avoir un output avec le bon transcript
        done2 = ws2.sent[-1]
        assert done2["response"]["output"][0]["content"][0]["transcript"] == "Réponse deux."

    @pytest.mark.asyncio
    async def test_tour3_sequence_complete(self, fake_llm, fake_tts, direct_config):
        """Le 3e tour (et au-delà) émet aussi la séquence complète."""
        from src.realtime import direct_mode

        direct_config.split_min_chars = 5
        session_state = {}

        for i in range(3):
            fake_llm.scenarios[:] = [[
                _content_chunk(f"Réponse numéro {i + 1}."),
                _done_chunk(),
            ]]
            ws = FakeWebSocket()
            await direct_mode.run_direct_turn(ws, session_state, f"Question {i + 1}")

            types = ws.types()
            assert types[0] == "response.created", f"Tour {i+1}: manquant response.created"
            assert types[1] == "response.output_item.added", f"Tour {i+1}: manquant output_item.added"
            assert types[2] == "response.content_part.added", f"Tour {i+1}: manquant content_part.added"
            assert protocol.EV_AUDIO_DELTA in types, f"Tour {i+1}: manquant audio delta"
            assert "response.content_part.done" in types, f"Tour {i+1}: manquant content_part.done"
            assert "response.output_item.done" in types, f"Tour {i+1}: manquant output_item.done"
            assert types[-1] == "response.done", f"Tour {i+1}: manquant response.done"

    @pytest.mark.asyncio
    async def test_output_item_added_contient_item_message(self, fake_llm, fake_tts,
                                                            direct_config):
        """``response.output_item.added`` contient un item de type message/assistant."""
        from src.realtime import direct_mode

        direct_config.split_min_chars = 5
        fake_llm.scenarios[:] = [[
            _content_chunk("Test."),
            _done_chunk(),
        ]]

        ws = FakeWebSocket()
        session_state = {}
        await direct_mode.run_direct_turn(ws, session_state, "Test")

        # L'événement output_item.added est le 2e émis
        item_added = ws.sent[1]
        assert item_added["type"] == "response.output_item.added"
        assert "item" in item_added
        assert item_added["item"]["type"] == "message"
        assert item_added["item"]["role"] == "assistant"
        assert item_added["item"]["id"] == item_added["item_id"]
        assert item_added["output_index"] == 0

    @pytest.mark.asyncio
    async def test_content_part_added_type_audio(self, fake_llm, fake_tts,
                                                  direct_config):
        """``response.content_part.added`` déclare part type=audio."""
        from src.realtime import direct_mode

        direct_config.split_min_chars = 5
        fake_llm.scenarios[:] = [[
            _content_chunk("Test audio."),
            _done_chunk(),
        ]]

        ws = FakeWebSocket()
        session_state = {}
        await direct_mode.run_direct_turn(ws, session_state, "Test")

        part_added = ws.sent[2]
        assert part_added["type"] == "response.content_part.added"
        assert part_added["part"]["type"] == "audio"
        assert part_added["content_index"] == 0
        assert part_added["output_index"] == 0


# ---------------------------------------------------------------------------
# Interuption client (response.cancel) + mode REALTIME_PROTOCOL_DEBUG
# ---------------------------------------------------------------------------

class TestDirectModeCancel:
    """``response.cancel`` du client OWUI : le tour doit cesser d'émettre.

    Bug prod corrélé : les deltas audio d'une réponse annulée/interrupted
    sont jetés silencieusement par le client (src/lib/utils/realtime.ts:417-418) ;
    un serveur qui continue à émettre désynchronise l'état du player et les
    tours suivants peuvent être marqués « interrupted » à leur naissance.
    """

    @pytest.mark.asyncio
    async def test_reponse_deja_annulee_aucun_audio_emis(self, fake_llm, fake_tts,
                                                         direct_config, monkeypatch):
        from src.realtime import direct_mode, protocol as protocol_module

        direct_config.split_min_chars = 5
        counter = {"n": 0}

        def fake_new_id(prefix):
            counter["n"] += 1
            return f"{prefix}_fixed_{counter['n']}"

        monkeypatch.setattr(protocol_module, "new_id", fake_new_id)
        # item = item_fixed_1, response = resp_fixed_2 (déjà annulée côté client).
        session_state = {"cancelled_response_ids": {"resp_fixed_2"}}
        fake_llm.scenarios[:] = [[
            _content_chunk("Bonjour, comment ça va ?"),
            _done_chunk(),
        ]]

        ws = FakeWebSocket()
        await direct_mode.run_direct_turn(ws, session_state, "Salut")

        types = ws.types()
        # Cycle de vie ouvert puis clos proprement — sans aucun audio/texte.
        assert types[0] == "response.created"
        assert types[-1] == "response.done"
        assert ws.sent[-1]["response"]["status"] == "cancelled"
        assert protocol.EV_AUDIO_DELTA not in types
        assert protocol.EV_AUDIO_TRANSCRIPT_DELTA not in types
        # L'id annulé est retiré de l'état (pas de fuite entre les tours).
        assert "resp_fixed_2" not in session_state["cancelled_response_ids"]

    @pytest.mark.asyncio
    async def test_cancel_milieu_de_tour_arrete_le_streaming(self, fake_llm, fake_tts,
                                                             direct_config, monkeypatch):
        """Cancel posé après la 1re phrase : la 2e ne doit jamais être émise."""
        from src.realtime import direct_mode, protocol as protocol_module

        direct_config.split_min_chars = 5
        counter = {"n": 0}

        def fake_new_id(prefix):
            counter["n"] += 1
            return f"{prefix}_fixed_{counter['n']}"

        monkeypatch.setattr(protocol_module, "new_id", fake_new_id)
        session_state = {"cancelled_response_ids": set()}
        fake_llm.scenarios[:] = [[
            _content_chunk("Première phrase. "),
            _content_chunk("Deuxième phrase jamais entendue."),
            _done_chunk(),
        ]]

        # Cancel déclenché dès que la 1re phrase a été synthétisée.
        ws = FakeWebSocket()

        class _CancelAfterFirstSentence:
            """Synthèse qui marque la réponse annulée après la 1re phrase."""

            async def __call__(self, text, model_manager, voice=None,
                               language="fr", speed=1.0):
                pcm = await original_fake_synthesize(text, model_manager)
                if len(fake_tts) == 1:
                    session_state["cancelled_response_ids"].add("resp_fixed_2")
                return pcm

        async def original_fake_synthesize(text, model_manager, voice=None,
                                           language="fr", speed=1.0):
            fake_tts.append(text)
            return b"\x00\x00" * 2400

        monkeypatch.setattr(direct_mode, "synthesize_text_pcm16",
                            _CancelAfterFirstSentence())
        await direct_mode.run_direct_turn(ws, session_state, "Salut")

        types = ws.types()
        assert types[-1] == "response.done"
        assert ws.sent[-1]["response"]["status"] == "cancelled"
        # Une seule phrase synthétisée : la 2e n'a pas été prononcée.
        assert len(fake_tts) == 1


class TestProtocolDebugMode:
    """``REALTIME_PROTOCOL_DEBUG`` : logs émis/reçus sans base64 complet."""

    @pytest.mark.asyncio
    async def test_debug_loggue_ids_tailles_et_preview_tronquee(self, fake_llm,
                                                                fake_tts,
                                                                direct_config,
                                                                caplog):
        import logging

        from src.realtime import direct_mode

        direct_config.protocol_debug = True
        direct_config.split_min_chars = 5
        fake_llm.scenarios[:] = [[
            _content_chunk("Bonjour ça va."),
            _done_chunk(),
        ]]

        ws = FakeWebSocket()
        with caplog.at_level(logging.INFO, logger="src.realtime.direct_mode"):
            await direct_mode.run_direct_turn(ws, {}, "Salut")

        lines = [r.message for r in caplog.records if "[PROTOCOL]" in r.message]
        assert lines, "aucune ligne [PROTOCOL] journalisée"
        # Événement de structure : type + id de réponse.
        assert any("[PROTOCOL] → response.created" in m and "response.id=" in m
                   for m in lines)
        # Deltas audio : ids, taille du payload, prévisualisation tronquée.
        audio = [m for m in lines
                 if "[PROTOCOL] → " + protocol.EV_AUDIO_DELTA in m]
        assert audio, "aucun delta audio journalisé"
        for line in audio:
            assert "item_id=" in line and "response_id=" in line
            assert "content_index=" in line and "output_index=" in line
            assert "delta_chars=" in line and "pcm_bytes=" in line
            preview = line.split("preview='", 1)[1].split("'", 1)[0]
            assert len(preview) <= protocol.PROTOCOL_DEBUG_PREVIEW_CHARS
        # Le base64 complet ne doit jamais apparaître.
        full_delta = next(e["delta"] for e in ws.sent
                          if e["type"] == protocol.EV_AUDIO_DELTA)
        assert not any(full_delta in line for line in lines)


# ---------------------------------------------------------------------------
# Snapshots de contexte OWUI (conversation.item.create) — ne doivent JAMAIS
# être synthétisés en TTS (bug prod : 7 phrases anglaises à chaque connexion).
# ---------------------------------------------------------------------------

_SNAPSHOT_TEXT = ("Current chat snapshot (replaces the previous snapshots). "
                  "The user speaks French.")


def _snapshot_event() -> protocol.RealtimeEvent:
    """``conversation.item.create`` factice : snapshot de contexte OWUI."""
    return protocol.RealtimeEvent(protocol.EV_CONVERSATION_ITEM_CREATE, {
        "item": {"content": [{"type": "text", "text": _SNAPSHOT_TEXT}]},
    })


@pytest.fixture
def route_config(monkeypatch):
    """Singletons de config (routes / direct_mode) sur une config de test."""
    from src.realtime import config as config_module
    from src.realtime import direct_mode, routes

    cfg = _make_config(mode="direct")
    monkeypatch.setattr(config_module, "realtime_config", cfg)
    monkeypatch.setattr(routes, "realtime_config", cfg)
    monkeypatch.setattr(direct_mode, "realtime_config", cfg)
    return cfg


class TestContextSnapshotNotSynthesized:

    @pytest.mark.asyncio
    async def test_direct_snapshot_stocké_historique_sans_tts(self, route_config,
                                                               monkeypatch):
        """Mode direct : snapshot → BoundedHistory, AUCUNE synthèse TTS."""
        from src.realtime import routes

        async def fail_tts(*args, **kwargs):
            raise AssertionError("La file TTS ne doit pas être appelée pour un snapshot")

        monkeypatch.setattr(routes, "speak_text_over_ws", fail_tts)

        ws = FakeWebSocket()
        session_state = {}
        await routes._handle_conversation_item_create(ws, session_state,
                                                      _snapshot_event())

        # Rien envoyé au client (pas de response.output_audio.delta, pas d'erreur).
        assert ws.sent == []
        # Le snapshot est stocké en silence dans l'historique LLM (son but).
        history = session_state.get("llm_history")
        assert history is not None
        contents = [m.get("content", "") for m in history.build()]
        assert any("Current chat snapshot" in c for c in contents)

    @pytest.mark.asyncio
    async def test_pipeline_snapshot_sans_tool_call_ignoré(self, route_config,
                                                           monkeypatch):
        """Mode V1 : snapshot reçu avant tout tour utilisateur → ignoré."""
        from src.realtime import routes

        route_config.mode = "pipeline"

        async def fail_tts(*args, **kwargs):
            raise AssertionError("Un snapshot sans tool call en attente "
                                 "ne doit pas être synthétisé")

        monkeypatch.setattr(routes, "speak_text_over_ws", fail_tts)

        ws = FakeWebSocket()
        session_state = {}
        await routes._handle_conversation_item_create(ws, session_state,
                                                      _snapshot_event())

        assert ws.sent == []
        # V1 : le snapshot est droppé (pas d'historique LLM en mode pipeline).
        assert "llm_history" not in session_state

    @pytest.mark.asyncio
    async def test_pipeline_function_call_output_matché_prononcé(self, route_config,
                                                                  monkeypatch):
        """Mode V1 : seul un ``function_call_output`` dont le ``call_id``
        correspond au tool call en attente est prononcé (matching strict —
        bug prod : snapshot consommé via l'ancien drapeau booléen)."""
        from src.realtime import routes

        route_config.mode = "pipeline"

        spoken = []

        async def fake_speak(send_text, text, model_manager, item_id,
                             response_id, voice=None, language="fr"):
            spoken.append(text)
            return 1

        monkeypatch.setattr(routes, "speak_text_over_ws", fake_speak)

        ws = FakeWebSocket()
        session_state = {"pending_tool_call": {"call_id": "call_1", "watchdog": None}}

        def _result_event(call_id):
            return protocol.RealtimeEvent(protocol.EV_CONVERSATION_ITEM_CREATE, {
                "item": {
                    "type": "function_call_output", "call_id": call_id,
                    "output": json.dumps(
                        {"status": "completed", "answer": "Il fait beau."}),
                },
            })

        # call_id correspondant → prononcé, attente consommée.
        await routes._handle_conversation_item_create(
            ws, session_state, _result_event("call_1"))
        assert spoken == ["Il fait beau."]
        assert session_state["pending_tool_call"] is None

        # Doublon / call_id inconnu → ignoré (pas de 2e synthèse).
        await routes._handle_conversation_item_create(
            ws, session_state, _result_event("call_1"))
        await routes._handle_conversation_item_create(
            ws, session_state, _result_event("call_AUTRE"))
        assert len(spoken) == 1

    @pytest.mark.asyncio
    async def test_pipeline_snapshot_pendant_attente_ne_est_pas_consommé(self,
                                                                         route_config,
                                                                         monkeypatch):
        """Bug 1 (prod) : snapshot ``chat_context_N`` reçu pendant l'attente
        du tool call → stocké silencieusement, le tool call reste en attente."""
        from src.realtime import routes

        route_config.mode = "pipeline"

        async def fail_tts(*args, **kwargs):
            raise AssertionError("Un snapshot ne doit jamais être synthétisé")

        monkeypatch.setattr(routes, "speak_text_over_ws", fail_tts)

        ws = FakeWebSocket()
        session_state = {"pending_tool_call": {"call_id": "call_1", "watchdog": None}}
        await routes._handle_conversation_item_create(
            ws, session_state, _snapshot_event())

        assert ws.sent == []
        assert session_state["pending_tool_call"]["call_id"] == "call_1"
        assert _SNAPSHOT_TEXT in session_state.get("chat_context_snapshot", "")

    @pytest.mark.asyncio
    async def test_relay_v1_marque_pending_tool_call(self, monkeypatch):
        """Le relais V1 pose ``pending_tool_call`` (call_id + watchdog) après
        le tool call émis au format Bridge OWUI."""
        from src.realtime import tools_relay

        async def no_ack(websocket, session_state):
            return False

        monkeypatch.setattr(tools_relay, "speak_ack", no_ack)

        ws = FakeWebSocket()
        session_state = {"last_transcript_item_id": "item_9"}
        try:
            await tools_relay.relay_transcript_to_owui(ws, session_state,
                                                       "Quel temps fait-il ?")
            pending = session_state["pending_tool_call"]
            assert pending["call_id"].startswith("call_")
            assert pending["input_item_id"] == "item_9"
            # Le tool call a bien été émis au client (format Bridge complet).
            types = ws.types()
            assert "response.created" in types
            assert "response.output_item.done" in types
            item_done = next(e for e in ws.sent
                             if e["type"] == "response.output_item.done")
            assert item_done["item"]["call_id"] == pending["call_id"]
            assert json.loads(item_done["item"]["arguments"]) == {
                "request": "Quel temps fait-il ?"}
        finally:
            tools_relay.cancel_pending_tool_call(session_state)
        assert session_state["pending_tool_call"] is None
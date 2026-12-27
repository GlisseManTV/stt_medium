"""Tests de sérialisation des événements Realtime (src/realtime/protocol.py).

Vérifie les allers-retours JSON : construction serveur → ``to_json`` →
``parse_event`` (client), gestion des trames invalides et couverture des
noms d'événements du sous-ensemble Realtime API.
"""

import json

from src.realtime import protocol


class TestRealtimeEventBasics:
    """Sérialisation de base : RealtimeEvent et parse_event."""

    def test_to_dict_merges_type_and_payload(self):
        event = protocol.RealtimeEvent("test.event", {"foo": "bar"})
        assert event.to_dict() == {"type": "test.event", "foo": "bar"}

    def test_to_json_is_valid_utf8_json(self):
        event = protocol.RealtimeEvent("test.event", {"texte": "salut à toi"})
        data = json.loads(event.to_json())
        assert data["type"] == "test.event"
        assert data["texte"] == "salut à toi"

    def test_parse_event_roundtrip(self):
        original = protocol.RealtimeEvent("x.y", {"a": 1, "b": [2, 3]})
        parsed = protocol.parse_event(original.to_json())
        assert parsed is not None
        assert parsed.type == "x.y"
        assert parsed.payload == {"a": 1, "b": [2, 3]}

    def test_parse_event_accepts_bytes(self):
        parsed = protocol.parse_event(b'{"type": "session.update"}')
        assert parsed is not None
        assert parsed.type == "session.update"

    def test_parse_event_rejects_invalid(self):
        assert protocol.parse_event("not json") is None
        assert protocol.parse_event("[1, 2, 3]") is None  # pas un objet
        assert protocol.parse_event('{"no_type": 1}') is None  # sans "type"
        assert protocol.parse_event(None) is None
        assert protocol.parse_event(b"\xff\xfe invalid utf-8") is None

    def test_new_id_prefix(self):
        rid = protocol.new_id("resp")
        assert rid.startswith("resp_")
        assert len(rid) > 5


class TestServerEventConstructors:
    """Chaque constructeur serveur produit le format attendu par OWUI."""

    def test_session_created(self):
        event = protocol.session_created_event("sess_1", "stt-realtime")
        data = json.loads(event.to_json())
        assert data["type"] == "session.created"
        assert data["session"]["id"] == "sess_1"
        assert data["session"]["model"] == "stt-realtime"
        assert data["session"]["modalities"] == ["text", "audio"]

    def test_session_updated(self):
        config = {"audio": {"format": {"type": "audio/pcm", "rate": 24000}}}
        event = protocol.session_updated_event(config)
        data = json.loads(event.to_json())
        assert data["type"] == "session.updated"
        assert data["session"] == config

    def test_speech_started_stopped(self):
        started = json.loads(protocol.speech_started_event("item_1", 0).to_json())
        stopped = json.loads(protocol.speech_stopped_event("item_1", 1500).to_json())
        assert started["type"] == "input_audio_buffer.speech_started"
        assert started["item_id"] == "item_1"
        assert stopped["type"] == "input_audio_buffer.speech_stopped"
        assert stopped["audio_end_ms"] == 1500

    def test_transcription_completed(self):
        event = protocol.transcription_completed_event("item_1", "bonjour le monde")
        data = json.loads(event.to_json())
        assert data["type"] == "conversation.item.input_audio_transcription.completed"
        assert data["transcript"] == "bonjour le monde"
        assert data["content_index"] == 0

    def test_function_call_args_done(self):
        event = protocol.function_call_args_done_event(
            call_id="call_1",
            name="generate_chat_completion",
            arguments=json.dumps({"prompt": "quel temps il fait ?"}),
        )
        data = json.loads(event.to_json())
        assert data["type"] == "response.function_call_arguments.done"
        assert data["name"] == "generate_chat_completion"
        assert data["call_id"] == "call_1"
        args = json.loads(data["arguments"])
        assert args["prompt"] == "quel temps il fait ?"

    def test_audio_delta_is_base64_payload(self):
        import base64

        pcm = b"\x00\x01" * 480  # 480 octets de PCM factice
        event = protocol.audio_delta_event(base64.b64encode(pcm).decode())
        data = json.loads(event.to_json())
        assert data["type"] == "response.output_audio.delta"
        assert base64.b64decode(data["delta"]) == pcm

    def test_audio_transcript_delta_and_done(self):
        delta = json.loads(protocol.audio_transcript_delta_event("Salut !").to_json())
        done = json.loads(protocol.audio_transcript_done_event("Salut !").to_json())
        assert delta["type"] == "response.output_audio_transcript.delta"
        assert delta["delta"] == "Salut !"
        assert done["type"] == "response.output_audio_transcript.done"
        assert done["transcript"] == "Salut !"

    def test_response_done(self):
        event = protocol.response_done_event("resp_1")
        data = json.loads(event.to_json())
        assert data["type"] == "response.done"
        assert data["response"]["id"] == "resp_1"
        assert data["response"]["status"] == "completed"

    def test_error_event_openai_shape(self):
        event = protocol.error_event("Invalid API key", error_type="authentication_error")
        data = json.loads(event.to_json())
        assert data["type"] == "error"
        assert data["error"]["message"] == "Invalid API key"
        assert data["error"]["type"] == "authentication_error"

    def test_audio_done_and_committed_events(self):
        committed = json.loads(protocol.input_audio_committed_event("item_9").to_json())
        cleared = json.loads(protocol.input_audio_cleared_event().to_json())
        audio_done = json.loads(protocol.audio_done_event().to_json())
        assert committed["type"] == "input_audio_buffer.committed"
        assert committed["item_id"] == "item_9"
        assert cleared["type"] == "input_audio_buffer.cleared"
        assert audio_done["type"] == "response.output_audio.done"


class TestLifecycleEventConstructors:
    """Constructeurs des événements de cycle de vie (bug prod : 2e tour muet)."""

    def test_response_output_item_added_event(self):
        event = protocol.response_output_item_added_event("resp_1", "item_1")
        data = json.loads(event.to_json())
        assert data["type"] == "response.output_item.added"
        assert data["response_id"] == "resp_1"
        assert data["item_id"] == "item_1"
        assert data["output_index"] == 0
        assert data["item"]["id"] == "item_1"
        assert data["item"]["type"] == "message"
        assert data["item"]["role"] == "assistant"
        assert data["item"]["content"] == []

    def test_response_content_part_added_event(self):
        event = protocol.response_content_part_added_event("resp_1", "item_1")
        data = json.loads(event.to_json())
        assert data["type"] == "response.content_part.added"
        assert data["response_id"] == "resp_1"
        assert data["item_id"] == "item_1"
        assert data["output_index"] == 0
        assert data["content_index"] == 0
        assert data["part"]["type"] == "audio"

    def test_response_content_part_done_event(self):
        event = protocol.response_content_part_done_event(
            "resp_1", "item_1", "Bonjour le monde")
        data = json.loads(event.to_json())
        assert data["type"] == "response.content_part.done"
        assert data["response_id"] == "resp_1"
        assert data["item_id"] == "item_1"
        assert data["part"]["type"] == "audio"
        assert data["part"]["transcript"] == "Bonjour le monde"

    def test_response_output_item_done_event(self):
        event = protocol.response_output_item_done_event(
            "resp_1", "item_1", "Salut !")
        data = json.loads(event.to_json())
        assert data["type"] == "response.output_item.done"
        assert data["response_id"] == "resp_1"
        assert data["item_id"] == "item_1"
        assert data["output_index"] == 0
        assert data["item"]["id"] == "item_1"
        assert data["item"]["type"] == "message"
        assert data["item"]["role"] == "assistant"
        assert len(data["item"]["content"]) == 1
        assert data["item"]["content"][0]["type"] == "audio"
        assert data["item"]["content"][0]["transcript"] == "Salut !"

    def test_response_done_with_output(self):
        """response.done enrichi avec output (spec OpenAI Realtime)."""
        event = protocol.response_done_event(
            "resp_1", item_id="item_1", transcript="Réponse complète.")
        data = json.loads(event.to_json())
        assert data["type"] == "response.done"
        response = data["response"]
        assert response["id"] == "resp_1"
        assert response["status"] == "completed"
        assert "output" in response
        output = response["output"]
        assert len(output) == 1
        assert output[0]["id"] == "item_1"
        assert output[0]["type"] == "message"
        assert output[0]["content"][0]["transcript"] == "Réponse complète."

    def test_response_done_without_output_backward_compat(self):
        """response.done sans item_id/transcript : format legacy conservé."""
        event = protocol.response_done_event("resp_2")
        data = json.loads(event.to_json())
        assert data["type"] == "response.done"
        assert data["response"]["id"] == "resp_2"
        assert data["response"]["status"] == "completed"
        # Pas d'output si pas d'item_id/transcript (rétrocompatibilité V1).
        assert "output" not in data["response"]


class TestKnownEventTypes:
    """Couverture des noms d'événements du sous-ensemble Realtime."""

    def test_all_expected_event_names_present(self):
        expected = {
            # client → serveur
            "session.update",
            "input_audio_buffer.append",
            "input_audio_buffer.commit",
            "input_audio_buffer.clear",
            "conversation.item.create",
            "response.create",
            "response.cancel",
            # serveur → client
            "session.created",
            "session.updated",
            "input_audio_buffer.speech_started",
            "input_audio_buffer.speech_stopped",
            "input_audio_buffer.committed",
            "input_audio_buffer.cleared",
            "conversation.item.input_audio_transcription.completed",
            "response.created",
            "response.output_item.added",
            "response.content_part.added",
            "response.content_part.done",
            "response.output_item.done",
            "response.function_call_arguments.done",
            "response.output_audio_transcript.delta",
            "response.output_audio_transcript.done",
            "response.output_audio.delta",
            "response.output_audio.done",
            "response.done",
            "error",
        }
        assert expected.issubset(protocol.KNOWN_EVENT_TYPES)

"""Faux serveur WebSocket Realtime — capture du trafic d'un client OWUI.

Script AUTONOME (indépendant de l'app FastAPI) qui simule un serveur compatible
OpenAI Realtime API, uniquement pour CAPTURER et JOURNALISER le trafic envoyé
par un client Realtime (Open WebUI). Objectif : valider sur la vraie version
d'OWUI les noms d'événements et le contenu exact de ``session.update``
(audio format, turn_detection, transcription, tools, instructions) avant
d'implémenter les handlers réels (plan ``plans/realtime-voice-plan.md``,
étape 2.0).

Usage :

    python -m src.realtime.capture_server --port 9300

Puis pointer Open WebUI vers ``ws://<hôte>:9300/v1/realtime?model=stt-realtime``
(API Base URL ``http://<hôte>:9300/v1``). Tout le trafic (en-têtes de
connexion inclus, pour valider le bearer token) est journalisé sur stdout et
incrémenté dans un fichier JSONL (``--out``, défaut ``realtime_capture.jsonl``).
Les payloads audio base64 sont tronqués dans le journal pour rester lisible.

Dépendance : ``pip install websockets`` (ajouté à Docker/requirements.txt).
"""

import argparse
import asyncio
import base64
import datetime
import json
import logging
import sys
from pathlib import Path

logger = logging.getLogger("realtime.capture")

# Longue maximale d'un champ base64 avant troncature dans le journal.
_MAX_B64_PREVIEW = 96

# Événements client traités avec une réponse minimale pour laisser le client
# continuer son handshake (sinon OWUI peut abandonner avant d'envoyer le reste).
_KNOWN_CLIENT_EVENTS = {
    "session.update",
    "input_audio_buffer.append",
    "input_audio_buffer.commit",
    "input_audio_buffer.clear",
    "conversation.item.create",
    "response.create",
    "response.cancel",
}


def _truncate_base64(value: str) -> str:
    """Tronque une valeur base64 volumineuse pour un journal lisible."""
    if len(value) > _MAX_B64_PREVIEW:
        return value[:_MAX_B64_PREVIEW] + f"...(+{len(value) - _MAX_B64_PREVIEW} chars)"
    return value


def _redact_for_log(event: dict) -> dict:
    """Copie de l'événement avec les champs audio tronqués (journal lisible).

    Les secrets d'authentification (Authorization) sont aussi masqués.
    """
    redacted = dict(event)
    if "audio" in redacted and isinstance(redacted["audio"], str):
        redacted["audio"] = _truncate_base64(redacted["audio"])
    if "session" in redacted and isinstance(redacted["session"], dict):
        # Le bloc session peut contenir des instructions très longues : on le
        # garde ENTIÈRE (c'est l'objet principal de la capture) mais tronque
        # toute chaîne base64 qui s'y trouverait.
        def _deep_truncate(obj):
            if isinstance(obj, dict):
                return {k: (_truncate_base64(v) if isinstance(v, str) and len(v) > _MAX_B64_PREVIEW else _deep_truncate(v)) for k, v in obj.items()}
            if isinstance(obj, list):
                return [_deep_truncate(v) for v in obj]
            return obj

        redacted["session"] = _deep_truncate(redacted["session"])
    return redacted


def _log_headers(headers) -> None:
    """Journalise les en-têtes de connexion (bearer token inclus, masqué)."""
    try:
        items = dict(headers)
    except Exception:
        logger.info("[CAPTURE] En-têtes indisponibles")
        return
    safe = {}
    for key, value in items.items():
        if key.lower() == "authorization":
            # On confirme la présence du bearer sans exposer la clé en clair.
            safe[key] = value.split(" ", 1)[0] + " <redacted>" if " " in value else "<redacted>"
        else:
            safe[key] = value
    logger.info("[CAPTURE] En-têtes: %s", json.dumps(safe, ensure_ascii=False))


class CaptureServer:
    """Serveur WS de capture : journalise tout, répond au strict minimum."""

    def __init__(self, out_path: Path):
        self.out_path = out_path
        self.event_count = 0

    def _write_jsonl(self, record: dict) -> None:
        """Ajoute un enregistrement au fichier JSONL (best-effort)."""
        try:
            with open(self.out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as e:  # la capture ne doit jamais planter le serveur
            logger.warning("[CAPTURE] Échec d'écriture JSONL: %s", e)

    async def _reply(self, websocket, payload: dict) -> None:
        """Envoie un événement serveur minimal au client."""
        try:
            await websocket.send(json.dumps(payload, ensure_ascii=False))
        except Exception as e:
            logger.warning("[CAPTURE] Échec d'envoi: %s", e)

    async def handle(self, websocket, *args) -> None:
        """Boucle de traitement d'une connexion cliente."""
        remote = getattr(websocket, "remote_address", None)
        path = getattr(websocket, "path", getattr(websocket, "request", None) and websocket.request.path or "?")
        logger.info("[CAPTURE] Connexion cliente: %s path=%s", remote, path)

        # En-têtes HTTP du handshake (validation du bearer token OWUI).
        headers = getattr(websocket, "request_headers", None) or getattr(websocket, "headers", None)
        if headers:
            _log_headers(headers)

        # Handshake initial : session.created (le client attend cet événement).
        session_id = f"capture-{datetime.datetime.now().strftime('%Y%m%d%H%M%S%f')}"
        await self._reply(websocket, {
            "type": "session.created",
            "session": {
                "id": session_id,
                "object": "realtime.session",
                "model": "stt-realtime",
                "modalities": ["text", "audio"],
                "note": "capture server — aucun traitement réel",
            },
        })

        try:
            async for raw in websocket:
                if isinstance(raw, bytes):
                    logger.info("[CAPTURE] trame binaire de %d octets (inattendu)", len(raw))
                    self._write_jsonl({"ts": datetime.datetime.now().isoformat(), "direction": "in", "binary": len(raw)})
                    continue

                try:
                    event = json.loads(raw)
                except json.JSONDecodeError:
                    logger.warning("[CAPTURE] JSON invalide: %.200s", raw)
                    continue

                event_type = event.get("type", "?")
                self.event_count += 1
                redacted = _redact_for_log(event)
                logger.info("[CAPTURE] #%d EVENT %s: %s",
                            self.event_count, event_type,
                            json.dumps(redacted, ensure_ascii=False))
                self._write_jsonl({
                    "ts": datetime.datetime.now().isoformat(),
                    "direction": "in",
                    "event": event,
                })

                # Réponses minimales pour permettre au client de continuer.
                if event_type == "session.update":
                    await self._reply(websocket, {
                        "type": "session.updated",
                        "session": event.get("session", {}),
                    })
                elif event_type == "input_audio_buffer.commit":
                    await self._reply(websocket, {
                        "type": "input_audio_buffer.committed",
                        "item_id": "capture-item",
                    })
                elif event_type == "input_audio_buffer.clear":
                    await self._reply(websocket, {"type": "input_audio_buffer.cleared"})
                elif event_type not in _KNOWN_CLIENT_EVENTS:
                    logger.info("[CAPTURE] Événement inconnu (ignoré): %s", event_type)
        except Exception as e:
            logger.info("[CAPTURE] Connexion fermée: %s", e)
        finally:
            logger.info("[CAPTURE] Session terminée — %d événements capturés "
                        "(journal JSONL: %s)", self.event_count, self.out_path)


async def run(host: str, port: int, out_path: Path) -> None:
    """Démarre le serveur de capture (compatible websockets legacy et >=13)."""
    try:
        import websockets
    except ImportError:
        print("Le paquet 'websockets' est requis : pip install websockets", file=sys.stderr)
        sys.exit(1)

    server_factory = CaptureServer(out_path)

    async def handler(websocket, *args):
        await server_factory.handle(websocket, *args)

    logger.info("[CAPTURE] Serveur Realtime de capture sur ws://%s:%d/v1/realtime", host, port)
    server = websockets.serve(handler, host, port)

    # Compatibilité : websockets legacy (await serve) vs API moderne
    # (async context manager, websockets >= 13).
    if hasattr(server, "__aenter__"):
        async with server:
            await asyncio.Future()  # tourne jusqu'à Ctrl-C
    else:
        await server  # type: ignore[misc]
        await asyncio.Future()  # tourne jusqu'à Ctrl-C


def main() -> None:
    """Point d'entrée CLI : ``python -m src.realtime.capture_server``."""
    parser = argparse.ArgumentParser(
        description="Faux serveur WS Realtime pour capturer le trafic OWUI."
    )
    parser.add_argument("--host", default="0.0.0.0", help="Hôte d'écoute (défaut 0.0.0.0)")
    parser.add_argument("--port", type=int, default=9300, help="Port d'écoute (défaut 9300)")
    parser.add_argument("--out", default="realtime_capture.jsonl",
                        help="Fichier JSONL de capture (défaut realtime_capture.jsonl)")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    try:
        asyncio.run(run(args.host, args.port, Path(args.out)))
    except KeyboardInterrupt:
        print("\n[CAPTURE] Arrêt demandé — capture terminée.")


if __name__ == "__main__":
    main()

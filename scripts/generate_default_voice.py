"""Génère le WAV de voix par défaut XTTS-v2 de qualité (français de France).

XTTS-v2 exige un WAV de référence pour la synthèse zero-shot. Les voix
espeak-ng générées au build (cf. Docker/dockerfile) servent de fallback
mais sonnent artificielles. Ce script charge XTTS-v2 et synthétise une
phrase française avec un speaker de référence fourni par l'utilisateur
ou un speaker interne, puis écrit le résultat dans le fichier de voix
par défaut (`TTS_DEFAULT_SPEAKER`, par défaut `/app/speakers/default_fr.wav`).

Usage (dans le container, avec GPU disponible) :

    # Avec un speaker WAV fourni par l'utilisateur (recommandé pour un
    # vrai français de France) :
    python scripts/generate_default_voice.py --speaker-wav mon_speaker.wav

    # Sans speaker : utilise le WAV de fallback espeak comme référence de
    # clonage (timbre imperfect mais généré sans dépendance externe) :
    python scripts/generate_default_voice.py --use-fallback-speaker

Le script écrase le fichier de voix par défaut après confirmation (sauf
`--yes`). XTTS-v2 clone le timbre du WAV de référence fourni. Pour un vrai
français de France, fournissez un WAV de référence contenant 6-10 s d'une
parole française native.

Variables d'environnement (cf. src/tts/config.py) :
- `TTS_DEFAULT_SPEAKER` : fichier de sortie (défaut `/app/speakers/default_fr.wav`)
- `TTS_MODEL_DIR`       : cache des modèles (défaut `/app/models/tts`)
- `DEVICE`              : `cuda` ou `cpu` (défaut `cuda`)
"""

import argparse
import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

DEFAULT_TEXT = (
    "Bonjour, je suis la voix par défaut de votre service de synthèse vocale. "
    "Cette voix a été générée par XTTS-v2 avec un français de France naturel."
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Génère le WAV de voix par défaut XTTS-v2 (français de France)."
    )
    parser.add_argument(
        "--speaker-wav",
        type=str,
        default=None,
        help=(
            "Chemin vers un WAV de référence (6-10 s de parole française native, "
            "mono). Si omis, --use-fallback-speaker est requis."
        ),
    )
    parser.add_argument(
        "--use-fallback-speaker",
        action="store_true",
        help=(
            "Utilise le WAV espeak de fallback (TTS_DEFAULT_SPEAKER actuel) comme "
            "speaker de référence. Timbre espeak-cloné — pas idéal, mais permet "
            "de tester le script sans fournir de WAV."
        ),
    )
    parser.add_argument(
        "--text",
        type=str,
        default=DEFAULT_TEXT,
        help="Texte à synthétiser (défaut : phrase française de présentation).",
    )
    parser.add_argument(
        "--language",
        type=str,
        default="fr",
        help="Code langue ISO 639-1 (défaut : fr).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=(
            "Fichier de sortie WAV (défaut : TTS_DEFAULT_SPEAKER, "
            "par défaut /app/speakers/default_fr.wav)."
        ),
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Écrase le fichier de sortie sans confirmation interactive.",
    )
    args = parser.parse_args()

    # Import différé : TTS_HOME et COQUI_TOS_AGREED sont définis par
    # src.tts.config au moment de l'import, avant tout import de TTS.
    from src.tts.config import config

    output_path = Path(args.output or config.default_speaker)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Déterminer le speaker de référence
    if args.speaker_wav:
        speaker_wav = Path(args.speaker_wav)
        if not speaker_wav.is_file():
            logger.error("Speaker WAV introuvable : %s", speaker_wav)
            return 1
    elif args.use_fallback_speaker:
        # Utilise le WAV espeak actuel comme speaker de référence
        fallback = Path(config.default_speaker)
        if not fallback.is_file():
            logger.error(
                "Fallback espeak introuvable : %s. Fournissez --speaker-wav.", fallback
            )
            return 1
        speaker_wav = fallback
        logger.warning(
            "Utilisation du WAV espeak de fallback comme speaker de référence — "
            "le timbre sera espeak-cloné. Pour un vrai français de France, "
            "fournissez un WAV de 6-10 s avec --speaker-wav."
        )
    else:
        parser.error("Fournissez --speaker-wav ou --use-fallback-speaker.")
        return 2

    # Confirmation si on écrase le fichier par défaut
    if output_path.exists() and not args.yes:
        response = input(
            f"Le fichier {output_path} existe déjà. Écraser ? [o/N] "
        ).strip().lower()
        if response not in ("o", "oui", "y", "yes"):
            logger.info("Annulé par l'utilisateur.")
            return 0

    # Charger XTTS-v2 et synthétiser
    logger.info("Chargement XTTS-v2 (device=%s)...", config.device)
    try:
        from TTS.api import TTS

        tts = TTS(config.model_name).to(config.device)
    except Exception as e:
        logger.error("Échec du chargement XTTS-v2 : %s", e)
        return 1

    logger.info("Synthèse en cours (texte=%.50s...)", args.text)
    try:
        tts.tts_to_file(
            text=args.text,
            language=args.language,
            speaker_wav=str(speaker_wav),
            speed=1.0,
            file_path=str(output_path),
        )
    except Exception as e:
        logger.error("Échec de la synthèse : %s", e)
        return 1

    if not output_path.is_file() or output_path.stat().st_size == 0:
        logger.error("Le fichier de sortie est vide ou absent : %s", output_path)
        return 1

    logger.info(
        "Voix par défaut XTTS-v2 générée : %s (%d octets)",
        output_path,
        output_path.stat().st_size,
    )
    logger.info(
        "La voix par défaut est désormais %s. Redémarrez le container pour "
        "que les modifications soient prises en compte (ou attendez le "
        "prochain redémarrage automatique).",
        output_path,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

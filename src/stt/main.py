"""Point d'entrée de l'application FastAPI."""

import os
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from .api.routes import get_model, router

VERSION_FILE = Path(__file__).resolve().parent.parent.parent / "VERSION"


def get_version() -> str:
    """Lit la version depuis le fichier VERSION à la racine."""
    try:
        return VERSION_FILE.read_text().strip()
    except Exception:
        return "unknown"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the Whisper model at startup (optional warm-up)."""
    print(f"[INFO] STT Whisper API v{get_version()}")
    try:
        get_model()
        print("[INFO] Whisper model pre-loaded at startup")
    except Exception as e:
        print(f"[WARNING] Model pre-load failed: {e}")
    yield


app = FastAPI(
    title="STT Whisper API",
    version="1.0.0",
    lifespan=lifespan,
)


app.include_router(router)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=9200)
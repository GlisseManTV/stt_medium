"""Point d'entrée de l'application FastAPI."""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from .api.routes import get_model, router
from .middleware import DebugMiddleware


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the Whisper model at startup (optional warm-up)."""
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
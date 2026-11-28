"""OpenAI-compatible memory proxy server (``pip install 'memory-manager[server]'``)."""

from .config import ServerConfig
from .service import CompactionWorker, MemoryService

__all__ = ["CompactionWorker", "MemoryService", "ServerConfig", "create_app"]


def __getattr__(name: str):  # lazy, so the service layer works without FastAPI installed
    if name == "create_app":
        from .app import create_app

        return create_app
    raise AttributeError(name)

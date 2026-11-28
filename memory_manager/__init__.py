"""Tiered memory manager for extending LLM context with local memory tiers."""

from .active_context import ActiveContext, ContextItem
from .cold_store import ColdStoreManager
from .db import MemoryDatabase, MemoryDatabaseError
from .embeddings import Embedder, FunctionEmbedder, OpenAIEmbedder, SemanticScale, VectorStore
from .hot_buffer import HotBufferManager
from .models import MemoryEntry, MemorySession, MemoryTierConfig, RetrievalResult, WarmSection
from .ollama_integration import OllamaIntegration
from .orchestrator import TieredMemoryManager
from .session_store import SessionStore
from .summarizer import HeuristicSummarizer, OllamaSummarizer, normalize_summary
from .trigger import OffloadTrigger, TriggerConfig
from .warm_store import WarmStoreManager

__version__ = "0.3.0"

__all__ = [
    "ActiveContext",
    "ColdStoreManager",
    "Embedder",
    "FunctionEmbedder",
    "OpenAIEmbedder",
    "SemanticScale",
    "VectorStore",
    "ContextItem",
    "HeuristicSummarizer",
    "HotBufferManager",
    "MemoryDatabase",
    "MemoryDatabaseError",
    "MemoryEntry",
    "MemorySession",
    "MemoryTierConfig",
    "OllamaIntegration",
    "OllamaSummarizer",
    "OffloadTrigger",
    "RetrievalResult",
    "SessionStore",
    "TieredMemoryManager",
    "TriggerConfig",
    "WarmSection",
    "WarmStoreManager",
    "normalize_summary",
]

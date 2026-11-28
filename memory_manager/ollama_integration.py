"""Prompt/tool adapter for Ollama-style (and OpenAI-style) chat clients."""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from .hot_buffer import SPECIAL_TAGS
from .orchestrator import TieredMemoryManager
from .storage import estimate_tokens

MAX_READ_LIMIT = 20


class OllamaIntegration:
    """Prepare memory context and tool schemas for a chat call, and run the tools."""

    def __init__(self, memory_manager: TieredMemoryManager, primary_model: str = "qwen2.5:7b"):
        self.memory_manager = memory_manager
        self.primary_model = primary_model

    def get_context_for_llm_call(
        self, message: dict[str, Any], exclude_entry_ids: list[str] | None = None
    ) -> tuple[str, list[dict[str, Any]]]:
        query = str(message.get("content", ""))
        system_prompt = self.memory_manager.build_context_for_llm(
            query=query, exclude_entry_ids=exclude_entry_ids or ()
        )
        return system_prompt, self.tool_definitions()

    def estimate_context_usage(self) -> dict[str, Any]:
        context = self.memory_manager.build_context_for_llm()
        tokens = estimate_tokens(context, overhead=200)
        max_tokens = self.memory_manager.active_context.max_tokens
        return {"total_estimate": tokens, "max_available": max_tokens, "usage_percent": min(1.0, tokens / max_tokens)}

    def tool_definitions(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": "read_memory",
                    "description": "Retrieve relevant warm/cold memories for a topic.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string"},
                            "limit": {"type": "integer", "default": 5, "minimum": 1, "maximum": MAX_READ_LIMIT},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "tag_memory_entry",
                    "description": (
                        "Tag a hot-buffer entry: pin (keep verbatim), archive (compact soon), "
                        "discard (drop without summarizing), or high-priority."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "entry_id": {"type": "string"},
                            "tag": {"type": "string", "enum": sorted(SPECIAL_TAGS)},
                        },
                        "required": ["entry_id", "tag"],
                    },
                },
            },
        ]

    def execute_tool(self, name: str, arguments: dict[str, Any] | None) -> Any:
        """Run a memory tool call. Bad arguments return an error dict instead of raising."""
        arguments = arguments if isinstance(arguments, dict) else {}
        if name == "read_memory":
            query = str(arguments.get("query", "")).strip()
            if not query:
                return {"error": "query is required"}
            try:
                limit = int(arguments.get("limit", 5))
            except (TypeError, ValueError):
                limit = 5
            limit = max(1, min(MAX_READ_LIMIT, limit))
            return [asdict(r) for r in self.memory_manager.refresh_context(query, limit)]
        if name == "tag_memory_entry":
            tag = str(arguments.get("tag", "")).strip()
            entry_id = str(arguments.get("entry_id", "")).strip()
            if tag not in SPECIAL_TAGS:
                return {"ok": False, "error": f"tag must be one of {sorted(SPECIAL_TAGS)}"}
            if not self.memory_manager.hot_buffer.tag_entry(entry_id, tag):
                return {"ok": False, "error": f"unknown entry_id {entry_id!r}"}
            return {"ok": True}
        return {"error": f"unknown memory tool: {name}"}

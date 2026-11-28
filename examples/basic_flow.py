"""Run a small local memory-manager flow without calling an LLM server."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from memory_manager import TieredMemoryManager


def main() -> None:
    manager = TieredMemoryManager(
        session_id="demo",
        db_path=Path(__file__).resolve().parent / "demo_memory.sqlite3",
        project_name="Memory Manager Demo",
        pinned_summary="Show how hot, warm, and cold memory work together.",
    )
    manager.add_user_message("We are building a local memory layer for LLM chats.")
    manager.add_assistant_message(
        "Decision: warm storage is canonical; cold storage is rebuildable.",
        tags=["decision", "high-priority"],
    )

    # keep_recent=0 compacts everything so the demo shows warm/cold retrieval;
    # in a real chat the default keeps the last few turns verbatim.
    warm_section_id = manager.compact_hot_to_warm(keep_recent=0)
    context = manager.build_context_for_llm("What did we decide about storage?")

    print(f"session_id: {manager.session_id}")
    print(f"warm_section_id: {warm_section_id}")
    print(f"stats: {manager.stats()}")
    print("\n--- prompt context ---")
    print(context)


if __name__ == "__main__":
    main()

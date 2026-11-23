"""Core behaviour: the hot -> warm -> cold flow, context assembly, and the trigger."""

from memory_manager import OffloadTrigger, OllamaIntegration, TieredMemoryManager, TriggerConfig


def test_hot_to_warm_to_cold_flow(make_manager):
    manager = make_manager(auto_index=False)
    first = manager.add_user_message("We need hot, warm, and cold memory tiers.")
    manager.add_assistant_message(
        "Decision: warm storage is canonical and cold storage is rebuildable.",
        tags=["decision", "high-priority"],
    )

    assert first.startswith("entry_")
    assert len(manager.hot_buffer.get_entries()) == 2

    section_id = manager.compact_hot_to_warm(keep_recent=0)
    assert section_id and section_id.startswith("warm_")
    assert manager.hot_buffer.get_entries() == []

    chunks = manager.index_warm_to_cold()
    assert chunks
    assert manager.index_warm_to_cold() == []  # already indexed

    results = manager.refresh_context("canonical rebuildable storage")
    assert results
    assert any("canonical" in result.content for result in results)


def test_context_and_ollama_adapter(make_manager):
    manager = make_manager()
    manager.set_current_task("Design context assembly")
    manager.add_decision("Use pinned context with explicit safety boundaries.", "architecture")
    entry_id = manager.add_user_message("Context assembly should include recent entries.")

    context = manager.build_context_for_llm("context assembly")
    assert "Current user instructions override" in context
    assert "Design context assembly" in context
    assert "recent entries" in context
    assert "tier=hot" in context
    assert entry_id in context

    adapter = OllamaIntegration(manager)
    system_prompt, tools = adapter.get_context_for_llm_call({"content": "context assembly"})
    assert system_prompt
    assert tools[0]["function"]["name"] == "read_memory"
    assert adapter.estimate_context_usage()["total_estimate"] > 0


def test_reindexing_warm_section_replaces_existing_cold_chunks(make_manager):
    manager = make_manager(auto_index=False)
    manager.add_user_message("alpha beta gamma " * 600)

    section_id = manager.compact_hot_to_warm(keep_recent=0)
    assert section_id
    first_chunks = manager.index_warm_to_cold()
    second_chunks = manager.index_warm_to_cold(include_indexed=True)

    assert first_chunks and second_chunks
    assert not set(first_chunks) & set(second_chunks)
    results = manager.cold_store.retrieve(manager.session_id, "alpha beta gamma", k=50)
    matching = [r for r in results if r.metadata.get("source_section_id") == section_id]
    assert len(matching) == len(second_chunks)


def test_rebuild_cold_index_from_warm(make_manager):
    manager = make_manager()
    manager.add_user_message("the deployment target is kubernetes on hetzner")
    manager.compact_hot_to_warm(keep_recent=0)
    assert manager.cold_store.retrieve(manager.session_id, "kubernetes")
    manager.cold_store.clear_session(manager.session_id)
    assert manager.cold_store.retrieve(manager.session_id, "kubernetes") == []
    assert manager.rebuild_cold_index()
    assert manager.cold_store.retrieve(manager.session_id, "kubernetes")


def test_session_id_is_normalized_across_storage_layers(make_manager):
    manager = make_manager("Project A / demo!")
    assert manager.session_id == "ProjectAdemo"
    manager.add_user_message("normalization links warm and cold storage")
    section_id = manager.compact_hot_to_warm(keep_recent=0)
    section = manager.warm_store.get_section(manager.session_id, section_id)
    assert section["session_id"] == "ProjectAdemo"
    result = manager.cold_store.retrieve(manager.session_id, "normalization", k=1)[0]
    assert result.source.startswith("cold://ProjectAdemo/")


def test_sessions_are_isolated(make_manager):
    a = make_manager("a")
    b = make_manager("b")
    a.add_user_message("the secret codename is bluebird")
    a.compact_hot_to_warm(keep_recent=0)
    assert a.refresh_context("codename bluebird")
    assert b.refresh_context("codename bluebird") == []
    assert b.hot_buffer.get_entries() == []


def _push_out_of_rolling_summary(manager):
    """Compact filler so earlier sections age out of the (small) rolling summary."""
    for i in range(3):
        manager.add_user_message(f"unrelated filler chatter number {i} " + "blah " * 20)
        manager.compact_hot_to_warm(keep_recent=0)


def test_retrieved_context_includes_memory_provenance(make_manager):
    manager = make_manager(max_rolling_chars=200)
    manager.add_user_message("provenance should appear for retrieved canonical context")
    section_id = manager.compact_hot_to_warm(keep_recent=0)
    _push_out_of_rolling_summary(manager)
    assert "provenance" not in manager.session.rolling_summary

    context = manager.build_context_for_llm("provenance canonical context")
    assert "source=warm://" in context or "source=cold://" in context
    assert "relevance=" in context
    assert section_id in context or "section=session_summary" in context


def test_retrieval_does_not_duplicate_a_section_across_tiers(make_manager):
    manager = make_manager()
    manager.add_user_message("the cache layer uses redis with a five minute ttl")
    section_id = manager.compact_hot_to_warm(keep_recent=0)
    results = manager.refresh_context("redis cache ttl")
    from_section = [r for r in results if r.metadata.get("source_section_id") == section_id]
    assert len(from_section) == 1


def test_composite_trigger_hard_limit_and_semantic_seam():
    hard = OffloadTrigger(TriggerConfig(context_size=10, token_soft_pct=0.5, token_hard_pct=0.8))
    hard_result = hard.evaluate([{"content": "x" * 40}])
    assert hard_result["should_offload"] is True
    assert "hard token limit" in hard_result["reasons"]

    composite = OffloadTrigger(TriggerConfig(context_size=1000))
    result = composite.evaluate(
        [{"content": "The tests are passing and this work is done"}],
        pinned_embedding=[1.0, 0.0],
        embed_fn=lambda _: [0.0, 1.0],
    )
    assert result["should_offload"] is True
    assert "structural seam" in result["reasons"]
    assert any(reason.startswith("semantic drift") for reason in result["reasons"])


def test_distillation_updates_session_state(make_manager):
    class StructuredSummarizer:
        def summarize_entries(self, entries, context=None):
            return {
                "summary": "The canonical design now uses composite offloading.",
                "decisions": ["Use a hard token limit."],
                "next_steps": ["Calibrate semantic drift."],
                "facts": {"context_size": 8192},
                "notes_for_core": "Check retrieval quality before changing stores.",
                "confidence": 0.9,
            }

    manager = make_manager("distillation", summarizer=StructuredSummarizer())
    manager.add_user_message("Distill this exchange")
    section_id = manager.compact_hot_to_warm(keep_recent=0)
    context = manager.build_context_for_llm()
    section = manager.warm_store.get_section(manager.session_id, section_id)

    assert "composite offloading" in context
    assert "Check retrieval quality" in context
    assert "Calibrate semantic drift" in context
    assert "Use a hard token limit." in context
    assert section["relations"] == {"parent_ids": [], "child_ids": [], "related_ids": []}


def test_context_orders_memories_before_chronological_recent_turns(make_manager):
    manager = make_manager(keep_recent=2, max_rolling_chars=200)
    manager.add_user_message("old topic: the database schema uses uuid primary keys")
    manager.add_assistant_message("noted uuid keys", auto_compact=False)
    manager.compact_hot_to_warm(keep_recent=0)
    _push_out_of_rolling_summary(manager)
    manager.add_user_message("first recent message")
    manager.add_assistant_message("second recent message", auto_compact=False)
    manager.compact_hot_to_warm()

    context = manager.build_context_for_llm("uuid primary keys")
    assert context.index("## Relevant Memories") < context.index("## Recent Conversation")
    assert context.index("first recent message") < context.index("second recent message")


def test_exclude_entry_ids_prevents_duplicating_current_message(make_manager):
    manager = make_manager()
    entry_id = manager.add_user_message("what is the deploy target?")
    context = manager.build_context_for_llm("deploy target", exclude_entry_ids=[entry_id])
    assert "what is the deploy target?" not in context


def test_tiny_budget_keeps_newest_turns(make_manager):
    manager = make_manager()
    for i in range(30):
        manager.add_user_message(f"message number {i} " + "pad " * 50)
    context = manager.build_context_for_llm(max_tokens=1200)
    assert "message number 29" in context
    assert "message number 0 " not in context


def test_stats(make_manager):
    manager = make_manager()
    manager.add_user_message("hello")
    stats = manager.stats()
    assert stats["live_entries"] == 1
    assert stats["warm_sections"] == 0


def test_memory_already_in_rolling_summary_is_not_repeated(make_manager):
    manager = make_manager()
    manager.add_user_message("the queue is rabbitmq")
    manager.compact_hot_to_warm(keep_recent=0)
    context = manager.build_context_for_llm("rabbitmq queue")
    assert context.count("the queue is rabbitmq") == 1
    assert "## Relevant Memories" not in context

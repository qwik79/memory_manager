"""Message fingerprinting and history trimming (no web framework needed)."""

from memory_manager.server.history import (
    inject_system,
    message_refs,
    message_text,
    next_ref,
    select_tail,
    split_system,
)


def test_refs_are_stable_and_distinguish_repeats():
    history = [
        {"role": "system", "content": "be nice"},
        {"role": "user", "content": "continue"},
        {"role": "assistant", "content": "part 1"},
        {"role": "user", "content": "continue"},
    ]
    refs = message_refs(history)
    assert refs[0] is None
    assert refs[1] != refs[3]  # same text, different occurrence
    assert message_refs(history) == refs
    # Appending keeps earlier refs unchanged.
    assert message_refs([*history, {"role": "assistant", "content": "part 2"}])[:4] == refs
    assert next_ref(history, "assistant", "part 2") == message_refs(
        [*history, {"role": "assistant", "content": "part 2"}]
    )[4]


def test_multimodal_text_is_extracted():
    message = {"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "image_url", "image_url": {}}]}
    assert message_text(message) == "hi"


def test_select_tail_cuts_only_before_user_turns():
    conversation = [
        {"role": "user", "content": "a " * 400},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "1"}]},
        {"role": "tool", "content": "result " * 100},
        {"role": "assistant", "content": "b " * 100},
        {"role": "user", "content": "latest question"},
    ]
    assert select_tail(conversation, 100_000) == 0
    assert select_tail(conversation, 20) == 4
    assert select_tail(conversation, 0) == 4  # final turn always kept


def test_inject_system_merges_into_first_system_message():
    system, convo = split_system([{"role": "system", "content": "base"}, {"role": "user", "content": "q"}])
    assert convo == [{"role": "user", "content": "q"}]
    merged = inject_system(system, "MEMORY")
    assert merged == [{"role": "system", "content": "base\n\nMEMORY"}]
    assert inject_system([], "MEMORY") == [{"role": "system", "content": "MEMORY"}]

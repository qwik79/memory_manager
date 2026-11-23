import pytest

from memory_manager import TieredMemoryManager


@pytest.fixture
def db_path(tmp_path):
    return tmp_path / "memory.sqlite3"


@pytest.fixture
def make_manager(db_path):
    created = []

    def factory(session_id="test_session", **kwargs):
        kwargs.setdefault("project_name", "Test Project")
        kwargs.setdefault("pinned_summary", "Build a memory system.")
        manager = TieredMemoryManager(session_id, db_path=db_path, **kwargs)
        created.append(manager)
        return manager

    yield factory
    for manager in created:
        manager.db.close()

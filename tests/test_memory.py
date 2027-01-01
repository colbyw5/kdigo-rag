"""Unit tests for user-context memory isolation -- no API calls."""

import pytest
from langgraph.store.memory import InMemoryStore

from app.ui_helpers import new_user_id
from kdigo_guideline_rag import memory
from kdigo_guideline_rag.memory import UserContext, update_memory


class FakeExtractor:
    """Stands in for the TrustCall extractor: stores each question as a fact about the user."""

    def invoke(self, inputs: dict) -> dict:
        ((_, question),) = inputs["messages"]
        return {"responses": [UserContext(content=question)], "response_metadata": [{}]}


@pytest.fixture(autouse=True)
def fake_extractor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(memory, "_extractor", lambda: FakeExtractor())


def _turn(store: InMemoryStore, user_id: str, question: str) -> str:
    config = {"configurable": {"user_id": user_id}}
    return update_memory({"question": question}, config, store=store)["user_context"]


def test_each_ui_session_gets_its_own_user_id() -> None:
    assert len({new_user_id() for _ in range(100)}) == 100


def test_two_ui_sessions_do_not_share_memory() -> None:
    """One server store (as in the deployment), two browser sessions: neither sees the other's facts."""
    store = InMemoryStore()
    alice, bob = new_user_id(), new_user_id()

    _turn(store, alice, "I am a nephrology fellow")
    bob_context = _turn(store, bob, "I am a pharmacy student")
    alice_context = _turn(store, alice, "What is AKD?")

    assert "nephrology fellow" not in bob_context and "pharmacy student" in bob_context
    assert "nephrology fellow" in alice_context and "pharmacy student" not in alice_context


def test_memory_persists_within_one_session() -> None:
    store = InMemoryStore()
    session = new_user_id()
    _turn(store, session, "I am a nephrology fellow")
    assert "nephrology fellow" in _turn(store, session, "What is AKD?")

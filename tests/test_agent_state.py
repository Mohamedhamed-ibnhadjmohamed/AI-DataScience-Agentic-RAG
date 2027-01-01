"""Tests unitaires de ``AgentState`` (étape 6.3)."""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from src.agent.state import (
    STATUS_RUNNING,
    AgentLimits,
    AgentState,
    create_initial_state,
)
from tests.agent_test_utils import block_network

pytestmark = pytest.mark.unit


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch):
    block_network(monkeypatch)


def test_initialisation_correcte_de_agent_state():
    state = create_initial_state("Quel est le mécanisme d'attention ?", start_time=10.0)

    assert isinstance(state, dict)
    assert issubclass(AgentState, dict)
    assert state["question"] == "Quel est le mécanisme d'attention ?"
    assert state["start_time"] == 10.0
    assert len(state["messages"]) == 1
    assert isinstance(state["messages"][0], HumanMessage)
    assert state["messages"][0].content == state["question"]
    assert state["status"] == STATUS_RUNNING
    assert state["answer_completeness"] == "unavailable"
    assert state["final_answer"] is None
    assert state["stop_reason"] is None
    assert state["next_action"] is None
    assert state["has_unrecoverable_error"] is False
    assert state["iterations"] == 0
    assert state["llm_calls"] == 0
    assert state["tool_calls_requested"] == 0
    assert state["tool_calls_executed"] == 0
    assert state["tool_calls_rejected"] == 0
    assert state["input_tokens_partial"] is None
    assert state["output_tokens_partial"] is None
    assert state["tokens_complete"] is True
    assert state["tool_internal_llm_calls"] == 0
    assert state["tool_internal_input_tokens_partial"] is None
    assert state["tool_internal_output_tokens_partial"] is None
    assert state["tool_internal_tokens_complete"] is True
    assert state["conversation_summary"] is None
    for key in (
        "requested_tool_calls",
        "pending_tool_calls",
        "tool_results",
        "sources",
        "errors",
        "trace",
        "tool_call_ids_seen",
        "seen_tool_signatures",
        "reflection_notes",
        "metrics",
    ):
        assert state[key] == ({} if key == "metrics" else [])
    # Aucun objet non sérialisable dans l'état initial
    import json

    json.dumps(state, ensure_ascii=False, allow_nan=False, default=str)


def test_independance_de_deux_etats():
    a = create_initial_state("Question A")
    b = create_initial_state("Question B")

    assert a is not b
    assert a["messages"] is not b["messages"]
    for key in (
        "requested_tool_calls", "pending_tool_calls", "tool_results", "sources",
        "errors", "trace", "tool_call_ids_seen", "seen_tool_signatures", "metrics",
        "reflection_notes",
    ):
        assert a[key] is not b[key]

    a["errors"].append("erreur A")
    a["sources"].append({"source": "nlp.pdf"})
    a["trace"].append({"node": "agent"})
    assert b["errors"] == []
    assert b["sources"] == []
    assert b["trace"] == []
    assert b["question"] == "Question B"


def test_conservation_des_messages_et_correspondance_tool_call_id():
    state = create_initial_state("Question ?")
    ai_msg = AIMessage(
        content="",
        tool_calls=[{"name": "document_search", "args": {"question": "attention"}, "id": "call_abc", "type": "tool_call"}],
    )
    tool_msg = ToolMessage(content="{}", tool_call_id="call_abc", status="success")

    # add_messages: simulation du réducteur tel qu'utilisé par LangGraph
    from langgraph.graph.message import add_messages

    merged = add_messages(state["messages"], [ai_msg, tool_msg])
    assert len(merged) == 3
    assert isinstance(merged[0], HumanMessage)
    assert merged[1].tool_calls[0]["id"] == "call_abc"
    assert merged[2].tool_call_id == "call_abc"
    assert state["messages"] == [state["messages"][0]]  # non muté


def test_agent_limits_validees():
    limits = AgentLimits()
    assert limits.max_iterations == 5
    assert limits.max_tool_calls == 6
    assert limits.max_invalid_corrections == 2
    assert limits.effective_recursion_limit == 2 * 5 + 6

    assert AgentLimits(max_iterations=2, recursion_limit=9).effective_recursion_limit == 9
    with pytest.raises(ValueError):
        AgentLimits(max_iterations=0)
    with pytest.raises(ValueError):
        AgentLimits(max_tool_calls=-1)
    with pytest.raises(ValueError):
        AgentLimits(recursion_limit=2)

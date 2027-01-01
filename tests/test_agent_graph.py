"""Tests unitaires du graphe LangGraph et du routage conditionnel (étape 6.6 / 6.7)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from src.agent.graph import (
    build_agent_graph,
    render_mermaid,
    route_after_agent,
    route_after_tool_execution,
)
from src.agent.nodes import make_agent_node, make_tool_execution_node
from src.agent.state import AgentLimits, create_initial_state
from tests.agent_test_utils import (
    SMALL_LIMITS,
    ScriptedLLM,
    ai,
    block_network,
    doc_payload,
    make_fake_tool,
    sql_payload,
    tc,
    web_payload,
)

pytestmark = pytest.mark.unit
_PROJECT_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch):
    block_network(monkeypatch)


def test_construction_et_compilation_du_graphe():
    llm = ScriptedLLM([ai("Réponse directe.")])
    graph = build_agent_graph(llm=llm)

    compiled_graph = graph.get_graph()
    nodes = set(compiled_graph.nodes)
    assert {"__start__", "agent", "tool_execution", "finalize", "controlled_stop", "__end__"} <= nodes
    edges = {(e.source, e.target) for e in compiled_graph.edges}
    assert (START, "agent") in edges
    assert ("finalize", END) in edges
    assert ("controlled_stop", END) in edges
    assert any(src == "agent" for src, _ in edges)
    assert any(src == "tool_execution" for src, _ in edges)
    assert StateGraph is not None

    state = graph.invoke(create_initial_state("Question ?"), config={"recursion_limit": 16})
    assert state["final_answer"] == "Réponse directe."
    assert state["status"] == "success"
    assert state["stop_reason"] == "final_answer"
    assert llm.call_count == 1
    assert state["tool_calls_executed"] == 0


def test_mermaid_correspond_au_veritable_graphe_construit():
    llm = ScriptedLLM([ai("Ok")])
    graph = build_agent_graph(llm=llm)
    mermaid = render_mermaid(graph)
    for name in ("__start__", "agent", "tool_execution", "finalize", "controlled_stop", "__end__"):
        assert name in mermaid
    assert "__start__ --> agent" in mermaid
    assert "finalize --> __end__" in mermaid
    assert "controlled_stop --> __end__" in mermaid
    assert mermaid == graph.get_graph().draw_mermaid()


def test_routage_technique_fonde_sur_les_veritables_tool_calls():
    state = create_initial_state("Q ?")
    state = dict(state, messages=state["messages"] + [ai("", [tc("sql_search", {"question": "x"}, "c1")])])
    assert route_after_agent(state) == "tool_execution"
    assert route_after_tool_execution(dict(state, next_action="agent", stop_reason=None, has_unrecoverable_error=False)) == "agent"
    assert route_after_tool_execution(dict(state, stop_reason="max_tool_calls")) == "controlled_stop"
    assert route_after_agent(dict(state, final_answer="Réponse", messages=[AIMessage(content="Réponse")])) == "finalize"
    assert route_after_agent(dict(state, stop_reason="llm_timeout")) == "controlled_stop"


def test_reponse_directe_sans_outil():
    llm = ScriptedLLM([ai("Le CNN utilise des filtres de convolution.")])
    state = build_agent_graph(llm=llm).invoke(create_initial_state("CNN ?"))
    assert state["iterations"] == 1
    assert state["tool_calls_requested"] == 0
    assert state["tools_used"] if "tools_used" in state else True
    assert state["tool_results"] == []
    assert state["sources"] == []
    assert state["status"] == "success"


def test_enchainement_de_deux_outils():
    llm = ScriptedLLM(
        [
            ai("", [tc("document_search", {"question": "Transformer"}, "d1")]),
            ai("", [tc("sql_search", {"question": "Combien d'algorithmes ?"}, "s1")]),
            ai("Synthèse combinant le document et la base SQLite."),
        ]
    )
    log: list[dict[str, Any]] = []
    tools = [
        make_fake_tool("document_search", [doc_payload()], calls_log=log),
        make_fake_tool("sql_search", [sql_payload()], calls_log=log),
        make_fake_tool("web_search", [], calls_log=log),
    ]
    state = build_agent_graph(llm=llm, tools_list=tools).invoke(
        create_initial_state("Documents + SQL ?")
    )
    assert [r["tool"] for r in state["tool_results"]] == ["document_search", "sql_search"]
    assert len(log) == 2
    assert state["iterations"] == 3
    assert state["tool_calls_executed"] == 2
    assert len(state["sources"]) == 2
    assert state["status"] == "success"


def test_enchainement_des_trois_outils():
    llm = ScriptedLLM(
        [
            ai("", [tc("document_search", {"question": "Random Forest"}, "d1")]),
            ai("", [tc("sql_search", {"question": "Applications du Random Forest"}, "s1")]),
            ai("", [tc("web_search", {"query": "Random Forest actualités", "search_type": "text", "max_results": 5}, "w1")]),
            ai("Synthèse des trois sources."),
        ]
    )
    log: list[dict[str, Any]] = []
    tools = [
        make_fake_tool("document_search", [doc_payload()], calls_log=log),
        make_fake_tool("sql_search", [sql_payload()], calls_log=log),
        make_fake_tool("web_search", [web_payload()], calls_log=log),
    ]
    state = build_agent_graph(llm=llm, tools_list=tools).invoke(
        create_initial_state("Trois sources ?")
    )
    assert [r["tool"] for r in state["tool_results"]] == [
        "document_search", "sql_search", "web_search"
    ]
    assert len(state["sources"]) == 3
    assert state["tool_calls_executed"] == 3
    assert state["iterations"] == 4
    assert state["status"] == "success"


def test_plusieurs_tool_calls_simultanes_dans_un_ai_message():
    llm = ScriptedLLM(
        [
            ai(
                "",
                [
                    tc("document_search", {"question": "Transformer"}, "p1"),
                    tc("sql_search", {"question": "Algorithmes"}, "p2"),
                ],
            ),
            ai("Les deux sources ont été consultées."),
        ]
    )
    log: list[dict[str, Any]] = []
    tools = [
        make_fake_tool("document_search", [doc_payload()], calls_log=log),
        make_fake_tool("sql_search", [sql_payload()], calls_log=log),
        make_fake_tool("web_search", [], calls_log=log),
    ]
    state = build_agent_graph(llm=llm, tools_list=tools).invoke(create_initial_state("Deux ?"))
    assert len(log) == 2
    assert [m.tool_call_id for m in state["messages"] if isinstance(m, ToolMessage)] == ["p1", "p2"]
    assert state["tool_calls_executed"] == 2
    assert state["status"] == "success"


def test_correction_appel_invalide_via_graphe_complet():
    llm = ScriptedLLM(
        [
            ai("", [tc("document_search", {"question": "attention", "scores": []}, "bad")]),
            ai("", [tc("document_search", {"question": "attention"}, "good")]),
            ai("Réponse après correction."),
        ]
    )
    log: list[dict[str, Any]] = []
    tools = [
        make_fake_tool("document_search", [doc_payload()], calls_log=log),
        make_fake_tool("sql_search", [], calls_log=log),
        make_fake_tool("web_search", [], calls_log=log),
    ]
    state = build_agent_graph(llm=llm, tools_list=tools).invoke(create_initial_state("Attention ?"))
    assert log == [{"question": "attention"}]
    assert state["tool_calls_requested"] == 2
    assert state["tool_calls_executed"] == 1
    assert state["tool_calls_rejected"] == 1
    assert state["invalid_correction_rounds"] == 1
    assert state["status"] == "success"


def test_limite_d_iterations_arret_controle():
    llm = ScriptedLLM(
        [ai("", [tc("document_search", {"question": f"q{i}"}, f"c{i}")]) for i in range(6)]
    )
    log: list[dict[str, Any]] = []
    tools = [
        make_fake_tool("document_search", [doc_payload() for _ in range(6)], calls_log=log),
        make_fake_tool("sql_search", [], calls_log=log),
        make_fake_tool("web_search", [], calls_log=log),
    ]
    limits = AgentLimits(max_iterations=2, max_tool_calls=6)
    state = build_agent_graph(llm=llm, tools_list=tools, limits=limits).invoke(
        create_initial_state("Question ?"), config={"recursion_limit": limits.effective_recursion_limit}
    )
    assert llm.call_count == 2
    assert state["iterations"] == 2
    assert state["stop_reason"] == "max_iterations"
    assert state["final_answer"] is None
    assert state["status"] in {"partial", "impossible"}


def test_limite_d_appels_d_outils_arret_controle():
    llm = ScriptedLLM(
        [
            ai("", [tc("document_search", {"question": f"q{i}"}, f"c{i}")]) for i in range(3)
        ]
    )
    log: list[dict[str, Any]] = []
    tools = [
        make_fake_tool("document_search", [doc_payload() for _ in range(3)], calls_log=log),
        make_fake_tool("sql_search", [], calls_log=log),
        make_fake_tool("web_search", [], calls_log=log),
    ]
    limits = AgentLimits(max_iterations=5, max_tool_calls=2)
    state = build_agent_graph(llm=llm, tools_list=tools, limits=limits).invoke(
        create_initial_state("Question ?"), config={"recursion_limit": limits.effective_recursion_limit}
    )
    assert state["tool_calls_executed"] == 2
    assert len(log) == 2
    assert state["tool_calls_rejected"] == 1
    assert state["stop_reason"] == "max_tool_calls"


def test_detection_boucle_repetitive_arret_controle():
    llm = ScriptedLLM(
        [
            ai("", [tc("document_search", {"question": "même question"}, "r1")]),
            ai("", [tc("document_search", {"question": "même question"}, "r2")]),
        ]
    )
    log: list[dict[str, Any]] = []
    tools = [
        make_fake_tool("document_search", [doc_payload(), doc_payload()], calls_log=log),
        make_fake_tool("sql_search", [], calls_log=log),
        make_fake_tool("web_search", [], calls_log=log),
    ]
    state = build_agent_graph(llm=llm, tools_list=tools).invoke(create_initial_state("Question ?"))
    assert len(log) == 1
    assert state["stop_reason"] == "repeated_tool_calls"
    assert state["has_unrecoverable_error"] is False or state["stop_reason"] is not None
    assert state["tool_results"][-1]["outcome"] == "rejected_repeated_call"


def test_arret_controle_sur_erreur_llm_sans_boucle():
    from src.agent.llm import AgentLLMConnectionError

    llm = ScriptedLLM([AgentLLMConnectionError("Ollama indisponible")])
    state = build_agent_graph(llm=llm).invoke(create_initial_state("Question ?"))
    assert state["stop_reason"] == "llm_connection_error"
    assert state["status"] == "blocked"
    assert llm.call_count == 1
    assert state["final_answer"] is None
    assert state["metrics"]["agent_llm_calls"] == 1


def test_absence_d_appel_reseau_a_l_import():
    code = (
        "import socket\n"
        "socket.socket.connect = lambda *a, **k: (_ for _ in ()).throw(AssertionError('reseau'))\n"
        "socket.socket.connect_ex = lambda *a, **k: (_ for _ in ()).throw(AssertionError('reseau'))\n"
        "import src.agent.state, src.agent.prompts, src.agent.nodes, src.agent.graph, src.agent.agent\n"
        "g = src.agent.graph.build_agent_graph(llm=object())\n"
        "print('OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", code],
        cwd=str(_PROJECT_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert "OK" in proc.stdout

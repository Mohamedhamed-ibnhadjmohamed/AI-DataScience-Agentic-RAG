"""Tests unitaires de l'interface Python et CLI du Single Agent (étape 6.8)."""

from __future__ import annotations

import json
from typing import Any

import pytest

from src.agent import agent as agent_module
from src.agent.agent import main, run_agent
from src.agent.graph import build_agent_graph
from src.agent.state import AgentLimits, create_initial_state
from tests.agent_test_utils import (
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


@pytest.fixture(autouse=True)
def _no_network(monkeypatch: pytest.MonkeyPatch):
    block_network(monkeypatch)


def _tools(log, *, document=None, sql=None, web=None):
    return [
        make_fake_tool("document_search", [document] if document is not None else [], calls_log=log),
        make_fake_tool("sql_search", [sql] if sql is not None else [], calls_log=log),
        make_fake_tool("web_search", [web] if web is not None else [], calls_log=log),
    ]


def test_structure_de_sortie_et_serialisation_json_stricte():
    llm = ScriptedLLM([ai("Réponse finale.", input_tokens=80, output_tokens=15)])
    result = run_agent("Question test ?", llm=llm)
    expected_keys = {
        "question", "status", "answer_completeness", "answer", "tools_used",
        "tool_results", "sources", "trace", "metrics", "stop_reason", "errors",
    }
    assert expected_keys <= set(result)
    assert result["question"] == "Question test ?"
    assert result["status"] == "success"
    assert result["answer"] == "Réponse finale."
    assert result["stop_reason"] == "final_answer"
    assert result["tools_used"] == []
    assert result["errors"] == []
    assert result["metrics"]["iterations"] == 1
    assert result["metrics"]["llm_calls"] == 1
    assert result["metrics"]["agent_llm_calls"] == 1
    assert result["metrics"]["tool_internal_llm_calls"] == 0
    assert result["metrics"]["tool_calls_requested"] == 0
    assert result["metrics"]["tool_calls_executed"] == 0
    assert result["metrics"]["tool_calls_rejected"] == 0
    assert result["metrics"]["input_tokens"] == 80
    assert result["metrics"]["output_tokens"] == 15
    assert result["metrics"]["execution_time_s"] >= 0.0
    assert json.loads(json.dumps(result, ensure_ascii=False, allow_nan=False)) == result


@pytest.mark.parametrize("bad", ["", "   ", "\n\t", None, 123])
def test_question_vide_ou_invalide_sans_llm_ni_outil(bad):
    called = {"llm": 0, "tools": 0}
    llm = ScriptedLLM([])
    graph = build_agent_graph(llm=llm)
    result = run_agent(bad, graph=graph)
    assert llm.call_count == 0
    assert called["llm"] == 0
    assert result["tools_used"] == []
    assert result["tool_results"] == []
    assert result["status"] == "impossible"
    assert result["answer"] is None
    assert result["metrics"]["llm_calls"] == 0
    assert result["metrics"]["tool_calls_executed"] == 0
    assert result["stop_reason"] in {"empty_question", "invalid_question"}
    assert result["errors"]


def test_question_trop_longue_rejetee_avant_graphe():
    result = run_agent("a" * 2500)
    assert result["stop_reason"] == "invalid_question"
    assert result["metrics"]["llm_calls"] == 0


def test_question_hors_perimetre_reponse_directe_sans_outil():
    llm = ScriptedLLM([ai("Je suis spécialisé en IA/Data Science et ne peux pas proposer de recette de cuisine.")])
    result = run_agent("Quelle recette de cuisine puis-je préparer ce soir ?", llm=llm)
    assert llm.call_count == 1
    assert result["tools_used"] == []
    assert result["sources"] == []
    assert "recette" in result["answer"].lower()
    assert result["status"] == "success"


def test_comptabilisation_separee_des_appels_llm_internes_sql_sans_double_comptage():
    llm = ScriptedLLM(
        [
            ai("", [tc("sql_search", {"question": "Combien d'algorithmes ?"}, "s1")], input_tokens=100, output_tokens=10),
            ai("20 algorithmes.", input_tokens=110, output_tokens=20),
        ]
    )
    log: list[dict[str, Any]] = []
    tools = _tools(log, sql=sql_payload(llm_calls=2, input_tokens=1200, output_tokens=45))
    result = run_agent("Combien d'algorithmes ?", llm=llm, tools_list=tools)

    m = result["metrics"]
    assert m["agent_llm_calls"] == 2
    assert m["tool_internal_llm_calls"] == 2
    assert m["llm_calls"] == 4  # total global, sans double comptage
    assert m["input_tokens"] == 100 + 110 + 1200
    assert m["output_tokens"] == 10 + 20 + 45
    assert m["tokens_complete"] is True
    assert result["tool_results"][0]["internal_llm_calls"] == 2
    assert len(log) == 1


def test_metriques_indisponibles_restent_null_et_sommes_partielles_exposees():
    first = ai("", [tc("sql_search", {"question": "Q"}, "s1")])
    first.usage_metadata = {"input_tokens": 50}  # output_tokens absent => donnée partielle
    llm = ScriptedLLM([first, ai("Réponse", input_tokens=60, output_tokens=12)])
    log: list[dict[str, Any]] = []
    tools = _tools(log, sql=sql_payload(llm_calls=1, input_tokens=300, output_tokens=40))
    result = run_agent("Q ?", llm=llm, tools_list=tools)
    m = result["metrics"]
    assert m["input_tokens"] is None
    assert m["output_tokens"] is None
    assert m["input_tokens_partial"] == 50 + 60 + 300
    assert m["output_tokens_partial"] == 12 + 40
    assert m["tokens_complete"] is False


def test_conservation_et_deduplication_des_sources_multi_outils():
    shared = {"source": "nlp.pdf", "page": 5, "reference": "nlp.pdf | page 5"}
    llm = ScriptedLLM(
        [
            ai(
                "",
                [
                    tc("document_search", {"question": "Transformer"}, "d1"),
                    tc("document_search", {"question": "Attention"}, "d2"),
                    tc("web_search", {"query": "LLM"}, "w1"),
                ],
            ),
            ai("Synthèse."),
        ]
    )
    log: list[dict[str, Any]] = []
    tools = _tools(
        log,
        document=doc_payload(sources=[shared]),
        web=web_payload(sources=[{"title": "T", "url": "https://example.org/1", "domain": "example.org"}]),
    )
    result = run_agent("Multi ?", llm=llm, tools_list=tools)
    assert result["tools_used"] == ["document_search", "web_search"]
    assert result["metrics"]["tool_calls_executed"] == 3
    assert len(result["sources"]) == 2
    assert result["sources"][0]["provenance"] == ["document_search"]
    assert result["sources"][1]["untrusted_external_content"] is True
    assert len(result["trace"]) >= 3


def test_reponse_partielle_honnête_si_recherche_infructueuse():
    llm = ScriptedLLM(
        [
            ai("", [tc("sql_search", {"question": "Astronomie ?"}, "s1")]),
            ai("Aucun algorithme n'est enregistré dans le domaine Astronomie dans la base SQLite."),
        ]
    )
    log: list[dict[str, Any]] = []
    tools = _tools(log, sql=sql_payload(status="no_results", sources=[], llm_calls=1))
    result = run_agent("Astronomie ?", llm=llm, tools_list=tools)
    assert result["status"] == "partial"
    assert result["answer_completeness"] == "partial"
    assert result["sources"] == []
    assert result["tool_results"][0]["outcome"] == "no_results"
    assert result["stop_reason"] == "final_answer"


def test_trace_des_appels_et_observations():
    llm = ScriptedLLM(
        [
            ai("", [tc("document_search", {"question": "Transformer"}, "t1")]),
            ai("Réponse fondée."),
        ]
    )
    log: list[dict[str, Any]] = []
    tools = _tools(log, document=doc_payload())
    result = run_agent("Transformer ?", llm=llm, tools_list=tools)
    events = [(t["node"], t["event"]) for t in result["trace"]]
    assert ("agent", "llm_response") in events
    assert ("tool_execution", "call_executed") in events
    assert ("finalize", "completed") in events
    executed = next(t for t in result["trace"] if t["event"] == "call_executed")
    assert executed["details"]["call_id"] == "t1"
    assert executed["details"]["outcome"] == "usable"


def test_cli_affiche_reponse_outils_sources_et_metriques(monkeypatch, capsys):
    monkeypatch.setattr(
        agent_module,
        "run_agent",
        lambda q: {
            "question": q,
            "status": "success",
            "answer_completeness": "complete",
            "answer": "Réponse CLI",
            "tools_used": ["document_search"],
            "sources": [{"tool": "document_search", "reference": "nlp.pdf | page 5"}],
            "trace": [],
            "metrics": {"iterations": 1, "llm_calls": 1},
            "stop_reason": "final_answer",
            "errors": [],
        },
    )
    code = main(["--question", "Test CLI"])
    out = capsys.readouterr().out
    assert code == 0
    assert "Réponse CLI" in out
    assert "document_search" in out
    assert "nlp.pdf | page 5" in out
    assert '"iterations": 1' in out

"""Tests du nouveau graphe, sans appels réels; à exécuter après installation."""
import json
import pytest
from langchain_core.messages import AIMessage
from src.agent.enhanced import normalize_tool_message, run_assistant
from agent_test_utils import ai, ScriptedLLM, make_fake_tool, doc_payload, tc

pytestmark = pytest.mark.unit

def review(decision, answer="Attention : produit scalaire normalisé.", note="Vérifier"):
    return ai(json.dumps({"decision":decision,"answer":answer,"note":note}))

def test_fallback_json():
    msg = ai('{"name":"document_search","arguments":{"question":"attention"}}')
    normalized = normalize_tool_message(msg)
    assert normalized.tool_calls[0]["name"] == "document_search"
    assert normalized.tool_calls[0]["args"] == {"question":"attention"}

def test_fallback_xml():
    msg = ai('<tool><name>document_search</name><arguments><argument><type>object</type><value>{"question":"attention"}</value></argument></arguments></tool>')
    assert normalize_tool_message(msg).tool_calls[0]["name"] == "document_search"

def test_normal_text_not_a_call():
    msg = ai('Le JSON {"name":"sql_search","arguments":{}} est un exemple.')
    assert normalize_tool_message(msg) is msg

def test_reflection_with_sources_and_memory():
    log = []
    doc = make_fake_tool("document_search", [doc_payload()], calls_log=log)
    decision = ScriptedLLM([ai(tool_calls=[tc("document_search",{"question":"attention"})]), ai("Réponse à vérifier")])
    reviewer = ScriptedLLM([review("accept")])
    result = run_assistant("Et l'attention ?", history=[{"question":"Transformer ?", "answer":"Architecture NLP."}],
                           decision_model=decision, review_model=reviewer, tools_list=[doc])
    assert result["status"] == "success"
    assert result["tools_used"] == ["document_search"]
    assert result["metrics"]["llm_calls"] == 3
    assert any("Transformer ?" == m.content for m in decision.prompts[0])
    assert any(t.get("node") == "reflection" for t in result["trace"])

def test_reformulation():
    log = []
    doc = make_fake_tool("document_search", [doc_payload(status="no_relevant_results",num_results=0), doc_payload()], calls_log=log)
    decision = ScriptedLLM([
        ai(tool_calls=[tc("document_search",{"question":"terme vague"})]), ai("Pas de réponse"),
        ai(tool_calls=[tc("document_search",{"question":"scaled dot product attention"},"call_2")]), ai("Réponse")])
    reviewer = ScriptedLLM([review("retry"), review("accept")])
    result = run_assistant("Explique attention", decision_model=decision, review_model=reviewer, tools_list=[doc])
    assert len(log)==2 and log[0]!=log[1]
    assert result["sources"]
    assert result["metrics"]["llm_calls"]==6

def test_no_source_never_accepts_factual_answer():
    decision = ScriptedLLM([ai("Une affirmation inventée"),ai("Encore inventée")])
    reviewer = ScriptedLLM([review("accept"),review("accept")])
    result = run_assistant("Explique l’IA", decision_model=decision, review_model=reviewer, tools_list=[])
    assert not result["sources"]
    assert result["status"]=="impossible"
    assert "sources suffisantes" in result["answer"]

def test_invalid_question_no_invocation():
    result = run_assistant(" ")
    assert result["metrics"]["llm_calls"]==0

"""Tests permanents du Web Tool LangChain `web_search` (étape 5.6).

Tests unitaires/sécurité : aucun réseau réel, aucun Ollama, aucun ChromaDB.
"""

from __future__ import annotations

import asyncio
import json
import math
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.messages import ToolMessage

from src.tools.web_tool import (
    TOOL_DESCRIPTION,
    TOOL_NAME,
    VALID_STATUSES,
    WebSearchInput,
    run_web_search,
    web_search,
)


def _service_result(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "query": "machine learning",
        "search_type": "text",
        "status": "success",
        "results": [
            {
                "title": "Machine learning - Wikipedia",
                "url": "https://en.wikipedia.org/wiki/Machine_learning",
                "snippet": "Machine learning is a field of AI.",
                "source": "en.wikipedia.org",
                "published_at": None,
                "search_type": "text",
                "domain": "en.wikipedia.org",
                "normalized_url": "https://en.wikipedia.org/wiki/Machine_learning",
                "source_type": "encyclopedia",
                "lexical_relevance_score": 0.8,
                "snippet_truncated": False,
                "title_truncated": False,
            }
        ],
        "sources": ["en.wikipedia.org"],
        "num_results": 1,
        "metadata": {
            "provider": "ddgs",
            "backend": None,
            "requested_results": 3,
            "raw_results_count": 1,
            "raw_list_truncated": False,
            "processed_results_limit": 50,
            "invalid_results_count": 0,
            "duplicate_results_count": 0,
            "filtered_results_count": 0,
            "returned_results_count": 1,
        },
        "search_calls": 1,
        "llm_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "execution_time_s": 0.12,
        "error": None,
        "error_type": None,
        "reason": None,
        "attempts": 1,
        "retry_count": 0,
        "network_time_s": 0.1,
        "processing_time_s": 0.01,
        "timeout_seconds": 10.0,
        "time_budget_seconds": 10.0,
        "external_content_untrusted": True,
        "security_warnings": [],
    }
    base.update(overrides)
    return base


def _assert_json_strict(payload: dict[str, Any]) -> str:
    dumped = json.dumps(payload, ensure_ascii=False, allow_nan=False)
    assert isinstance(dumped, str)
    return dumped


# ---------------------------------------------------------------------------
# Contrat / schéma
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestWebToolContract:
    def test_import_and_name(self):
        assert web_search.name == TOOL_NAME == "web_search"

    def test_description_mentions_modes_and_safety(self):
        desc = web_search.description.lower()
        assert "text" in desc and "news" in desc
        assert "extraits" in desc or "snippet" in desc
        assert "sources" in desc
        assert "ne pas" in desc

    def test_schema_required_and_defaults(self):
        schema = web_search.args_schema.model_json_schema()
        assert schema.get("required") == ["query"]
        props = schema["properties"]
        assert set(props.keys()) == {"query", "search_type", "max_results"}
        assert props["query"]["maxLength"] == 500
        assert props["search_type"]["default"] == "text"
        assert props["search_type"]["enum"] == ["text", "news"]
        assert props["max_results"]["default"] == 5
        assert props["max_results"]["minimum"] == 1
        assert props["max_results"]["maximum"] == 10
        assert schema.get("additionalProperties") is False

    def test_internal_params_not_exposed(self):
        props = web_search.args_schema.model_json_schema()["properties"]
        for forbidden in ("timeout", "backend", "retry", "max_retries", "time_budget_seconds", "timeout_seconds"):
            assert forbidden not in props

    def test_strict_types(self):
        with pytest.raises(Exception):
            WebSearchInput(query=123, search_type="text", max_results=3)  # type: ignore[arg-type]
        with pytest.raises(Exception):
            WebSearchInput(query="ok", search_type="text", max_results=True)  # type: ignore[arg-type]
        with pytest.raises(Exception):
            WebSearchInput(query="ok", search_type="text", max_results="3")  # type: ignore[arg-type]

    def test_extra_fields_forbidden(self):
        with pytest.raises(Exception):
            WebSearchInput(query="ok", search_type="text", max_results=3, timeout=10)  # type: ignore[call-arg]


@pytest.mark.unit
class TestWebToolInvocation:
    def test_direct_invocation_success(self):
        with patch("src.tools.web_tool.WebSearchService") as MockSvc:
            inst = MockSvc.return_value
            inst.search.return_value = _service_result()
            result = run_web_search("machine learning", "text", 3)
        assert result["status"] == "success"
        assert result["tool_name"] == "web_search"
        assert result["num_results"] == 1
        assert result["has_sufficient_context"] is True
        assert result["is_technical_error"] is False
        assert result["external_content_untrusted"] is True
        assert result["llm_calls"] == 0
        assert result["input_tokens"] == 0
        assert result["output_tokens"] == 0
        _assert_json_strict(result)

    def test_invoke_success(self):
        with patch("src.tools.web_tool.WebSearchService") as MockSvc:
            MockSvc.return_value.search.return_value = _service_result()
            result = web_search.invoke({"query": "machine learning", "search_type": "text", "max_results": 3})
        assert result["status"] == "success"
        _assert_json_strict(result)

    def test_ainvoke_success(self):
        async def _run():
            with patch("src.tools.web_tool.WebSearchService") as MockSvc:
                MockSvc.return_value.search.return_value = _service_result()
                return await web_search.ainvoke({"query": "machine learning", "search_type": "text", "max_results": 2})
        result = asyncio.run(_run())
        assert result["status"] == "success"

    def test_tool_call_invocation(self):
        with patch("src.tools.web_tool.WebSearchService") as MockSvc:
            MockSvc.return_value.search.return_value = _service_result()
            out = web_search.invoke({"name": "web_search", "args": {"query": "machine learning", "search_type": "text", "max_results": 3}, "id": "call_1", "type": "tool_call"})
        assert isinstance(out, ToolMessage)
        payload = json.loads(out.content)
        assert payload["status"] == "success"

    def test_toolmessage_transport_vs_business_status(self):
        with patch("src.tools.web_tool.WebSearchService") as MockSvc:
            MockSvc.return_value.search.return_value = _service_result(status="error", results=[], sources=[], num_results=0, error="timeout", error_type="TimeoutException")
            out = web_search.invoke({"name": "web_search", "args": {"query": "test", "search_type": "text", "max_results": 3}, "id": "call_2", "type": "tool_call"})
        assert isinstance(out, ToolMessage)
        assert out.status == "success"  # transport
        payload = json.loads(out.content)
        assert payload["status"] == "error"  # business

    def test_invalid_mode_via_invoke_handled(self):
        result = web_search.invoke({"query": "test", "search_type": "video", "max_results": 3})
        assert result["status"] == "invalid_query"
        assert result["is_technical_error"] is False

    def test_extra_field_via_invoke_handled(self):
        result = web_search.invoke({"query": "test", "search_type": "text", "max_results": 3, "timeout": 5})
        assert result["status"] == "invalid_query"

    def test_max_results_invalid_via_invoke_handled(self):
        result = web_search.invoke({"query": "test", "search_type": "text", "max_results": 0})
        assert result["status"] == "invalid_query"

    def test_parameter_transmission(self):
        with patch("src.tools.web_tool.WebSearchService") as MockSvc:
            inst = MockSvc.return_value
            inst.search.return_value = _service_result(search_type="news")
            run_web_search("llm news", "news", 7)
            inst.search.assert_called_once_with(query="llm news", search_type="news", max_results=7)

    def test_no_extra_retry_at_tool_level(self):
        with patch("src.tools.web_tool.WebSearchService") as MockSvc:
            inst = MockSvc.return_value
            inst.search.return_value = _service_result(status="error", results=[], sources=[], num_results=0, attempts=2, retry_count=1, search_calls=2, error_type="TimeoutException", error="timeout")
            result = run_web_search("test", "text", 3)
        assert MockSvc.call_count == 1
        assert inst.search.call_count == 1
        assert result["retry_count"] == 1


# ---------------------------------------------------------------------------
# 5.x Correctifs obligatoires (régression)
# ---------------------------------------------------------------------------


@pytest.mark.unit
class TestWebToolCorrections:
    def test_direct_invalid_type_not_forwarded_to_service(self):
        with patch("src.tools.web_tool.WebSearchService") as MockSvc:
            result = run_web_search(query=123, search_type="text", max_results=3)  # type: ignore[arg-type]
        assert result["status"] == "invalid_query"
        assert result["search_calls"] == 0
        MockSvc.assert_not_called()

    @pytest.mark.parametrize("bad_max", [True, False, "3", 1.5])
    def test_direct_invalid_max_results_not_forwarded(self, bad_max):
        with patch("src.tools.web_tool.WebSearchService") as MockSvc:
            result = run_web_search(query="ok", search_type="text", max_results=bad_max)  # type: ignore[arg-type]
        assert result["status"] == "invalid_query"
        MockSvc.assert_not_called()

    def test_nan_payload_becomes_structured_error(self):
        with patch("src.tools.web_tool.WebSearchService") as MockSvc:
            inst = MockSvc.return_value
            inst.search.return_value = _service_result(
                results=[{**_service_result()["results"][0], "lexical_relevance_score": float("nan")}],
            )
            # NaN inside nested value should be sanitized by _json_safe or rejected cleanly.
            result = run_web_search("q", "text", 3)
        _assert_json_strict(result)
        # Either sanitized to success with score None or clean error; but must be JSON strict.
        assert result["status"] in VALID_STATUSES

    def test_non_serializable_payload_returns_controlled_error(self):
        class Bad:
            pass
        with patch("src.tools.web_tool.WebSearchService") as MockSvc:
            inst = MockSvc.return_value
            inst.search.return_value = _service_result(metadata={"bad": Bad()})
            result = run_web_search("q", "text", 3)
        _assert_json_strict(result)
        # metadata is normalized; bad object becomes string or error. no crash.
        assert result["status"] in VALID_STATUSES

    def test_external_content_untrusted_forced_true(self):
        with patch("src.tools.web_tool.WebSearchService") as MockSvc:
            inst = MockSvc.return_value
            inst.search.return_value = _service_result(external_content_untrusted=False)
            result = run_web_search("q", "text", 3)
        assert result["external_content_untrusted"] is True

    @pytest.mark.parametrize("bad_results", [[None], [{}], [{"title": "x"}], [{"url": "https://example.com"}], "not-a-list"])
    def test_invalid_success_results_rejected(self, bad_results):
        with patch("src.tools.web_tool.WebSearchService") as MockSvc:
            inst = MockSvc.return_value
            inst.search.return_value = _service_result(results=bad_results, num_results=len(bad_results) if isinstance(bad_results, list) else 1)
            result = run_web_search("q", "text", 3)
        assert result["status"] == "error"
        assert result["error_type"] == "InvalidServiceResult"
        assert result["results"] == []
        assert result["sources"] == []

    def test_num_results_mismatch_rejected(self):
        with patch("src.tools.web_tool.WebSearchService") as MockSvc:
            inst = MockSvc.return_value
            inst.search.return_value = _service_result(num_results=99)
            result = run_web_search("q", "text", 3)
        assert result["status"] == "error"
        assert result["error_type"] == "InvalidServiceResult"

    def test_error_status_with_results_not_presented_as_proof(self):
        with patch("src.tools.web_tool.WebSearchService") as MockSvc:
            inst = MockSvc.return_value
            inst.search.return_value = _service_result(status="error", error="x", error_type="X")
            result = run_web_search("q", "text", 3)
        assert result["status"] == "error"
        assert result["results"] == []
        assert result["num_results"] == 0

    def test_no_results_status_with_results_not_presented_as_proof(self):
        with patch("src.tools.web_tool.WebSearchService") as MockSvc:
            inst = MockSvc.return_value
            inst.search.return_value = _service_result(status="no_results")
            result = run_web_search("q", "text", 3)
        assert result["status"] == "error"
        assert result["error_type"] == "InvalidServiceResult"

    def test_security_warnings_preserved(self):
        with patch("src.tools.web_tool.WebSearchService") as MockSvc:
            inst = MockSvc.return_value
            inst.search.return_value = _service_result(security_warnings=["Alerte: contenu suspect"])
            result = run_web_search("q", "text", 3)
        assert result["security_warnings"] == ["Alerte: contenu suspect"]

    def test_metrics_zero_vs_missing(self):
        with patch("src.tools.web_tool.WebSearchService") as MockSvc:
            inst = MockSvc.return_value
            raw = _service_result()
            del raw["network_time_s"]
            raw["processing_time_s"] = 0.0
            inst.search.return_value = raw
            result = run_web_search("q", "text", 3)
        # missing metric makes result inconsistent -> controlled error
        assert result["status"] == "error"
        assert result["error_type"] == "InvalidServiceResult"

    def test_llm_metrics_forced_zero(self):
        with patch("src.tools.web_tool.WebSearchService") as MockSvc:
            inst = MockSvc.return_value
            inst.search.return_value = _service_result(llm_calls=3, input_tokens=99, output_tokens=88)
            result = run_web_search("q", "text", 3)
        assert result["llm_calls"] == 0
        assert result["input_tokens"] == 0
        assert result["output_tokens"] == 0

    def test_secret_not_leaked_in_error(self):
        with patch("src.tools.web_tool.WebSearchService") as MockSvc:
            inst = MockSvc.return_value
            inst.search.side_effect = RuntimeError("token=SECRET123 password=hunter2 C:\\Users\\mhbm\\secret")
            result = run_web_search("q", "text", 3)
        dumped = json.dumps(result, ensure_ascii=False)
        assert "SECRET123" not in dumped
        assert "hunter2" not in dumped
        assert "mhbm" not in dumped
        assert result["status"] == "error"

    def test_requested_fields_sanitized(self):
        with patch("src.tools.web_tool.WebSearchService") as MockSvc:
            result = run_web_search(query="ok", search_type="text", max_results={"bad": "x"})  # type: ignore[arg-type]
        assert result["status"] == "invalid_query"
        _assert_json_strict(result)
        assert "bad" not in json.dumps(result)

    def test_service_timeout_and_budget_preserved_in_metadata(self):
        with patch("src.tools.web_tool.WebSearchService") as MockSvc:
            inst = MockSvc.return_value
            inst.search.return_value = _service_result(timeout_seconds=10.0, time_budget_seconds=10.0)
            result = run_web_search("q", "text", 3)
        assert result["metadata"].get("timeout_seconds") == 10.0
        assert result["metadata"].get("time_budget_seconds") == 10.0


@pytest.mark.unit
class TestWebToolEmptyQueryNoNetwork:
    def test_empty_query_no_ddgs_call(self, monkeypatch):
        # Real criterion: no network/DDGS call. Service may be instantiated.
        from ddgs import DDGS
        def boom(*a, **k):
            raise AssertionError("DDGS must not be called for empty query")
        monkeypatch.setattr(DDGS, "text", boom)
        monkeypatch.setattr(DDGS, "news", boom)
        result = run_web_search("", "text", 3)
        assert result["status"] == "empty_query"
        assert result["search_calls"] == 0
        assert result["attempts"] == 0
        assert result["retry_count"] == 0
        assert result["is_technical_error"] is False
        assert result["results"] == []
        _assert_json_strict(result)

    def test_whitespace_query_no_ddgs_call(self, monkeypatch):
        from ddgs import DDGS
        monkeypatch.setattr(DDGS, "text", lambda *a, **k: (_ for _ in ()).throw(AssertionError("DDGS.text called")))
        monkeypatch.setattr(DDGS, "news", lambda *a, **k: (_ for _ in ()).throw(AssertionError("DDGS.news called")))
        result = run_web_search("   ", "text", 3)
        assert result["status"] == "empty_query"
        assert result["search_calls"] == 0


@pytest.mark.unit
class TestWebToolStatuses:
    def test_success_status_contract(self):
        with patch("src.tools.web_tool.WebSearchService") as MockSvc:
            MockSvc.return_value.search.return_value = _service_result()
            result = run_web_search("machine learning", "text", 3)
        assert result["status"] == "success"
        assert result["has_sufficient_context"] is True
        assert result["is_technical_error"] is False
        assert isinstance(result["sources"], list) and len(result["sources"]) == 1
        src = result["sources"][0]
        for key in ["title", "url", "normalized_url", "domain", "source", "source_type", "published_at"]:
            assert key in src
        assert result["sources"][0]["url"] == result["results"][0]["url"]
        _assert_json_strict(result)

    def test_no_results_status(self):
        with patch("src.tools.web_tool.WebSearchService") as MockSvc:
            MockSvc.return_value.search.return_value = _service_result(status="no_results", results=[], sources=[], num_results=0, reason="Aucun résultat.", metadata={})
            result = run_web_search("rare query", "text", 3)
        assert result["status"] == "no_results"
        assert result["has_sufficient_context"] is False
        assert result["is_technical_error"] is False
        assert result["results"] == []
        assert result["sources"] == []

    def test_invalid_query_status(self):
        with patch("src.tools.web_tool.WebSearchService") as MockSvc:
            MockSvc.return_value.search.return_value = _service_result(status="invalid_query", results=[], sources=[], num_results=0, error="bad", error_type="InvalidSearchType", search_calls=0, attempts=0, retry_count=0)
            result = run_web_search("q", "images", 3)
        assert result["status"] == "invalid_query"
        assert result["is_technical_error"] is False

    def test_error_status(self):
        with patch("src.tools.web_tool.WebSearchService") as MockSvc:
            MockSvc.return_value.search.return_value = _service_result(status="error", results=[], sources=[], num_results=0, error="timeout", error_type="TimeoutException")
            result = run_web_search("q", "text", 3)
        assert result["status"] == "error"
        assert result["is_technical_error"] is True
        assert result["has_sufficient_context"] is False

    def test_success_without_exploitable_snippet_has_no_context(self):
        with patch("src.tools.web_tool.WebSearchService") as MockSvc:
            MockSvc.return_value.search.return_value = _service_result(results=[{**_service_result()["results"][0], "snippet": None}])
            result = run_web_search("q", "text", 3)
        assert result["status"] == "success"
        assert result["has_sufficient_context"] is False
        assert result["num_results"] == 1

    def test_news_date_preserved(self):
        news_item = {**_service_result()["results"][0], "published_at": "2027-01-01T00:00:00+00:00", "search_type": "news", "source": "NewsSite"}
        with patch("src.tools.web_tool.WebSearchService") as MockSvc:
            MockSvc.return_value.search.return_value = _service_result(search_type="news", results=[news_item], sources=["NewsSite"])
            result = run_web_search("llm", "news", 3)
        assert result["results"][0]["published_at"] == "2027-01-01T00:00:00+00:00"
        assert result["sources"][0]["published_at"] == "2027-01-01T00:00:00+00:00"

    def test_no_fictive_sources(self):
        with patch("src.tools.web_tool.WebSearchService") as MockSvc:
            MockSvc.return_value.search.return_value = _service_result(status="no_results", results=[], sources=[], num_results=0)
            result = run_web_search("q", "text", 3)
        assert result["sources"] == []
        assert result["results"] == []


@pytest.mark.unit
class TestWebToolNonRegression:
    def test_import_all_three_tools(self):
        from src.tools import document_search as ds, sql_search as ss, web_search as ws
        assert ds.name == "document_search"
        assert ss.name == "sql_search"
        assert ws.name == "web_search"

    def test_schemas_preserved(self):
        from src.tools import document_search as ds, sql_search as ss
        ds_schema = ds.args_schema.model_json_schema()
        ss_schema = ss.args_schema.model_json_schema()
        assert list(ds_schema["properties"].keys()) == ["question"]
        assert list(ss_schema["properties"].keys()) == ["question"]
        ws_schema = web_search.args_schema.model_json_schema()
        assert list(ws_schema["properties"].keys()) == ["query", "search_type", "max_results"]

    def test_no_ollama_import_or_call(self):
        # The web tool module must not import ollama.
        import src.tools.web_tool as wt
        assert not hasattr(wt, "ollama")
        assert "ollama" not in wt.__dict__

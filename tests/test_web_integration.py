"""Tests d'intégration réelle du Web Tool (étape 5.6).

Ces tests effectuent de vraies recherches DDGS.
Ils sont désactivés par défaut et ne doivent pas s'exécuter en CI/unitaire.

Activation explicite :
    $env:RUN_WEB_INTEGRATION="1"
    .\\.venv\\Scripts\\python.exe -m pytest tests/test_web_integration.py -m integration -v
"""

from __future__ import annotations

import json
import os
import time

import pytest

from src.tools.web_tool import run_web_search


RUN_WEB_INTEGRATION = os.environ.get("RUN_WEB_INTEGRATION") == "1"
pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not RUN_WEB_INTEGRATION, reason="Integration Web desactivee (definir RUN_WEB_INTEGRATION=1)."),
]


def _assert_common_contract(result: dict) -> None:
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    assert result["tool_name"] == "web_search"
    assert result["status"] in {"success", "no_results", "empty_query", "invalid_query", "error"}
    assert isinstance(result["results"], list)
    assert isinstance(result["sources"], list)
    assert result["num_results"] == len(result["results"])
    assert result["llm_calls"] == 0
    assert result["input_tokens"] == 0
    assert result["output_tokens"] == 0
    assert result["external_content_untrusted"] is True
    assert isinstance(result["search_calls"], int)
    assert isinstance(result["attempts"], int)
    assert isinstance(result["retry_count"], int)
    assert result["retry_count"] <= 1
    assert result["search_calls"] == result["attempts"]
    for src in result["sources"]:
        assert isinstance(src, dict)
        assert isinstance(src.get("url"), str) and src["url"].startswith("http")


def _run_case(query: str, search_type: str = "text", max_results: int = 3) -> dict:
    t0 = time.perf_counter()
    result = run_web_search(query=query, search_type=search_type, max_results=max_results)
    result["_wall_time_s"] = round(time.perf_counter() - t0, 4)
    _assert_common_contract(result)
    return result


class TestWebIntegrationReal:
    def test_t1_general_ml(self):
        r = _run_case("Machine Learning artificial intelligence", "text", 3)
        assert r["status"] in {"success", "no_results", "error"}
        if r["status"] == "success":
            assert r["num_results"] >= 1
            assert r["is_technical_error"] is False

    def test_t2_scientific_paper(self):
        r = _run_case("Attention Is All You Need Transformer paper", "text", 3)
        assert r["status"] in {"success", "no_results", "error"}
        if r["status"] == "success":
            assert any("arxiv" in (s.get("domain") or "") or "wikipedia" in (s.get("domain") or "") or s.get("url") for s in r["sources"])

    def test_t3_official_doc(self):
        r = _run_case("PyTorch official documentation neural networks", "text", 3)
        assert r["status"] in {"success", "no_results", "error"}

    def test_t4_news_llm(self):
        r = _run_case("Latest large language model research", "news", 3)
        assert r["status"] in {"success", "no_results", "error"}
        if r["status"] == "success":
            # news mode should expose published_at when provider gives it
            assert any(item.get("published_at") for item in r["results"])

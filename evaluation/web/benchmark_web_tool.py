"""Benchmark reproductible du Web Search Tool (étape 5.7).

Exécute les 20 cas définis dans benchmark_queries.json via le Web Tool existant
(run_web_search / web_search). Ne modifie pas le moteur de recherche.

Contraintes respectées:
- aucune recherche parallèle
- une seule exécution par cas
- intervalle entre recherches réseau
- pas de retry manuel hors retries internes du service
- E3/E4 exécutés sans réseau (validation locale)
"""

from __future__ import annotations

import csv
import json
import platform
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

# Permet l'exécution depuis le repo racine.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.tools.web_tool import TOOL_NAME, run_web_search, web_search  # noqa: E402
from src.web_search_service import (  # noqa: E402
    DEFAULT_MAX_RESULTS,
    DEFAULT_TIMEOUT_SECONDS,
    MAX_TIMEOUT_SECONDS,
    WebSearchService,
)

EVAL_DIR = Path(__file__).resolve().parent
QUERIES_PATH = EVAL_DIR / "benchmark_queries.json"
RESULTS_ROOT = EVAL_DIR / "results"
NETWORK_SLEEP_SECONDS = 3.0


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def iso_z(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def safe_float(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        v = float(value)
        if v != v or v in (float("inf"), float("-inf")):
            return None
        return v
    return None


def safe_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    return None


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if value != value or value in (float("inf"), float("-inf")):
            return None
        return value
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return str(value)


def normalize_domain(url: str | None) -> str | None:
    if not isinstance(url, str) or not url.strip():
        return None
    try:
        host = urlsplit(url).hostname
    except Exception:
        return None
    return host.lower() if host else None


def load_cases(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = data.get("cases")
    if not isinstance(cases, list) or len(cases) != 20:
        raise ValueError("benchmark_queries.json doit contenir exactement 20 cas.")
    required = {
        "query_id",
        "category",
        "category_name",
        "query",
        "search_type",
        "max_results",
        "objective",
        "expected_theme",
        "reference_domains",
        "evaluation_criteria",
        "expected_behavior",
    }
    ids = set()
    for case in cases:
        missing = required - set(case.keys())
        if missing:
            raise ValueError(f"Cas {case.get('query_id')} incomplet: {sorted(missing)}")
        qid = case["query_id"]
        if qid in ids:
            raise ValueError(f"query_id dupliqué: {qid}")
        ids.add(qid)
    return cases


def detect_versions() -> dict[str, Any]:
    import ddgs
    import langchain
    import langchain_core
    import pandas
    import matplotlib

    versions = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "ddgs": getattr(ddgs, "__version__", "unknown"),
        "langchain": getattr(langchain, "__version__", "unknown"),
        "langchain_core": getattr(langchain_core, "__version__", "unknown"),
        "pandas": getattr(pandas, "__version__", "unknown"),
        "matplotlib": matplotlib.__version__,
    }
    return versions


def make_run_dir() -> Path:
    base = utc_now().strftime("%Y%m%dT%H%M%SZ")
    candidate = RESULTS_ROOT / base
    suffix = 1
    while candidate.exists():
        candidate = RESULTS_ROOT / f"{base}_{suffix:02d}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)
    (candidate / "figures").mkdir(parents=True, exist_ok=True)
    return candidate


def is_local_validation_case(case: dict[str, Any]) -> bool:
    # E3/E4 doivent être exécutés sans réseau (validation locale).
    return case["query_id"] in {"E3", "E4"}


def reference_domain_match(domain: str | None, reference_domains: list[str]) -> bool:
    if not domain:
        return False
    d = domain.lower()
    for ref in reference_domains:
        r = str(ref).lower().strip()
        if not r:
            continue
        if d == r or d.endswith("." + r):
            return True
    return False


def main() -> int:
    cases = load_cases(QUERIES_PATH)
    run_dir = make_run_dir()
    run_started = utc_now()

    versions = detect_versions()
    config = {
        "run_id": run_dir.name,
        "run_started_at_utc": iso_z(run_started),
        "tool_name": TOOL_NAME,
        "tool_function": "src.tools.web_tool.run_web_search",
        "langchain_tool_invoke_tested": False,
        "max_results_per_case": 5,
        "runs_per_case": 1,
        "execution_mode": "sequential",
        "network_sleep_seconds_between_network_cases": NETWORK_SLEEP_SECONDS,
        "retry_policy_note": "Aucun retry manuel ajouté; seuls les retries internes existants du WebSearchService sont comptabilisés.",
        "backend_changed_for_benchmark": False,
        "ddgs_timeout_seconds_default": DEFAULT_TIMEOUT_SECONDS,
        "ddgs_timeout_seconds_max": MAX_TIMEOUT_SECONDS,
        "service_default_max_results": DEFAULT_MAX_RESULTS,
        "notes": [
            "Les cas E3/E4 sont des validations locales sans réseau.",
            "Les contenus Web sont non fiables et non vérifiés automatiquement.",
            "Les résultats peuvent varier entre exécutions (dépendance fournisseur/réseau).",
        ],
        "versions": versions,
    }

    # Vérification rapide du contrat d'invocation LangChain (sans réseau) pour traçabilité.
    lc_check = web_search.invoke({"query": "", "search_type": "text", "max_results": 5})
    config["langchain_tool_invoke_tested"] = bool(isinstance(lc_check, dict) and lc_check.get("status") == "empty_query")

    raw_records: list[dict[str, Any]] = []
    benchmark_rows: list[dict[str, Any]] = []
    source_rows: list[dict[str, Any]] = []

    network_cases_executed = 0
    for index, case in enumerate(cases):
        qid = case["query_id"]
        is_local = is_local_validation_case(case)
        started_wall = utc_now()
        t0 = time.perf_counter()
        result: dict[str, Any]
        error_capture: str | None = None
        try:
            result = run_web_search(
                query=case["query"],
                search_type=case["search_type"],
                max_results=case["max_results"],
            )
        except Exception as exc:  # ne devrait pas arriver
            result = {
                "status": "error",
                "message": "Exception non capturée par run_web_search (anomalie).",
                "results": [],
                "sources": [],
                "num_results": 0,
                "has_sufficient_context": False,
                "is_technical_error": True,
                "search_calls": None,
                "attempts": None,
                "retry_count": None,
                "llm_calls": None,
                "input_tokens": None,
                "output_tokens": None,
                "network_time_s": None,
                "processing_time_s": None,
                "execution_time_s": None,
                "error": str(exc),
                "error_type": type(exc).__name__,
                "metadata": {},
                "security_warnings": [],
            }
            error_capture = f"{type(exc).__name__}: {exc}"
        wall_time_s = round(time.perf_counter() - t0, 6)
        ended_wall = utc_now()

        if not is_local:
            network_cases_executed += 1

        results = result.get("results") if isinstance(result.get("results"), list) else []
        sources = result.get("sources") if isinstance(result.get("sources"), list) else []
        metadata = result.get("metadata") if isinstance(result.get("metadata"), dict) else {}

        raw_results_count = safe_int(metadata.get("raw_results_count"))
        invalid_results_count = safe_int(metadata.get("invalid_results_count"))
        duplicate_results_count = safe_int(metadata.get("duplicate_results_count"))
        filtered_results_count = safe_int(metadata.get("filtered_results_count"))
        returned_results_count = safe_int(metadata.get("returned_results_count"))
        if returned_results_count is None:
            returned_results_count = safe_int(result.get("num_results"))

        domains = []
        results_with_snippets = 0
        results_with_dates = 0
        lexical_scores: list[float] = []
        for item in results:
            if not isinstance(item, dict):
                continue
            domain = item.get("domain") if isinstance(item.get("domain"), str) else normalize_domain(item.get("url"))
            if domain:
                domains.append(domain.lower())
            snippet = item.get("snippet")
            if isinstance(snippet, str) and snippet.strip():
                results_with_snippets += 1
            published_at = item.get("published_at")
            if isinstance(published_at, str) and published_at.strip():
                results_with_dates += 1
            score = safe_float(item.get("lexical_relevance_score"))
            if score is not None:
                lexical_scores.append(score)

        unique_domains_count = len(set(domains))
        mean_lexical_relevance = round(sum(lexical_scores) / len(lexical_scores), 6) if lexical_scores else None

        service_execution_time_s = safe_float(metadata.get("service_execution_time_s"))
        timeout_seconds = safe_float(metadata.get("timeout_seconds"))
        time_budget_seconds = safe_float(metadata.get("time_budget_seconds"))

        row = {
            "query_id": qid,
            "category": case["category"],
            "category_name": case["category_name"],
            "query": case["query"],
            "search_type": case["search_type"],
            "requested_max_results": case["max_results"],
            "status": result.get("status"),
            "num_results": safe_int(result.get("num_results")),
            "has_sufficient_context": result.get("has_sufficient_context"),
            "is_technical_error": result.get("is_technical_error"),
            "execution_time_s": safe_float(result.get("execution_time_s")),
            "wall_time_s": wall_time_s,
            "service_execution_time_s": service_execution_time_s,
            "network_time_s": safe_float(result.get("network_time_s")),
            "processing_time_s": safe_float(result.get("processing_time_s")),
            "search_calls": safe_int(result.get("search_calls")),
            "attempts": safe_int(result.get("attempts")),
            "retry_count": safe_int(result.get("retry_count")),
            "timeout_seconds": timeout_seconds,
            "time_budget_seconds": time_budget_seconds,
            "llm_calls": safe_int(result.get("llm_calls")),
            "input_tokens": safe_int(result.get("input_tokens")),
            "output_tokens": safe_int(result.get("output_tokens")),
            "raw_results_count": raw_results_count,
            "invalid_results_count": invalid_results_count,
            "duplicate_results_count": duplicate_results_count,
            "filtered_results_count": filtered_results_count,
            "returned_results_count": returned_results_count,
            "unique_domains_count": unique_domains_count,
            "results_with_snippets": results_with_snippets,
            "results_with_dates": results_with_dates,
            "mean_lexical_relevance": mean_lexical_relevance,
            "security_warnings_count": len(result.get("security_warnings") or []) if isinstance(result.get("security_warnings"), list) else None,
            "error_type": result.get("error_type"),
            "error": result.get("error"),
            "reason": result.get("reason"),
            "is_local_validation_case": is_local,
            "started_at_utc": iso_z(started_wall),
            "ended_at_utc": iso_z(ended_wall),
            "benchmark_exception": error_capture,
        }
        benchmark_rows.append(row)

        raw_records.append(
            {
                "case": case,
                "execution": {
                    "is_local_validation_case": is_local,
                    "started_at_utc": iso_z(started_wall),
                    "ended_at_utc": iso_z(ended_wall),
                    "wall_time_s": wall_time_s,
                },
                "result": json_safe(result),
            }
        )

        for rank, item in enumerate(results, start=1):
            if not isinstance(item, dict):
                continue
            domain = item.get("domain") if isinstance(item.get("domain"), str) else normalize_domain(item.get("url"))
            ref_domains = [str(x) for x in (case.get("reference_domains") or [])]
            source_rows.append(
                {
                    "query_id": qid,
                    "category": case["category"],
                    "search_type": case["search_type"],
                    "rank": rank,
                    "title": item.get("title"),
                    "url": item.get("url"),
                    "normalized_url": item.get("normalized_url"),
                    "domain": domain,
                    "source": item.get("source"),
                    "source_type": item.get("source_type"),
                    "snippet": item.get("snippet"),
                    "published_at": item.get("published_at"),
                    "lexical_relevance_score": safe_float(item.get("lexical_relevance_score")),
                    "snippet_truncated": item.get("snippet_truncated"),
                    "title_truncated": item.get("title_truncated"),
                    "reference_domain_match": reference_domain_match(domain, ref_domains),
                    "reference_domains_expected": "|".join(ref_domains),
                }
            )

        print(f"[{index+1}/20] {qid} status={result.get('status')} num_results={result.get('num_results')} wall={wall_time_s}s")

        # Pause entre recherches réseau (pas après le dernier cas, pas pour local-only si inutile).
        next_case = cases[index + 1] if index + 1 < len(cases) else None
        if next_case is not None and not is_local and not is_local_validation_case(next_case):
            time.sleep(NETWORK_SLEEP_SECONDS)
        elif next_case is not None and not is_local and is_local_validation_case(next_case):
            # Pas de besoin de pause avant une validation locale.
            pass
        elif next_case is not None and is_local and not is_local_validation_case(next_case):
            # Pas de pause avant la première requête réseau.
            pass

    run_ended = utc_now()
    config["run_ended_at_utc"] = iso_z(run_ended)
    config["run_duration_s"] = round((run_ended - run_started).total_seconds(), 6)
    config["network_cases_count"] = sum(1 for c in cases if not is_local_validation_case(c))
    config["local_validation_cases_count"] = sum(1 for c in cases if is_local_validation_case(c))

    # Sauvegardes
    (run_dir / "raw_results.json").write_text(
        json.dumps(
            {
                "config": json_safe(config),
                "records": json_safe(raw_records),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    benchmark_fields = list(benchmark_rows[0].keys()) if benchmark_rows else []
    with (run_dir / "benchmark_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=benchmark_fields)
        writer.writeheader()
        for row in benchmark_rows:
            writer.writerow(row)

    source_fields = list(source_rows[0].keys()) if source_rows else [
        "query_id","category","search_type","rank","title","url","normalized_url","domain","source","source_type","snippet","published_at","lexical_relevance_score","snippet_truncated","title_truncated","reference_domain_match","reference_domains_expected"
    ]
    with (run_dir / "retrieved_sources.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=source_fields)
        writer.writeheader()
        for row in source_rows:
            writer.writerow(row)

    # Résumé minimal pour l'analyse (l'analyse détaillée est faite par analyze_web_results.py)
    summary = {
        "run_id": run_dir.name,
        "run_started_at_utc": config["run_started_at_utc"],
        "run_ended_at_utc": config["run_ended_at_utc"],
        "total_cases": len(benchmark_rows),
        "network_cases": config["network_cases_count"],
        "local_validation_cases": config["local_validation_cases_count"],
        "statuses": {},
        "versions": versions,
    }
    for row in benchmark_rows:
        status = str(row.get("status"))
        summary["statuses"][status] = summary["statuses"].get(status, 0) + 1
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"RUN_DIR={run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

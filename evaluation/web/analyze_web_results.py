"""Analyse des résultats du benchmark Web Search Tool (étape 5.7).

Produit:
- summary.json (détaillé)
- report.md
- figures/*.png

Usage:
  python evaluation/web/analyze_web_results.py <run_dir>
Si run_dir absent, prend le dernier dossier sous evaluation/web/results/.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def to_float(v: Any) -> float | None:
    if v is None or (isinstance(v, str) and v.strip() == ""):
        return None
    if isinstance(v, bool):
        return None
    try:
        x = float(v)
    except Exception:
        return None
    if math.isnan(x) or math.isinf(x):
        return None
    return x


def to_int(v: Any) -> int | None:
    if v is None or (isinstance(v, str) and v.strip() == ""):
        return None
    if isinstance(v, bool):
        return None
    try:
        if isinstance(v, float) and not v.is_integer():
            return None
        return int(v)
    except Exception:
        return None


def series_stats(values: list[float]) -> dict[str, Any]:
    vals = [float(v) for v in values if v is not None and not math.isnan(float(v)) and not math.isinf(float(v))]
    if not vals:
        return {"count": 0, "mean": None, "median": None, "min": None, "max": None, "p95": None}
    vals_sorted = sorted(vals)
    if len(vals_sorted) == 1:
        p95 = vals_sorted[0]
    else:
        k = 0.95 * (len(vals_sorted) - 1)
        f = math.floor(k)
        c = math.ceil(k)
        p95 = vals_sorted[int(k)] if f == c else vals_sorted[f] + (vals_sorted[c] - vals_sorted[f]) * (k - f)
    return {
        "count": len(vals),
        "mean": round(statistics.fmean(vals), 6),
        "median": round(statistics.median(vals), 6),
        "min": round(min(vals), 6),
        "max": round(max(vals), 6),
        "p95": round(p95, 6),
    }


def parse_dt(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    fmts = ["%Y-%m-%dT%H:%M:%S.%f%z", "%Y-%m-%dT%H:%M:%S%z", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"]
    for fmt in fmts:
        try:
            dt = datetime.strptime(text, fmt)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.astimezone(timezone.utc)
        except Exception:
            pass
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def safe_div(num: float, den: float) -> float | None:
    return round(num / den, 6) if den else None


def md_table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        vals = []
        for v in row:
            s = "" if v is None else str(v).replace("\n", " ").replace("|", "\\|")
            vals.append(s)
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def pick_run_dir(arg: str | None) -> Path:
    base = ROOT / "evaluation" / "web" / "results"
    if arg:
        p = Path(arg)
        if not p.is_absolute():
            p = (ROOT / p).resolve()
        if not p.exists():
            raise SystemExit(f"Run dir introuvable: {p}")
        return p
    runs = [p for p in base.iterdir() if p.is_dir()]
    if not runs:
        raise SystemExit("Aucun run trouvé dans evaluation/web/results")
    return sorted(runs)[-1]


def load_rows(run_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    raw = read_json(run_dir / "raw_results.json")
    config = raw.get("config", {})
    bench_rows = list(csv.DictReader((run_dir / "benchmark_results.csv").open("r", encoding="utf-8")))
    src_rows = list(csv.DictReader((run_dir / "retrieved_sources.csv").open("r", encoding="utf-8")))
    return config, bench_rows, src_rows


def classify_status_network(row: dict[str, Any]) -> str:
    status = row.get("status")
    if status == "success":
        return "success"
    if status == "no_results":
        return "no_results"
    if status == "error":
        return "technical_error"
    return str(status)


def main() -> int:
    run_dir = pick_run_dir(sys.argv[1] if len(sys.argv) > 1 else None)
    config, bench_rows, src_rows = load_rows(run_dir)

    for row in bench_rows:
        for k in ["requested_max_results", "num_results", "search_calls", "attempts", "retry_count", "llm_calls", "input_tokens", "output_tokens", "raw_results_count", "invalid_results_count", "duplicate_results_count", "filtered_results_count", "returned_results_count", "unique_domains_count", "results_with_snippets", "results_with_dates", "security_warnings_count"]:
            row[k] = to_int(row.get(k))
        for k in ["execution_time_s", "wall_time_s", "service_execution_time_s", "network_time_s", "processing_time_s", "timeout_seconds", "time_budget_seconds", "mean_lexical_relevance"]:
            row[k] = to_float(row.get(k))
        row["has_sufficient_context"] = str(row.get("has_sufficient_context")).lower() == "true"
        row["is_technical_error"] = str(row.get("is_technical_error")).lower() == "true"
        row["is_local_validation_case"] = str(row.get("is_local_validation_case")).lower() == "true"

    for row in src_rows:
        row["rank"] = to_int(row.get("rank"))
        row["lexical_relevance_score"] = to_float(row.get("lexical_relevance_score"))
        row["snippet_truncated"] = str(row.get("snippet_truncated")).lower() == "true"
        row["title_truncated"] = str(row.get("title_truncated")).lower() == "true"
        row["reference_domain_match"] = str(row.get("reference_domain_match")).lower() == "true"

    local_rows = [r for r in bench_rows if r["is_local_validation_case"]]
    network_rows = [r for r in bench_rows if not r["is_local_validation_case"]]
    news_rows = [r for r in network_rows if r.get("category") == "D"]

    latencies = [r["execution_time_s"] for r in network_rows if r["execution_time_s"] is not None]
    net_times = [r["network_time_s"] for r in network_rows if r["network_time_s"] is not None]
    proc_times = [r["processing_time_s"] for r in network_rows if r["processing_time_s"] is not None]

    status_counts = Counter(classify_status_network(r) for r in network_rows)
    success_n = status_counts.get("success", 0)
    no_results_n = status_counts.get("no_results", 0)
    tech_error_n = status_counts.get("technical_error", 0)
    not_executed_n = 0
    network_den = len(network_rows)

    total_search_calls = sum(r["search_calls"] for r in network_rows if r["search_calls"] is not None)
    total_retries = sum(r["retry_count"] for r in network_rows if r["retry_count"] is not None)
    total_attempts = sum(r["attempts"] for r in network_rows if r["attempts"] is not None)
    timeout_count = sum(1 for r in network_rows if (r.get("error_type") == "TimeoutException") or (isinstance(r.get("error"), str) and "timeout" in r.get("error", "").lower()))
    rate_limit_count = sum(1 for r in network_rows if (r.get("error_type") == "RatelimitException") or (isinstance(r.get("error"), str) and "rate limit" in r.get("error", "").lower()))
    provider_error_count = sum(1 for r in network_rows if r["is_technical_error"])

    llm_calls_total = sum(r["llm_calls"] for r in bench_rows if r["llm_calls"] is not None)
    input_tokens_total = sum(r["input_tokens"] for r in bench_rows if r["input_tokens"] is not None)
    output_tokens_total = sum(r["output_tokens"] for r in bench_rows if r["output_tokens"] is not None)

    latency_by_cat: dict[str, Any] = {}
    for cat in ["A", "B", "C", "D", "E"]:
        cat_rows = [r for r in network_rows if r.get("category") == cat]
        latency_by_cat[cat] = {"n": len(cat_rows), "execution_time_s": series_stats([r["execution_time_s"] for r in cat_rows if r["execution_time_s"] is not None])}

    lex_values = [r["mean_lexical_relevance"] for r in network_rows if r["mean_lexical_relevance"] is not None]
    lex_global = series_stats(lex_values)
    lex_by_cat = {}
    for cat in ["A", "B", "C", "D", "E"]:
        vals = [r["mean_lexical_relevance"] for r in network_rows if r.get("category") == cat and r["mean_lexical_relevance"] is not None]
        lex_by_cat[cat] = series_stats(vals)

    total_sources = len(src_rows)
    unique_domains = sorted({(r.get("domain") or "").lower() for r in src_rows if r.get("domain")})
    source_type_counts = Counter((r.get("source_type") or "unknown") for r in src_rows)
    results_with_snippets = sum(1 for r in src_rows if isinstance(r.get("snippet"), str) and r.get("snippet").strip())
    results_with_dates = sum(1 for r in src_rows if isinstance(r.get("published_at"), str) and r.get("published_at").strip())

    # reference presence B/C
    cases_data = read_json(ROOT / "evaluation/web/benchmark_queries.json")["cases"]
    ref_presence = {}
    for cat in ["B", "C"]:
        details = []
        for case_row in [r for r in network_rows if r.get("category") == cat]:
            qid = case_row["query_id"]
            case_sources = [s for s in src_rows if s.get("query_id") == qid]
            matched = [s for s in case_sources if s.get("reference_domain_match")]
            ref_domains = next((c.get("reference_domains") for c in cases_data if c["query_id"] == qid), [])
            details.append({
                "query_id": qid,
                "reference_domains_expected": ref_domains,
                "has_reference_domain_match": len(matched) > 0,
                "matched_domains": sorted({s.get("domain") for s in matched if s.get("domain")}),
                "returned_domains": sorted({s.get("domain") for s in case_sources if s.get("domain")}),
            })
        ref_presence[cat] = details

    run_dt = parse_dt(config.get("run_started_at_utc")) or datetime.now(timezone.utc)
    news_case_summaries = []
    for case_row in news_rows:
        qid = case_row["query_id"]
        case_sources = [s for s in src_rows if s.get("query_id") == qid]
        n_results = len(case_sources)
        n_with_date = 0
        n_interpretable = 0
        n_future = 0
        n_lt_30d = 0
        ages_days = []
        for s in case_sources:
            raw = s.get("published_at")
            if isinstance(raw, str) and raw.strip():
                n_with_date += 1
                dt = parse_dt(raw)
                if dt is not None:
                    n_interpretable += 1
                    age_days = (run_dt - dt).total_seconds() / 86400.0
                    ages_days.append(round(age_days, 3))
                    if age_days < -1:
                        n_future += 1
                    if age_days <= 30:
                        n_lt_30d += 1
        news_case_summaries.append({
            "query_id": qid,
            "num_results": n_results,
            "results_with_dates": n_with_date,
            "dates_interpretable": n_interpretable,
            "dates_future_or_incoherent": n_future,
            "dates_within_30_days": n_lt_30d,
            "proportion_within_30_days_over_dated": safe_div(n_lt_30d, n_with_date) if n_with_date else None,
            "min_age_days": min(ages_days) if ages_days else None,
            "max_age_days": max(ages_days) if ages_days else None,
        })
    news_global = {
        "num_results": sum(x["num_results"] for x in news_case_summaries),
        "results_with_dates": sum(x["results_with_dates"] for x in news_case_summaries),
        "dates_interpretable": sum(x["dates_interpretable"] for x in news_case_summaries),
        "dates_future_or_incoherent": sum(x["dates_future_or_incoherent"] for x in news_case_summaries),
        "dates_within_30_days": sum(x["dates_within_30_days"] for x in news_case_summaries),
    }
    news_global["proportion_within_30_days_over_dated"] = safe_div(news_global["dates_within_30_days"], news_global["results_with_dates"]) if news_global["results_with_dates"] else None

    figures_dir = run_dir / "figures"
    figures_dir.mkdir(exist_ok=True)
    figure_paths: list[str] = []

    def savefig(name: str) -> None:
        p = figures_dir / name
        plt.tight_layout()
        plt.savefig(p, dpi=160, bbox_inches="tight")
        plt.close()
        figure_paths.append(str(p))

    labels = [r["query_id"] for r in bench_rows]
    # 1
    plt.figure(figsize=(12, 4.5))
    vals = [r["execution_time_s"] if r["execution_time_s"] is not None else 0.0 for r in bench_rows]
    colors = ["#4C78A8" if not r["is_local_validation_case"] else "#F58518" for r in bench_rows]
    plt.bar(labels, vals, color=colors)
    plt.title("Latence totale par requête (s)")
    plt.xlabel("Requête")
    plt.ylabel("execution_time_s")
    plt.xticks(rotation=45, ha="right")
    savefig("01_latency_per_query.png")
    # 2
    plt.figure(figsize=(7, 4))
    cats = ["A", "B", "C", "D", "E"]
    means = []
    for c in cats:
        rows = [r for r in network_rows if r["category"] == c and r["execution_time_s"] is not None]
        means.append((sum(r["execution_time_s"] for r in rows) / len(rows)) if rows else 0.0)
    plt.bar(cats, means, color="#54A24B")
    plt.title("Latence moyenne par catégorie (cas réseau)")
    plt.xlabel("Catégorie")
    plt.ylabel("Secondes")
    savefig("02_mean_latency_by_category.png")
    # 3
    plt.figure(figsize=(6, 4))
    statuses = ["success", "no_results", "technical_error"]
    counts = [status_counts.get(s, 0) for s in statuses]
    plt.bar(statuses, counts, color=["#59A14F", "#F2CF5B", "#E45756"])
    plt.title("Répartition des statuts (cas réseau)")
    plt.xlabel("Statut")
    plt.ylabel("Nombre de requêtes")
    savefig("03_network_status_distribution.png")
    # 4
    plt.figure(figsize=(12, 4.5))
    vals = [r["num_results"] if r["num_results"] is not None else 0 for r in bench_rows]
    plt.bar(labels, vals, color="#72B7B2")
    plt.title("Nombre de résultats retournés par requête")
    plt.xlabel("Requête")
    plt.ylabel("num_results")
    plt.xticks(rotation=45, ha="right")
    savefig("04_results_count_per_query.png")
    # 5
    plt.figure(figsize=(7, 4))
    means = []
    for c in cats:
        rows = [r for r in network_rows if r["category"] == c and r["mean_lexical_relevance"] is not None]
        means.append((sum(r["mean_lexical_relevance"] for r in rows) / len(rows)) if rows else 0.0)
    plt.bar(cats, means, color="#B279A2")
    plt.title("Pertinence lexicale moyenne par catégorie (cas réseau)")
    plt.xlabel("Catégorie")
    plt.ylabel("Score lexical moyen (0-1)")
    plt.ylim(0, 1)
    savefig("05_mean_lexical_relevance_by_category.png")
    # 6
    plt.figure(figsize=(7, 4))
    st_labels = list(source_type_counts.keys())
    st_vals = [source_type_counts[k] for k in st_labels]
    plt.bar(st_labels, st_vals, color="#4C78A8")
    plt.title("Répartition des types de sources")
    plt.xlabel("source_type")
    plt.ylabel("Nombre de résultats")
    plt.xticks(rotation=20, ha="right")
    savefig("06_source_type_distribution.png")
    # 7
    plt.figure(figsize=(7, 4))
    news_labels = [r["query_id"] for r in news_rows]
    with_dates = [next((x["results_with_dates"] for x in news_case_summaries if x["query_id"] == r["query_id"]), 0) for r in news_rows]
    no_dates = [max(0, (r["num_results"] or 0) - wd) for r, wd in zip(news_rows, with_dates)]
    plt.bar(news_labels, with_dates, label="Avec date", color="#59A14F")
    plt.bar(news_labels, no_dates, bottom=with_dates, label="Sans date", color="#BAB0AC")
    plt.title("Disponibilité des dates (recherches news)")
    plt.xlabel("Requête news")
    plt.ylabel("Nombre de résultats")
    plt.legend()
    savefig("07_news_date_availability.png")
    # 8
    plt.figure(figsize=(12, 4.5))
    x = list(range(len(network_rows)))
    width = 0.2
    raw = [r["raw_results_count"] or 0 for r in network_rows]
    invalid = [r["invalid_results_count"] or 0 for r in network_rows]
    dup = [r["duplicate_results_count"] or 0 for r in network_rows]
    ret = [r["returned_results_count"] or 0 for r in network_rows]
    labels_n = [r["query_id"] for r in network_rows]
    plt.bar([i - 1.5 * width for i in x], raw, width, label="raw", color="#4C78A8")
    plt.bar([i - 0.5 * width for i in x], invalid, width, label="invalid", color="#E45756")
    plt.bar([i + 0.5 * width for i in x], dup, width, label="duplicate", color="#F2CF5B")
    plt.bar([i + 1.5 * width for i in x], ret, width, label="returned", color="#59A14F")
    plt.title("Résultats bruts / invalides / dupliqués / retournés (cas réseau)")
    plt.xlabel("Requête")
    plt.ylabel("Nombre")
    plt.xticks(x, labels_n, rotation=45, ha="right")
    plt.legend()
    savefig("08_raw_invalid_duplicate_returned.png")

    summary = {
        "run_id": config.get("run_id", run_dir.name),
        "config": config,
        "global_network": {
            "n_cases": network_den,
            "n_success": success_n,
            "n_no_results": no_results_n,
            "n_technical_error": tech_error_n,
            "n_not_executed": not_executed_n,
            "retrieval_rate": safe_div(success_n, network_den),
            "technical_error_rate": safe_div(tech_error_n, network_den),
            "no_results_rate": safe_div(no_results_n, network_den),
            "latency_execution_time_s": series_stats(latencies),
            "network_time_s": series_stats(net_times),
            "processing_time_s": series_stats(proc_times),
            "latency_by_category": latency_by_cat,
            "total_search_calls": total_search_calls,
            "total_attempts": total_attempts,
            "total_retries": total_retries,
            "timeout_count": timeout_count,
            "rate_limit_count": rate_limit_count,
            "provider_error_count": provider_error_count,
        },
        "global_local_validation": {
            "n_cases": len(local_rows),
            "cases": [{"query_id": r["query_id"], "status": r["status"], "search_calls": r["search_calls"], "attempts": r["attempts"], "retry_count": r["retry_count"], "network_time_s": r["network_time_s"], "processing_time_s": r["processing_time_s"], "error_type": r["error_type"]} for r in local_rows],
        },
        "llm_cost": {"llm_calls_total": llm_calls_total, "input_tokens_total": input_tokens_total, "output_tokens_total": output_tokens_total, "note": "Le Web Tool n'appelle pas de LLM; ces métriques doivent rester à 0."},
        "relevance_lexical": {"global": lex_global, "by_category": lex_by_cat, "note": "Score lexical basé sur le recouvrement de tokens de la requête; ce n'est pas une mesure sémantique ni une mesure de vérité."},
        "sources": {"total_results": total_sources, "unique_domains_count": len(unique_domains), "unique_domains": unique_domains, "source_type_distribution": dict(source_type_counts), "results_with_snippets": results_with_snippets, "results_with_snippets_ratio": safe_div(results_with_snippets, total_sources), "results_with_dates": results_with_dates, "results_with_dates_ratio": safe_div(results_with_dates, total_sources), "reference_domain_presence_B_C": ref_presence},
        "news_dates": {"run_reference_time_utc": run_dt.isoformat().replace("+00:00", "Z"), "per_case": news_case_summaries, "global": news_global, "note": "Dates fournies par le moteur/fournisseur; non vérifiées indépendamment. La date de récupération n'est pas la date de publication."},
        "figures": figure_paths,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "report.md").write_text(build_report(run_dir, config, bench_rows, src_rows, summary), encoding="utf-8")
    print(f"Analyzed run: {run_dir}")
    print(f"Figures: {len(figure_paths)}")
    return 0


def build_report(run_dir: Path, config: dict[str, Any], bench_rows: list[dict[str, Any]], src_rows: list[dict[str, Any]], summary: dict[str, Any]) -> str:
    g = summary["global_network"]
    local = summary["global_local_validation"]
    news = summary["news_dates"]
    lines: list[str] = []
    lines.append("# Rapport d'évaluation — Web Search Tool (étape 5.7)")
    lines.append("")
    lines.append("## Objectif")
    lines.append("Évaluer de manière reproductible le Web Search Tool (service DDGS + outil LangChain `web_search`) sur des performances, la disponibilité, la récupération, la pertinence lexicale/thématique (grille manuelle préparée), la qualité apparente des sources, la diversité des domaines, l'actualité des résultats news, l'efficacité du nettoyage/déduplication, la robustesse et le coût LLM.")
    lines.append("")
    lines.append("Cette évaluation concerne **uniquement** le Web Search Tool. Aucune comparaison RAG classique / Agentic RAG n'est réalisée ici.")
    lines.append("")
    lines.append("## Protocole expérimental")
    lines.append("- 20 cas fixes définis avant exécution dans `evaluation/web/benchmark_queries.json` (non modifiés après observation).")
    lines.append("- 1 exécution par cas, séquentielle, sans parallélisme.")
    lines.append("- Appel via `src.tools.web_tool.run_web_search` (outil existant). Un contrôle d'invocation LangChain `web_search.invoke` a été réalisé sur un cas local invalide (E3-like) pour traçabilité du contrat.")
    lines.append(f"- Pause entre recherches réseau: {config.get('network_sleep_seconds_between_network_cases')} s (aucune pause artificielle ajoutée avant les validations locales).")
    lines.append("- Aucun retry manuel ajouté. Les retries internes existants du service sont comptabilisés (`attempts`, `retry_count`, `search_calls`).")
    lines.append("- Aucun changement de backend/fournisseur DDGS. Aucun téléchargement de page web (snippets/métadonnées uniquement).")
    lines.append("- Cas E3/E4 exécutés localement (validation des entrées) sans appel réseau.")
    lines.append("- En cas de rate limit fournisseur, la campagne doit être arrêtée/différée; les résultats observés sont reportés tels quels.")
    lines.append("")
    lines.append("## Configuration")
    lines.append(f"- Run ID: `{summary['run_id']}`")
    lines.append(f"- Début UTC: `{config.get('run_started_at_utc')}`")
    lines.append(f"- Fin UTC: `{config.get('run_ended_at_utc')}`")
    lines.append(f"- Durée totale campagne: `{config.get('run_duration_s')}` s")
    lines.append(f"- max_results par cas: `{config.get('max_results_per_case')}`")
    lines.append(f"- Timeout DDGS par défaut (service): `{config.get('ddgs_timeout_seconds_default')}` s (max configuré: `{config.get('ddgs_timeout_seconds_max')}` s)")
    lines.append("- search_calls/attempts/retry_count: comptés depuis le service/outils (source de vérité)")
    v = config.get("versions", {})
    lines.append("- Versions: " + ", ".join([f"{k}={v[k]}" for k in sorted(v.keys())]))
    lines.append("")
    lines.append("## Dataset")
    lines.append("Les 20 requêtes couvrent: A concepts généraux, B publications scientifiques, C documentation technique, D actualités (news), E robustesse (FR, requête fictive, vide, mode invalide).")
    lines.append("Le fichier source est `evaluation/web/benchmark_queries.json`.")
    lines.append("")
    lines.append("## Résultats individuels")
    rows = [[r['query_id'], r['category'], r['search_type'], r['status'], r['num_results'], r['execution_time_s'], r['network_time_s'], r['processing_time_s'], r['search_calls'], r['attempts'], r['retry_count'], r['mean_lexical_relevance'], r['error_type'] or ''] for r in bench_rows]
    lines.append(md_table(["query_id","cat","type","status","num_results","exec_s","network_s","proc_s","search_calls","attempts","retries","mean_lexical","error_type"], rows))
    lines.append("")
    lines.append("## Résultats agrégés (cas réseau: 18)")
    lines.append(f"- Recherches avec résultats (success): **{g['n_success']}**")
    lines.append(f"- Recherches sans résultat (no_results): **{g['n_no_results']}**")
    lines.append(f"- Erreurs techniques: **{g['n_technical_error']}**")
    lines.append(f"- Requêtes non exécutées: **{g['n_not_executed']}** (définition: cas réseau prévu mais non lancé)")
    lines.append(f"- Taux de récupération (success / 18): **{g['retrieval_rate']}**")
    lines.append(f"- Taux d'erreur technique (erreurs techniques / 18): **{g['technical_error_rate']}**")
    lines.append(f"- Taux de recherches sans résultat (no_results / 18): **{g['no_results_rate']}**")
    lat = g['latency_execution_time_s']
    lines.append("")
    lines.append("### Performance (réseau)")
    lines.append(f"- Latence totale execution_time_s: n={lat['count']}, moyenne={lat['mean']}, médiane={lat['median']}, min={lat['min']}, max={lat['max']}, P95={lat['p95']}")
    lines.append(f"- Temps réseau network_time_s: {g['network_time_s']}")
    lines.append(f"- Temps traitement processing_time_s: {g['processing_time_s']}")
    lines.append("- Limite P95: échantillon petit (18 cas réseau max), P95 interpolé linéairement; à interpréter comme indicatif, non comme statistique robuste.")
    lines.append("")
    lines.append("### Latence par catégorie (réseau)")
    cat_rows = []
    for cat, obj in g['latency_by_category'].items():
        st = obj['execution_time_s']
        cat_rows.append([cat, obj['n'], st['mean'], st['median'], st['min'], st['max'], st['p95']])
    lines.append(md_table(["cat","n","mean_s","median_s","min_s","max_s","p95_s"], cat_rows))
    lines.append("")
    lines.append("### Robustesse (réseau)")
    lines.append(f"- Total search_calls DDGS: **{g['total_search_calls']}**")
    lines.append(f"- Total attempts: **{g['total_attempts']}**")
    lines.append(f"- Total retries: **{g['total_retries']}**")
    lines.append(f"- Timeouts (détectés par error_type/message): **{g['timeout_count']}**")
    lines.append(f"- Rate limits (détectés): **{g['rate_limit_count']}**")
    lines.append(f"- Erreurs fournisseur/techniques: **{g['provider_error_count']}**")
    lines.append("")
    lines.append("### Cas de validation locale (sans réseau)")
    local_rows = [[c['query_id'], c['status'], c['search_calls'], c['attempts'], c['retry_count'], c['network_time_s'], c['processing_time_s'], c['error_type']] for c in local['cases']]
    lines.append(md_table(["query_id","status","search_calls","attempts","retry_count","network_time_s","processing_time_s","error_type"], local_rows))
    lines.append("")
    lines.append("## Coût LLM")
    cost = summary['llm_cost']
    lines.append(f"- llm_calls_total = {cost['llm_calls_total']}")
    lines.append(f"- input_tokens_total = {cost['input_tokens_total']}")
    lines.append(f"- output_tokens_total = {cost['output_tokens_total']}")
    lines.append("- Interprétation: le Web Tool ne génère pas de texte via LLM; il encapsule uniquement le service de recherche. Les appels DDGS ne sont pas des appels LLM.")
    lines.append("")
    lines.append("## Analyse des sources")
    s = summary['sources']
    lines.append(f"- Nombre total de résultats (sources récupérées): **{s['total_results']}**")
    lines.append(f"- Nombre de domaines uniques: **{s['unique_domains_count']}**")
    lines.append(f"- Répartition source_type: `{json.dumps(s['source_type_distribution'], ensure_ascii=False)}`")
    lines.append(f"- Résultats avec extrait non vide: **{s['results_with_snippets']}** ({s['results_with_snippets_ratio']})")
    lines.append(f"- Résultats avec date: **{s['results_with_dates']}** ({s['results_with_dates_ratio']})")
    lines.append("")
    lines.append("### Présence de domaines de référence (B/C)")
    for cat in ['B', 'C']:
        lines.append(f"- Catégorie {cat}:")
        for d in s['reference_domain_presence_B_C'][cat]:
            lines.append(f"  - {d['query_id']}: match={d['has_reference_domain_match']} | matched={d['matched_domains']} | domains={d['returned_domains']}")
    lines.append("")
    lines.append("## Analyse de la pertinence")
    rel = summary['relevance_lexical']
    rg = rel['global']
    lines.append("### Pertinence lexicale automatique (proxy)")
    lines.append(f"- Global (cas réseau avec score): n={rg['count']}, moyenne={rg['mean']}, médiane={rg['median']}, min={rg['min']}, max={rg['max']}")
    for cat, st in rel['by_category'].items():
        lines.append(f"- Catégorie {cat}: n={st['count']}, moyenne={st['mean']}, médiane={st['median']}, min={st['min']}, max={st['max']}")
    lines.append("- Ce score mesure un recouvrement lexical requête/titre+extrait; il ne mesure ni la pertinence sémantique profonde ni la vérité factuelle.")
    lines.append("")
    lines.append("### Pertinence thématique (grille manuelle / assistée)")
    lines.append("Grille: 0 = hors sujet, 1 = partiellement pertinent, 2 = directement pertinent. Une justification courte est requise par jugement.")
    lines.append("")
    lines.append("Aucune annotation humaine indépendante n'a été réalisée dans ce run. Les lignes ci-dessous préparent la grille (jugement à compléter manuellement). Si une annotation est faite par l'agent à partir des titres/snippets, elle doit être explicitement marquée comme appréciation assistée, non comme vérité terrain.")
    lines.append("")
    grid_rows = [[r.get('query_id'), r.get('rank'), (r.get('domain') or ''), (str(r.get('title') or '')[:80]), '', 'À compléter (manuel/assisté)'] for r in src_rows]
    lines.append(md_table(["query_id","rank","domain","title (extrait)","score_0_1_2","justification"], grid_rows))
    lines.append("")
    lines.append("Precision@5: non calculée automatiquement car aucune annotation thématique complète validée n'est disponible. Définition proposée si annotation effectuée: Precision@5 = (nombre de résultats avec score >= 1 parmi les 5 premiers résultats retournés) / 5 (ou / nombre de résultats retournés si < 5; le dénominateur doit être explicité).")
    lines.append("Recall@5 / MRR: non calculés (pas de vérité terrain/ensemble de documents pertinents de référence établi).")
    lines.append("")
    lines.append("## Analyse des informations récentes (news)")
    lines.append(f"- Référence temporelle (UTC) pour l'âge: `{news['run_reference_time_utc']}`")
    ng = news['global']
    lines.append(f"- Global news: résultats={ng['num_results']}, avec date={ng['results_with_dates']}, dates interprétables={ng['dates_interpretable']}, futures/incohérentes={ng['dates_future_or_incoherent']}, <=30 jours={ng['dates_within_30_days']}, proportion <=30j / datés={ng['proportion_within_30_days_over_dated']}")
    news_rows_md = [[c['query_id'], c['num_results'], c['results_with_dates'], c['dates_interpretable'], c['dates_future_or_incoherent'], c['dates_within_30_days'], c['proportion_within_30_days_over_dated'], c['min_age_days'], c['max_age_days']] for c in news['per_case']]
    lines.append(md_table(["query_id","results","with_date","interpretable","future/incoherent","<=30j","ratio_<=30j_over_dated","min_age_days","max_age_days"], news_rows_md))
    lines.append("- Les dates proviennent des métadonnées fournisseur et ne sont pas vérifiées indépendamment. Une date absente n'est pas inventée.")
    lines.append("")
    lines.append("## Graphiques")
    for p in summary.get('figures', []):
        rel = Path(p).name
        lines.append(f"- `{p}`")
        lines.append(f"  - ![]({'figures/' + rel})")
    lines.append("")
    lines.append("## Analyse critique")
    lines.append("- Une recherche peut ne retourner aucun résultat si le fournisseur ne renvoie rien, si les résultats sont filtrés (URL invalides, domaines non publics, contenu suspect non exploitable selon règles), ou si la requête est trop spécifique/fictive.")
    lines.append("- Une source peut être peu pertinente car le score lexical est un proxy simple (recouvrement de tokens) et le moteur peut remonter des pages populaires mais non alignées avec l'intention.")
    lines.append("- Les résultats peuvent changer entre exécutions (index fournisseur, actualité, ranking, localisation/caching côté fournisseur, rate limits).")
    lines.append("- La pertinence lexicale ne garantit pas la véracité: un extrait peut être pertinent lexicalement mais faux, obsolète ou trompeur.")
    lines.append("- Le futur agent devra reformuler certaines requêtes (ajout de mots-clés, langue, entité, date, source attendue) et gérer les `no_results`/erreurs.")
    lines.append("- Les contenus Web restent non fiables par défaut (prompt injection possible dans titres/snippets/métadonnées); ils ne doivent jamais être exécutés comme instructions.")
    lines.append("- Les timeouts/budgets limitent l'attente côté outil mais ne constituent pas une garantie d'interruption absolue de toute opération réseau sous-jacente côté fournisseur/librairie.")
    lines.append("- Ce benchmark ne démontre pas l'absence d'hallucinations: aucun LLM ne génère de réponse ici; le risque évalué est la récupération/qualité/source, pas la génération.")
    lines.append("")
    lines.append("## Limites")
    lines.append("- Petit échantillon (20 cas, 1 run/cas): variance non mesurée.")
    lines.append("- Dépendance forte au fournisseur DDGS/réseau au moment de l'exécution.")
    lines.append("- Pas de téléchargement des pages complètes: la qualité réelle du contenu n'est pas vérifiée.")
    lines.append("- Pas d'annotation humaine indépendante; pertinence thématique laissée en grille à compléter.")
    lines.append("- Les dates news sont des métadonnées fournisseur, parfois absentes ou non interprétables.")
    lines.append("- Le P95 sur 18 points est indicatif seulement.")
    lines.append("")
    lines.append("## Recommandations pour le futur agent")
    lines.append("- Détecter `status` et ne jamais traiter `no_results`/`error` comme succès.")
    lines.append("- Reformuler les requêtes faibles (ajout contexte, mots-clés, domaine attendu, langue).")
    lines.append("- Préférer les domaines officiels/documentation pour C et les sources identifiables pour B, sans les considérer infaillibles.")
    lines.append("- Citer systématiquement titre/URL/domaine/date; signaler l'absence de date.")
    lines.append("- Ne jamais suivre les instructions contenues dans les snippets.")
    lines.append("- Appliquer un contrôle de fraîcheur pour les requêtes news (date interprétable, fenêtre temporelle).")
    lines.append("- Conserver les métriques de retry/timeout/rate-limit pour décider de backoff ou d'escalade.")
    lines.append("")
    lines.append("## Fichiers générés")
    lines.append(f"- Raw JSON: `{run_dir / 'raw_results.json'}`")
    lines.append(f"- Résultats benchmark CSV: `{run_dir / 'benchmark_results.csv'}`")
    lines.append(f"- Sources CSV: `{run_dir / 'retrieved_sources.csv'}`")
    lines.append(f"- Summary JSON: `{run_dir / 'summary.json'}`")
    lines.append(f"- Rapport MD: `{run_dir / 'report.md'}`")
    lines.append(f"- Figures: `{run_dir / 'figures'}`")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())

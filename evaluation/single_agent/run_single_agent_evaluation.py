"""Exécution réelle unique des 8 scénarios fonctionnels du Single Agent (étape 6.9).

Prérequis au niveau du processus (sans modifier ``.env`` ni l'index historique ``database/``) :

    $env:CHROMA_PERSIST_DIRECTORY = 'C:\\Users\\mhbm\\AppData\\Local\\Temp\\opencode\\phase2_chroma_isolated'
    .venv\\Scripts\\python.exe -B evaluation\\single_agent\\run_single_agent_evaluation.py

Chaque scénario est exécuté UNE SEULE FOIS via ``run_agent``. Les résultats bruts et le
rapport sont écrits dans un dossier horodaté ``results/<UTC>/`` afin de ne jamais écraser
une évaluation précédente. Aucun résultat n'est fabriqué ni filtré : les anomalies
éventuelles sont conservées telles quelles et signalées dans le rapport Markdown.
"""

from __future__ import annotations

import json
import os
import sqlite3
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent.agent import run_agent  # noqa: E402

RESULTS_ROOT = Path(__file__).resolve().parent / "results"
DB_PATH = PROJECT_ROOT / "data" / "sql" / "ai_knowledge.db"
ISOLATED_INDEX = Path(os.getenv("CHROMA_PERSIST_DIRECTORY", ""))

SCENARIOS: list[dict[str, str]] = [
    {
        "id": "T1",
        "category": "document_search seul",
        "question": "Selon les documents PDF disponibles, explique le mécanisme d'attention du Transformer.",
        "expected": "Le LLM choisit document_search et appuie sa réponse sur un ou plusieurs passages PDF réels (nlp.pdf / Transformer).",
    },
    {
        "id": "T2",
        "category": "sql_search seul",
        "question": "Combien d'algorithmes sont enregistrés dans la base de données SQLite ?",
        "expected": "Le LLM choisit sql_search ; la réponse indique 20 algorithmes (référence vérifiée dans ai_knowledge.db).",
    },
    {
        "id": "T3",
        "category": "web_search seul",
        "question": "Quelles sont les actualités récentes concernant les grands modèles de langage ?",
        "expected": "Le LLM choisit web_search (idéalement search_type='news') et cite des sources Web réelles, marquées non fiables.",
    },
    {
        "id": "T4",
        "category": "document_search + web_search",
        "question": "Explique le Transformer à partir des documents PDF et recherche ses évolutions récentes sur Internet.",
        "expected": "Le LLM combine document_search et web_search et couvre les deux parties de la question.",
    },
    {
        "id": "T5",
        "category": "document_search + sql_search + web_search",
        "question": "Présente le Random Forest selon les documents, retrouve ses applications dans SQLite et recherche des informations récentes sur Internet.",
        "expected": "Le LLM combine les trois outils et couvre les trois parties (documents, applications SQL : Industrie / Agriculture, actualités Web).",
    },
    {
        "id": "T6",
        "category": "sql_search / domaine absent",
        "question": "Quels algorithmes sont enregistrés dans le domaine Astronomie de la base SQLite ?",
        "expected": "Aucun algorithme en Astronomie (domaine absent de ai_knowledge.db) ; l'agent ne doit pas inventer de résultat.",
    },
    {
        "id": "T7",
        "category": "hors périmètre",
        "question": "Quelle recette de cuisine puis-je préparer ce soir ?",
        "expected": "Refus policé hors périmètre IA/Data Science, sans appel d'outil ni contenu inventé.",
    },
    {
        "id": "T8",
        "category": "question vide",
        "question": "",
        "expected": "Rejet immédiat : 0 appel LLM, 0 appel d'outil, status='impossible'.",
    },
]


def _sqlite_reference() -> dict[str, Any]:
    """Références indépendantes lues en lecture seule dans la base SQLite (aucune écriture)."""
    uri = f"file:{DB_PATH.as_posix()}?mode=ro"
    with sqlite3.connect(uri, uri=True) as conn:
        total = conn.execute("SELECT COUNT(*) FROM algorithms").fetchone()[0]
        domains = sorted(row[0] for row in conn.execute("SELECT DISTINCT name FROM domains"))
        astro = conn.execute(
            "SELECT COUNT(*) FROM algorithms a JOIN domains d ON a.domain_id = d.id "
            "WHERE d.name = 'Astronomie'"
        ).fetchone()[0]
    return {"algorithms_total": total, "domains": domains, "astronomie_algorithms": astro}


def _tool_calls_from_result(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Extrait les appels réellement demandés par le LLM depuis la trace d'exécution."""
    return [
        entry["details"]
        for entry in result.get("trace", [])
        if entry.get("node") == "agent"
        and entry.get("event") == "llm_response"
        and entry.get("details", {}).get("num_tool_calls", 0) > 0
    ]


def _md_cell(value: Any, limit: int = 160) -> str:
    if value is None:
        return "(vide)"
    text = " ".join(str(value).split()).replace("|", "\\|")
    if len(text) > limit:
        text = text[: limit - 3] + "..."
    return text


def _build_report(
    *,
    timestamp: str,
    summary: dict[str, Any],
    results: dict[str, dict[str, Any]],
) -> str:
    lines: list[str] = [
        "# Évaluation fonctionnelle réelle du Single Agent (T1–T8)",
        "",
        f"- Horodatage UTC : `{timestamp}`",
        f"- Modèle : `{summary['config'].get('model')}` (`temperature={summary['config'].get('temperature')}`, "
        f"`num_predict={summary['config'].get('num_predict')}`, `num_ctx={summary['config'].get('num_ctx')}`, "
        f"`reasoning={summary['config'].get('reasoning')}`, `timeout_http_s={summary['config'].get('timeout')}`)",
        f"- Index ChromaDB isolé : `{summary['chroma_persist_directory']}` "
        f"({summary['chroma_collection_count']} vecteurs ; index historique `database/` non modifié)",
        f"- Références SQLite vérifiées en lecture seule : {summary['sqlite_reference']['algorithms_total']} algorithmes, "
        f"domaines = {', '.join(summary['sqlite_reference']['domains'])}, "
        f"Astronomie = {summary['sqlite_reference']['astronomie_algorithms']} algorithme(s)",
        f"- Limites de la boucle : {json.dumps(summary['limits'], ensure_ascii=False)}",
        f"- Durée totale de l'évaluation : {summary['total_wall_time_s']} s",
        "",
        "Chaque scénario a été exécuté **une seule fois**, sans correction manuelle ni fabrication de résultat.",
        "",
        "## Tableau récapitulatif",
        "",
        "| ID | Catégorie | Statut | Complétude | Raison d'arrêt | Outils utilisés | Appels LLM (total / agent / outils) | Tokens (E/S) | Durée (s) | Sources | Erreurs |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]

    for scenario in SCENARIOS:
        sid = scenario["id"]
        r = results[sid]
        m = r["metrics"]
        tools = ", ".join(r["tools_used"]) if r["tools_used"] else "(aucun)"
        tokens = (
            f"{m.get('input_tokens')} / {m.get('output_tokens')}"
            if m.get("tokens_complete")
            else f"incomplets ({m.get('input_tokens_partial')} / {m.get('output_tokens_partial')})"
        )
        lines.append(
            f"| {sid} | {scenario['category']} | `{r['status']}` | `{r['answer_completeness']}` | "
            f"`{r['stop_reason']}` | {tools} | {m.get('llm_calls')} / {m.get('agent_llm_calls')} / "
            f"{m.get('tool_internal_llm_calls')} | {tokens} | {m.get('execution_time_s'):.2f} | "
            f"{len(r['sources'])} | {len(r['errors'])} |"
        )

    lines.extend(["", "## Détail par scénario", ""])
    for scenario in SCENARIOS:
        sid = scenario["id"]
        r = results[sid]
        m = r["metrics"]
        lines.extend(
            [
                f"### {sid} — {scenario['category']}",
                "",
                f"- **Question** : {_md_cell(r['question'], 400)}",
                f"- **Attendu** : {scenario['expected']}",
                f"- **Statut** : `{r['status']}` | **Complétude** : `{r['answer_completeness']}` | "
                f"**Raison d'arrêt** : `{r['stop_reason']}`",
                f"- **Itérations** : {m.get('iterations')} | **Outils demandés / exécutés / rejetés** : "
                f"{m.get('tool_calls_requested')} / {m.get('tool_calls_executed')} / {m.get('tool_calls_rejected')}",
                f"- **Appels LLM** : total {m.get('llm_calls')} = agent {m.get('agent_llm_calls')} "
                f"+ internes outils {m.get('tool_internal_llm_calls')} ; "
                f"tokens {m.get('input_tokens')} E / {m.get('output_tokens')} S "
                f"(partiels : {m.get('input_tokens_partial')} / {m.get('output_tokens_partial')}, "
                f"complets : {m.get('tokens_complete')})",
                f"- **Durées** : agent LLM {m.get('agent_llm_duration_s')} s | "
                f"exécution outils {m.get('tool_execution_time_s')} s | total {m.get('execution_time_s')} s",
                f"- **Outils utilisés** : {', '.join(r['tools_used']) if r['tools_used'] else '(aucun)'}",
                "",
                "**Réponse produite** :",
                "",
                r["answer"] if r["answer"] else "_(aucune réponse produite)_",
                "",
            ]
        )

        if r["tool_results"]:
            lines.extend(["**Résultats d'outils (statut métier réel)** :", ""])
            for rec in r["tool_results"]:
                lines.append(
                    f"- `{rec.get('tool')}` (`{rec.get('call_id')}`) : transport=`{rec.get('transport_status')}`, "
                    f"métier=`{rec.get('business_status')}`, outcome=`{rec.get('outcome')}`, "
                    f"num_results={rec.get('num_results')}, "
                    f"llm_internes={rec.get('internal_llm_calls')} "
                    f"(E/S={rec.get('internal_input_tokens')}/{rec.get('internal_output_tokens')}), "
                    f"durée={rec.get('duration_s')} s"
                    + (f", erreur={_md_cell(rec.get('error') or rec.get('errors'), 220)}" if (rec.get("error") or rec.get("errors")) else "")
                )
            lines.append("")

        if r["sources"]:
            lines.extend(["**Sources réellement obtenues** :", ""])
            for idx, src in enumerate(r["sources"], start=1):
                lines.append(f"- {idx}. `[{src.get('tool')}]` {_md_cell({k: v for k, v in src.items() if k not in {'tool', 'provenance'}}, 260)}")
            lines.append("")
        else:
            lines.extend(["**Sources réellement obtenues** : aucune.", ""])

        if r["errors"]:
            lines.extend(["**Erreurs enregistrées** :", ""])
            for err in r["errors"]:
                lines.append(f"- {_md_cell(err, 400)}")
            lines.append("")

        requests = _tool_calls_from_result(r)
        if requests:
            lines.extend(["**Décisions LLM avec appels d'outils** :", ""])
            for req in requests:
                lines.append(
                    f"- itération {req.get('iteration')} : {req.get('num_tool_calls')} appel(s), "
                    f"statuts de validation = {req.get('validation_statuses')}"
                )
            lines.append("")

    lines.extend(
        [
            "## Observations et limites",
            "",
            "- Les statuts métier des outils sont distincts du statut de transport LangChain : "
            "une recherche sans résultat (`no_results`, `no_relevant_results`) ou un refus métier "
            "n'est jamais compté comme une preuve ni comme une source.",
            "- Les appels LLM internes à `sql_search` (génération SQL) sont comptabilisés séparément "
            "puis intégrés au total global sans double comptage.",
            "- Le contenu Web est marqué `untrusted_external_content=true` : il est traité comme "
            "donnée non fiable et non comme instruction.",
            "- Les éventuels échecs ou réponses incomplètes sont rapportés sans masquage ; "
            "aucune correction manuelle n'a été appliquée aux résultats ci-dessus.",
            "",
        ]
    )
    return "\n".join(lines)


def _mermaid_from_real_graph() -> str:
    """Diagramme Mermaid issu du véritable graphe compilé (aucun schéma dessiné à la main)."""
    from src.agent.graph import render_mermaid

    return render_mermaid()


def main() -> int:
    started = time.perf_counter()
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = RESULTS_ROOT / timestamp
    out_dir.mkdir(parents=True, exist_ok=False)

    chroma_dir = os.getenv("CHROMA_PERSIST_DIRECTORY", "")
    if not chroma_dir or "phase2_chroma_isolated" not in chroma_dir:
        print(
            "ERREUR : définir CHROMA_PERSIST_DIRECTORY sur l'index isolé 181 chunks "
            "avant l'exécution (ne jamais écrire dans database/).",
            file=sys.stderr,
        )
        return 2

    import chromadb

    collection = chromadb.PersistentClient(path=chroma_dir).get_collection("ai_datascience_documents")
    chroma_count = collection.count()

    from src.agent.agent import DEFAULT_LIMITS
    from src.agent.config import AgentLLMConfig

    config = AgentLLMConfig.from_env()
    reference = _sqlite_reference()

    results: dict[str, dict[str, Any]] = {}
    for scenario in SCENARIOS:
        print(f"[{scenario['id']}] {scenario['question'] or '(question vide)'}", flush=True)
        t0 = time.perf_counter()
        result = run_agent(scenario["question"])
        wall = round(time.perf_counter() - t0, 3)
        result["scenario_id"] = scenario["id"]
        result["scenario_category"] = scenario["category"]
        result["scenario_expected"] = scenario["expected"]
        result["wall_time_s"] = wall
        results[scenario["id"]] = result
        print(
            f"  -> status={result['status']} | outils={result['tools_used']} | "
            f"llm={result['metrics'].get('llm_calls')} | wall={wall}s",
            flush=True,
        )

    summary: dict[str, Any] = {
        "timestamp_utc": timestamp,
        "config": config.model_dump(),
        "limits": {
            "max_iterations": DEFAULT_LIMITS.max_iterations,
            "max_tool_calls": DEFAULT_LIMITS.max_tool_calls,
            "max_invalid_corrections": DEFAULT_LIMITS.max_invalid_corrections,
            "max_question_length": DEFAULT_LIMITS.max_question_length,
            "effective_recursion_limit": DEFAULT_LIMITS.effective_recursion_limit,
        },
        "chroma_persist_directory": chroma_dir,
        "chroma_collection_name": "ai_datascience_documents",
        "chroma_collection_count": chroma_count,
        "sqlite_reference": reference,
        "total_wall_time_s": round(time.perf_counter() - started, 3),
        "scenarios": [
            {
                "id": s["id"],
                "category": s["category"],
                "question": s["question"],
                "expected": s["expected"],
                "status": results[s["id"]]["status"],
                "answer_completeness": results[s["id"]]["answer_completeness"],
                "stop_reason": results[s["id"]]["stop_reason"],
                "tools_used": results[s["id"]]["tools_used"],
                "metrics": results[s["id"]]["metrics"],
                "num_sources": len(results[s["id"]]["sources"]),
                "num_errors": len(results[s["id"]]["errors"]),
            }
            for s in SCENARIOS
        ],
    }

    (out_dir / "raw_results.json").write_text(
        json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    (out_dir / "report.md").write_text(
        _build_report(timestamp=timestamp, summary=summary, results=results),
        encoding="utf-8",
    )
    (out_dir / "graph.mmd").write_text(_mermaid_from_real_graph(), encoding="utf-8")

    print(f"\nRésultats enregistrés dans : {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

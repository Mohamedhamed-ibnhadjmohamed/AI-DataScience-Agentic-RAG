"""Interface Python et CLI du Single Agent (étape 6.8).

Point d'entrée : ``run_agent(question)``. Les dépendances (graphe compilé, LLM, outils,
limites, configuration) peuvent être injectées pour les tests unitaires.
Aucun appel réseau ni instanciation de LLM n'a lieu à l'import.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from typing import Any

from src.agent.config import AgentLLMConfig
from src.agent.graph import build_agent_graph
from src.agent.state import (
    STATUS_IMPOSSIBLE,
    AgentLimits,
    create_initial_state,
)

DEFAULT_LIMITS = AgentLimits()


def _validate_question(question: Any, max_length: int) -> tuple[str | None, str | None]:
    """Valide la question avant toute invocation du graphe (aucun LLM, aucun outil)."""
    if not isinstance(question, str):
        return None, "La question doit être une chaîne de caractères."
    cleaned = question.strip()
    if not cleaned:
        return None, "La question est vide : aucun appel LLM ni exécution d'outil n'est effectué."
    if len(cleaned) > max_length:
        return None, f"La question dépasse la longueur maximale autorisée ({max_length} caractères)."
    return cleaned, None


def _empty_result(question: str, reason: str, error: str) -> dict[str, Any]:
    return {
        "question": question,
        "status": STATUS_IMPOSSIBLE,
        "answer_completeness": "unavailable",
        "answer": None,
        "tools_used": [],
        "tool_results": [],
        "sources": [],
        "trace": [],
        "metrics": {
            "iterations": 0,
            "llm_calls": 0,
            "agent_llm_calls": 0,
            "tool_internal_llm_calls": 0,
            "tool_calls_requested": 0,
            "tool_calls_executed": 0,
            "tool_calls_rejected": 0,
            "input_tokens": None,
            "output_tokens": None,
            "input_tokens_partial": None,
            "output_tokens_partial": None,
            "tokens_complete": True,
            "agent_llm_duration_s": 0.0,
            "agent_generation_duration_s": None,
            "tool_execution_time_s": 0.0,
            "execution_time_s": 0.0,
            "model": None,
        },
        "stop_reason": reason,
        "errors": [error],
    }


def run_agent(
    question: str,
    *,
    graph: Any | None = None,
    config: AgentLLMConfig | None = None,
    limits: AgentLimits | None = None,
    llm: Any | None = None,
    tools_list: Any | None = None,
) -> dict[str, Any]:
    """Exécute le Single Agent sur une question et retourne un résultat JSON-sérialisable.

    Une question vide ou invalide est rejetée avant la construction du graphe : aucun appel
    LLM ni aucune exécution d'outil n'a lieu.
    """
    resolved_limits = DEFAULT_LIMITS if limits is None else limits
    started = time.perf_counter()
    clean_question, error = _validate_question(question, resolved_limits.max_question_length)
    if error is not None:
        result = _empty_result(
            question if isinstance(question, str) else "",
            "empty_question" if isinstance(question, str) and not question.strip() else "invalid_question",
            error,
        )
        result["metrics"]["execution_time_s"] = round(time.perf_counter() - started, 6)
        return result

    assert clean_question is not None
    try:
        compiled = (
            graph
            if graph is not None
            else build_agent_graph(config=config, llm=llm, tools_list=tools_list, limits=resolved_limits)
        )
        initial_state = create_initial_state(clean_question)
        final_state = compiled.invoke(
            initial_state,
            config={"recursion_limit": resolved_limits.effective_recursion_limit},
        )
    except Exception as exc:  # pragma: no cover - arrêt contrôlé si le graphe échoue
        result = _empty_result(clean_question, "graph_execution_error", f"{type(exc).__name__}: {exc}")
        result["metrics"]["execution_time_s"] = round(time.perf_counter() - started, 6)
        return result

    metrics = dict(final_state.get("metrics") or {})
    metrics["execution_time_s"] = round(time.perf_counter() - started, 6)

    tools_used: list[str] = []
    for item in final_state.get("tool_results") or []:
        name = item.get("tool")
        if isinstance(name, str) and name and name not in tools_used:
            tools_used.append(name)

    result: dict[str, Any] = {
        "question": clean_question,
        "status": final_state.get("status", STATUS_IMPOSSIBLE),
        "answer_completeness": final_state.get("answer_completeness", "unavailable"),
        "answer": final_state.get("final_answer"),
        "tools_used": tools_used,
        "tool_results": list(final_state.get("tool_results") or []),
        "sources": list(final_state.get("sources") or []),
        "trace": list(final_state.get("trace") or []),
        "metrics": metrics,
        "stop_reason": final_state.get("stop_reason"),
        "errors": list(final_state.get("errors") or []),
    }
    # Garantie de sérialisation JSON stricte (aucune valeur NaN/Infini, aucun objet non natif).
    json.dumps(result, ensure_ascii=False, allow_nan=False)
    return result


def main(argv: list[str] | None = None) -> int:
    """Point d'entrée CLI : ``python -m src.agent.agent``."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Single Agent LangGraph (IA / ML / DL / NLP)")
    parser.add_argument("--question", "-q", default=None, help="Question à poser à l'agent")
    args = parser.parse_args(argv)

    question = args.question
    if question is None:
        try:
            question = input("Question : ")
        except (EOFError, KeyboardInterrupt):
            print("\nInterruption : aucune question envoyée.")
            return 1

    result = run_agent(question)
    print("\n=== Réponse ===")
    print(result["answer"] or "(aucune réponse produite)")
    print("\n=== Outils utilisés ===")
    print(", ".join(result["tools_used"]) if result["tools_used"] else "(aucun)")
    print("\n=== Sources ===")
    if result["sources"]:
        for idx, src in enumerate(result["sources"], start=1):
            label = src.get("reference") or src.get("title") or src.get("database") or str(src)
            print(f"  {idx}. [{src.get('tool', '?')}] {label}")
    else:
        print("(aucune source réellement obtenue)")
    print("\n=== Métriques ===")
    print(json.dumps(result["metrics"], ensure_ascii=False, indent=2, allow_nan=False))
    print(f"Statut : {result['status']} | Raison d'arrêt : {result['stop_reason']}")
    if result["errors"]:
        print("Erreurs :")
        for err in result["errors"]:
            print(f"  - {err}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

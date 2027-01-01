"""Nœuds du Single Agent LangGraph (étape 6.5).

Fabriques de nœuds avec dépendances injectées (LLM, outils, limites, compteur de métriques)
afin de permettre des tests unitaires deterministes sans Ollama, Internet ni ChromaDB.
Aucun appel réseau n'est effectué à l'import.

Choix du nœud d'exécution des outils :
``ToolNode`` de LangGraph n'est PAS utilisé. Vérification faite sur ``langgraph==1.3.6`` :
il délègue directement ``tool.invoke(tool_call)`` sans vérifier l'identifiant d'appel, sans
refuser les identifiants dupliqués, sans contrôler les limites d'exécution ni distinguer
statut de transport LangChain et statut métier JSON. En outre, les trois ``StructuredTool``
possèdent un ``handle_validation_error`` qui transforme un appel invalide en ``ToolMessage``
après invocation de l'outil, ce qui ne permet pas de garantir « aucun appel invalide n'est
jamais exécuté » ni de comptabiliser strictement les rejets. Le nœud sécurisé ci-dessous
réutilise les véritables objets ``StructuredTool`` et leurs schémas Pydantic, mais valide
et filtre chaque appel AVANT toute invocation.
"""

from __future__ import annotations

import json
import math
import time
from collections.abc import Mapping, Sequence
from typing import Any

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable

from src.agent.llm import (
    AgentLLMConnectionError,
    AgentLLMEmptyResponseError,
    AgentLLMError,
    AgentLLMTimeoutError,
    LLMMetricsTracker,
    extract_llm_metrics,
    invoke_llm,
    validate_tool_calls,
    tools as DEFAULT_TOOLS,
)
from src.agent.prompts import SYSTEM_PROMPT
from src.agent.state import (
    EMPTY_BUSINESS_STATUSES,
    ERROR_BUSINESS_STATUSES,
    REFUSED_BUSINESS_STATUSES,
    STATUS_BLOCKED,
    STATUS_IMPOSSIBLE,
    STATUS_PARTIAL,
    STATUS_SUCCESS,
    TOOL_BUSINESS_STATUSES,
    USABLE_BUSINESS_STATUSES,
    AgentLimits,
    AgentState,
)

DEFAULT_LIMITS = AgentLimits()

# Arguments d'entrée autorisés, affichés dans les retours d'erreur pour aider le LLM à corriger
ALLOWED_ARGUMENTS: dict[str, str] = {
    "document_search": '{"question": "..."}',
    "sql_search": '{"question": "..."}',
    "web_search": '{"query": "...", "search_type": "text", "max_results": 5}',
}

_LIMIT_STOP_REASONS = frozenset(
    {
        "max_iterations",
        "max_tool_calls",
        "max_invalid_corrections",
        "repeated_tool_calls",
    }
)


# ---------------------------------------------------------------------------
# Utilitaires de sérialisation et de traçabilité
# ---------------------------------------------------------------------------


def _json_safe(value: Any) -> Any:
    """Convertit récursivement une valeur en structure strictement JSON-sérialisable."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "model_dump"):
        try:
            return _json_safe(value.model_dump())
        except Exception:  # pragma: no cover - défensif
            return str(type(value).__name__)
    return str(value)


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, Mapping) and isinstance(block.get("text"), str):
                parts.append(block["text"])
        return " ".join(parts)
    return ""


def _parse_tool_content(content: Any) -> dict[str, Any] | None:
    """Extrait le dict JSON métier d'un ToolMessage sans jamais en inventer un."""
    if isinstance(content, Mapping):
        return dict(content)
    if isinstance(content, list):
        for block in content:
            if isinstance(block, Mapping) and isinstance(block.get("text"), str):
                return _parse_tool_content(block["text"])
        return None
    if not isinstance(content, str):
        return None
    try:
        parsed = json.loads(content)
    except (TypeError, ValueError):
        return None
    return dict(parsed) if isinstance(parsed, Mapping) else None


def _trace_entry(state: AgentState, node: str, event: str, **details: Any) -> dict[str, Any]:
    return {
        "timestamp_s": round(max(0.0, time.perf_counter() - state.get("start_time", time.perf_counter())), 6),
        "node": node,
        "event": event,
        "details": _json_safe(details),
    }


def _sum_optional(current: int | None, incoming: int | None) -> int | None:
    if incoming is None:
        return current
    return (current or 0) + incoming


def _call_signature(name: Any, args: Any) -> str:
    """Signature canonique d'un appel, utilisée uniquement pour détecter les répétitions."""
    try:
        return json.dumps({"name": name, "args": args}, sort_keys=True, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return f"{name}:{repr(args)}"


def _rejection_content(name: Any, status: str, errors: list[str]) -> str:
    allowed = ALLOWED_ARGUMENTS.get(str(name))
    payload = {
        "tool_name": name,
        "status": "rejected_call",
        "is_technical_error": False,
        "message": "Appel d'outil refusé avant exécution : aucun outil n'a été lancé.",
        "rejection_reason": status,
        "errors": errors,
        "allowed_arguments": allowed,
    }
    return json.dumps(payload, ensure_ascii=False, allow_nan=False)


def _rejection_message(call_id: str, name: Any, status: str, errors: list[str]) -> ToolMessage:
    return ToolMessage(
        content=_rejection_content(name, status, errors),
        tool_call_id=call_id,
        status="error",
    )


# ---------------------------------------------------------------------------
# Nœud Agent (décision du LLM)
# ---------------------------------------------------------------------------


def make_agent_node(
    llm: Runnable,
    *,
    tracker: LLMMetricsTracker | None = None,
    tools_list: Sequence[Any] | None = None,
    limits: AgentLimits | None = None,
):
    """Fabrique le nœud de décision du LLM (sans jamais exécuter les outils)."""
    resolved_limits = DEFAULT_LIMITS if limits is None else limits
    resolved_tools = list(DEFAULT_TOOLS if tools_list is None else tools_list)
    local_tracker = LLMMetricsTracker() if tracker is None else tracker

    def agent_node(state: AgentState) -> dict[str, Any]:
        trace: list[dict[str, Any]] = []
        errors: list[str] = []

        def _stop(error_kind: str, message: str, *, stop_reason: str, status: str) -> dict[str, Any]:
            snap = local_tracker.to_dict()
            errors.append(f"{error_kind}: {message}")
            trace.append(
                _trace_entry(
                    state,
                    "agent",
                    "error",
                    error_type=error_kind,
                    message=message,
                    stop_reason=stop_reason,
                    metrics=snap,
                )
            )
            return {
                "errors": errors,
                "trace": trace,
                "pending_tool_calls": [],
                "final_answer": None,
                "stop_reason": stop_reason,
                "status": status,
                "answer_completeness": "unavailable",
                "has_unrecoverable_error": True,
                "next_action": "controlled_stop",
                "llm_calls": snap["llm_calls"] if snap else state["llm_calls"],
                "agent_llm_duration_s": snap["total_duration_s"] if snap else state["agent_llm_duration_s"],
                "agent_generation_duration_s": (
                    snap["generation_duration_s"] if snap else state["agent_generation_duration_s"]
                ),
                "agent_model": (snap["model_name"] if snap else state["agent_model"]),
            }

        if state["iterations"] >= resolved_limits.max_iterations:
            trace.append(
                _trace_entry(
                    state,
                    "agent",
                    "limit_reached",
                    stop_reason="max_iterations",
                    iterations=state["iterations"],
                    limit=resolved_limits.max_iterations,
                )
            )
            return {
                "trace": trace,
                "pending_tool_calls": [],
                "stop_reason": "max_iterations",
                "status": STATUS_PARTIAL,
                "answer_completeness": "partial",
                "has_unrecoverable_error": True,
                "next_action": "controlled_stop",
            }

        prompt = [SystemMessage(content=SYSTEM_PROMPT)] + list(state["messages"])
        try:
            response = invoke_llm(llm, prompt, tracker=local_tracker)
        except AgentLLMTimeoutError as exc:
            return _stop("AgentLLMTimeoutError", str(exc), stop_reason="llm_timeout", status=STATUS_BLOCKED)
        except AgentLLMConnectionError as exc:
            return _stop(
                "AgentLLMConnectionError", str(exc), stop_reason="llm_connection_error", status=STATUS_BLOCKED
            )
        except AgentLLMEmptyResponseError as exc:
            return _stop(
                "AgentLLMEmptyResponseError", str(exc), stop_reason="llm_empty_response", status=STATUS_IMPOSSIBLE
            )
        except AgentLLMError as exc:
            return _stop(type(exc).__name__, str(exc), stop_reason="llm_error", status=STATUS_BLOCKED)
        except Exception as exc:  # pragma: no cover - invoke_llm normalise déjà les erreurs connues
            return _stop(type(exc).__name__, str(exc), stop_reason="llm_error", status=STATUS_BLOCKED)

        metrics = extract_llm_metrics(response)
        validations = validate_tool_calls(response, resolved_tools)
        text = _message_text(getattr(response, "content", ""))
        has_calls = bool(validations)

        snap = local_tracker.to_dict()
        input_partial = _sum_optional(state["input_tokens_partial"], metrics["input_tokens"])
        output_partial = _sum_optional(state["output_tokens_partial"], metrics["output_tokens"])
        tokens_complete = (
            state["tokens_complete"]
            and metrics["input_tokens"] is not None
            and metrics["output_tokens"] is not None
        )

        trace.append(
            _trace_entry(
                state,
                "agent",
                "llm_response",
                iteration=state["iterations"] + 1,
                num_tool_calls=len(validations),
                validation_statuses=[v["status"] for v in validations],
                final_answer=not has_calls,
                metrics=metrics,
                messages_added=1,
            )
        )

        return {
            "messages": [response],
            "iterations": state["iterations"] + 1,
            "llm_calls": snap["llm_calls"] if snap else state["llm_calls"] + 1,
            "agent_llm_duration_s": snap["total_duration_s"] if snap else state["agent_llm_duration_s"],
            "agent_generation_duration_s": (
                snap["generation_duration_s"] if snap else state["agent_generation_duration_s"]
            ),
            "agent_model": (snap["model_name"] if snap else state["agent_model"]) or metrics["model"],
            "input_tokens_partial": input_partial,
            "output_tokens_partial": output_partial,
            "tokens_complete": tokens_complete,
            "requested_tool_calls": [
                {
                    "iteration": state["iterations"] + 1,
                    "name": v["name"],
                    "args": _json_safe(v["args"]),
                    "id": v["id"],
                    "is_valid": v["is_valid"],
                    "status": v["status"],
                    "errors": list(v["errors"]),
                }
                for v in validations
            ],
            "pending_tool_calls": validations,
            "tool_calls_requested": state["tool_calls_requested"] + len(validations),
            "final_answer": None if has_calls else text,
            "trace": trace,
            "next_action": "tool_execution" if has_calls else "finalize",
        }

    return agent_node


# ---------------------------------------------------------------------------
# Nœud d'exécution sécurisée des outils
# ---------------------------------------------------------------------------


def _normalize_business_status(tool_name: str, payload: dict[str, Any] | None, transport_status: str) -> str:
    """Distingue transport LangChain et statut métier JSON de l'outil."""
    raw = payload.get("status") if payload else None
    business = raw.strip().lower() if isinstance(raw, str) else "error"
    allowed = TOOL_BUSINESS_STATUSES.get(tool_name, frozenset())
    if business not in allowed:
        return "error"
    if transport_status == "error" and business == "success":
        # Transport en erreur malgré un statut métier success : incohérence, jamais une preuve.
        return "error"
    return business


def _classify_outcome(
    tool_name: str,
    business_status: str,
    payload: dict[str, Any] | None,
    transport_status: str,
) -> str:
    if business_status in ERROR_BUSINESS_STATUSES or transport_status == "error":
        return "error"
    if business_status in EMPTY_BUSINESS_STATUSES:
        return "no_results"
    if business_status in REFUSED_BUSINESS_STATUSES:
        return "rejected"
    if business_status in USABLE_BUSINESS_STATUSES:
        if payload is not None and payload.get("is_technical_error"):
            return "error"
        num_results = payload.get("num_results") if payload else 0
        sources = payload.get("sources") if payload else []
        has_context = payload.get("has_sufficient_context") if payload else None
        if has_context is False or (not isinstance(num_results, int) or num_results <= 0) or not sources:
            return "no_results"
        return "usable"
    return "error"


def _extract_sources(tool_name: str, outcome: str, payload: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Conserve uniquement les sources réellement retournées lors d'un résultat exploitable."""
    if outcome != "usable" or payload is None:
        return []
    raw_sources = payload.get("sources")
    if not isinstance(raw_sources, list):
        return []
    clean: list[dict[str, Any]] = []
    for item in raw_sources:
        if not isinstance(item, Mapping):
            continue
        entry = _json_safe(dict(item))
        entry["tool"] = tool_name
        entry["provenance"] = [tool_name]
        if tool_name == "web_search":
            entry["untrusted_external_content"] = True
        clean.append(entry)
    return clean


def _extract_internal_metrics(payload: dict[str, Any] | None) -> dict[str, Any]:
    """Métriques des appels LLM internes aux outils (uniquement sql_search les expose)."""
    if payload is None:
        return {
            "internal_llm_calls": 0,
            "internal_input_tokens": None,
            "internal_output_tokens": None,
            "internal_tokens_complete": True,
        }
    raw_calls = payload.get("llm_calls")
    calls = raw_calls if isinstance(raw_calls, int) and not isinstance(raw_calls, bool) and raw_calls >= 0 else 0
    in_tok = payload.get("input_tokens")
    out_tok = payload.get("output_tokens")
    in_tok = in_tok if isinstance(in_tok, int) and not isinstance(in_tok, bool) and in_tok >= 0 else None
    out_tok = out_tok if isinstance(out_tok, int) and not isinstance(out_tok, bool) and out_tok >= 0 else None
    complete = calls == 0 or (in_tok is not None and out_tok is not None)
    return {
        "internal_llm_calls": calls,
        "internal_input_tokens": in_tok,
        "internal_output_tokens": out_tok,
        "internal_tokens_complete": complete,
    }


def make_tool_execution_node(
    tools_list: Sequence[Any] | None = None,
    *,
    limits: AgentLimits | None = None,
):
    """Fabrique le nœud sécurisé de validation et d'exécution des appels d'outils."""
    resolved_tools = list(DEFAULT_TOOLS if tools_list is None else tools_list)
    resolved_limits = DEFAULT_LIMITS if limits is None else limits
    by_name = {getattr(tool, "name", None): tool for tool in resolved_tools}

    def tool_execution_node(state: AgentState) -> dict[str, Any]:
        calls = list(state["pending_tool_calls"])
        ids_seen = list(state["tool_call_ids_seen"])
        signatures = list(state["seen_tool_signatures"])
        messages: list[ToolMessage] = []
        records: list[dict[str, Any]] = []
        sources: list[dict[str, Any]] = []
        errors: list[str] = []
        trace: list[dict[str, Any]] = []

        executed = state["tool_calls_executed"]
        rejected = state["tool_calls_rejected"]
        internal_calls = state["tool_internal_llm_calls"]
        internal_in = state["tool_internal_input_tokens_partial"]
        internal_out = state["tool_internal_output_tokens_partial"]
        internal_complete = state["tool_internal_tokens_complete"]
        tool_time = state["tool_execution_time_s"]

        had_rejection = False
        stop_reason: str | None = None
        unrecoverable = state["has_unrecoverable_error"]

        for entry in calls:
            name = entry.get("name")
            args = entry.get("args")
            call_id = entry.get("id")
            validation_status = entry.get("status", "valid")
            val_errors = [str(e) for e in (entry.get("errors") or [])]

            # 1. Identifiant : absence ou duplication => corrélation impossible, chemin contrôlé.
            if not isinstance(call_id, str) or not call_id.strip():
                reason = "Identifiant de tool call manquant ou invalide : corrélation impossible."
                errors.append(reason)
                rejected += 1
                had_rejection = True
                unrecoverable = True
                records.append(
                    {
                        "tool": name,
                        "call_id": None,
                        "args": _json_safe(args),
                        "transport_status": None,
                        "business_status": None,
                        "outcome": "rejected_no_id",
                        "errors": val_errors + [reason],
                        "duration_s": 0.0,
                        "sources": [],
                    }
                )
                trace.append(_trace_entry(state, "tool_execution", "unrecoverable_call", reason=reason))
                continue

            if call_id in ids_seen:
                reason = f"Identifiant de tool call dupliqué ou ambigu : '{call_id}'."
                errors.append(reason)
                rejected += 1
                had_rejection = True
                unrecoverable = True
                records.append(
                    {
                        "tool": name,
                        "call_id": call_id,
                        "args": _json_safe(args),
                        "transport_status": None,
                        "business_status": None,
                        "outcome": "rejected_duplicate_id",
                        "errors": val_errors + [reason],
                        "duration_s": 0.0,
                        "sources": [],
                    }
                )
                trace.append(_trace_entry(state, "tool_execution", "unrecoverable_call", reason=reason))
                continue
            ids_seen.append(call_id)

            # 2. Validation Pydantic / nom autorisé (issue de validate_tool_calls, sans assouplissement).
            if validation_status != "valid":
                rejected += 1
                had_rejection = True
                detail_errors = val_errors or [f"Appel invalide ({validation_status})."]
                messages.append(_rejection_message(call_id, name, validation_status, detail_errors))
                records.append(
                    {
                        "tool": name,
                        "call_id": call_id,
                        "args": _json_safe(args),
                        "transport_status": "error",
                        "business_status": "rejected_call",
                        "outcome": "rejected_" + str(validation_status),
                        "errors": detail_errors,
                        "duration_s": 0.0,
                        "sources": [],
                    }
                )
                trace.append(
                    _trace_entry(
                        state, "tool_execution", "call_rejected", call_id=call_id, tool=name,
                        reason=validation_status, errors=detail_errors, tool_invoked=False,
                    )
                )
                continue

            # 3. Détection d'appels identiques répétés (boucle inutile).
            signature = _call_signature(name, args)
            if signature in signatures:
                stop_reason = "repeated_tool_calls"
                rejected += 1
                had_rejection = True
                detail_errors = ["Appel identique déjà exécuté lors de cette session : répétition refusée."]
                messages.append(_rejection_message(call_id, name, "repeated_tool_call", detail_errors))
                records.append(
                    {
                        "tool": name,
                        "call_id": call_id,
                        "args": _json_safe(args),
                        "transport_status": "error",
                        "business_status": "rejected_call",
                        "outcome": "rejected_repeated_call",
                        "errors": detail_errors,
                        "duration_s": 0.0,
                        "sources": [],
                    }
                )
                trace.append(
                    _trace_entry(
                        state, "tool_execution", "repeated_call", call_id=call_id, tool=name,
                        signature=signature, tool_invoked=False,
                    )
                )
                continue

            # 4. Limite d'appels d'outils exécutés.
            if executed >= resolved_limits.max_tool_calls:
                if stop_reason is None:
                    stop_reason = "max_tool_calls"
                rejected += 1
                had_rejection = True
                detail_errors = [
                    f"Limite d'appels d'outils exécutés atteinte ({resolved_limits.max_tool_calls})."
                ]
                messages.append(_rejection_message(call_id, name, "tool_call_limit_exceeded", detail_errors))
                records.append(
                    {
                        "tool": name,
                        "call_id": call_id,
                        "args": _json_safe(args),
                        "transport_status": "error",
                        "business_status": "rejected_call",
                        "outcome": "rejected_limit_exceeded",
                        "errors": detail_errors,
                        "duration_s": 0.0,
                        "sources": [],
                    }
                )
                trace.append(
                    _trace_entry(
                        state, "tool_execution", "call_limit_exceeded", call_id=call_id, tool=name,
                        limit=resolved_limits.max_tool_calls, tool_invoked=False,
                    )
                )
                continue

            # 5. Exécution réelle du StructuredTool (uniquement après toutes les validations).
            tool = by_name.get(name)
            if tool is None:  # défensif : validate_tool_calls a déjà vérifié le nom
                rejected += 1
                had_rejection = True
                detail_errors = [f"Outil inconnu : '{name}'."]
                messages.append(_rejection_message(call_id, name, "unknown_tool", detail_errors))
                records.append(
                    {
                        "tool": name,
                        "call_id": call_id,
                        "args": _json_safe(args),
                        "transport_status": "error",
                        "business_status": "rejected_call",
                        "outcome": "rejected_unknown_tool",
                        "errors": detail_errors,
                        "duration_s": 0.0,
                        "sources": [],
                    }
                )
                continue

            signatures.append(signature)
            tool_call = {"name": name, "args": args, "id": call_id, "type": "tool_call"}
            started = time.perf_counter()
            try:
                msg = tool.invoke(tool_call)
            except Exception as exc:  # pragma: no cover - les outils ne lèvent normalement pas
                duration = time.perf_counter() - started
                tool_time += duration
                executed += 1
                payload = None
                transport_status = "error"
                business_status = "error"
                outcome = "error"
                detail_errors = [f"Exception inattendue de l'outil {name} : {type(exc).__name__}."]
                errors.append(detail_errors[0])
                content = _rejection_content(name, "tool_exception", detail_errors)
                msg = ToolMessage(content=content, tool_call_id=call_id, status="error")
            else:
                duration = time.perf_counter() - started
                tool_time += duration
                executed += 1
                if not isinstance(msg, ToolMessage) or getattr(msg, "tool_call_id", None) != call_id:
                    unrecoverable = True
                    errors.append(
                        f"ToolMessage non corrélé à l'identifiant '{call_id}' : arrêt contrôlé."
                    )
                    trace.append(
                        _trace_entry(state, "tool_execution", "unrecoverable_correlation", call_id=call_id)
                    )
                    records.append(
                        {
                            "tool": name,
                            "call_id": call_id,
                            "args": _json_safe(args),
                            "transport_status": None,
                            "business_status": None,
                            "outcome": "rejected_correlation_error",
                            "errors": ["Correspondance AIMessage/ToolMessage impossible."],
                            "duration_s": round(duration, 6),
                            "sources": [],
                        }
                    )
                    continue
                transport_status = str(getattr(msg, "status", None) or "success")
                payload = _parse_tool_content(getattr(msg, "content", None))
                business_status = _normalize_business_status(str(name), payload, transport_status)
                outcome = _classify_outcome(str(name), business_status, payload, transport_status)
                detail_errors = []
                if outcome == "error":
                    err_text = (payload or {}).get("error") or (payload or {}).get("message")
                    detail_errors = [str(err_text or f"Erreur métier de l'outil {name} ({business_status}).")]
                    errors.append(f"{name} [{business_status}]: {detail_errors[0]}")
                messages.append(msg)

            internal = _extract_internal_metrics(payload)
            internal_calls += internal["internal_llm_calls"]
            internal_in = _sum_optional(internal_in, internal["internal_input_tokens"])
            internal_out = _sum_optional(internal_out, internal["internal_output_tokens"])
            internal_complete = internal_complete and internal["internal_tokens_complete"]

            call_sources = _extract_sources(str(name), outcome, payload)
            sources.extend(call_sources)
            records.append(
                {
                    "tool": name,
                    "call_id": call_id,
                    "args": _json_safe(args),
                    "signature": signature,
                    "transport_status": transport_status,
                    "business_status": business_status,
                    "status": business_status,
                    "outcome": outcome,
                    "duration_s": round(duration, 6),
                    "num_results": (payload or {}).get("num_results"),
                    "has_sufficient_context": (payload or {}).get("has_sufficient_context"),
                    "is_technical_error": (payload or {}).get("is_technical_error"),
                    "error": (payload or {}).get("error"),
                    "errors": detail_errors,
                    "sources": call_sources,
                    "internal_llm_calls": internal["internal_llm_calls"],
                    "internal_input_tokens": internal["internal_input_tokens"],
                    "internal_output_tokens": internal["internal_output_tokens"],
                    "internal_tokens_complete": internal["internal_tokens_complete"],
                }
            )
            trace.append(
                _trace_entry(
                    state,
                    "tool_execution",
                    "call_executed",
                    call_id=call_id,
                    tool=name,
                    args=_json_safe(args),
                    transport_status=transport_status,
                    business_status=business_status,
                    outcome=outcome,
                    duration_s=round(duration, 6),
                    num_sources=len(call_sources),
                    internal_llm_calls=internal["internal_llm_calls"],
                )
            )

        new_rounds = state["invalid_correction_rounds"] + (1 if had_rejection else 0)
        if unrecoverable and stop_reason is None:
            stop_reason = "malformed_tool_call_no_id"
        elif new_rounds > resolved_limits.max_invalid_corrections and stop_reason is None:
            stop_reason = "max_invalid_corrections"

        next_action = "controlled_stop" if stop_reason else "agent"
        if stop_reason:
            trace.append(
                _trace_entry(state, "tool_execution", "stop", stop_reason=stop_reason, next_action=next_action)
            )

        return {
            "messages": messages,
            "tool_results": records,
            "sources": list(state["sources"]) + sources,
            "pending_tool_calls": [],
            "errors": errors,
            "trace": trace,
            "tool_call_ids_seen": ids_seen,
            "seen_tool_signatures": signatures,
            "tool_calls_executed": executed,
            "tool_calls_rejected": rejected,
            "invalid_correction_rounds": new_rounds,
            "tool_internal_llm_calls": internal_calls,
            "tool_internal_input_tokens_partial": internal_in,
            "tool_internal_output_tokens_partial": internal_out,
            "tool_internal_tokens_complete": internal_complete,
            "tool_execution_time_s": round(tool_time, 6),
            "stop_reason": stop_reason,
            "has_unrecoverable_error": unrecoverable or bool(stop_reason),
            "next_action": next_action,
        }

    return tool_execution_node


# ---------------------------------------------------------------------------
# Finalisation / arrêt contrôlé
# ---------------------------------------------------------------------------


def _dedup_sources(sources: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Déduplique les sources sans perdre leur provenance (liste ``provenance``)."""
    result: list[dict[str, Any]] = []
    positions: dict[str, int] = {}
    for item in sources:
        if not isinstance(item, Mapping):
            continue
        entry = _json_safe(dict(item))
        provenance = entry.get("provenance")
        if not isinstance(provenance, list) or not provenance:
            tool = entry.get("tool")
            provenance = [tool] if isinstance(tool, str) and tool else []
            entry["provenance"] = provenance
        key_source = {k: v for k, v in entry.items() if k not in {"provenance", "tool"}}
        key = json.dumps(key_source, sort_keys=True, ensure_ascii=False, default=str)
        if key in positions:
            existing = result[positions[key]]
            for tool in provenance:
                if tool not in existing["provenance"]:
                    existing["provenance"].append(tool)
        else:
            positions[key] = len(result)
            result.append(entry)
    return result


def build_metrics(state: AgentState) -> dict[str, Any]:
    """Construit les métriques finales à partir de l'état réellement cumulé.

    Les appels LLM internes aux outils sont comptabilisés séparément puis intégrés au total
    global, sans double comptage. Les sommes de tokens indisponibles restent ``None`` et
    les sommes partielles sont exposées explicitement.
    """
    agent_calls = int(state["llm_calls"])
    internal_calls = int(state["tool_internal_llm_calls"])
    tokens_complete = bool(state["tokens_complete"] and state["tool_internal_tokens_complete"])

    input_partial = _sum_optional(
        state["input_tokens_partial"], state["tool_internal_input_tokens_partial"]
    )
    output_partial = _sum_optional(
        state["output_tokens_partial"], state["tool_internal_output_tokens_partial"]
    )

    return {
        "iterations": int(state["iterations"]),
        "llm_calls": agent_calls + internal_calls,
        "agent_llm_calls": agent_calls,
        "tool_internal_llm_calls": internal_calls,
        "tool_calls_requested": int(state["tool_calls_requested"]),
        "tool_calls_executed": int(state["tool_calls_executed"]),
        "tool_calls_rejected": int(state["tool_calls_rejected"]),
        "input_tokens": input_partial if tokens_complete else None,
        "output_tokens": output_partial if tokens_complete else None,
        "input_tokens_partial": input_partial,
        "output_tokens_partial": output_partial,
        "tokens_complete": tokens_complete,
        "agent_llm_duration_s": round(float(state["agent_llm_duration_s"]), 6),
        "agent_generation_duration_s": state["agent_generation_duration_s"],
        "tool_execution_time_s": round(float(state["tool_execution_time_s"]), 6),
        "execution_time_s": round(
            max(0.0, time.perf_counter() - float(state["start_time"])), 6
        ),
        "model": state["agent_model"],
    }


def _finalize(state: AgentState, *, forced_stop: bool) -> dict[str, Any]:
    """Agrège sources, métriques, statut et raison d'arrêt de façon honnête."""
    answer = state["final_answer"]
    if not isinstance(answer, str) or not answer.strip():
        answer = None

    sources = _dedup_sources(state["sources"])
    errors = list(state["errors"])
    trace = list(state["trace"])
    stop_reason = state["stop_reason"]
    results = list(state["tool_results"])
    usable = sum(1 for r in results if r.get("outcome") == "usable")
    resolved_tools = {r.get("tool") for r in results if r.get("outcome") == "usable"}
    unresolved_rejections = sum(
        1
        for r in results
        if str(r.get("outcome", "")).startswith("rejected_") and r.get("tool") not in resolved_tools
    )
    problems = sum(1 for r in results if r.get("outcome") in {"error", "rejected", "no_results"})
    problems += unresolved_rejections

    if not answer:
        status = STATUS_BLOCKED if (stop_reason or "").startswith("llm_") else STATUS_IMPOSSIBLE
        completeness = "unavailable"
        if stop_reason is None:
            stop_reason = "empty_final_answer"
        if not any("Aucune réponse finale" in e for e in errors):
            errors.append("Aucune réponse finale exploitable produite par le LLM.")
    elif stop_reason or forced_stop:
        status = STATUS_PARTIAL if usable > 0 else (
            STATUS_BLOCKED if (stop_reason or "").startswith("llm_") else STATUS_IMPOSSIBLE
        )
        completeness = "partial" if usable > 0 else "unavailable"
        if stop_reason is None:
            stop_reason = "controlled_stop"
    elif problems > 0:
        status = STATUS_PARTIAL
        completeness = "partial"
        stop_reason = "final_answer"
    else:
        status = STATUS_SUCCESS
        completeness = "complete"
        stop_reason = "final_answer"

    execution_time_s = round(max(0.0, time.perf_counter() - float(state["start_time"])), 6)
    metrics = build_metrics(state)
    metrics["execution_time_s"] = execution_time_s

    trace.append(
        _trace_entry(
            state,
            "controlled_stop" if forced_stop else "finalize",
            "completed",
            status=status,
            answer_completeness=completeness,
            stop_reason=stop_reason,
            num_sources=len(sources),
            num_tool_results=len(results),
        )
    )

    return {
        "final_answer": answer,
        "sources": sources,
        "errors": errors,
        "trace": trace,
        "status": status,
        "answer_completeness": completeness,
        "stop_reason": stop_reason,
        "execution_time_s": execution_time_s,
        "metrics": metrics,
        "next_action": None,
        "has_unrecoverable_error": False,
    }


def make_finalize_node():
    """Fabrique le nœud de finalisation (réponse finale du LLM)."""
    return lambda state: _finalize(state, forced_stop=False)


def make_controlled_stop_node():
    """Fabrique le nœud d'arrêt contrôlé en cas d'erreur ou de limite atteinte."""
    return lambda state: _finalize(state, forced_stop=True)


def create_nodes(
    llm: Runnable,
    *,
    tracker: LLMMetricsTracker | None = None,
    tools_list: Sequence[Any] | None = None,
    limits: AgentLimits | None = None,
) -> dict[str, Any]:
    """Crée l'ensemble des nœuds du graphe avec les mêmes dépendances injectées."""
    return {
        "agent": make_agent_node(llm, tracker=tracker, tools_list=tools_list, limits=limits),
        "tool_execution": make_tool_execution_node(tools_list=tools_list, limits=limits),
        "finalize": make_finalize_node(),
        "controlled_stop": make_controlled_stop_node(),
    }


__all__ = [
    "ALLOWED_ARGUMENTS",
    "DEFAULT_LIMITS",
    "make_agent_node",
    "make_tool_execution_node",
    "make_finalize_node",
    "make_controlled_stop_node",
    "create_nodes",
    "build_metrics",
]

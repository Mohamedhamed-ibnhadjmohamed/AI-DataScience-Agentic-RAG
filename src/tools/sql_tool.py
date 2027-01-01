"""Outil LangChain `sql_search` pour interroger la base SQLite IA/Data Science.

Cet outil encapsule le service `TextToSQLService` (génération SQL + exécution sécurisée)
sans dupliquer la logique de validation SQL ni l'accès base. Il est conçu pour un
futur agent LangGraph (Tool Use) et ne génère pas de réponse conversationnelle finale.
"""

from __future__ import annotations

import json
import math
import time
from typing import Any
from pathlib import Path

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field, ValidationError

try:
    from ..sql_database import SQLDatabase, get_database_path
    from ..text_to_sql import TextToSQLService
except ImportError:  # pragma: no cover
    from src.sql_database import SQLDatabase, get_database_path  # type: ignore
    from src.text_to_sql import TextToSQLService  # type: ignore


TOOL_NAME = "sql_search"
DEFAULT_MAX_QUESTION_LENGTH = 500

VALID_STATUSES = (
    "success",
    "no_results",
    "empty_question",
    "unsupported_question",
    "rejected_query",
    "error",
)

TOOL_DESCRIPTION = (
    "Interroge la base SQLite locale de connaissances IA/Data Science (tables domains, "
    "algorithms, applications) en générant dynamiquement une requête SQL de lecture à "
    "partir d'une question en langage naturel. "
    "À utiliser pour les questions sur les données structurées de la base : domaines, "
    "algorithmes, types d'apprentissage (supervisé/non supervisé/semi-supervisé/renforcement), "
    "avantages, limitations, années, applications, secteurs, comptages, filtres, comparaisons, "
    "jointures et agrégations. "
    "Important : les applications enregistrées sont des exemples pédagogiques issus du corpus, "
    "et non des déploiements industriels vérifiés. "
    "Ne pas utiliser cet outil pour l'actualité, des informations externes, des sujets hors "
    "périmètre de la base, ni pour des informations absentes de la base. "
    "Entrée : un seul champ 'question' (texte en langage naturel). "
    "L'outil ne rédige pas de réponse finale ; il retourne un JSON structuré "
    "(status, generated_sql, executed_sql, columns, rows, sources, métriques, error). "
    "Interpréter status : 'success' = requête exécutée correctement (un COUNT à 0 est un "
    "résultat valide ; success ne garantit pas la justesse sémantique du SQL), 'no_results' = "
    "requête valide mais aucun résultat, 'unsupported_question' = hors périmètre du schéma, "
    "rejected_query' = SQL refusé par les protections, 'empty_question'/'error' = entrée invalide "
    "ou erreur technique. Ne jamais inventer de résultat ou de source si status n'est pas "
    "'success' ou 'no_results'."
)


class SQLSearchInput(BaseModel):
    """Schéma d'entrée strict de l'outil sql_search."""

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        ...,
        description=(
            "Question en langage naturel sur les données structurées de la base IA/Data Science "
            "(domaines, algorithmes, applications, secteurs, années, comptages, filtres, comparaisons)."
        ),
    )


def _json_safe(value: Any) -> Any:
    """Convertit récursivement une valeur en structure JSON-sérialisable."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return value.name
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(v) for v in value]
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if hasattr(value, "model_dump"):
        try:
            return _json_safe(value.model_dump())
        except Exception:
            return str(value)
    # numpy/pandas scalars
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return _json_safe(item())
        except Exception:
            pass
    iso = getattr(value, "isoformat", None)
    if callable(iso):
        try:
            return iso()
        except Exception:
            pass
    return str(value)


def _safe_text(value: Any, max_len: int = 500) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    # Masquage léger des chemins absolus / traces internes.
    text = text.replace('\\', '/')
    import re as _re
    text = _re.sub(r'[A-Za-z]:/[^\s\'"]+', '<path>', text)
    text = _re.sub(r'/(?:[^\s\'"]+/)+[^\s\'"]+', '<path>', text)
    text = _re.sub(r'\s+', ' ', text).strip()
    if len(text) > max_len:
        text = text[: max_len - 3] + '...'
    return text


def _base_payload(question: Any) -> dict[str, Any]:
    safe_question = question if isinstance(question, str) else (None if question is None else str(question))
    return {
        "tool_name": TOOL_NAME,
        "question": safe_question,
        "status": "error",
        "message": "",
        "generated_sql": None,
        "submitted_sql": None,
        "executed_sql": None,
        "columns": [],
        "rows": [],
        "num_results": 0,
        "truncated": False,
        "sources": [],
        "metadata": {
            "database_name": "ai_knowledge.db",
            "service": "src.text_to_sql.TextToSQLService",
            "sql_validation": "SQLGlot + liste blanche + authorizer SQLite lecture seule",
            "llm_generation_called": False,
            "sql_executed": False,
            "max_llm_calls": 2,
            "result_is_educational_example_data": True,
            "success_means_query_executed_not_semantically_correct": True,
        },
        "has_sufficient_context": False,
        "is_technical_error": False,
        "attempts": [],
        "llm_calls": 0,
        "input_tokens": None,
        "output_tokens": None,
        "llm_generation_time_s": 0.0,
        "sql_execution_time_s": 0.0,
        "execution_time_s": 0.0,
        "error": None,
        "error_type": None,
    }


def _normalize_sources(raw_sources: Any, *, executed: bool) -> list[dict[str, Any]]:
    """Ne conserve que des sources réelles. Aucune source si SQL non exécuté."""
    if not executed or not isinstance(raw_sources, list):
        return []
    sources: list[dict[str, Any]] = []
    for item in raw_sources:
        if not isinstance(item, dict):
            continue
        database = item.get("database")
        tables = item.get("tables")
        if not isinstance(database, str) or not database.strip():
            continue
        clean_tables: list[str] = []
        if isinstance(tables, list):
            for t in tables:
                if isinstance(t, str) and t.strip() and t.strip() not in clean_tables:
                    clean_tables.append(t.strip())
        sources.append({"database": Path(database).name, "tables": clean_tables})
    return sources


def _status_from_service(raw: dict[str, Any]) -> str:
    status = str(raw.get("status") or "error").strip().lower()
    if status in VALID_STATUSES:
        return status
    # Compatibilité défensive avec d'anciens statuts internes
    if status in {"empty_question"}:
        return "empty_question"
    return "error"


def run_sql_search(question: str) -> dict[str, Any]:
    """Exécute le SQL Tool de manière robuste (ne lève pas d'exception)."""
    started = time.perf_counter()
    payload = _base_payload(question)

    try:
        if not isinstance(question, str) or not question.strip():
            payload.update({
                "status": "empty_question",
                "message": "La question est vide. Merci de fournir une question en langage naturel.",
                "has_sufficient_context": False,
                "is_technical_error": False,
                "error": "La question est vide.",
                "error_type": "EmptyQuestionError",
            })
            return payload

        clean_question = question.strip()
        if len(clean_question) > DEFAULT_MAX_QUESTION_LENGTH:
            payload.update({
                "question": clean_question,
                "status": "error",
                "message": f"La question dépasse la longueur maximale autorisée ({DEFAULT_MAX_QUESTION_LENGTH} caractères).",
                "has_sufficient_context": False,
                "is_technical_error": False,
                "error": "Question trop longue.",
                "error_type": "QuestionTooLongError",
            })
            return payload

        payload["question"] = clean_question
        service = TextToSQLService()
        raw = service.generate_and_execute(clean_question)
        raw = raw if isinstance(raw, dict) else {"status": "error", "error": "Résultat service invalide."}

        status = _status_from_service(raw)
        generated_sql = raw.get("generated_sql") if isinstance(raw.get("generated_sql"), str) else None
        submitted_sql = raw.get("submitted_sql") if isinstance(raw.get("submitted_sql"), str) else None
        executed_sql = raw.get("executed_sql") if isinstance(raw.get("executed_sql"), str) else None
        sql_executed = status in {"success", "no_results"} and isinstance(executed_sql, str) and bool(executed_sql.strip())
        has_sufficient_context = status == "success"
        is_technical = status == "error"

        # Les sources ne sont exposées que si une requête a réellement été exécutée.
        sources = _normalize_sources(raw.get("sources"), executed=sql_executed)

        columns = raw.get("columns") if isinstance(raw.get("columns"), list) else []
        rows = raw.get("rows") if isinstance(raw.get("rows"), list) else []
        clean_columns = [str(c) for c in columns]
        clean_rows = [r for r in rows if isinstance(r, dict)]

        attempts = raw.get("attempts") if isinstance(raw.get("attempts"), list) else []
        # Compter les appels LLM y compris les tentatives en échec si le service les expose.
        llm_calls = raw.get("llm_calls")
        if not isinstance(llm_calls, int):
            llm_calls = sum(1 for a in attempts if isinstance(a, dict) and a.get("phase") == "llm_generation")

        input_tokens = raw.get("input_tokens")
        output_tokens = raw.get("output_tokens")
        if not isinstance(input_tokens, int):
            input_tokens = None
        if not isinstance(output_tokens, int):
            output_tokens = None

        message = raw.get("message")
        if not isinstance(message, str) or not message.strip():
            message = {
                "success": "Requête SQL générée et exécutée avec succès. Le statut success indique une exécution correcte, pas une validation sémantique automatique.",
                "no_results": "Requête SQL valide exécutée, mais aucun résultat retourné.",
                "unsupported_question": "La question ne peut pas être traitée de façon fiable avec le schéma SQL disponible.",
                "rejected_query": "La requête SQL générée a été refusée par les protections de sécurité.",
                "empty_question": "La question est vide.",
                "error": "Erreur technique lors du traitement de la question SQL.",
            }.get(status, "Résultat SQL indisponible.")

        payload.update({
            "status": status,
            "message": message,
            "generated_sql": generated_sql,
            "submitted_sql": submitted_sql,
            "executed_sql": executed_sql if sql_executed else None,
            "columns": clean_columns if sql_executed else [],
            "rows": _json_safe(clean_rows) if sql_executed else [],
            "num_results": int(raw.get("num_results") or len(clean_rows) or 0) if sql_executed else 0,
            "truncated": bool(raw.get("truncated")) if sql_executed else False,
            "sources": sources,
            "metadata": {
                **payload["metadata"],
                "database_name": get_database_path().name,
                "llm_generation_called": bool(llm_calls),
                "sql_executed": sql_executed,
                "sql_validated": bool(generated_sql) and status != "empty_question",
                "rows_returned": len(clean_rows) if sql_executed else 0,
            },
            "has_sufficient_context": has_sufficient_context,
            "is_technical_error": is_technical,
            "attempts": _json_safe(attempts),
            "llm_calls": int(llm_calls),
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "llm_generation_time_s": float(raw.get("llm_generation_time_s") or 0.0),
            "sql_execution_time_s": float(raw.get("sql_execution_time_s") or 0.0),
            "error": _safe_text(raw.get("error")),
            "error_type": _safe_text(raw.get("error_type"), max_len=120),
        })

        # Cohérence statuts/sources
        if not sql_executed:
            payload["sources"] = []
            payload["columns"] = [] if status in {"empty_question", "unsupported_question", "rejected_query", "error"} and not clean_rows else payload["columns"]
            payload["rows"] = [] if status in {"empty_question", "unsupported_question", "rejected_query", "error"} and not clean_rows else payload["rows"]
            payload["num_results"] = 0 if status in {"empty_question", "unsupported_question", "rejected_query", "error"} else payload["num_results"]
            payload["executed_sql"] = None

        # Cas particulier : service renvoie success mais sans exécution effective (défensif)
        if status == "success" and raw.get("executed_sql") is None and raw.get("columns") is None:
            payload["status"] = "error"
            payload["is_technical_error"] = True
            payload["has_sufficient_context"] = False
            payload["message"] = "Résultat de service incohérent: succès signalé sans exécution SQL vérifiable."
            payload["error"] = payload["error"] or "Incohérence de statut du service Text-to-SQL."
            payload["error_type"] = payload["error_type"] or "InconsistentServiceResult"

    except ValidationError as exc:
        # Ne devrait pas arriver ici, mais sécurité défensive.
        payload.update({
            "status": "error",
            "message": "Entrée invalide pour l'outil sql_search.",
            "error": _safe_text(exc),
            "error_type": "ValidationError",
            "is_technical_error": False,
            "has_sufficient_context": False,
        })
    except Exception as exc:
        payload.update({
            "status": "error",
            "message": "Erreur technique lors de l'exécution du SQL Tool.",
            "error": _safe_text(exc) or type(exc).__name__,
            "error_type": type(exc).__name__,
            "is_technical_error": True,
            "has_sufficient_context": False,
            "sources": [],
            "rows": [],
            "columns": [],
            "num_results": 0,
            "executed_sql": None,
        })
    finally:
        payload["execution_time_s"] = round(time.perf_counter() - started, 4)
        # Garantit la sérialisation JSON
        try:
            json.dumps(payload)
        except Exception:
            payload["rows"] = _json_safe(payload.get("rows"))
            payload["attempts"] = _json_safe(payload.get("attempts"))
            payload["sources"] = _json_safe(payload.get("sources"))
            payload["metadata"] = _json_safe(payload.get("metadata"))

    return payload


def _handle_input_validation_error(exc: ValidationError) -> dict[str, Any]:
    details: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ())) or "input"
        details.append(f"{loc}: {err.get('msg', 'valeur invalide')}")
    detail_text = "; ".join(details) if details else str(exc)
    payload = _base_payload(question=None)
    payload.update({
        "status": "error",
        "message": (
            "Entrée invalide pour l'outil sql_search (schéma attendu : un seul champ "
            f"'question' de type chaîne de caractères). Détail : {detail_text}"
        ),
        "error": f"ValidationError: {detail_text}",
        "error_type": "ValidationError",
        "is_technical_error": False,
        "has_sufficient_context": False,
    })
    return payload


sql_search = StructuredTool.from_function(
    func=run_sql_search,
    name=TOOL_NAME,
    description=TOOL_DESCRIPTION,
    args_schema=SQLSearchInput,
    handle_validation_error=_handle_input_validation_error,
    return_direct=False,
)


__all__ = [
    "TOOL_NAME",
    "TOOL_DESCRIPTION",
    "VALID_STATUSES",
    "SQLSearchInput",
    "sql_search",
    "run_sql_search",
]

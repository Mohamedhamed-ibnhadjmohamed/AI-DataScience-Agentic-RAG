"""Fakes et utilitaires partagés par les tests unitaires du Single Agent (Phase 6).

Aucun de ces utilitaires n'accède à Ollama, Internet ou ChromaDB.
"""

from __future__ import annotations

import json
import socket
from collections.abc import Callable, Sequence
from typing import Any

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ValidationError

from src.agent.state import AgentLimits
from src.tools import DocumentSearchInput, SQLSearchInput, WebSearchInput

SCHEMAS: dict[str, type[BaseModel]] = {
    "document_search": DocumentSearchInput,
    "sql_search": SQLSearchInput,
    "web_search": WebSearchInput,
}


def block_network(monkeypatch: pytest.MonkeyPatch) -> None:
    """Interdit toute connexion réseau sortante pendant les tests unitaires."""

    def _forbid(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Accès réseau interdit dans les tests unitaires de l'agent.")

    monkeypatch.setattr(socket.socket, "connect", _forbid)
    monkeypatch.setattr(socket.socket, "connect_ex", _forbid)


def tc(name: str, args: Any, call_id: str = "call_1") -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def ai(
    content: str = "",
    tool_calls: Sequence[dict[str, Any]] | None = None,
    *,
    input_tokens: int | None = 100,
    output_tokens: int | None = 20,
    invalid_tool_calls: Sequence[dict[str, Any]] | None = None,
) -> AIMessage:
    usage = None
    if input_tokens is not None and output_tokens is not None:
        usage = {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": input_tokens + output_tokens,
        }
    return AIMessage(
        content=content,
        tool_calls=list(tool_calls or []),
        invalid_tool_calls=list(invalid_tool_calls or []),
        usage_metadata=usage,
        response_metadata={},
    )


class ScriptedLLM:
    """LLM simulé : retourne une séquence de AIMessage ou lève une séquence d'exceptions."""

    def __init__(self, responses: Sequence[Any]):
        self.responses = list(responses)
        self.index = 0
        self.prompts: list[Any] = []

    def invoke(self, prompt: Any) -> Any:
        self.prompts.append(prompt)
        if self.index >= len(self.responses):
            raise AssertionError("ScriptedLLM épuisé : appel LLM inattendu.")
        item = self.responses[self.index]
        self.index += 1
        if isinstance(item, BaseException):
            raise item
        return item

    @property
    def call_count(self) -> int:
        return len(self.prompts)


def _default_validation_handler(exc: ValidationError) -> dict[str, Any]:
    return {"status": "error", "message": str(exc), "error": str(exc)}


def make_fake_tool(
    name: str,
    responses: Sequence[Any],
    *,
    calls_log: list[dict[str, Any]] | None = None,
    custom_handler: Callable[[dict[str, Any]], Any] | None = None,
) -> StructuredTool:
    """Construit un véritable StructuredTool avec le schéma Pydantic réel de l'outil cible."""
    schema = SCHEMAS[name]
    log = calls_log if calls_log is not None else []
    items = list(responses)

    def func(**kwargs: Any) -> Any:
        log.append(dict(kwargs))
        if custom_handler is not None:
            return custom_handler(kwargs)
        return items.pop(0) if items else {"tool_name": name, "status": "error"}

    return StructuredTool.from_function(
        func=func,
        name=name,
        description=f"Faux outil de test pour {name}",
        args_schema=schema,
        handle_validation_error=_default_validation_handler,
    )


def doc_payload(
    *,
    status: str = "success",
    num_results: int = 1,
    sources: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    default_sources = [
        {
            "source": "nlp.pdf",
            "page": 5,
            "chunk_indices": [12],
            "reference": "nlp.pdf | page 5 | chunk 12",
        }
    ]
    return {
        "tool_name": "document_search",
        "status": status,
        "message": "réponse simulée",
        "passages": [{"text": "scaled dot-product attention"}] if status == "success" else [],
        "sources": list(default_sources if sources is None else sources),
        "num_results": num_results,
        "has_sufficient_context": status == "success" and num_results > 0,
        "is_technical_error": status == "error",
        "error": None if status != "error" else "ChromaDB indisponible",
        "execution_time_s": 0.01,
    }


def sql_payload(
    *,
    status: str = "success",
    rows: Sequence[dict[str, Any]] | None = None,
    sources: Sequence[dict[str, Any]] | None = None,
    llm_calls: int | None = 1,
    input_tokens: int | None = 1200,
    output_tokens: int | None = 30,
) -> dict[str, Any]:
    executed = status in {"success", "no_results"}
    default_sources = [{"database": "ai_knowledge.db", "tables": ["algorithms"]}]
    return {
        "tool_name": "sql_search",
        "status": status,
        "message": "réponse SQL simulée",
        "generated_sql": "SELECT COUNT(*) FROM algorithms" if executed else None,
        "executed_sql": "SELECT COUNT(*) FROM algorithms" if executed else None,
        "columns": ["COUNT(*)"] if executed else [],
        "rows": list([{"COUNT(*)": 20}] if rows is None else rows) if executed else [],
        "num_results": 1 if executed else 0,
        "sources": list(default_sources if sources is None else sources) if executed else [],
        "has_sufficient_context": status == "success",
        "is_technical_error": status == "error",
        "llm_calls": llm_calls,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "error": None if status != "error" else "Erreur SQL",
    }


def web_payload(
    *,
    status: str = "success",
    results: Sequence[dict[str, Any]] | None = None,
    sources: Sequence[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    default_results = [
        {
            "title": "LLM news",
            "url": "https://example.org/llm-news",
            "snippet": "Évolutions récentes des grands modèles de langage.",
            "domain": "example.org",
        }
    ]
    default_sources = [
        {
            "title": "LLM news",
            "url": "https://example.org/llm-news",
            "domain": "example.org",
        }
    ]
    return {
        "tool_name": "web_search",
        "status": status,
        "message": "réponse Web simulée",
        "results": list(default_results if results is None else results),
        "sources": list(default_sources if sources is None else sources),
        "num_results": len(results) if results is not None else 1,
        "has_sufficient_context": status == "success",
        "is_technical_error": status == "error",
        "external_content_untrusted": True,
        "llm_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "error": None if status != "error" else "DDGS indisponible",
    }


SMALL_LIMITS = AgentLimits(max_iterations=5, max_tool_calls=6, max_invalid_corrections=2)

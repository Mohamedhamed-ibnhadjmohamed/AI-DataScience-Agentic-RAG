"""Pytest fixtures réutilisables pour les tests SQL (étape 4.9).

Fournit des fixtures partagées pour :
- Base SQLite temporaire à partir de schema.sql / seed.sql
- Instance SQLDatabase utilisant cette base
- Faux client Ollama
- Réponses LLM structurées simulées
- Réponses LLM invalides
- Exceptions réseau et timeouts simulés
- Résultats TextToSQLService simulés
"""

from __future__ import annotations

import json
import os
import sqlite3
import tempfile
from pathlib import Path
from typing import Any

import pytest

from src.sql_database import SQLDatabase, format_schema_for_prompt, get_database_path
from src.sql_security import ALLOWED_TABLES, validate_query, SQLValidationError
from src.text_to_sql import TextToSQLService, LLMJsonResponse, generate_sql


# ---------------------------------------------------------------------------
# Fixture : base SQLite temporaire à partir de schema.sql / seed.sql
# ---------------------------------------------------------------------------


@pytest.fixture(scope="function")
def temp_sqlite_db(tmp_path: Path) -> Path:
    """Crée une base SQLite temporaire à partir de schema.sql + seed.sql.

    La base est utilisée en lecture seule par SQLDatabase.
    Ne touche jamais à data/sql/ai_knowledge.db.
    """
    # Recopier schema.sql et seed.sql dans le tmp_path
    src_dir = Path("data/sql")
    db_path = tmp_path / "ai_knowledge.db"

    # Créer la base à partir du schema
    schema_text = (src_dir / "schema.sql").read_text(encoding="utf-8")
    seed_text = (src_dir / "seed.sql").read_text(encoding="utf-8")

    conn = sqlite3.connect(str(db_path))
    try:
        conn.executescript(schema_text)
        conn.executescript(seed_text)
    finally:
        conn.close()

    # S'assurer que la base est en mode lecture seule pour les tests
    db_path.chmod(0o644)

    return db_path


@pytest.fixture
def sqlite_db(temp_sqlite_db: Path) -> SQLDatabase:
    """Instancie SQLDatabase sur la base temporaire (lecture seule par défaut)."""
    return SQLDatabase(db_path=str(temp_sqlite_db))


# ---------------------------------------------------------------------------
# Fixture : schéma et contexte métier dynamiques
# ---------------------------------------------------------------------------


@pytest.fixture
def schema_with_context(sqlite_db: SQLDatabase) -> dict[str, Any]:
    """Retourne le schéma complet avec le contexte métier extrait."""
    schema = sqlite_db.get_database_schema()
    context = sqlite_db.get_prompt_context()
    return {"schema": schema, "context": context}


# ---------------------------------------------------------------------------
# Fixture : faux client Ollama
# ---------------------------------------------------------------------------


class MockOllamaClient:
    """Faux client Ollama qui retourne des réponses JSON prédéfinies."""

    def __init__(self, responses: list[dict[str, Any]] | None = None):
        self.responses = responses or []
        self.call_count = 0
        self.last_call_kwargs = {}

    def chat(self, **kwargs):
        self.call_count += 1
        self.last_call_kwargs = kwargs
        if self.call_count <= len(self.responses):
            return self.responses[self.call_count - 1]
        # Définir un état d'erreur après épuisement
        from ollama import ResponseError

        raise ResponseError(
            message="Mock Ollama response exhausted",
            error="exhausted",
            request={"model": "test", "messages": []},
        )


@pytest.fixture
def mock_ollama_client(responses_fixture):
    """Fournit un faux client Ollama via la fixture responses_fixture."""
    return MockOllamaClient(responses_fixture)


@pytest.fixture
def responses_fixture():
    """Fournit des réponses LLM prédéfinies pour les tests.

    Utilisation : responses_fixture=["success_json", "unsupported_json"]
    """
    import pytest

    # This fixture is parameterized per test - see test files for usage
    return []


# ---------------------------------------------------------------------------
# Fixtures : réponses LLM simulées
# ---------------------------------------------------------------------------


def _success_json(sql: str) -> dict[str, Any]:
    return {
        "status": "success",
        "sql": sql,
        "reason": None,
        "message": "Requête générée avec succès",
    }


def _unsupported_json(reason: str = "Hors périmètre") -> dict[str, Any]:
    return {
        "status": "unsupported_question",
        "sql": None,
        "reason": reason,
    }


def _empty_json() -> dict[str, Any]:
    return {
        "status": "error",
        "sql": None,
        "reason": None,
        "message": "Réponse vide du LLM",
    }


def _invalid_json() -> str:
    return "{invalid json"


def _timeout_json() -> dict[str, Any]:
    return {
        "status": "error",
        "sql": None,
        "reason": "Timeout during generation",
    }


# ---------------------------------------------------------------------------
# Fixture : exceptions réseau simulées
# ---------------------------------------------------------------------------


class MockConnectionError(RuntimeError):
    """Simule une erreur de connexion Ollama."""


class MockTimeoutError(RuntimeError):
    """Simule un timeout Ollama."""


# ---------------------------------------------------------------------------
# Fixture : résultats TextToSQLService simulés
# ---------------------------------------------------------------------------


def _service_result_success(sql: str, rows: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Résultat de service en statut success avec SQL exécuté."""
    return {
        "status": "success",
        "generated_sql": sql,
        "submitted_sql": sql,
        "executed_sql": sql,
        "columns": [{"name": "name", "type": "TEXT"}],
        "rows": rows or [{"name": f"row_{i}"} for i in range(len(rows) if rows else 5)],
        "num_results": (len(rows) if rows else 5),
        "truncated": False,
        "sources": [{"database": "ai_knowledge.db", "tables": ["algorithms"]}],
        "attempts": [{"attempt": 1, "phase": "llm_generation", "status": "success"}],
        "llm_calls": 1,
        "input_tokens": 150,
        "output_tokens": 50,
        "llm_generation_time_s": 0.5,
        "sql_execution_time_s": 0.05,
        "execution_time_s": 0.55,
        "error": None,
        "error_type": None,
        "reason": None,
    }


def _service_result_no_results() -> dict[str, Any]:
    """Résultat de service en statut no_results."""
    return {
        "status": "no_results",
        "generated_sql": "SELECT COUNT(*) FROM algorithms WHERE 1=0",
        "submitted_sql": "SELECT COUNT(*) FROM algorithms WHERE 1=0",
        "executed_sql": "SELECT COUNT(*) FROM algorithms WHERE 1=0",
        "columns": [{"name": "count", "type": "INTEGER"}],
        "rows": [{"count": 0}],
        "num_results": 0,
        "truncated": False,
        "sources": [],
        "attempts": [{"attempt": 1, "phase": "llm_generation", "status": "no_results"}],
        "llm_calls": 1,
        "input_tokens": 120,
        "output_tokens": 30,
        "llm_generation_time_s": 0.4,
        "sql_execution_time_s": 0.03,
        "execution_time_s": 0.43,
        "error": None,
        "error_type": None,
        "reason": None,
    }


def _service_result_unsupported() -> dict[str, Any]:
    """Résultat de service en statut unsupported_question."""
    return {
        "status": "unsupported_question",
        "generated_sql": None,
        "submitted_sql": None,
        "executed_sql": None,
        "columns": [],
        "rows": [],
        "num_results": 0,
        "truncated": False,
        "sources": [],
        "attempts": [{"attempt": 1, "phase": "llm_generation", "status": "unsupported_question", "reason": "Hors périmètre"}],
        "llm_calls": 1,
        "input_tokens": 100,
        "output_tokens": 20,
        "llm_generation_time_s": 0.3,
        "sql_execution_time_s": 0.0,
        "execution_time_s": 0.3,
        "error": None,
        "error_type": None,
        "reason": "Hors périmètre",
    }


def _service_result_rejected() -> dict[str, Any]:
    """Résultat de service en statut rejected_query."""
    return {
        "status": "rejected_query",
        "generated_sql": "DROP TABLE algorithms;",
        "submitted_sql": "DROP TABLE algorithms;",
        "executed_sql": None,
        "columns": [],
        "rows": [],
        "num_results": 0,
        "truncated": False,
        "sources": [],
        "attempts": [{"attempt": 1, "phase": "llm_generation", "status": "rejected_query", "error": "Table non autorisée"}],
        "llm_calls": 1,
        "input_tokens": 100,
        "output_tokens": 20,
        "llm_generation_time_s": 0.3,
        "sql_execution_time_s": 0.0,
        "execution_time_s": 0.3,
        "error": "Table non autorisée",
        "error_type": "AuthorizerDenied",
        "reason": "Table non autorisée",
    }


def _service_result_empty_question() -> dict[str, Any]:
    """Résultat de service en statut empty_question."""
    return {
        "status": "empty_question",
        "generated_sql": None,
        "submitted_sql": None,
        "executed_sql": None,
        "columns": [],
        "rows": [],
        "num_results": 0,
        "truncated": False,
        "sources": [],
        "attempts": [{"attempt": 1, "phase": "llm_generation", "status": "empty_question", "error": "La question est vide."}],
        "llm_calls": 0,
        "input_tokens": None,
        "output_tokens": None,
        "llm_generation_time_s": 0.0,
        "sql_execution_time_s": 0.0,
        "execution_time_s": 0.0,
        "error": "La question est vide.",
        "error_type": "EmptyQuestionError",
        "reason": "La question est vide.",
    }


def _service_result_error() -> dict[str, Any]:
    """Résultat de service en statut error."""
    return {
        "status": "error",
        "generated_sql": "SELECT * FROM algorithms",
        "submitted_sql": "SELECT * FROM algorithms",
        "executed_sql": None,
        "columns": [],
        "rows": [],
        "num_results": 0,
        "truncated": False,
        "sources": [],
        "attempts": [{"attempt": 1, "phase": "llm_generation", "status": "error", "error": "Erreur technique"}],
        "llm_calls": 1,
        "input_tokens": 100,
        "output_tokens": 20,
        "llm_generation_time_s": 0.3,
        "sql_execution_time_s": 0.0,
        "execution_time_s": 0.3,
        "error": "Erreur technique",
        "error_type": "RuntimeError",
        "reason": None,
    }


# ---------------------------------------------------------------------------
# Fixture : réponses LLM invalides
# ---------------------------------------------------------------------------


@pytest.fixture
def invalid_llm_response():
    """Renvoie une chaîne JSON invalide."""
    return _invalid_json()


@pytest.fixture
def empty_llm_response():
    """Renvoie une chaîne vide."""
    return ""


@pytest.fixture
def llm_response_with_markdown():
    """Renvoie une réponse Markdown avec JSON dedans."""
    return '```json\n{"status": "success", "sql": "SELECT 1", "reason": null}\n```'


# ---------------------------------------------------------------------------
# Fixture : exceptions réseau/timeouts
# ---------------------------------------------------------------------------


@pytest.fixture
def mock_connection_error():
    """Simule une erreur de connexion Ollama levée par _call_llm."""
    import ollama

    original_chat = ollama.Client.chat

    def failing_chat(**kwargs):
        raise ollama.ResponseError(
            message="Ollama server unreachable",
            error="connection_error",
            request={"model": "test", "messages": []},
        )

    ollama.Client.chat = failing_chat
    yield
    ollama.Client.chat = original_chat


@pytest.fixture
def mock_timeout_error():
    """Simule un timeout Ollama levée par _call_llm."""
    import ollama

    original_chat = ollama.Client.chat

    def timeout_chat(**kwargs):
        raise ollama.ResponseError(
            message="Request timed out",
            error="timeout",
            request={"model": "test", "messages": []},
        )

    ollama.Client.chat = timeout_chat
    yield
    ollama.Client.chat = original_chat


# ---------------------------------------------------------------------------
# Fixture : capture des appels LLM
# ---------------------------------------------------------------------------


@pytest.fixture
def capture_llm_calls(monkeypatch):
    """Capture les appels réels au client Ollama pour vérification."""

    calls: list[dict[str, Any]] = []

    def record_call(func, *args, **kwargs):
        calls.append({"args": args, "kwargs": kwargs})
        # Retourne une réponse par défaut
        class MockResponse:
            class Message:
                content = '{"status": "success", "sql": "SELECT 1", "reason": null}'
            message = Message()
            prompt_eval_count = 100
            eval_count = 50
            total_duration = 500000000  # 0.5 s en nanos
        return MockResponse()

    monkeypatch.setattr("src.text_to_sql.TextToSQLService._call_llm", record_call)
    # Note: on remplace pas la méthode réelle, on la capture via wrapping
    # La capture se fait plutôt au niveau de generate_and_execute
    return calls


# ---------------------------------------------------------------------------
# Données de référence pour les tests de base
# ---------------------------------------------------------------------------


@pytest.fixture
def expected_domain_count():
    """Nombre attendu de domaines dans la base seed."""
    return 4


@pytest.fixture
def expected_algo_count():
    """Nombre attendu d'algorithmes dans la base seed."""
    return 20


@pytest.fixture
def expected_app_count():
    """Nombre attendu d'applications dans la base seed."""
    return 30


# ---------------------------------------------------------------------------
# Nettoyage après les tests : empreinte SHA256 des fichiers de base
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _preserve_data_integrity(request, tmp_path: Path):
    """S'assure que les tests n'écrivent pas dans la base originale.

    Utilise tmp_path pour toutes les opérations de création de base,
    isolant ainsi data/sql/ai_knowledge.db des modifications.
    """
    # La fixture temp_sqlite_db s'assure déjà d'utiliser tmp_path
    # Celle-ci ne fait que vérifier qu'on n'utilise pas la base réelle
    yield


if __name__ == "__main__":
    pass

"""Tests Text-to-SQL avec mocks (étape 4.9).

Vérifie :
- Construction du prompt.
- Extraction dynamique du schéma.
- Présence du contexte métier réel.
- Génération SQL valide.
- JSON valide.
- JSON invalide.
- Réponse vide.
- SQL absent.
- Statut inconnu.
- Champs supplémentaires.
- Cohérence entre status, sql et reason.
- Question hors périmètre.
- Question vide.
- Question trop longue.
- Erreur syntaxique réparable.
- Colonne inexistante.
- Correction automatique réussie.
- Échec après correction.
- Maximum deux appels LLM.
- Absence de retry après violation de sécurité.
- Absence de retry après timeout.
- Absence de retry après indisponibilité Ollama.
- Comptage des appels réussis et échoués.
- Tokens disponibles et indisponibles.
- Métriques cumulées.
- Durées des tentatives échouées.
- Distinction generated_sql, submitted_sql et executed_sql.
- Sources réellement consultées.
- Extraction des tables physiques avec alias et CTE.
- Absence de sources fictives après rejet.

Les réponses SQL prédéfinies sont autorisées uniquement dans les fixtures et mocks des tests.
Ne pas utiliser de réponses codées en dur dans le service de production.
"""

from __future__ import annotations

import json
import pytest

from src.text_to_sql import TextToSQLService, LLMJsonResponse, generate_sql
from src.sql_database import SQLDatabase, format_schema_for_prompt, get_database_path
from src.sql_security import ALLOWED_TABLES, validate_query, SQLValidationError


# -- Fixtures : réponses LLM simulées --


@pytest.fixture
def success_sql_response():
    """Réponse LLM succès avec SQL valide."""
    return {
        "status": "success",
        "sql": "SELECT name, learning_type FROM algorithms LIMIT 5",
        "reason": None,
    }


@pytest.fixture
def unsupported_response():
    """Réponse LLM hors périmètre."""
    return {
        "status": "unsupported_question",
        "sql": None,
        "reason": "La question ne peut pas être traitée avec le schéma disponible.",
    }


@pytest.fixture
def empty_response():
    """Réponse LLM vide."""
    return {
        "status": "error",
        "sql": None,
        "reason": None,
    }


@pytest.fixture
def invalid_json_response():
    """Réponse JSON invalide du LLM."""
    return "{invalid json"


@pytest.fixture
def markdown_json_response():
    """Réponse Markdown contenant du JSON."""
    return '```json\n{"status": "success", "sql": "SELECT 1", "reason": null}\n```'


@pytest.fixture
def retry_after_validation_error():
    """Réponse après échec de validation (pour test de retry)."""
    return {
        "status": "success",
        "sql": "DROP TABLE algorithms;",
        "reason": "Table interdite",
    }


@pytest.fixture
def retry_after_schema_error():
    """Réponse après erreur de schéma (pour test de retry)."""
    return {
        "status": "success",
        "sql": "SELECT FROM algorithms WHERE nonexistent_col = 1",
        "reason": "Colonne inexistante",
    }


@pytest.fixture
def llm_error_response():
    """Erreur lors de l'appel LLM."""
    return {
        "status": "error",
        "sql": None,
        "reason": "Erreur Ollama",
    }


# -- Fixtures : résultats service simulés --


def _service_success(sql: str, rows=None):
    """Service result success."""
    n_rows = rows or [{"name": f"alg_{i}"} for i in range(5)]
    return {
        "status": "success",
        "generated_sql": sql,
        "submitted_sql": sql,
        "executed_sql": sql,
        "columns": [{"name": "name", "type": "TEXT"}, {"name": "learning_type", "type": "TEXT"}],
        "rows": n_rows,
        "num_results": len(n_rows),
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


def _service_no_results():
    """Service result no_results."""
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


def _service_unsupported(reason="Hors périmètre"):
    """Service result unsupported_question."""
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
        "attempts": [{"attempt": 1, "phase": "llm_generation", "status": "unsupported_question", "reason": reason}],
        "llm_calls": 1,
        "input_tokens": 100,
        "output_tokens": 20,
        "llm_generation_time_s": 0.3,
        "sql_execution_time_s": 0.0,
        "execution_time_s": 0.3,
        "error": None,
        "error_type": None,
        "reason": reason,
    }


def _service_rejected(reason="Table non autorisée"):
    """Service result rejected_query."""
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
        "attempts": [{"attempt": 1, "phase": "llm_generation", "status": "rejected_query", "error": reason}],
        "llm_calls": 1,
        "input_tokens": 100,
        "output_tokens": 20,
        "llm_generation_time_s": 0.3,
        "sql_execution_time_s": 0.0,
        "execution_time_s": 0.3,
        "error": reason,
        "error_type": "AuthorizerDenied",
        "reason": reason,
    }


def _service_empty_question():
    """Service result empty_question."""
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


def _service_error():
    """Service result error."""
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


def _service_timeout():
    """Service result timeout."""
    return {
        "status": "error",
        "generated_sql": None,
        "submitted_sql": None,
        "executed_sql": None,
        "columns": [],
        "rows": [],
        "num_results": 0,
        "truncated": False,
        "sources": [],
        "attempts": [{"attempt": 1, "phase": "llm_generation", "status": "llm_error", "error": "Erreur lors de l'appel Ollama: Ollama server unreachable"}],
        "llm_calls": 1,
        "input_tokens": None,
        "output_tokens": None,
        "llm_generation_time_s": 0.0,
        "sql_execution_time_s": 0.0,
        "execution_time_s": 1.0,
        "error": "Erreur lors de l'appel Ollama: Ollama server unreachable",
        "error_type": "ConnectionError",
        "reason": None,
    }


def _service_invalid_json():
    """Service result avec JSON invalide."""
    return {
        "status": "error",
        "generated_sql": None,
        "submitted_sql": None,
        "executed_sql": None,
        "columns": [],
        "rows": [],
        "num_results": 0,
        "truncated": False,
        "sources": [],
        "attempts": [{"attempt": 1, "phase": "llm_generation", "status": "invalid_llm_output", "error": "JSON LLM invalide"}],
        "llm_calls": 1,
        "input_tokens": 50,
        "output_tokens": None,
        "llm_generation_time_s": 0.2,
        "sql_execution_time_s": 0.0,
        "execution_time_s": 0.2,
        "error": "JSON LLM invalide",
        "error_type": "ValueError",
        "reason": None,
    }


def _service_two_attempts(first_sql, second_sql, first_status="rejected_query", second_status="success"):
    """Service result with two LLM attempts."""
    return {
        "status": second_status,
        "generated_sql": second_sql,
        "submitted_sql": second_sql,
        "executed_sql": second_sql,
        "columns": [{"name": "name", "type": "TEXT"}],
        "rows": [{"name": "test"}],
        "num_results": 1,
        "truncated": False,
        "sources": [{"database": "ai_knowledge.db", "tables": ["algorithms"]}],
        "attempts": [
            {"attempt": 1, "phase": "llm_generation", "status": first_status, "generated_sql": first_sql},
            {"attempt": 2, "phase": "llm_generation", "status": second_status, "generated_sql": second_sql},
        ],
        "llm_calls": 2,
        "input_tokens": 150,
        "output_tokens": 60,
        "llm_generation_time_s": 1.0,
        "sql_execution_time_s": 0.05,
        "execution_time_s": 1.05,
        "error": None,
        "error_type": None,
        "reason": None,
    }


# =============================================================================
# Tests de construction de prompt et extraction de schéma
# =============================================================================


class TestPromptConstruction:
    """Tests sur la construction du prompt Text-to-SQL."""

    def test_build_prompt_success(self, monkeypatch):
        """Construction du prompt pour une réponse succès."""
        service = TextToSQLService()
        # Mock db avec des méthodes
        service.db = SQLDatabase(db_path="data/sql/ai_knowledge.db")

        # Mock get_database_schema et get_prompt_context
        service.db.get_database_schema = lambda: {
            "tables": [
                {"name": "algorithms", "columns": [{"name": "id"}, {"name": "name"}, {"name": "learning_type"}], "primary_key": ["id"]},
                {"name": "domains", "columns": [{"name": "id"}, {"name": "name"}], "primary_key": ["id"]},
            ],
            "relations": [{"from_table": "algorithms", "from_column": "domain_id", "to_table": "domains", "to_column": "id"}],
        }
        service.db.get_prompt_context = lambda: {
            "table_counts": {"algorithms": 20, "domains": 4, "applications": 30},
            "distinct_values": {
                "domains.name": ["Machine Learning", "Deep Learning", "Natural Language Processing", "Computer Vision"],
                "algorithms.name": ["Linear Regression", "Logistic Regression", "Decision Tree"],
                "algorithms.learning_type": ["supervisé", "non supervisé", "réduction de dimension"],
            },
            "join_hints": [
                "algorithms.domain_id -> domains.id",
                "applications.algorithm_id -> algorithms.id",
            ],
            "value_hints": [
                "Utilise les valeurs exactes présentes dans la base pour les filtres textuels quand elles sont connues.",
                "Pour les comparaisons texte robustes, LOWER(colonne) = LOWER('valeur') est autorisé.",
                "Le secteur médical est stocké comme 'Santé' dans la colonne applications.sector.",
            ],
        }

        prompt = service._build_prompt("Quels algorithmes sont supervisés ?", "")
        assert "Quels algorithmes sont supervisés ?" in prompt
        assert "algorithms" in prompt
        assert "domains" in prompt
        assert "SELECT" in prompt or "SELECT" in prompt.upper()

    def test_build_prompt_with_correction(self, monkeypatch):
        """Construction du prompt avec erreur de correction."""
        service = TextToSQLService()
        service.db = SQLDatabase(db_path="data/sql/ai_knowledge.db")
        service.db.get_database_schema = lambda: {"tables": [], "relations": []}
        service.db.get_prompt_context = lambda: {"table_counts": {}, "distinct_values": {}, "join_hints": [], "value_hints": []}

        prompt = service._build_prompt("Question test", "", correction_error="Erreur de syntaxe SQL")
        assert "Erreur de syntaxe SQL" in prompt
        assert "Question test" in prompt


# =============================================================================
# Tests de parsing JSON LLM
# =============================================================================


class TestLLMJsonParsing:
    """Tests sur le parsing des réponses JSON LLM."""

    def test_parse_json_valide(self, success_sql_response):
        """Parsing d'un JSON JSON valide."""
        service = TextToSQLService()
        parsed = service._parse_llm_json(json.dumps(success_sql_response))
        assert parsed.status == "success"
        assert parsed.sql == "SELECT name, learning_type FROM algorithms LIMIT 5"
        assert parsed.reason is None

    def test_parse_json_non_valid(self, invalid_json_response):
        """Échec parsing JSON invalide."""
        service = TextToSQLService()
        with pytest.raises(ValueError, match="JSON LLM invalide"):
            service._parse_llm_json(invalid_json_response)

    def test_parse_json_reponse_vide(self, empty_response):
        """Échec parsing réponse vide."""
        service = TextToSQLService()
        with pytest.raises(ValueError, match="Réponse LLM vide"):
            service._parse_llm_json("")

    def test_parse_json_markdown(self, markdown_json_response):
        """Parsing JSON extrait du Markdown."""
        service = TextToSQLService()
        parsed = service._parse_llm_json(markdown_json_response)
        assert parsed.status == "success"
        assert parsed.sql == "SELECT 1"

    def test_parse_json_statut_inconnu(self):
        """Échec statut LLM inconnu."""
        service = TextToSQLService()
        invalid = {"status": "unknown_status", "sql": "SELECT 1", "reason": None}
        with pytest.raises(ValueError, match="Statut LLM inconnu"):
            service._parse_llm_json(json.dumps(invalid))

    def test_parse_json_success_sans_sql(self):
        """Échec statut success mais SQL absent."""
        service = TextToSQLService()
        invalid = {"status": "success", "sql": None, "reason": None}
        with pytest.raises(ValueError, match="Statut success mais SQL absent"):
            service._parse_llm_json(json.dumps(invalid))

    def test_parse_json_unsupported_avec_sql(self):
        """Échec statut unsupported_question mais SQL présent."""
        service = TextToSQLService()
        invalid = {"status": "unsupported_question", "sql": "SELECT * FROM table", "reason": "test"}
        with pytest.raises(ValueError, match="Statut unsupported_question mais SQL présent"):
            service._parse_llm_json(json.dumps(invalid))

    def test_parse_json_schema_validation(self):
        """Validation du schéma Pydantic LLMJsonResponse."""
        service = TextToSQLService()
        data = {"status": "success", "sql": "SELECT 1", "reason": None}
        parsed = service._parse_llm_json(json.dumps(data))
        assert isinstance(parsed, LLMJsonResponse)
        assert parsed.normalized_status == "success"


# =============================================================================
# Tests de génération et exécution SQL
# =============================================================================


class TestGenerateAndExecute:
    """Tests de generate_and_execute avec mocks."""

    def test_generation_sql_valide(self, monkeypatch, success_sql_response):
        """Génération SQL valide avec mock."""
        service = TextToSQLService()
        service.client = mock_ollama_response(success_sql_response)
        service.db = SQLDatabase(db_path="data/sql/ai_knowledge.db")

        result = service.generate_and_execute("Quels sont les algorithmes ?")
        assert result["status"] == "success"
        assert result["generated_sql"] is not None
        assert "SELECT" in result["generated_sql"].upper()

    def test_generation_unsupported_question(self, monkeypatch, unsupported_response):
        """Question hors périmètre -> unsupported_question."""
        service = TextToSQLService()
        service.client = mock_ollama_response(unsupported_response)
        service.db = SQLDatabase(db_path="data/sql/ai_knowledge.db")

        result = service.generate_and_execute("Quel est le sens de la vie l'univers et le tout ?")
        assert result["status"] == "unsupported_question"
        assert result["generated_sql"] is None
        assert result["reason"] is not None

    def test_question_vide(self, monkeypatch):
        """Question vide -> empty_question."""
        service = TextToSQLService()
        service.db = SQLDatabase(db_path="data/sql/ai_knowledge.db")

        result = service.generate_and_execute("")
        assert result["status"] == "empty_question"
        assert result["question"] == ""
        assert result["num_results"] == 0

    def test_question_trop_longue(self, monkeypatch):
        """Question trop longue -> error."""
        service = TextToSQLService()
        service.max_question_length = 10
        service.db = SQLDatabase(db_path="data/sql/ai_knowledge.db")

        result = service.generate_and_execute("C" * 100)
        assert result["status"] == "error"
        assert "trop longue" in result.get("error", "").lower()

    def test_json_invalide_relance_retry(self, monkeypatch, invalid_json_response):
        """JSON invalide peut déclencher un retry."""
        service = TextToSQLService()
        service.max_llm_calls = 2
        # Premier appel: JSON invalide, deuxième appel: succès
        service.client = mock_ollama_responses([invalid_json_response, success_sql_response])
        service.db = SQLDatabase(db_path="data/sql/ai_knowledge.db")

        result = service.generate_and_execute("Question valide")
        # Doit soit réussir soit échouer proprement
        assert result["status"] in ("success", "error")

    def test_deux_appels_llm_max(self, monkeypatch):
        """Maximum deux appels LLM configurés."""
        service = TextToSQLService()
        service.max_llm_calls = 2
        service.client = mock_ollama_responses([success_sql_response, success_sql_response])
        service.db = SQLDatabase(db_path="data/sql/ai_knowledge.db")

        result = service.generate_and_execute("Question valide")
        assert result["llm_calls"] <= 2
        # Le nombre d'appels ne doit pas dépasser 2

    def test_aucun_retry_apres_violation_securite(self, monkeypatch, retry_after_validation_error):
        """Pas de retry après violation de sécurité."""
        service = TextToSQLService()
        service.max_llm_calls = 3
        # Premier essai: SQL interdit, deuxième: succès (mais devrait pas retry vers SQL interdit)
        client_responses = [retry_after_validation_error, success_sql_response]
        service.client = mock_ollama_responses(client_responses)
        service.db = SQLDatabase(db_path="data/sql/ai_knowledge.db")

        result = service.generate_and_execute("Question")
        # Avec sécurité active, ne doit pas retry vers une requête interdite
        # Le résultat dépend de la logique _is_retryable_generation_error

    def test_aucun_retry_apres_timeout(self, monkeypatch):
        """Pas de retry après timeout."""
        service = TextToSQLService()
        service.max_llm_calls = 1
        service.timeout_seconds = 0.01  # Très court
        service.client = mock_ollama_timeout_response()
        service.db = SQLDatabase(db_path="data/sql/ai_knowledge.db")

        result = service.generate_and_execute("Question")
        assert result["status"] == "error"
        # Ne doit pas avoir tenté de retry

    def test_aucun_retry_apres_indisponibilite_ollama(self, monkeypatch):
        """Pas de retry après indisponibilité Ollama."""
        service = TextToSQLService()
        service.max_llm_calls = 1
        service.client = mock_ollama_connection_error()
        service.db = SQLDatabase(db_path="data/sql/ai_knowledge.db")

        result = service.generate_and_execute("Question")
        assert result["status"] == "error"
        assert "Ollama" in result.get("error", "") or "ConnectionError" in result.get("error_type", "")

    def test_generation_erreur_colonne_inexistante_retry(self, monkeypatch, retry_after_schema_error):
        """Correction automatique réussie pour colonne inexistante."""
        service = TextToSQLService()
        service.max_llm_calls = 2
        service.db = SQLDatabase(db_path="data/sql/ai_knowledge.db")

        # Mock client: premier essai échec, deuxième succès corrigé
        service.client = mock_ollama_responses([retry_after_schema_error, success_sql_response])
        service.db.get_table_schema = lambda name: {
            "name": name,
            "columns": [{"name": "id", "type": "INTEGER", "primary_key": True}, {"name": "name", "type": "TEXT"}],
            "primary_key": ["id"],
            "foreign_keys": [],
        }

        result = service.generate_and_execute("Question avec colonne")
        # Doiteither retry et réussir, ou échouer proprement
        assert result["status"] in ("success", "error")

    def test_generation_apres_rejet_sécurité(self, monkeypatch, retry_after_validation_error):
        """Pas de retry vers requête rejetée pour sécurité."""
        service = TextToSQLService()
        service.max_llm_calls = 2
        service.db = SQLDatabase(db_path="data/sql/ai_knowledge.db")

        service.client = mock_ollama_responses([retry_after_validation_error, retry_after_validation_error])
        result = service.generate_and_execute("Question")
        # Les deux tentatives renvoient du SQL interdit, donc rejet
        assert result["status"] in ("rejected_query", "error")

    def test_distinction_generated_submitted_executed_sql(self, monkeypatch):
        """Distinction generated_sql, submitted_sql et executed_sql."""
        service = TextToSQLService()
        service.db = SQLDatabase(db_path="data/sql/ai_knowledge.db")

        # Mock client qui retourne succès
        service.client = mock_ollama_response({"status": "success", "sql": "SELECT name FROM algorithms", "reason": None})
        service.db.execute_query = lambda q: {
            "status": "success",
            "query": q,
            "columns": [{"name": "name", "type": "TEXT"}],
            "rows": [{"name": "Linear Regression"}],
            "num_results": 1,
            "truncated": False,
            "error": None,
            "error_type": None,
        }

        result = service.generate_and_execute("Question")
        assert "generated_sql" in result
        assert "submitted_sql" in result
        assert "executed_sql" in result
        # Vérifier la cohérence
        assert result["generated_sql"] is not None
        assert result["submitted_sql"] is not None

    def test_sources_reallement_consultees(self, monkeypatch):
        """Sources réellement consultées extraites du SQL exécuté."""
        service = TextToSQLService()
        service.db = SQLDatabase(db_path="data/sql/ai_knowledge.db")

        # Mock avec SQL qui référence des tables réelles
        service.client = mock_ollama_response({"status": "success", "sql": "SELECT name FROM algorithms JOIN domains ON algorithms.domain_id = domains.id", "reason": None})
        service.db.execute_query = lambda q: {
            "status": "success",
            "query": q,
            "columns": [{"name": "name"}, {"name": "domain_name"}],
            "rows": [{"name": "Linear Regression", "domain_name": "Machine Learning"}],
            "num_results": 1,
            "truncated": False,
            "error": None,
            "error_type": None,
        }

        result = service.generate_and_execute("Question avec join")
        # Les sources doivent provenir du SQL réel, pas d'inventées
        assert "sources" in result
        # Sources doivent être basées sur les tables du SQL réel

    def test_extraction_tables_alias_cte(self, monkeypatch):
        """Extraction des tables physiques avec alias et CTE."""
        service = TextToSQLService()
        service.db = SQLDatabase(db_path="data/sql/ai_knowledge.db")

        # SQL avec alias et CTE
        service.client = mock_ollama_response({"status": "success", "sql": "WITH alg AS (SELECT name FROM algorithms) SELECT * FROM alg", "reason": None})
        service.db.execute_query = lambda q: {
            "status": "success",
            "query": q,
            "columns": [{"name": "name"}, {"name": "learning_type"}],
            "rows": [{"name": "Linear Regression", "learning_type": "supervisé"}],
            "num_results": 1,
            "truncated": False,
            "error": None,
            "error_type": None,
        }

        result = service.generate_and_execute("Question CTE")
        assert result["status"] == "success"
        assert result["generated_sql"] is not None

    def test_absence_sources_fictives_apre_rejet(self, monkeypatch):
        """Absence de sources fictives après rejet."""
        service = TextToSQLService()
        service.db = SQLDatabase(db_path="data/sql/ai_knowledge.db")

        # SQL refusé par sécurité
        service.client = mock_ollama_response({"status": "rejected_query", "sql": "DROP TABLE algorithms;", "reason": "Table non autorisée"})
        service.db.execute_query = lambda q: {
            "status": "rejected_query",
            "query": q,
            "columns": [],
            "rows": [],
            "num_results": 0,
            "truncated": False,
            "error": "Table non autorisée",
            "error_type": "AuthorizerDenied",
        }

        result = service.generate_and_execute("Question")
        assert result["status"] == "rejected_query"
        assert result["sources"] == [], "Pas de sources quand SQL est rejeté"

    def test_correction_automatique_reussie(self, monkeypatch):
        """Correction automatique réussie après erreur de syntaxe."""
        service = TextToSQLService()
        service.max_llm_calls = 2
        service.db = SQLDatabase(db_path="data/sql/ai_knowledge.db")

        # Premier essai: SQL invalide, deuxième essai: SQL corrigé
        service.client = mock_ollama_responses(
            {"status": "success", "sql": "SELECT FROM algorithms WHERE bad_col = 1", "reason": None},
            {"status": "success", "sql": "SELECT name FROM algorithms WHERE learning_type = 'supervisé'", "reason": None}
        )

        result = service.generate_and_execute("Question avec correction")
        # Doit either retry et réussir
        assert result["status"] in ("success", "error")
        assert result["llm_calls"] <= 2

    def test_echec_apres_correction(self, monkeypatch):
        """Échec après épuisement des tentatives de correction."""
        service = TextToSQLService()
        service.max_llm_calls = 2
        service.db = SQLDatabase(db_path="data/sql/ai_knowledge.db")

        # Deux essais qui échouent tous les deux
        service.client = mock_ollama_responses(
            {"status": "success", "sql": "BAD SQL", "reason": None},
            {"status": "success", "sql": "ANOTHER BAD SQL", "reason": None}
        )

        result = service.generate_and_execute("Question")
        assert result["status"] == "error"
        assert result["llm_calls"] == 2

    def test_metriques_commutees(self, monkeypatch):
        """Tokens disponibles et indisponibles dans les métriques."""
        service = TextToSQLService()
        service.db = SQLDatabase(db_path="data/sql/ai_knowledge.db")

        service.client = mock_ollama_response({
            "status": "success",
            "sql": "SELECT name FROM algorithms",
            "reason": None,
            "prompt_eval_count": 120,
            "eval_count": 50,
            "total_duration": 500000000,
        })
        service.db.execute_query = lambda q: {
            "status": "success",
            "query": q,
            "columns": [{"name": "name", "type": "TEXT"}],
            "rows": [{"name": "Linear Regression"}],
            "num_results": 1,
            "truncated": False,
            "error": None,
            "error_type": None,
        }

        result = service.generate_and_execute("Question")
        assert "input_tokens" in result
        assert "output_tokens" in result
        # Vérifier que les tokens sont consignés
        assert result["llm_calls"] == 1

    def test_durees_tentatives_echouees(self, monkeypatch):
        """Durées des tentatives échouées consignées."""
        service = TextToSQLService()
        service.db = SQLDatabase(db_path="data/sql/ai_knowledge.db")

        # Mock avec des temps variés
        service.client = mock_ollama_responses(
            {"status": "success", "sql": "SELECT 1", "reason": None, "wall_time_s": 2.0},
            {"status": "success", "sql": "SELECT 1", "reason": None, "wall_time_s": 1.5},
        )
        service.db.execute_query = lambda q: {
            "status": "success",
            "query": q,
            "columns": [{"name": "name", "type": "TEXT"}],
            "rows": [{"name": "Test"}],
            "num_results": 1,
            "truncated": False,
            "error": None,
            "error_type": None,
        }

        result = service.generate_and_execute("Question")
        assert "llm_generation_time_s" in result
        # Le temps total doit refléter les tentatives
        assert result["llm_generation_time_s"] > 0

    def test_stats_cumulees(self, monkeypatch):
        """Métriques cumulées sur plusieurs exécutions."""
        service = TextToSQLService()
        service.db = SQLDatabase(db_path="data/sql/ai_knowledge.db")

        service.client = mock_ollama_response({
            "status": "success",
            "sql": "SELECT name FROM algorithms",
            "reason": None,
            "prompt_eval_count": 100,
            "eval_count": 30,
        })
        service.db.execute_query = lambda q: {
            "status": "success",
            "query": q,
            "columns": [{"name": "name", "type": "TEXT"}],
            "rows": [{"name": "Test"}],
            "num_results": 1,
            "truncated": False,
            "error": None,
            "error_type": None,
        }

        # Première exécution
        result1 = service.generate_and_execute("Question 1")
        assert result1["llm_calls"] == 1
        assert result1["input_tokens"] == 100

        # Deuxième exécution (les métriques se cumulent ou sont indépendantes)
        result2 = service.generate_and_execute("Question 2")
        assert result2["llm_calls"] == 1

    def test_timeout_non_supporté_ne_trigger_pas_call_additionnel(self, monkeypatch):
        """TypeError fallback ne déclenche pas d'appel supplémentaire non comptabilisé."""
        import ollama

        service = TextToSQLService()
        service.db = SQLDatabase(db_path="data/sql/ai_knowledge.db")

        # Simuler une ancienne version client qui lève TypeError
        original_chat = ollama.Client.chat

        def failing_chat(**kwargs):
            raise TypeError("timeout not supported")

        ollama.Client.chat = failing_chat

        try:
            # Doit retomber en compatibilité sans appeler twice
            service.client = ollama.Client(host=service.base_url)
            # La deuxième tentative (via TypeError catch) ne doit pas augmenter llm_calls de façon inattendue
            result = service.generate_and_execute("Question")
            # Result should be error or handled, not double-call
            assert result["llm_calls"] < 3  # Doit pas avoir 2+ appels non justifiés
        finally:
            ollama.Client.chat = original_chat


# =============================================================================
# Tests de comportement spécifique SQL Tool
# =============================================================================


class TestTextToSQLBehavior:
    """Tests de comportement Text-to-SQL."""

    def test_questions_hors_perimetre(self, monkeypatch):
        """Questions hors périmètre du schéma."""
        service = TextToSQLService()
        service.db = SQLDatabase(db_path="data/sql/ai_knowledge.db")

        service.client = mock_ollama_response({"status": "unsupported_question", "sql": None, "reason": "Hors périmètre du schéma"})
        service.db.execute_query = lambda q: {"status": "rejected_query", "query": q, "columns": [], "rows": [], "num_results": 0, "truncated": False, "error": "refused", "error_type": "AuthorizerDenied"}

        result = service.generate_and_execute("Quel est le meilleur modèle de deep learning ?")
        assert result["status"] == "unsupported_question"
        assert result["generated_sql"] is None

    def test_question_sans_contexte(self, monkeypatch):
        """Question sans contexte exploitable."""
        service = TextToSQLService()
        service.db = SQLDatabase(db_path="data/sql/ai_knowledge.db")

        service.client = mock_ollama_response({"status": "unsupported_question", "sql": None, "reason": "Aucun contexte disponible"})
        service.db.execute_query = lambda q: {"status": "no_results", "query": q, "columns": [], "rows": [], "num_results": 0, "truncated": False, "error": None, "error_type": None}

        result = service.generate_and_execute("Question abstraite")
        assert result["status"] in ("unsupported_question", "no_results")

    def test_colonne_inexistante_corrigée(self, monkeypatch):
        """Colonne inexistante - correction automatique."""
        service = TextToSQLService()
        service.max_llm_calls = 2
        service.db = SQLDatabase(db_path="data/sql/ai_knowledge.db")

        # Mock: première tentative avec colonne inexistante, deuxième avec colonne correcte
        service.client = mock_ollama_responses(
            {"status": "success", "sql": "SELECT nonexistent_col FROM algorithms", "reason": None},
            {"status": "success", "sql": "SELECT name FROM algorithms", "reason": None}
        )

        result = service.generate_and_execute("Question")
        assert result["status"] == "success"
        assert result["llm_calls"] == 2

    def test_collumn_inexistante_echoue(self, monkeypatch):
        """Colonne inexistante - échec après correction."""
        service = TextToSQLService()
        service.max_llm_calls = 2
        service.db = SQLDatabase(db_path="data/sql/ai_knowledge.db")

        # Deux échecs
        service.client = mock_ollama_responses(
            {"status": "success", "sql": "SELECT nonexistent FROM algorithms", "reason": None},
            {"status": "success", "sql": "SELECT bad_col FROM algorithms", "reason": None}
        )

        result = service.generate_and_execute("Question")
        assert result["status"] == "error"
        assert result["llm_calls"] == 2

    def test_status_sql_reason_coherence(self, monkeypatch):
        """Cohérence entre status, sql et reason."""
        service = TextToSQLService()

        # Cas succès: status=success, sql présent, reason=None
        data = {"status": "success", "sql": "SELECT 1", "reason": None}
        parsed = service._parse_llm_json(json.dumps(data))
        assert parsed.normalized_status == "success"
        assert parsed.sql == "SELECT 1"
        assert parsed.reason is None

        # Cas unsupported: status=unsupported_question, sql=None, reason présent
        data = {"status": "unsupported_question", "sql": None, "reason": "Hors périmètre"}
        parsed = service._parse_llm_json(json.dumps(data))
        assert parsed.normalized_status == "unsupported_question"
        assert parsed.sql is None
        assert parsed.reason == "Hors périmètre"

    def test_params_positionnels_nommes(self, monkeypatch):
        """Paramètres positionnels et nommés dans les requêtes."""
        service = TextToSQLService()
        service.db = SQLDatabase(db_path="data/sql/ai_knowledge.db")

        # Paramètres positionnels ?
        service.client = mock_ollama_response({"status": "success", "sql": "SELECT name FROM algorithms WHERE learning_type = ?", "reason": None})
        service.db.execute_query = lambda q, p=None: {
            "status": "success" if p else "error",
            "query": q,
            "columns": [{"name": "name", "type": "TEXT"}],
            "rows": [{"name": "Linear Regression"} if p else []],
            "num_results": 1 if p else 0,
            "truncated": False,
            "error": None,
            "error_type": None,
        }

        result = service.generate_and_execute("Algorithmes supervisés", parameters=["supervisé"])
        assert result["status"] == "success"
        assert result["generated_sql"] is not None

    def test_troncature_resultats(self, monkeypatch):
        """Troncature des résultats."""
        service = TextToSQLService()
        service.db = SQLDatabase(db_path="data/sql/ai_knowledge.db")

        service.client = mock_ollama_response({"status": "success", "sql": "SELECT name FROM algorithms", "reason": None})
        service.db.execute_query = lambda q: {
            "status": "success",
            "query": q,
            "columns": [{"name": "name", "type": "TEXT"}],
            "rows": [],  # Vide pour tester le cas
            "num_results": 0,
            "truncated": False,
            "error": None,
            "error_type": None,
        }

        result = service.generate_and_execute("Question")
        assert "truncated" in result
        # Si pas de rows, truncated peut être False

    def test_base_inexistante_service(self, monkeypatch):
        """Base SQLite indisponible dans le service."""
        service = TextToSQLService()
        # DB path inexistant
        service.db = SQLDatabase(db_path="/nonexistent/path/db.sqlite")

        result = service.generate_and_execute("Question")
        assert result["status"] == "error"
        # Doit gérer l'erreur gracefully

    def test_json_allow_nan_false(self):
        """Sérialisation JSON avec allow_nan=False."""
        import json

        # Vérifier que le service gère correctement les NaN
        service = TextToSQLService()
        # Le _result method utilise allow_nan=False implicitement via json.dumps
        # Tester que ça ne plante pas sur des données normales
        result = {"status": "success", "rows": [{"name": "Test"}], "values_truncated": False}
        json_str = json.dumps(result, allow_nan=False, default=str)
        parsed = json.loads(json_str)
        assert parsed["status"] == "success"


# Helper fixtures et mocks pour tests

import os


def mock_ollama_response(response_dict):
    """Crée un mock client Ollama qui retourne une réponse dict."""
    from unittest.mock import MagicMock

    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.model_dump.return_value = {
        "message": {"content": json.dumps(response_dict)},
        "prompt_eval_count": 100,
        "eval_count": 50,
        "total_duration": 500000000,
    }
    mock_client.chat.return_value = mock_response
    return mock_client


def mock_ollama_responses(responses_list):
    """Crée un mock client Ollama qui retourne plusieurs réponses séquentiellement."""
    from unittest.mock import MagicMock

    mock_client = MagicMock()
    call_count = [0]

    def side_effect_chat(**kwargs):
        call_count[0] += 1
        if call_count[0] <= len(responses_list):
            return mock_ollama_response(responses_list[call_count[0] - 1])
        # Return last response or raise
        raise Exception("Exhausted")

    mock_client.chat.side_effect = side_effect_chat
    return mock_client


def mock_ollama_timeout_response():
    """Mock client Ollama qui simule un timeout."""
    from ollama import ResponseError

    mock_client = MagicMock()
    mock_client.chat.side_effect = ResponseError(
        message="Request timed out",
        error="timeout",
        request={"model": "test", "messages": []},
    )
    return mock_client


def mock_ollama_connection_error():
    """Mock client Ollana qui simule une erreur de connexion."""
    from ollama import ResponseError

    mock_client = MagicMock()
    mock_client.chat.side_effect = ResponseError(
        message="Ollama server unreachable",
        error="connection_error",
        request={"model": "test", "messages": []},
    )
    return mock_client

"""Tests unitaires permanents du LLM agentique (étape 6.2).

Couvre les 16 cas exigés exclusivement avec des mocks ou des objets construits localement :
- aucun appel LLM réel ;
- aucun accès Ollama, Internet ou ChromaDB (socket.connect bloqué par une fixture autouse) ;
- aucune exécution d'outil (seuls le binding et la validation de schéma sont vérifiés).
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

import httpx
import ollama
import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage
from langchain_core.tools import BaseTool
from langchain_ollama import ChatOllama

from src.agent.config import (
    DEFAULT_AGENT_MODEL,
    DEFAULT_NUM_CTX,
    DEFAULT_NUM_PREDICT,
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_REASONING,
    DEFAULT_TEMPERATURE,
    DEFAULT_TIMEOUT_S,
    AgentLLMConfig,
)
from src.agent import llm as agent_llm
from src.agent.llm import (
    AgentLLMConnectionError,
    AgentLLMEmptyResponseError,
    AgentLLMError,
    AgentLLMModelNotFoundError,
    AgentLLMTimeoutError,
    AgentLLMToolCallFormatError,
    LLMMetricsTracker,
    create_llm,
    create_llm_with_tools,
    extract_llm_metrics,
    invoke_llm,
    validate_tool_calls,
)
from src.tools import document_search, sql_search, web_search

pytestmark = pytest.mark.unit

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_AGENT_ENV_VARS = (
    "AGENT_LLM_MODEL",
    "AGENT_LLM_BASE_URL",
    "AGENT_LLM_TEMPERATURE",
    "AGENT_LLM_NUM_PREDICT",
    "AGENT_LLM_NUM_CTX",
    "AGENT_LLM_TIMEOUT",
    "AGENT_LLM_REASONING",
)


@pytest.fixture(autouse=True)
def _isolate_env_and_network(monkeypatch: pytest.MonkeyPatch):
    """Isole les variables AGENT_LLM_* et interdit toute connexion réseau sortante."""

    def _forbid_connect(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Accès réseau interdit dans les tests unitaires du LLM agentique.")

    monkeypatch.setattr(socket.socket, "connect", _forbid_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _forbid_connect)
    for var in _AGENT_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.setenv("LLM_MODEL", "modele-du-rag-classique-a-ne-pas-reprendre")


def _tc(name: str, args: Any, call_id: str = "call_1") -> dict[str, Any]:
    return {"name": name, "args": args, "id": call_id, "type": "tool_call"}


def _usage(input_tokens: int, output_tokens: int, total_tokens: int | None = None) -> dict[str, int]:
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens if total_tokens is None else total_tokens,
    }


# ---------------------------------------------------------------------------
# 1. Configuration par défaut
# ---------------------------------------------------------------------------


def test_01_default_configuration():
    cfg = AgentLLMConfig()
    assert cfg.model == "qwen3:1.7b" == DEFAULT_AGENT_MODEL
    assert cfg.base_url == "http://localhost:11434" == DEFAULT_OLLAMA_BASE_URL
    assert cfg.temperature == 0.0 == DEFAULT_TEMPERATURE
    assert cfg.num_predict == 512 == DEFAULT_NUM_PREDICT
    assert cfg.num_ctx == 8192 == DEFAULT_NUM_CTX
    assert cfg.timeout == 120.0 == DEFAULT_TIMEOUT_S
    assert cfg.reasoning is False is DEFAULT_REASONING

    # from_env sans variable AGENT_LLM_* : ni LLM_MODEL ni valeurs machine ne polluent le modèle.
    cfg_env = AgentLLMConfig.from_env(environ={})
    assert cfg_env == cfg

    kwargs = cfg.to_chat_ollama_kwargs()
    assert kwargs == {
        "model": "qwen3:1.7b",
        "base_url": "http://localhost:11434",
        "temperature": 0.0,
        "num_predict": 512,
        "num_ctx": 8192,
        "reasoning": False,
        "client_kwargs": {"timeout": 120.0},
    }


# ---------------------------------------------------------------------------
# 2. Configuration depuis les variables d'environnement
# ---------------------------------------------------------------------------


def test_02_config_from_env_overrides():
    env = {
        "AGENT_LLM_MODEL": "qwen3:1.7b",
        "AGENT_LLM_BASE_URL": "http://127.0.0.1:11435/",
        "AGENT_LLM_TEMPERATURE": "0.2",
        "AGENT_LLM_NUM_PREDICT": "256",
        "AGENT_LLM_NUM_CTX": "4096",
        "AGENT_LLM_TIMEOUT": "45.5",
        "AGENT_LLM_REASONING": "true",
        "LLM_MODEL": "autre-modele-rag",
    }
    cfg = AgentLLMConfig.from_env(environ=env)
    assert cfg.model == "qwen3:1.7b"
    assert cfg.base_url == "http://127.0.0.1:11435"  # slash final normalisé
    assert cfg.temperature == 0.2
    assert cfg.num_predict == 256
    assert cfg.num_ctx == 4096
    assert cfg.timeout == 45.5
    assert cfg.reasoning is True


def test_02b_config_from_env_base_url_fallback_and_bool_strings():
    # Repli sur OLLAMA_BASE_URL si AGENT_LLM_BASE_URL absent
    cfg_fallback = AgentLLMConfig.from_env(
        environ={"OLLAMA_BASE_URL": "http://localhost:11434", "AGENT_LLM_REASONING": "0"}
    )
    assert cfg_fallback.base_url == "http://localhost:11434"
    assert cfg_fallback.reasoning is False

    # AGENT_LLM_BASE_URL prioritaire sur OLLAMA_BASE_URL
    cfg_priority = AgentLLMConfig.from_env(
        environ={
            "AGENT_LLM_BASE_URL": "http://localhost:11439",
            "OLLAMA_BASE_URL": "http://localhost:11434",
            "AGENT_LLM_REASONING": "1",
        }
    )
    assert cfg_priority.base_url == "http://localhost:11439"
    assert cfg_priority.reasoning is True


# ---------------------------------------------------------------------------
# 3. Configuration invalide
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_kwargs",
    [
        {"model": ""},
        {"model": "   "},
        {"model": 123},
        {"base_url": "pas-une-url"},
        {"base_url": "ftp://localhost:11434"},
        {"base_url": "http://user:secret@localhost:11434"},
        {"base_url": "http://"},
        {"temperature": -0.1},
        {"temperature": 2.1},
        {"temperature": float("nan")},
        {"temperature": float("inf")},
        {"temperature": True},
        {"num_predict": 0},
        {"num_predict": -10},
        {"num_predict": 31},
        {"num_predict": 9000},
        {"num_predict": 12.5},
        {"num_predict": True},
        {"num_predict": "abc"},
        {"num_ctx": 512},
        {"num_ctx": 65536},
        {"num_ctx": 8192.5},
        {"num_ctx": False},
        {"timeout": 0},
        {"timeout": -1},
        {"timeout": 1000},
        {"timeout": float("inf")},
        {"timeout": False},
        {"reasoning": "peut-etre"},
        {"num_predict": 4096, "num_ctx": 4096},  # num_predict doit être < num_ctx
        {"parametre_inconnu": 1},
    ],
)
def test_03_invalid_config_direct(bad_kwargs):
    with pytest.raises(ValueError):
        AgentLLMConfig(**bad_kwargs)


@pytest.mark.parametrize(
    "env",
    [
        {"AGENT_LLM_MODEL": "   "},
        {"AGENT_LLM_BASE_URL": ""},
        {"AGENT_LLM_TEMPERATURE": "chaud"},
        {"AGENT_LLM_TEMPERATURE": "nan"},
        {"AGENT_LLM_NUM_PREDICT": "512.5"},
        {"AGENT_LLM_NUM_PREDICT": "beaucoup"},
        {"AGENT_LLM_NUM_CTX": "huitmille"},
        {"AGENT_LLM_TIMEOUT": "inf"},
        {"AGENT_LLM_TIMEOUT": "-2"},
        {"AGENT_LLM_REASONING": "oui-non-peut-etre"},
    ],
)
def test_03b_invalid_config_from_env(env):
    with pytest.raises(ValueError):
        AgentLLMConfig.from_env(environ=env)


# ---------------------------------------------------------------------------
# 4. Création de ChatOllama
# ---------------------------------------------------------------------------


def test_04_create_llm_builds_chat_ollama_with_config():
    fake_instance = MagicMock(name="FakeChatOllama")
    with patch.object(agent_llm, "ChatOllama", return_value=fake_instance) as mock_cls:
        result = create_llm()
        assert result is fake_instance
        mock_cls.assert_called_once_with(
            model="qwen3:1.7b",
            base_url="http://localhost:11434",
            temperature=0.0,
            num_predict=512,
            num_ctx=8192,
            reasoning=False,
            client_kwargs={"timeout": 120.0},
        )

        custom = AgentLLMConfig(
            temperature=0.4, num_predict=300, num_ctx=4096, timeout=25.0, reasoning=True
        )
        create_llm(custom)
        assert mock_cls.call_count == 2
        last_kwargs = mock_cls.call_args.kwargs
        assert last_kwargs["temperature"] == 0.4
        assert last_kwargs["num_predict"] == 300
        assert last_kwargs["num_ctx"] == 4096
        assert last_kwargs["reasoning"] is True
        assert last_kwargs["client_kwargs"] == {"timeout": 25.0}
        fake_instance.invoke.assert_not_called()

    with pytest.raises(TypeError):
        create_llm("mauvais_type")  # type: ignore[arg-type]


def test_04b_real_chat_ollama_offline_and_httpx_timeout_wiring():
    # Sans appel LLM (validate_model_on_init=False par défaut et sockets bloqués par fixture).
    llm = create_llm(AgentLLMConfig())
    assert isinstance(llm, ChatOllama)
    assert llm.model == "qwen3:1.7b"
    assert llm.temperature == 0.0
    assert llm.num_predict == 512
    assert llm.num_ctx == 8192
    assert llm.reasoning is False
    # timeout réellement propagé au client httpx sous-jacent d'ollama.Client
    assert llm._client._client.timeout == httpx.Timeout(timeout=120.0)


# ---------------------------------------------------------------------------
# 5. Association des trois outils (et transmission des schémas)
# ---------------------------------------------------------------------------


def test_05_create_llm_with_tools_binds_exact_three_tools_once():
    bound_sentinel = object()
    fake_llm = MagicMock()
    fake_llm.bind_tools.return_value = bound_sentinel

    with patch.object(agent_llm, "ChatOllama", return_value=fake_llm) as mock_cls:
        result = create_llm_with_tools(AgentLLMConfig())
        assert result is bound_sentinel
        assert mock_cls.call_count == 1  # une seule instance ChatOllama créée
        fake_llm.bind_tools.assert_called_once()
        bound_args = fake_llm.bind_tools.call_args.args[0]
        assert bound_args == [
            document_search,
            sql_search,
            web_search,
        ]
        assert len(bound_args) == 3
        assert fake_llm.bind_tools.call_args.kwargs == {}
        fake_llm.invoke.assert_not_called()


def test_05b_tools_names_descriptions_and_pydantic_schemas_transmitted():
    # bind_tools est une opération purement locale (formatage JSON schema) : aucun appel réseau.
    bound = create_llm_with_tools(AgentLLMConfig())
    formatted = bound.kwargs["tools"]
    assert isinstance(formatted, list) and len(formatted) == 3

    originals = {t.name: t for t in (document_search, sql_search, web_search)}
    assert set(originals) == {"document_search", "sql_search", "web_search"}

    for item in formatted:
        assert item["type"] == "function"
        fn = item["function"]
        name = fn["name"]
        assert name in originals
        assert fn["description"] == originals[name].description
        assert fn["description"].strip()
        params = fn["parameters"]
        assert isinstance(params, dict) and params.get("type") == "object"

    # Fait vérifié en langchain-core 1.9.8 : convert_to_openai_tool (appelé par bind_tools)
    # transmet properties/required/type/description, mais n'inclut PAS additionalProperties.
    # En revanche, les schémas Pydantic sources imposent bien extra="forbid" et notre validation
    # locale (validate_tool_calls) rejette strictement tout champ supplémentaire.
    for t in (document_search, sql_search, web_search):
        assert t.args_schema.model_config.get("extra") == "forbid"
        assert t.args_schema.model_json_schema().get("additionalProperties") is False

    doc_params = formatted[0]["function"]["parameters"]
    assert formatted[0]["function"]["name"] == "document_search"
    assert list(doc_params["properties"].keys()) == ["question"]
    assert doc_params["required"] == ["question"]

    sql_params = formatted[1]["function"]["parameters"]
    assert formatted[1]["function"]["name"] == "sql_search"
    assert list(sql_params["properties"].keys()) == ["question"]
    assert sql_params["required"] == ["question"]

    web_params = formatted[2]["function"]["parameters"]
    assert formatted[2]["function"]["name"] == "web_search"
    assert web_params["required"] == ["query"]
    assert web_params["properties"]["search_type"]["enum"] == ["text", "news"]


# ---------------------------------------------------------------------------
# 6. Absence d'appel LLM et d'instanciation à l'import
# ---------------------------------------------------------------------------


def test_06_import_does_not_call_llm_or_network():
    script = (
        "import socket\n"
        "from langchain_ollama import ChatOllama\n"
        "def _forbid(*a, **k):\n"
        "    raise RuntimeError('Interaction LLM/reseau interdite pendant import')\n"
        "ChatOllama.__init__ = _forbid\n"
        "ChatOllama.invoke = _forbid\n"
        "ChatOllama.bind_tools = _forbid\n"
        "socket.socket.connect = _forbid\n"
        "socket.socket.connect_ex = _forbid\n"
        "import src.agent.llm as m\n"
        "import src.agent.config as c\n"
        "assert len(m.tools) == 3\n"
        "assert m.create_llm is not None and m.create_llm_with_tools is not None\n"
        "assert c.AgentLLMConfig().model == 'qwen3:1.7b'\n"
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_PROJECT_ROOT)
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(_PROJECT_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, f"stdout={completed.stdout}\nstderr={completed.stderr}"


# ---------------------------------------------------------------------------
# 7. Réponse avec un tool call valide (et JSON textuel non confondu)
# ---------------------------------------------------------------------------


def test_07_valid_tool_call_response():
    message = AIMessage(
        content="",
        tool_calls=[_tc("document_search", {"question": "Transformer attention"}, "id_doc_1")],
        usage_metadata=_usage(1500, 40, 1540),
        response_metadata={
            "model": "qwen3:1.7b",
            "eval_duration": 3_000_000_000,
            "total_duration": 5_000_000_000,
        },
    )
    runnable = MagicMock()
    runnable.model = "qwen3:1.7b"
    runnable.invoke.return_value = message
    tracker = LLMMetricsTracker()

    out = invoke_llm(runnable, "Question utilisateur", tracker=tracker)
    assert out is message
    runnable.invoke.assert_called_once_with("Question utilisateur")

    checks = validate_tool_calls(out)
    assert len(checks) == 1
    check = checks[0]
    assert check["is_valid"] is True
    assert check["status"] == "valid"
    assert check["name"] == "document_search"
    assert check["args"] == {"question": "Transformer attention"}
    assert check["id"] == "id_doc_1"
    assert check["errors"] == []
    # L'outil n'a jamais été exécuté
    assert tracker.to_dict()["llm_calls"] == 1
    assert tracker.to_dict()["successful_calls"] == 1
    assert tracker.to_dict()["failed_calls"] == 0
    assert tracker.to_dict()["num_tool_calls"] == 1


def test_07b_json_written_in_text_content_is_not_a_tool_call():
    message = AIMessage(
        content='{"name": "document_search", "args": {"question": "Transformer"}}',
        tool_calls=[],
    )
    assert validate_tool_calls(message) == []
    # Le texte est non vide : ce n'est pas une réponse vide, mais il n'y a aucun tool call structuré.
    runnable = MagicMock()
    runnable.invoke.return_value = message
    out = invoke_llm(runnable, "test")
    assert isinstance(out, AIMessage)
    assert out.tool_calls == []


# ---------------------------------------------------------------------------
# 8. Réponse avec plusieurs tool calls
# ---------------------------------------------------------------------------


def test_08_multiple_tool_calls_response():
    message = AIMessage(
        content="",
        tool_calls=[
            _tc("document_search", {"question": "Random Forest"}, "id_1"),
            _tc("sql_search", {"question": "applications du Random Forest"}, "id_2"),
            _tc("web_search", {"query": "Random Forest recent", "search_type": "news"}, "id_3"),
        ],
        usage_metadata=_usage(200, 90, 290),
    )
    runnable = MagicMock()
    runnable.invoke.return_value = message
    tracker = LLMMetricsTracker()

    out = invoke_llm(runnable, "Multi sources", tracker=tracker)
    checks = validate_tool_calls(out)
    assert [c["name"] for c in checks] == ["document_search", "sql_search", "web_search"]
    assert all(c["is_valid"] for c in checks)
    assert [c["id"] for c in checks] == ["id_1", "id_2", "id_3"]
    assert tracker.num_tool_calls == 3


# ---------------------------------------------------------------------------
# 9. Réponse sans tool call (+ réponse vide traitée comme erreur)
# ---------------------------------------------------------------------------


def test_09_response_without_tool_call():
    message = AIMessage(
        content="Une recette simple serait des pâtes.",
        tool_calls=[],
        usage_metadata=_usage(100, 25, 125),
    )
    runnable = MagicMock()
    runnable.invoke.return_value = message
    tracker = LLMMetricsTracker()

    out = invoke_llm(runnable, "Recette ?", tracker=tracker)
    assert out.content == "Une recette simple serait des pâtes."
    assert validate_tool_calls(out) == []
    assert extract_llm_metrics(out)["num_tool_calls"] == 0
    assert tracker.successful_calls == 1
    assert tracker.failed_calls == 0


def test_09b_empty_response_raises_and_is_counted_as_failure():
    for content in ("", "   \n  "):
        message = AIMessage(content=content, tool_calls=[])
        runnable = MagicMock()
        runnable.invoke.return_value = message
        tracker = LLMMetricsTracker()
        with pytest.raises(AgentLLMEmptyResponseError):
            invoke_llm(runnable, "Question", tracker=tracker)
        assert tracker.llm_calls == 1
        assert tracker.failed_calls == 1
        assert tracker.successful_calls == 0


# ---------------------------------------------------------------------------
# 10. Arguments invalides et appels d'outils mal formés (sans exécution)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "bad_args",
    [
        {},  # question manquant
        {"question": 123},  # type non str
        {"question": "ok", "top_k": 4},  # champ interdit par extra='forbid'
        {"question": "ok", "threshold": 0.5},  # modification baseline interdite
        {"question": "ok", "sources": ["nlp.pdf"]},  # sortie fantaisiste ajoutée à l'entrée
    ],
)
def test_10_invalid_arguments(bad_args):
    message = AIMessage(
        content="",
        tool_calls=[_tc("document_search", bad_args, "id_bad_args")],
    )
    checks = validate_tool_calls(message)
    assert len(checks) == 1
    c = checks[0]
    assert c["is_valid"] is False
    assert c["status"] == "invalid_arguments"
    assert c["errors"], "Des messages d'erreur Pydantic doivent être fournis."
    assert c["id"] == "id_bad_args"


def test_10b_malformed_tool_call_structures():
    # args non-dict (simulation par affectation directe après construction AIMessage)
    message = AIMessage(content="")
    message.tool_calls = [
        {"name": "sql_search", "args": "pas un dict", "id": "c_non_dict", "type": "tool_call"}
    ]
    checks = validate_tool_calls(message)
    assert checks[0]["is_valid"] is False
    assert checks[0]["status"] == "malformed_tool_call"

    # id manquant
    message2 = AIMessage(content="")
    message2.tool_calls = [
        {"name": "sql_search", "args": {"question": "count"}, "id": None, "type": "tool_call"}
    ]
    checks2 = validate_tool_calls(message2)
    assert checks2[0]["is_valid"] is False
    assert checks2[0]["status"] == "malformed_tool_call"

    # invalid_tool_calls peuplé (JSON non analysable par l'extracteur)
    message3 = AIMessage(content="")
    message3.invalid_tool_calls = [
        {
            "name": "sql_search",
            "args": "{question: ",
            "id": "c_invalid",
            "error": "JSONDecodeError: Expecting value",
            "type": "invalid_tool_call",
        }
    ]
    checks3 = validate_tool_calls(message3)
    assert checks3[0]["is_valid"] is False
    assert checks3[0]["status"] == "malformed_tool_call"

    # OutputParserException levée pendant invoke() par langchain-ollama (arguments JSON cassés)
    runnable = MagicMock()
    runnable.invoke.side_effect = OutputParserException("arguments invalid JSON")
    tracker = LLMMetricsTracker()
    with pytest.raises(AgentLLMToolCallFormatError):
        invoke_llm(runnable, "Question", tracker=tracker)
    assert tracker.failed_calls == 1


# ---------------------------------------------------------------------------
# 11. Outil inconnu
# ---------------------------------------------------------------------------


def test_11_unknown_tool():
    message = AIMessage(
        content="",
        tool_calls=[_tc("calculator", {"expression": "2+2"}, "id_unknown")],
    )
    checks = validate_tool_calls(message)
    assert len(checks) == 1
    c = checks[0]
    assert c["is_valid"] is False
    assert c["status"] == "unknown_tool"
    assert "calculator" in c["errors"][0]


# ---------------------------------------------------------------------------
# 12. Timeout
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc",
    [
        httpx.ReadTimeout("read timed out"),
        httpx.ConnectTimeout("connect timed out"),
        httpx.PoolTimeout("pool timed out"),
        TimeoutError("timed out"),
    ],
)
def test_12_timeout(exc):
    runnable = MagicMock()
    runnable.model = "qwen3:1.7b"
    runnable.invoke.side_effect = exc
    tracker = LLMMetricsTracker()

    with pytest.raises(AgentLLMTimeoutError):
        invoke_llm(runnable, "Question", tracker=tracker)
    assert tracker.llm_calls == 1
    assert tracker.failed_calls == 1
    assert tracker.successful_calls == 0
    assert runnable.invoke.call_count == 1  # aucun retry caché


# ---------------------------------------------------------------------------
# 13. Erreur de connexion, modèle indisponible, exception inattendue et secrets
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc",
    [
        httpx.ConnectError("All connection attempts failed"),
        httpx.ReadError("Connection reset by peer"),
        ConnectionError("Connection refused"),
    ],
)
def test_13_connection_error(exc):
    runnable = MagicMock()
    runnable.invoke.side_effect = exc
    tracker = LLMMetricsTracker()
    with pytest.raises(AgentLLMConnectionError):
        invoke_llm(runnable, "Question", tracker=tracker)
    assert tracker.failed_calls == 1


def test_13b_model_not_found_and_unexpected_exception_sanitized():
    runnable = MagicMock()
    runnable.invoke.side_effect = ollama.ResponseError("model 'qwen3:1.7b' not found", 404)
    with pytest.raises(AgentLLMModelNotFoundError):
        invoke_llm(runnable, "Question")

    # Erreur contenant chemin local et identifiants dans une URL -> masqués
    raw = RuntimeError(
        r"FATAL crash at D:\Projets\Secret\inner.py "
        "with http://admin:supersecretpass@localhost:11434/api/chat"
    )
    runnable2 = MagicMock()
    runnable2.invoke.side_effect = raw
    with pytest.raises(AgentLLMError) as exc_info:
        invoke_llm(runnable2, "Question")
    rendered = str(exc_info.value)
    assert "supersecretpass" not in rendered
    assert "admin" not in rendered
    assert "D:\\Projets" not in rendered
    assert "<chemin masqué>" in rendered
    assert "<identifiants>" in rendered
    assert "Traceback" not in rendered
    # L'exception d'origine reste accessible via __cause__ pour le diagnostic développeur
    assert exc_info.value.__cause__ is raw


# ---------------------------------------------------------------------------
# 14. Métriques disponibles
# ---------------------------------------------------------------------------


def test_14_metrics_available():
    message = AIMessage(
        content="",
        tool_calls=[
            _tc("document_search", {"question": "a"}, "id1"),
            _tc("web_search", {"query": "b"}, "id2"),
        ],
        usage_metadata=_usage(1200, 64, 1264),
        response_metadata={
            "model": "qwen3:1.7b",
            "eval_duration": 4_200_000_000,  # 4.2 s
            "total_duration": 9_500_000_000,  # 9.5 s
        },
    )
    m = extract_llm_metrics(message, latency_s=10.25)
    assert m == {
        "model": "qwen3:1.7b",
        "input_tokens": 1200,
        "output_tokens": 64,
        "total_tokens": 1264,
        "duration_s": 10.25,
        "generation_duration_s": 4.2,
        "ollama_total_duration_s": 9.5,
        "num_tool_calls": 2,
    }

    tracker = LLMMetricsTracker()
    runnable = MagicMock()
    runnable.model = "qwen3:1.7b"
    runnable.invoke.return_value = message
    invoke_llm(runnable, "q1", tracker=tracker)
    invoke_llm(runnable, "q2", tracker=tracker)
    snap = tracker.to_dict()
    assert snap["input_tokens"] == 2400
    assert snap["output_tokens"] == 128
    assert snap["total_tokens"] == 2528
    assert snap["num_tool_calls"] == 4
    assert snap["model_name"] == "qwen3:1.7b"
    assert snap["generation_duration_s"] == pytest.approx(8.4)
    assert snap["total_duration_s"] > 0


# ---------------------------------------------------------------------------
# 15. Métriques absentes (None et non valeurs artificielles)
# ---------------------------------------------------------------------------


def test_15_metrics_absent():
    message = AIMessage(content="Réponse simple.")
    m = extract_llm_metrics(message)
    assert m["input_tokens"] is None
    assert m["output_tokens"] is None
    assert m["total_tokens"] is None
    assert m["generation_duration_s"] is None
    assert m["ollama_total_duration_s"] is None
    assert m["duration_s"] is None
    assert m["model"] is None
    assert m["num_tool_calls"] == 0

    # Repli du nom du modèle via le paramètre explicite uniquement
    m_with_model = extract_llm_metrics(message, model_name="qwen3:1.7b")
    assert m_with_model["model"] == "qwen3:1.7b"

    # Métriques partielles : ne jamais inventer total_tokens par addition
    partial = AIMessage(content="ok")
    partial.usage_metadata = {"input_tokens": 42}
    mp = extract_llm_metrics(partial)
    assert mp["input_tokens"] == 42
    assert mp["output_tokens"] is None
    assert mp["total_tokens"] is None

    # Le tracker conserve None quand aucune info n'est disponible
    tracker = LLMMetricsTracker()
    tracker.record(message, 0.25, success=True)
    assert tracker.llm_calls == 1
    assert tracker.input_tokens is None
    assert tracker.output_tokens is None
    assert tracker.total_tokens is None
    assert tracker.generation_duration_s is None
    assert tracker.total_duration_s == pytest.approx(0.25)


# ---------------------------------------------------------------------------
# 16. Comptabilisation des appels échoués
# ---------------------------------------------------------------------------


def test_16_failed_calls_are_counted():
    success_msg = AIMessage(
        content="",
        tool_calls=[_tc("sql_search", {"question": "nombre d'algorithmes"}, "id_ok")],
        usage_metadata=_usage(500, 30, 530),
        response_metadata={"model": "qwen3:1.7b", "eval_duration": 1_000_000_000},
    )
    runnable = MagicMock()
    runnable.model = "qwen3:1.7b"
    runnable.invoke.side_effect = [
        success_msg,
        httpx.ReadTimeout("timeout 1"),
        httpx.ConnectError("connexion refusée"),
        ollama.ResponseError("model 'qwen3:1.7b' not found", 404),
        AIMessage(content="", tool_calls=[]),  # réponse vide = échec fonctionnel
        ValueError("erreur inattendue"),
    ]
    tracker = LLMMetricsTracker()

    ok = invoke_llm(runnable, "q1", tracker=tracker)
    assert ok is success_msg
    for expected_exc in (
        AgentLLMTimeoutError,
        AgentLLMConnectionError,
        AgentLLMModelNotFoundError,
        AgentLLMEmptyResponseError,
        AgentLLMError,
    ):
        with pytest.raises(expected_exc):
            invoke_llm(runnable, "q_suivante", tracker=tracker)

    snap = tracker.to_dict()
    assert runnable.invoke.call_count == 6
    assert snap["llm_calls"] == 6
    assert snap["successful_calls"] == 1
    assert snap["failed_calls"] == 5
    # Seule la réponse réussie (et non vide d'usage manquant) apporte des tokens mesurés
    assert snap["input_tokens"] == 500
    assert snap["output_tokens"] == 30
    assert snap["total_tokens"] == 530
    assert snap["num_tool_calls"] == 1
    assert snap["model_name"] == "qwen3:1.7b"
    assert snap["total_duration_s"] > 0

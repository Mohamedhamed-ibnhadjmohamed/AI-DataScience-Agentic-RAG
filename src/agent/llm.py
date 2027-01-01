"""Initialisation du LLM Ollama pour le Single Agent (étape 6.2).

Ce module fournit uniquement :
- la création d'une instance ``ChatOllama`` à partir de la configuration centralisée ;
- l'association des trois outils existants (``document_search``, ``sql_search``, ``web_search``)
  via ``bind_tools`` ;
- une invocation instrumentée (métriques réelles, comptage des échecs, erreurs normalisées) ;
- l'inspection et la validation Pydantic des ``tool_calls`` **sans exécuter les outils**.

Faits vérifiés sur les versions installées (``langchain-ollama==1.2.0``, ``langchain-core==1.9.8``,
``ollama==0.6.5``) :
- ``ChatOllama`` n'a ni champ ``timeout`` ni champ ``max_retries`` ni champ ``think`` : ces clés
  seraient ignorées silencieusement. On utilise ``client_kwargs={'timeout': ...}`` et ``reasoning``.
- ``bind_tools`` convertit les outils en format OpenAI function-calling (``type='function'``,
  ``function={'name', 'description', 'parameters'}``) ; le paramètre ``tool_choice`` est ignoré par
  Ollama (non supporté).
- ``ChatOllama`` agrège un flux HTTP ``stream=True`` en un ``AIMessage`` et n'effectue aucun retry
  automatique en interne. Le ``timeout`` ``httpx`` borne l'attente entre réceptions réseau (et la
  connexion), pas nécessairement la durée totale murale si des jetons continuent d'arriver.
- Les ``AIMessage.tool_calls`` sont extraits par LangChain (JSON/parsing des arguments), mais ne
  sont PAS validés contre ``args_schema`` à l'invocation : ``validate_tool_calls`` effectue cette
  validation Pydantic explicitement.
- Les identifiants ``id`` des ``tool_calls`` sont générés par ``langchain_ollama`` (UUID4), l'API
  ``/api/chat`` d'Ollama ne renvoyant pas d'identifiant de tool call.

Aucun LLM n'est instancié et aucun appel LLM n'est effectué à l'import du module.
"""

from __future__ import annotations

import math
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import httpx
import ollama
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import AIMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_ollama import ChatOllama
from pydantic import ValidationError

from src.agent.config import AgentLLMConfig, DEFAULT_AGENT_MODEL
from src.tools import document_search, sql_search, web_search

# Liste unique des trois outils réutilisés (jamais réimplémentés).
tools = [
    document_search,
    sql_search,
    web_search,
]


# ---------------------------------------------------------------------------
# Exceptions normalisées du LLM agentique
# ---------------------------------------------------------------------------


class AgentLLMError(RuntimeError):
    """Erreur générique ou inattendue lors d'un appel au LLM agentique."""


class AgentLLMTimeoutError(AgentLLMError):
    """Timeout lors de l'appel au serveur Ollama."""


class AgentLLMConnectionError(AgentLLMError):
    """Serveur Ollama indisponible ou erreur de connexion réseau."""


class AgentLLMModelNotFoundError(AgentLLMError):
    """Modèle introuvable ou non chargé sur le serveur Ollama."""


class AgentLLMEmptyResponseError(AgentLLMError):
    """Réponse du LLM sans texte et sans appel d'outil."""


class AgentLLMToolCallFormatError(AgentLLMError):
    """Appel d'outil syntaxiquement mal formé (JSON illisible lors du parsing LangChain)."""


_CREDENTIALS_IN_URL_RE = re.compile(r"(https?://)[^/@\s]+@", re.IGNORECASE)
_WINDOWS_PATH_RE = re.compile(r"[A-Za-z]:[\\/][^\s\"'<>]*")
_UNIX_HOME_RE = re.compile(r"(?:/Users/|/home/|/root/)[^\s\"'<>]*")


def _sanitize_detail(text: Any, max_length: int = 240) -> str:
    """Nettoie un message d'erreur : masque chemins/credentials et limite la longueur."""
    if text is None:
        return ""
    cleaned = " ".join(str(text).split())
    cleaned = _CREDENTIALS_IN_URL_RE.sub(r"\1<identifiants>@", cleaned)
    cleaned = _WINDOWS_PATH_RE.sub("<chemin masqué>", cleaned)
    cleaned = _UNIX_HOME_RE.sub("<chemin masqué>", cleaned)
    if len(cleaned) > max_length:
        cleaned = cleaned[: max_length - 3] + "..."
    return cleaned


def _to_agent_llm_error(exc: Exception, model: str) -> AgentLLMError:
    """Convertit une exception brute en ``AgentLLMError`` typée sans exposer de trace interne."""
    if isinstance(exc, AgentLLMError):
        return exc

    if isinstance(exc, OutputParserException):
        return AgentLLMToolCallFormatError(
            "Appel d'outil mal formé : les arguments générés par le LLM ne sont pas du JSON valide."
        )

    # Les timeouts httpx héritent de TransportError : ils doivent être testés AVANT le réseau.
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        return AgentLLMTimeoutError(
            f"Délai d'attente dépassé lors de l'appel au modèle {model}."
        )

    if isinstance(exc, ollama.ResponseError):
        status_code = getattr(exc, "status_code", -1)
        detail = _sanitize_detail(getattr(exc, "error", None) or str(exc))
        lowered = detail.lower()
        if status_code == 404 or "not found" in lowered or "introuvable" in lowered:
            return AgentLLMModelNotFoundError(
                f"Modèle '{model}' indisponible sur le serveur Ollama (modèle non trouvé)."
            )
        return AgentLLMError(
            f"Erreur du serveur Ollama (code {status_code}) : {detail or 'erreur non précisée'}"
        )

    if isinstance(exc, (httpx.ConnectError, httpx.TransportError, ConnectionError, OSError)):
        return AgentLLMConnectionError(
            f"Serveur Ollama injoignable ou erreur de connexion pour le modèle {model}."
        )

    detail = _sanitize_detail(str(exc))
    suffix = f" - {detail}" if detail else ""
    return AgentLLMError(
        f"Erreur inattendue lors de l'appel au modèle {model} ({type(exc).__name__}){suffix}."
    )


# ---------------------------------------------------------------------------
# Création du LLM et association des outils
# ---------------------------------------------------------------------------


def _resolve_config(config: AgentLLMConfig | None) -> AgentLLMConfig:
    if config is None:
        return AgentLLMConfig.from_env()
    if not isinstance(config, AgentLLMConfig):
        raise TypeError("config doit être une instance de AgentLLMConfig ou None.")
    return config


def create_llm(config: AgentLLMConfig | None = None) -> ChatOllama:
    """Crée une instance ``ChatOllama`` à partir de la configuration centralisée.

    Args:
        config: configuration explicite ; si ``None``, chargée via ``AgentLLMConfig.from_env()``.

    Returns:
        Instance ``ChatOllama`` configurée (sans appel LLM effectué à la création).

    Raises:
        TypeError: si ``config`` n'est ni ``AgentLLMConfig`` ni ``None``.
        ValueError: si la configuration est invalide (``ValidationError`` de Pydantic ou
            ``AgentLLMConfigError``).
    """
    cfg = _resolve_config(config)
    return ChatOllama(**cfg.to_chat_ollama_kwargs())


def create_llm_with_tools(config: AgentLLMConfig | None = None) -> Runnable:
    """Crée un ``ChatOllama`` (une seule instance) associé aux trois outils via ``bind_tools``.

    Les outils ne sont jamais exécutés ici : la sélection et les arguments sont laissés au LLM.

    Args:
        config: configuration explicite ; si ``None``, chargée via ``AgentLLMConfig.from_env()``.

    Returns:
        Runnable LangChain retourné par ``ChatOllama.bind_tools(tools)``.
    """
    llm = create_llm(config)
    return llm.bind_tools(tools)


# ---------------------------------------------------------------------------
# Métriques réelles (usage_metadata et response_metadata)
# ---------------------------------------------------------------------------


def _int_or_none(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value >= 0 else None


def _ns_to_seconds(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return round(float(value) / 1_000_000_000.0, 6)


def _seconds_or_none(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or value < 0:
        return None
    return round(float(value), 6)


def _content_to_text(content: Any) -> str:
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


def extract_llm_metrics(
    response: Any,
    latency_s: float | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
    """Extrait les métriques réellement présentes dans une réponse ``ChatOllama``.

    Toute métrique absente vaut ``None`` (jamais de valeur artificielle ou recalculée comme si
    elle provenait du serveur) :
    - ``input_tokens``, ``output_tokens``, ``total_tokens`` : depuis ``usage_metadata`` ;
    - ``generation_duration_s`` : ``response_metadata['eval_duration']`` (ns -> s), ``None`` si absent ;
    - ``ollama_total_duration_s`` : ``response_metadata['total_duration']`` (ns -> s), ``None`` si absent ;
    - ``duration_s`` : durée murale mesurée localement autour de l'appel (``latency_s``) ;
    - ``model`` : nom du modèle rapporté par Ollama (``model`` / ``model_name``) ou fourni en repli ;
    - ``num_tool_calls`` : nombre réel d'entrées dans ``AIMessage.tool_calls``.
    """
    usage_raw = getattr(response, "usage_metadata", None)
    usage = usage_raw if isinstance(usage_raw, Mapping) else {}
    meta_raw = getattr(response, "response_metadata", None)
    meta = meta_raw if isinstance(meta_raw, Mapping) else {}

    raw_model = meta.get("model") or meta.get("model_name") or model_name
    resolved_model = raw_model if isinstance(raw_model, str) and raw_model.strip() else None

    raw_tc = getattr(response, "tool_calls", None)
    tc_count = len(raw_tc) if isinstance(raw_tc, (list, tuple)) else 0

    return {
        "model": resolved_model,
        "input_tokens": _int_or_none(usage.get("input_tokens")),
        "output_tokens": _int_or_none(usage.get("output_tokens")),
        "total_tokens": _int_or_none(usage.get("total_tokens")),
        "duration_s": _seconds_or_none(latency_s),
        "generation_duration_s": _ns_to_seconds(meta.get("eval_duration")),
        "ollama_total_duration_s": _ns_to_seconds(meta.get("total_duration")),
        "num_tool_calls": tc_count,
    }


@dataclass
class LLMMetricsTracker:
    """Compteur cumulatif de métriques LLM, y compris pour les appels échoués.

    - ``llm_calls`` compte toutes les tentatives d'invocation via ``invoke_llm``.
    - ``failed_calls`` compte les tentatives terminées par une exception ``AgentLLMError``
      (timeout, connexion, modèle indisponible, réponse vide, erreur inattendue).
    - ``successful_calls`` compte les réponses LLM non vides retournées sans erreur.
    - Les compteurs de tokens et la durée de génération restent ``None`` tant qu'aucune
      réponse n'a fourni cette information (somme des seules valeurs réellement disponibles).
    """

    llm_calls: int = 0
    successful_calls: int = 0
    failed_calls: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    total_duration_s: float = 0.0
    generation_duration_s: float | None = None
    model_name: str | None = None
    num_tool_calls: int = 0

    def record(
        self,
        response: Any | None,
        latency_s: float,
        *,
        success: bool,
        model_name: str | None = None,
    ) -> None:
        """Enregistre une tentative d'appel LLM dans le compteur."""
        self.llm_calls += 1
        measured = _seconds_or_none(latency_s)
        if measured is not None:
            self.total_duration_s += measured

        if success:
            self.successful_calls += 1
        else:
            self.failed_calls += 1

        if response is None:
            return

        m = extract_llm_metrics(response, model_name=model_name)
        for field_name in ("input_tokens", "output_tokens", "total_tokens"):
            value = m[field_name]
            if value is not None:
                current = getattr(self, field_name) or 0
                setattr(self, field_name, current + value)

        gen_s = m["generation_duration_s"]
        if gen_s is not None:
            self.generation_duration_s = (self.generation_duration_s or 0.0) + gen_s

        if self.model_name is None and m["model"] is not None:
            self.model_name = m["model"]

        if success:
            self.num_tool_calls += m["num_tool_calls"]

    def to_dict(self) -> dict[str, Any]:
        """Retourne une copie sérialisable des métriques cumulées."""
        data = asdict(self)
        data["total_duration_s"] = round(self.total_duration_s, 6)
        if self.generation_duration_s is not None:
            data["generation_duration_s"] = round(self.generation_duration_s, 6)
        return data


def _resolve_model_name(runnable: Any, model_name: str | None) -> str:
    if model_name:
        return model_name
    direct = getattr(runnable, "model", None)
    if isinstance(direct, str) and direct.strip():
        return direct
    bound = getattr(runnable, "bound", None)
    inner = getattr(bound, "model", None) if bound is not None else None
    if isinstance(inner, str) and inner.strip():
        return inner
    return DEFAULT_AGENT_MODEL


def invoke_llm(
    runnable: Runnable,
    prompt: Any,
    *,
    tracker: LLMMetricsTracker | None = None,
    model_name: str | None = None,
) -> AIMessage:
    """Invoque un ``ChatOllama`` (ou un runnable lié aux outils) avec suivi des métriques et erreurs.

    Aucun retry automatique n'est effectué (un appel = une requête HTTP).

    Args:
        runnable: instance ``ChatOllama`` ou ``ChatOllama.bind_tools(...)``.
        prompt: question (``str``) ou séquence de messages LangChain.
        tracker: compteur cumulatif optionnel mis à jour pour succès comme pour échecs.
        model_name: nom du modèle utilisé pour l'affichage des erreurs (sinon déduit).

    Returns:
        ``AIMessage`` non vide (soit ``content`` non vide, soit au moins un tool call).

    Raises:
        AgentLLMTimeoutError: timeout réseau/HTTP.
        AgentLLMConnectionError: serveur Ollama indisponible ou erreur de connexion.
        AgentLLMModelNotFoundError: modèle absent du serveur Ollama.
        AgentLLMToolCallFormatError: tool call au JSON illisible (``OutputParserException``).
        AgentLLMEmptyResponseError: ni texte ni tool call dans la réponse.
        AgentLLMError: erreur Ollama ou erreur inattendue (message nettoyé).
    """
    resolved_model = _resolve_model_name(runnable, model_name)
    start = time.perf_counter()
    try:
        response = runnable.invoke(prompt)
    except Exception as exc:  # noqa: BLE001 - normalisation volontaire en erreurs métier
        elapsed = time.perf_counter() - start
        if tracker is not None:
            tracker.record(None, elapsed, success=False, model_name=resolved_model)
        raise _to_agent_llm_error(exc, resolved_model) from exc

    elapsed = time.perf_counter() - start
    text = _content_to_text(getattr(response, "content", ""))
    tool_calls = getattr(response, "tool_calls", None) or []
    invalid_tool_calls = getattr(response, "invalid_tool_calls", None) or []

    if not text.strip() and not tool_calls and not invalid_tool_calls:
        if tracker is not None:
            tracker.record(response, elapsed, success=False, model_name=resolved_model)
        raise AgentLLMEmptyResponseError(
            f"Réponse vide du LLM ({resolved_model}) : aucun contenu textuel ni appel d'outil."
        )

    if tracker is not None:
        tracker.record(response, elapsed, success=True, model_name=resolved_model)
    return response


# ---------------------------------------------------------------------------
# Inspection et validation Pydantic des tool_calls (sans exécution)
# ---------------------------------------------------------------------------


def _summarize_validation_error(exc: ValidationError, max_errors: int = 10) -> list[str]:
    details: list[str] = []
    for err in exc.errors()[:max_errors]:
        loc = ".".join(str(part) for part in err.get("loc", ())) or "input"
        msg = str(err.get("msg", "valeur invalide"))
        details.append(f"{loc} : {msg}")
    return details


def validate_tool_calls(
    response: Any,
    tools_list: Sequence[BaseTool] | None = None,
) -> list[dict[str, Any]]:
    """Inspecte et valide les tool calls structurés d'une réponse, sans les exécuter.

    Ne lit JAMAIS ``response.content`` : un JSON écrit dans le texte n'est pas un tool call.
    Distingue :
    - ``valid`` : outil connu, ``id`` présent et arguments conformes au schéma Pydantic de l'outil ;
    - ``unknown_tool`` : nom d'outil non associé au modèle ;
    - ``invalid_arguments`` : ``args`` est un dict mais ne respecte pas le schéma Pydantic ;
    - ``malformed_tool_call`` : structure invalide (args non-dict, nom/id manquant, ou entrée de
      ``AIMessage.invalid_tool_calls`` issue d'un échec de parsing JSON).

    Args:
        response: réponse typiquement ``AIMessage`` retournée par ``ChatOllama``.
        tools_list: outils de référence (par défaut la liste module ``tools``).

    Returns:
        Liste de dictionnaires ``{name, args, id, is_valid, status, errors}``.
    """
    available = tools if tools_list is None else list(tools_list)
    by_name: dict[str, BaseTool] = {}
    for item in available:
        item_name = getattr(item, "name", None)
        if isinstance(item_name, str) and item_name:
            by_name[item_name] = item

    results: list[dict[str, Any]] = []

    raw_tool_calls = getattr(response, "tool_calls", None)
    if isinstance(raw_tool_calls, (list, tuple)):
        for tc in raw_tool_calls:
            is_mapping = isinstance(tc, Mapping)
            name = tc.get("name") if is_mapping else None
            args = tc.get("args") if is_mapping else None
            call_id = tc.get("id") if is_mapping else None

            errors: list[str] = []
            status = "valid"
            matched_tool: BaseTool | None = None

            if not isinstance(name, str) or not name.strip():
                status = "malformed_tool_call"
                errors.append("Nom d'outil manquant ou invalide.")
            elif name not in by_name:
                status = "unknown_tool"
                errors.append(f"Outil inconnu : '{name}' (non associé au modèle).")
            else:
                matched_tool = by_name[name]

            if not isinstance(args, dict):
                if status == "valid":
                    status = "malformed_tool_call"
                errors.append("Les arguments doivent être un objet JSON (dictionnaire).")
            elif matched_tool is not None:
                schema = getattr(matched_tool, "args_schema", None)
                if schema is not None and hasattr(schema, "model_validate"):
                    try:
                        schema.model_validate(args)
                    except ValidationError as exc:
                        if status == "valid":
                            status = "invalid_arguments"
                        errors.extend(_summarize_validation_error(exc))

            if not isinstance(call_id, str) or not call_id.strip():
                if status == "valid":
                    status = "malformed_tool_call"
                errors.append("Identifiant de tool call (id) manquant ou invalide.")

            results.append(
                {
                    "name": name,
                    "args": args,
                    "id": call_id,
                    "is_valid": not errors,
                    "status": status,
                    "errors": errors,
                }
            )

    raw_invalid = getattr(response, "invalid_tool_calls", None)
    if isinstance(raw_invalid, (list, tuple)):
        for tc in raw_invalid:
            is_mapping = isinstance(tc, Mapping)
            name = tc.get("name") if is_mapping else None
            args = tc.get("args") if is_mapping else None
            call_id = tc.get("id") if is_mapping else None
            raw_err = tc.get("error") if is_mapping else None

            errors = ["Appel d'outil présent dans invalid_tool_calls (JSON d'arguments invalide)."]
            detail = _sanitize_detail(raw_err)
            if detail:
                errors.append(detail)

            results.append(
                {
                    "name": name,
                    "args": args,
                    "id": call_id,
                    "is_valid": False,
                    "status": "malformed_tool_call",
                    "errors": errors,
                }
            )

    return results


__all__ = [
    "tools",
    "create_llm",
    "create_llm_with_tools",
    "invoke_llm",
    "extract_llm_metrics",
    "LLMMetricsTracker",
    "validate_tool_calls",
    "AgentLLMError",
    "AgentLLMTimeoutError",
    "AgentLLMConnectionError",
    "AgentLLMModelNotFoundError",
    "AgentLLMEmptyResponseError",
    "AgentLLMToolCallFormatError",
]

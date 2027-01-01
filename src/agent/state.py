"""État partagé du Single Agent LangGraph (étape 6.3).

``AgentState`` est un ``TypedDict`` compatible avec ``StateGraph`` de LangGraph :
- ``messages`` utilise le réducteur ``add_messages`` (corrélation AIMessage / ToolMessage
  et conservation des ``tool_call_id``) ;
- les listes de traces, sources, résultats, erreurs et identifiants utilisent un réducteur
  d'extension non mutatif (jamais de liste partagée entre deux exécutions) ;
- les compteurs et agrégats scalaires sont des valeurs absolues recalculées par chaque nœud
  à partir de l'état précédent (pas de mutation d'objet partagé).

Aucun objet non sérialisable (client HTTP, ``LLMMetricsTracker``, Runnable...) n'est stocké
dans l'état : les dépendances sont injectées dans les fabriques de nœuds via ``nodes.py``.
Les champs ``conversation_summary`` et ``reflection_notes`` sont réservés à la Phase 7
et restent inutilisés ici.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Annotated, Any, TypedDict

from langgraph.graph.message import add_messages

# Statuts finaux de l'agent
STATUS_RUNNING = "running"
STATUS_SUCCESS = "success"
STATUS_PARTIAL = "partial"
STATUS_IMPOSSIBLE = "impossible"
STATUS_BLOCKED = "blocked"
VALID_AGENT_STATUSES = (STATUS_SUCCESS, STATUS_PARTIAL, STATUS_IMPOSSIBLE, STATUS_BLOCKED)

# Statuts métier réels des trois outils existants (contrats vérifiés dans src/tools/)
TOOL_BUSINESS_STATUSES: dict[str, frozenset[str]] = {
    "document_search": frozenset({"success", "no_relevant_results", "empty_question", "error"}),
    "sql_search": frozenset(
        {"success", "no_results", "empty_question", "unsupported_question", "rejected_query", "error"}
    ),
    "web_search": frozenset({"success", "no_results", "empty_query", "invalid_query", "error"}),
}

# Statuts métier considérés comme une recherche exploitable (et donc comme source potentielle)
USABLE_BUSINESS_STATUSES = frozenset({"success"})
EMPTY_BUSINESS_STATUSES = frozenset(
    {"no_results", "no_relevant_results", "empty_question", "empty_query"}
)
REFUSED_BUSINESS_STATUSES = frozenset({"unsupported_question", "rejected_query", "invalid_query"})
ERROR_BUSINESS_STATUSES = frozenset({"error"})


@dataclass(frozen=True)
class AgentLimits:
    """Limites techniques configurables de la boucle agentique.

    Ce sont des choix initiaux et non des exigences officielles du cahier des charges :
    - ``max_iterations`` : nombre maximal de tours de décision du LLM ;
    - ``max_tool_calls`` : nombre maximal d'appels d'outils réellement exécutés ;
    - ``max_invalid_corrections`` : nombre maximal de tours de correction après appels invalides ;
    - ``recursion_limit`` : limite de super-étapes LangGraph ; si ``None``, dérivée de
      ``max_iterations`` (2 nœuds par tour + marges de terminaison).
    """

    max_iterations: int = 5
    max_tool_calls: int = 6
    max_invalid_corrections: int = 2
    max_question_length: int = 2000
    recursion_limit: int | None = None

    def __post_init__(self) -> None:
        for name in ("max_iterations", "max_tool_calls", "max_invalid_corrections", "max_question_length"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} doit être un entier strictement positif (reçu {value!r}).")
        if self.recursion_limit is not None:
            if (
                isinstance(self.recursion_limit, bool)
                or not isinstance(self.recursion_limit, int)
                or self.recursion_limit < 3
            ):
                raise ValueError("recursion_limit doit être un entier >= 3 ou None.")

    @property
    def effective_recursion_limit(self) -> int:
        """Limite de récursion LangGraph cohérente avec le nombre de nœuds et de tours."""
        if self.recursion_limit is not None:
            return self.recursion_limit
        return 2 * self.max_iterations + 6


def _extend_list(current: list[Any] | None, incoming: Iterable[Any] | None) -> list[Any]:
    """Réducteur non mutatif pour les listes de l'état (copie fraîche à chaque mise à jour)."""
    base = [] if current is None else list(current)
    if incoming is None:
        return base
    if isinstance(incoming, (str, bytes)) or not isinstance(incoming, Iterable):
        return base + [incoming]
    return base + list(incoming)


class AgentState(TypedDict):
    """Contrat d'état échangé entre les nœuds du graphe du Single Agent."""

    # Entrée et conversation
    question: str
    messages: Annotated[list[Any], add_messages]
    start_time: float  # time.perf_counter() du début d'exécution (mesure locale)

    # Décisions et observations de l'agent
    # Les champs enAnnotated[_extend_list] sont extensifs ; les autres sont des valeurs
    # absolues recalculées à chaque nœud (remplacement simple, sans accumulation parasite).
    requested_tool_calls: Annotated[list[dict[str, Any]], _extend_list]
    pending_tool_calls: list[dict[str, Any]]
    tool_results: Annotated[list[dict[str, Any]], _extend_list]
    sources: list[dict[str, Any]]
    errors: Annotated[list[str], _extend_list]
    trace: Annotated[list[dict[str, Any]], _extend_list]
    tool_call_ids_seen: list[str]
    seen_tool_signatures: list[str]

    # Compteurs (valeurs absolues)
    iterations: int
    llm_calls: int
    tool_calls_requested: int
    tool_calls_executed: int
    tool_calls_rejected: int
    invalid_correction_rounds: int

    # Métriques LLM de l'agent (sommes partielles vs totaux complets)
    agent_llm_duration_s: float
    agent_generation_duration_s: float | None
    agent_model: str | None
    input_tokens_partial: int | None
    output_tokens_partial: int | None
    tokens_complete: bool

    # Métriques des appels LLM internes aux outils (ex. sql_search / TextToSQLService)
    tool_internal_llm_calls: int
    tool_internal_input_tokens_partial: int | None
    tool_internal_output_tokens_partial: int | None
    tool_internal_tokens_complete: bool
    tool_execution_time_s: float

    # Sortie et contrôle
    final_answer: str | None
    status: str
    answer_completeness: str  # "complete" | "partial" | "unavailable"
    stop_reason: str | None
    next_action: str | None  # "agent" | "controlled_stop" | "finalize"
    has_unrecoverable_error: bool
    execution_time_s: float
    metrics: dict[str, Any]

    # Réservé à la Phase 7 (mémoire / réflexion) : non implémenté ici
    conversation_summary: str | None
    reflection_notes: Annotated[list[str], _extend_list]


def create_initial_state(
    question: str,
    *,
    start_time: float | None = None,
) -> AgentState:
    """Crée un état initial neuf et indépendant pour une exécution donnée.

    Valeurs initiales :
    - ``messages`` contient uniquement le ``HumanMessage`` de l'utilisateur ;
      le ``SystemMessage`` est ajouté par le nœud agent à chaque invocation ;
    - tous les compteurs valent 0, les durées 0.0, les tokens ``None`` ;
    - ``status="running"``, ``final_answer=None``, ``stop_reason=None``,
      ``answer_completeness="unavailable"``.
    """
    from langchain_core.messages import HumanMessage

    return AgentState(
        question=question,
        messages=[HumanMessage(content=question)],
        start_time=time.perf_counter() if start_time is None else float(start_time),
        requested_tool_calls=[],
        pending_tool_calls=[],
        tool_results=[],
        sources=[],
        errors=[],
        trace=[],
        tool_call_ids_seen=[],
        seen_tool_signatures=[],
        iterations=0,
        llm_calls=0,
        tool_calls_requested=0,
        tool_calls_executed=0,
        tool_calls_rejected=0,
        invalid_correction_rounds=0,
        agent_llm_duration_s=0.0,
        agent_generation_duration_s=None,
        agent_model=None,
        input_tokens_partial=None,
        output_tokens_partial=None,
        tokens_complete=True,
        tool_internal_llm_calls=0,
        tool_internal_input_tokens_partial=None,
        tool_internal_output_tokens_partial=None,
        tool_internal_tokens_complete=True,
        tool_execution_time_s=0.0,
        final_answer=None,
        status=STATUS_RUNNING,
        answer_completeness="unavailable",
        stop_reason=None,
        next_action=None,
        has_unrecoverable_error=False,
        execution_time_s=0.0,
        metrics={},
        conversation_summary=None,
        reflection_notes=[],
    )


__all__ = [
    "AgentLimits",
    "AgentState",
    "STATUS_RUNNING",
    "STATUS_SUCCESS",
    "STATUS_PARTIAL",
    "STATUS_IMPOSSIBLE",
    "STATUS_BLOCKED",
    "VALID_AGENT_STATUSES",
    "TOOL_BUSINESS_STATUSES",
    "USABLE_BUSINESS_STATUSES",
    "EMPTY_BUSINESS_STATUSES",
    "REFUSED_BUSINESS_STATUSES",
    "ERROR_BUSINESS_STATUSES",
    "create_initial_state",
]

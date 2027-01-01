"""Graphe exécutable LangGraph du Single Agent (étape 6.7).

Architecture réelle :

```text
START
  |
  v
agent ----------- (réponse finale) ------> finalize ----------> END
  |                                          ^
  +-- (AIMessage.tool_calls) --> tool_execution
                                     |
                                     +-- (boucle autorisée) --> agent
                                     |
                                     +-- (limite / erreur) --> controlled_stop --> END
  |
  +-- (erreur LLM / limite) ----------------> controlled_stop --> END
```

Le choix métier de l'outil est effectué uniquement par le LLM ; le routage conditionnel
est purement technique (présence de ``AIMessage.tool_calls``, erreurs, limites, réponse finale).
Aucun appel réseau ni instanciation de LLM n'a lieu à l'import.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from langchain_core.messages import AIMessage
from langgraph.graph import END, START, StateGraph

from src.agent.config import AgentLLMConfig
from src.agent.llm import LLMMetricsTracker, create_llm_with_tools
from src.agent.nodes import create_nodes
from src.agent.state import AgentLimits, AgentState

DEFAULT_LIMITS = AgentLimits()


def route_after_agent(state: AgentState) -> str:
    """Routage technique après une décision du LLM."""
    if state.get("has_unrecoverable_error") or state.get("stop_reason"):
        return "controlled_stop"

    messages = state.get("messages") or []
    last_ai = next((m for m in reversed(messages) if isinstance(m, AIMessage)), None)
    raw_calls = list(getattr(last_ai, "tool_calls", None) or []) if last_ai is not None else []
    invalid_calls = list(getattr(last_ai, "invalid_tool_calls", None) or []) if last_ai is not None else []
    if raw_calls or invalid_calls or state.get("pending_tool_calls"):
        return "tool_execution"

    if isinstance(state.get("final_answer"), str) and state["final_answer"].strip():
        return "finalize"
    return "controlled_stop"


def route_after_tool_execution(state: AgentState) -> str:
    """Routage technique après validation / exécution des appels d'outils."""
    if state.get("has_unrecoverable_error") or state.get("stop_reason"):
        return "controlled_stop"
    return "agent" if state.get("next_action") == "agent" else "controlled_stop"


def build_agent_graph(
    config: AgentLLMConfig | None = None,
    *,
    llm: Any | None = None,
    tools_list: Sequence[Any] | None = None,
    limits: AgentLimits | None = None,
):
    """Construit et compile le véritable graphe LangGraph du Single Agent.

    Args:
        config: configuration ``AgentLLMConfig`` ; utilisée uniquement si ``llm`` n'est pas injecté.
        llm: runnable LangChain injecté (tests / réutilisation d'une instance).
        tools_list: liste injectée d'outils LangChain (par défaut les trois outils existants).
        limits: limites techniques de la boucle agentique.

    Returns:
        ``CompiledStateGraph`` prêt à être invoqué avec ``create_initial_state(question)``.
    """
    resolved_limits = DEFAULT_LIMITS if limits is None else limits
    tracker = LLMMetricsTracker()
    resolved_llm = create_llm_with_tools(config) if llm is None else llm
    nodes = create_nodes(
        resolved_llm,
        tracker=tracker,
        tools_list=tools_list,
        limits=resolved_limits,
    )

    builder: StateGraph = StateGraph(AgentState)
    builder.add_node("agent", nodes["agent"])
    builder.add_node("tool_execution", nodes["tool_execution"])
    builder.add_node("finalize", nodes["finalize"])
    builder.add_node("controlled_stop", nodes["controlled_stop"])

    builder.add_edge(START, "agent")
    builder.add_conditional_edges(
        "agent",
        route_after_agent,
        {
            "tool_execution": "tool_execution",
            "finalize": "finalize",
            "controlled_stop": "controlled_stop",
        },
    )
    builder.add_conditional_edges(
        "tool_execution",
        route_after_tool_execution,
        {
            "agent": "agent",
            "controlled_stop": "controlled_stop",
        },
    )
    builder.add_edge("finalize", END)
    builder.add_edge("controlled_stop", END)

    return builder.compile()


def render_mermaid(graph: Any | None = None) -> str:
    """Produit le diagramme Mermaid du VÉRITABLE graphe construit."""
    target = build_agent_graph() if graph is None else graph
    return target.get_graph().draw_mermaid()


__all__ = [
    "DEFAULT_LIMITS",
    "build_agent_graph",
    "render_mermaid",
    "route_after_agent",
    "route_after_tool_execution",
]

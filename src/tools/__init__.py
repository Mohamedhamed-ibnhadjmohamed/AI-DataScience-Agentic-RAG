"""Outils agentiques réutilisables (Tool Use / Tool Calling) du projet.

Ce paquet expose les outils LangChain conçus pour de futurs agents (LangGraph).
"""

from src.tools.document_tool import (
    TOOL_NAME,
    DocumentSearchInput,
    document_search,
    run_document_search,
)
from src.tools.sql_tool import (
    SQLSearchInput,
    TOOL_DESCRIPTION as SQL_TOOL_DESCRIPTION,
    TOOL_NAME as SQL_TOOL_NAME,
    VALID_STATUSES as SQL_VALID_STATUSES,
    run_sql_search,
    sql_search,
)
from src.tools.web_tool import (
    TOOL_DESCRIPTION as WEB_TOOL_DESCRIPTION,
    TOOL_NAME as WEB_TOOL_NAME,
    VALID_STATUSES as WEB_VALID_STATUSES,
    WebSearchInput,
    run_web_search,
    web_search,
)

__all__ = [
    # Document Tool (exports existants conservés)
    "TOOL_NAME",
    "DocumentSearchInput",
    "document_search",
    "run_document_search",
    # SQL Tool
    "SQL_TOOL_NAME",
    "SQL_TOOL_DESCRIPTION",
    "SQL_VALID_STATUSES",
    "SQLSearchInput",
    "sql_search",
    "run_sql_search",
    # Web Search Tool (étape 5.5)
    "WEB_TOOL_NAME",
    "WEB_TOOL_DESCRIPTION",
    "WEB_VALID_STATUSES",
    "WebSearchInput",
    "web_search",
    "run_web_search",
]

"""Configuration centralisée du LLM agentique (étape 6.2).

Ce module est la source unique des paramètres du LLM de l'agent LangChain/LangGraph.
Il est volontairement indépendant des paramètres du RAG classique :
- le modèle de l'agent utilise ``AGENT_LLM_MODEL`` (par défaut ``qwen3:1.7b``) et ne lit
  pas ``LLM_MODEL`` afin que la configuration du RAG classique n'altère pas l'agent ;
- l'URL du serveur Ollama lit ``AGENT_LLM_BASE_URL`` puis, en repli, ``OLLAMA_BASE_URL``
  (il s'agit du même serveur Ollama local), sans modifier ces variables.

Compatibilité vérifiée sur ``langchain-ollama==1.2.0`` :
- ``ChatOllama`` ignore silencieusement les champs inconnus (``extra='ignore'``) : ``timeout``
  et ``think`` ne sont PAS des champs de ``ChatOllama`` dans cette version.
- Le timeout est transmis via ``client_kwargs={'timeout': ...}`` au ``ollama.Client`` sous-jacent,
  qui le passe à ``httpx.Client``.
- Le mode réflexion de Qwen3 s'active/désactive via le champ ``reasoning`` de ``ChatOllama``
  (converti en ``think`` dans l'API Ollama). Par défaut ``reasoning=False`` : avec la réflexion
  active, les tokens de pensée interne consomment ``num_predict`` avant l'émission des
  ``tool_calls`` (réponses tronquées ``done_reason='length'`` observées à 128 et 256 tokens).

Aucun appel réseau ni appel LLM n'est effectué lors de l'import de ce module.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Valeurs initiales par défaut
DEFAULT_AGENT_MODEL = "qwen3:1.7b"
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_TEMPERATURE = 0.0
DEFAULT_NUM_PREDICT = 512
DEFAULT_NUM_CTX = 8192
DEFAULT_TIMEOUT_S = 120.0
DEFAULT_REASONING = False

# Bornes de validation
MIN_TEMPERATURE = 0.0
MAX_TEMPERATURE = 2.0
MIN_NUM_PREDICT = 32
MAX_NUM_PREDICT = 8192
MIN_NUM_CTX = 1024
MAX_NUM_CTX = 32768  # contexte natif de Qwen3 (32K) ; on évite les extensions YaRN non vérifiées
MIN_TIMEOUT_S = 1.0
MAX_TIMEOUT_S = 600.0

# Variables d'environnement propres à l'agent
ENV_MODEL = "AGENT_LLM_MODEL"
ENV_BASE_URL = "AGENT_LLM_BASE_URL"
ENV_OLLAMA_BASE_URL = "OLLAMA_BASE_URL"
ENV_TEMPERATURE = "AGENT_LLM_TEMPERATURE"
ENV_NUM_PREDICT = "AGENT_LLM_NUM_PREDICT"
ENV_NUM_CTX = "AGENT_LLM_NUM_CTX"
ENV_TIMEOUT = "AGENT_LLM_TIMEOUT"
ENV_REASONING = "AGENT_LLM_REASONING"

_TRUE_STRINGS = frozenset({"1", "true", "yes", "oui"})
_FALSE_STRINGS = frozenset({"0", "false", "no", "non"})


class AgentLLMConfigError(ValueError):
    """Erreur de configuration du LLM agentique (hérite de ``ValueError``).

    Lorsque la validation est effectuée par Pydantic, ``ValidationError`` (qui hérite
    également de ``ValueError``) est levée.
    """


def _parse_int_env(env: Mapping[str, str], key: str, default: int) -> int:
    if key not in env:
        return default
    raw = env[key].strip()
    try:
        # int(raw, 10) refuse '12.5', '', 'abc' ou les chaînes vides.
        return int(raw, 10)
    except (ValueError, TypeError):
        raise AgentLLMConfigError(
            f"Variable d'environnement {key} invalide : un entier est attendu (reçu {raw!r})."
        ) from None


def _parse_float_env(env: Mapping[str, str], key: str, default: float) -> float:
    if key not in env:
        return default
    raw = env[key].strip()
    try:
        value = float(raw)
    except (ValueError, TypeError):
        raise AgentLLMConfigError(
            f"Variable d'environnement {key} invalide : un nombre décimal est attendu (reçu {raw!r})."
        ) from None
    if not math.isfinite(value):
        raise AgentLLMConfigError(
            f"Variable d'environnement {key} invalide : valeur finie attendue (reçu {raw!r})."
        )
    return value


def _parse_bool_env(env: Mapping[str, str], key: str, default: bool) -> bool:
    if key not in env:
        return default
    raw = env[key].strip().lower()
    if raw in _TRUE_STRINGS:
        return True
    if raw in _FALSE_STRINGS:
        return False
    raise AgentLLMConfigError(
        f"Variable d'environnement {key} invalide : valeur booléenne attendue "
        f"(true/false, 1/0, yes/no ; reçu {env[key]!r})."
    )


class AgentLLMConfig(BaseModel):
    """Paramètres validés et centralisés du LLM de l'agent.

    Attributs :
        model: nom du modèle Ollama (par défaut ``qwen3:1.7b``).
        base_url: URL HTTP(S) du serveur Ollama.
        temperature: température d'échantillonnage dans [0.0, 2.0] (0 pour du déterministe).
        num_predict: nombre maximal de tokens générés par appel, dans [32, 8192] et
            strictement inférieur à ``num_ctx``.
        num_ctx: taille de la fenêtre de contexte en tokens, dans [1024, 32768].
        timeout: timeout HTTP en secondes (1 à 600 s), transmis à ``httpx`` via
            ``client_kwargs``. Voir ``llm.py`` pour sa portée réelle en streaming.
        reasoning: active le raisonnement interne de Qwen3 (``think`` Ollama). Désactivé
            par défaut pour préserver le budget ``num_predict`` et le tool calling.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(default=DEFAULT_AGENT_MODEL)
    base_url: str = Field(default=DEFAULT_OLLAMA_BASE_URL)
    temperature: float = Field(
        default=DEFAULT_TEMPERATURE,
        ge=MIN_TEMPERATURE,
        le=MAX_TEMPERATURE,
        allow_inf_nan=False,
    )
    num_predict: int = Field(
        default=DEFAULT_NUM_PREDICT,
        ge=MIN_NUM_PREDICT,
        le=MAX_NUM_PREDICT,
    )
    num_ctx: int = Field(
        default=DEFAULT_NUM_CTX,
        ge=MIN_NUM_CTX,
        le=MAX_NUM_CTX,
    )
    timeout: float = Field(
        default=DEFAULT_TIMEOUT_S,
        ge=MIN_TIMEOUT_S,
        le=MAX_TIMEOUT_S,
        allow_inf_nan=False,
    )
    reasoning: bool = Field(default=DEFAULT_REASONING)

    @field_validator("model", "base_url", mode="before")
    @classmethod
    def _validate_text_input(cls, value: Any) -> Any:
        if not isinstance(value, str):
            raise ValueError(f"Une chaîne de caractères est attendue (reçu {type(value).__name__}).")
        stripped = value.strip()
        if not stripped:
            raise ValueError("La valeur ne peut pas être vide ou composée uniquement d'espaces.")
        return stripped

    @field_validator("base_url")
    @classmethod
    def _validate_base_url(cls, value: str) -> str:
        parts = urlsplit(value)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(
                "base_url doit être une URL HTTP(S) valide avec un hôte "
                "(exemple : http://localhost:11434)."
            )
        # Refuser les identifiants intégrés dans l'URL pour éviter toute fuite de secret.
        if parts.username or parts.password:
            raise ValueError("base_url ne doit pas contenir d'identifiants (user:password@).")
        return value.rstrip("/")

    @field_validator("temperature", "timeout", mode="before")
    @classmethod
    def _reject_bool_for_float(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Une valeur booléenne n'est pas acceptée pour ce paramètre numérique.")
        return value

    @field_validator("num_predict", "num_ctx", mode="before")
    @classmethod
    def _reject_bool_and_fractional_for_int(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("Une valeur booléenne n'est pas acceptée pour un paramètre entier.")
        if isinstance(value, float) and not value.is_integer():
            raise ValueError("Un nombre entier est attendu (valeur décimale non entière reçue).")
        return value

    @model_validator(mode="after")
    def _validate_cross_parameters(self) -> "AgentLLMConfig":
        if self.num_predict >= self.num_ctx:
            raise ValueError(
                "num_predict doit être strictement inférieur à num_ctx pour laisser "
                "de la place au prompt et aux sorties d'outils."
            )
        return self

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "AgentLLMConfig":
        """Construit une configuration à partir des variables d'environnement.

        Lit ``environ`` (par défaut ``os.environ``). Ne charge pas de fichier ``.env``
        implicitement et n'a aucun effet de bord global : l'appelant peut charger son
        ``.env`` en amont s'il le souhaite.

        Priorités :
            - modèle : ``AGENT_LLM_MODEL`` (``LLM_MODEL`` du RAG classique est ignoré) ;
            - URL : ``AGENT_LLM_BASE_URL`` puis ``OLLAMA_BASE_URL`` puis la valeur par défaut.
        """
        env = os.environ if environ is None else environ

        if ENV_MODEL in env:
            model: Any = env[ENV_MODEL]
        else:
            model = DEFAULT_AGENT_MODEL

        if ENV_BASE_URL in env:
            base_url: Any = env[ENV_BASE_URL]
        elif ENV_OLLAMA_BASE_URL in env:
            base_url = env[ENV_OLLAMA_BASE_URL]
        else:
            base_url = DEFAULT_OLLAMA_BASE_URL

        return cls(
            model=model,
            base_url=base_url,
            temperature=_parse_float_env(env, ENV_TEMPERATURE, DEFAULT_TEMPERATURE),
            num_predict=_parse_int_env(env, ENV_NUM_PREDICT, DEFAULT_NUM_PREDICT),
            num_ctx=_parse_int_env(env, ENV_NUM_CTX, DEFAULT_NUM_CTX),
            timeout=_parse_float_env(env, ENV_TIMEOUT, DEFAULT_TIMEOUT_S),
            reasoning=_parse_bool_env(env, ENV_REASONING, DEFAULT_REASONING),
        )

    def to_chat_ollama_kwargs(self) -> dict[str, Any]:
        """Traduit la configuration en arguments réels de ``ChatOllama`` (v1.2.0).

        Aucune clé non supportée (``timeout`` ou ``think`` en paramètre direct) n'est passée :
        - ``timeout`` est placé dans ``client_kwargs`` (consommé par ``httpx.Client``) ;
        - ``reasoning`` correspond au champ ``reasoning`` de ``ChatOllama``.
        """
        return {
            "model": self.model,
            "base_url": self.base_url,
            "temperature": self.temperature,
            "num_predict": self.num_predict,
            "num_ctx": self.num_ctx,
            "reasoning": self.reasoning,
            "client_kwargs": {"timeout": self.timeout},
        }


__all__ = [
    "DEFAULT_AGENT_MODEL",
    "DEFAULT_OLLAMA_BASE_URL",
    "DEFAULT_TEMPERATURE",
    "DEFAULT_NUM_PREDICT",
    "DEFAULT_NUM_CTX",
    "DEFAULT_TIMEOUT_S",
    "DEFAULT_REASONING",
    "ENV_MODEL",
    "ENV_BASE_URL",
    "ENV_OLLAMA_BASE_URL",
    "ENV_TEMPERATURE",
    "ENV_NUM_PREDICT",
    "ENV_NUM_CTX",
    "ENV_TIMEOUT",
    "ENV_REASONING",
    "AgentLLMConfig",
    "AgentLLMConfigError",
]

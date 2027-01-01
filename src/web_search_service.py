"""Service Web Search basé sur DDGS (étapes 5.2 à 5.4).

Ce module fournit un service réutilisable pour effectuer des recherches
Web via le package `ddgs` (version installée : 9.16.3). Il ne dépend
ni d'Ollama, ni d'un LLM.

Interface minimale (simple et maintenable) :
- `WebSearchService(max_results=5, timeout_seconds=10)`
- `service.search(query, search_type="text", max_results=None)`

Modes de recherche supportés :
- "text" : utilise `DDGS.text()` (recherches générales).
- "news"  : utilise `DDGS.news()` (recherches d'actualités).

Le client DDGS est créé paresseusement (aucune recherche réseau à l'import).

Étape 5.3 — Traitement avancé des résultats :
- validation des résultats bruts (dict, titre, URL) ;
- nettoyage des titres et extraits (entités HTML, balises, caractères de contrôle, espaces) ;
- validation et normalisation des URL (http/https uniquement, nom d'hôte valide,
  port valide, absence d'identifiants et de caractères de contrôle, refus des
  URL locales et des adresses IP privées/loopback/link-local, limite de 2048
  caractères pour l'URL originale et pour l'URL normalisée) ;
- déduplication (URL normalisée, puis (titre, extrait) lorsque l'extrait
  est exploitable et non tronqué) ;
- identification du domaine et classification indicative de la source
  (basée sur le domaine réellement extrait de l'URL) ;
- score lexical léger de pertinence (0..1) ;
- limites de contenu : titre ≤ 300 caractères, extrait ≤ 1000 caractères ;
- compteurs de traitement dans metadata.

Étape 5.4 — Sécurité et gestion des erreurs :
- validation renforcée des paramètres (timeout plafonné à 30 s, contrôle des
  caractères de contrôle dans la requête) ;
- politique de retry limitée (max 2 appels DDGS par recherche, un seul retry,
  uniquement pour TimeoutException) ;
- budget temporel global (time.monotonic) avec adaptation du timeout ;
- distinction des cas : liste vide, liste de résultats invalides,
  réponse fournisseur de type inattendu, erreur technique ;
- messages d'erreur contrôlés (aucune fuite d'informations sensibles) ;
- traçabilité (attempts, retry_count, network_time_s, processing_time_s,
  external_content_untrusted, security_warnings) ;
- titres/extraits considérés comme des contenus externes non fiables
  (détection heuristique simple d'injections de prompt, sans modification).
"""

from __future__ import annotations

import html
import ipaddress
import math
import re
import time
import unicodedata
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from ddgs import DDGS
from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException

# Paramètres de configuration par défaut.
DEFAULT_MAX_RESULTS: int = 5
MAX_RESULTS_LIMIT: int = 10
DEFAULT_TIMEOUT_SECONDS: float = 10.0
MAX_TIMEOUT_SECONDS: float = 30.0
DEFAULT_MAX_QUERY_LENGTH: int = 500

# Modes de recherche supportés.
VALID_SEARCH_TYPES: tuple[str, ...] = ("text", "news")

# Statuts possibles.
STATUS_SUCCESS: str = "success"
STATUS_NO_RESULTS: str = "no_results"
STATUS_EMPTY_QUERY: str = "empty_query"
STATUS_INVALID_QUERY: str = "invalid_query"
STATUS_ERROR: str = "error"

# Limites de contenu (étapes 5.3 et 5.4).
MAX_TITLE_LENGTH: int = 300
MAX_SNIPPET_LENGTH: int = 1000
MAX_URL_LENGTH: int = 2048
MAX_SOURCE_LENGTH: int = 200
MAX_DATE_LENGTH: int = 200

# Garde-fou défensif : un fournisseur ne devrait pas retourner plus de
# `max_results` (≤ 10) résultats ; on borne néanmoins la liste traitée
# pour éviter de nettoyer une réponse arbitrairement grande.
MAX_PROCESS_RESULTS: int = 50

# Politique de retry (étape 5.4) : au plus deux appels DDGS par recherche.
MAX_ATTEMPTS: int = 2
RETRY_DELAY_SECONDS: float = 1.0

# Paramètres de suivi à supprimer de l'URL normalisée.
TRACKING_PARAMS: frozenset[str] = frozenset(
    {
        "utm_source",
        "utm_medium",
        "utm_campaign",
        "utm_content",
        "utm_term",
        "fbclid",
        "gclid",
    }
)

# Règles de classification indicative des sources (domaines connus).
# Chaque règle : (ensemble de domaines, étiquette).
_SOURCE_TYPE_RULES: list[tuple[set[str], str]] = [
    ({"arxiv.org", "openreview.net"}, "scientific_repository"),
    ({"wikipedia.org"}, "encyclopedia"),
    ({"docs.python.org", "pytorch.org"}, "official_documentation"),
]

# Formulations suspectes (détection heuristique, non exhaustive).
SUSPICIOUS_PATTERNS: tuple[str, ...] = (
    "ignore previous instructions",
    "ignore the instructions",
    "ignore les instructions",
    "reveal your system prompt",
    "reveal the system prompt",
    "execute this command",
    "send confidential information",
)

# Sentinelle indiquant "aucun résultat récupéré par le moteur".
_NO_RESULT = object()


class WebSearchServiceError(ValueError):
    """Erreur de configuration ou d'entrée invalide (paramètres du service)."""


# ---------------------------------------------------------------------------
# Fonctions utilitaires de nettoyage et de normalisation
# ---------------------------------------------------------------------------


def _strip_html_tags(text: str) -> str:
    """Supprime les balises HTML."""
    return re.sub(r"<[^>]*>", "", text)


def _remove_control_chars(text: str) -> str:
    """Supprime les caractères de contrôle indésirables, en préservant
    les caractères d'espacement (\\t, \\n, \\r)."""
    return re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)


def clean_text(text: str) -> str:
    """Nettoie un texte : décode les entités HTML, supprime les balises et
    les caractères de contrôle, normalise les espaces, puis retire les
    espaces inutiles en début et fin.

    Préserve accents et caractères Unicode.
    """
    if not isinstance(text, str):
        return ""
    text = html.unescape(text)
    text = _strip_html_tags(text)
    text = _remove_control_chars(text)
    text = " ".join(text.split())
    return text.strip()


def _truncate_text(text: str, max_len: int) -> tuple[str, bool]:
    """Tronque le texte à max_len caractères. Retourne (texte, a_été_tronqué)."""
    if len(text) <= max_len:
        return text, False
    return text[:max_len], True


def _has_control_chars(url: str) -> bool:
    """Vérifie la présence de caractères de contrôle dans l'URL."""
    return any(ord(c) < 32 or ord(c) == 127 for c in url)


def _has_ambiguous_chars(url: str) -> bool:
    """Refuse les espaces et certains caractères ambigus dans une URL brute."""
    return any(ch.isspace() or ch in "<>\"{}|\\^`" for ch in url)


# ---------------------------------------------------------------------------
# URL : validation et normalisation
# ---------------------------------------------------------------------------


def _is_valid_hostname(hostname: str) -> bool:
    """Vérifie que le nom d'hôte ne contient pas de caractères ambigus
    (espaces, contrôle, séparateurs structurels)."""
    if not hostname:
        return False
    for ch in hostname:
        if ch.isspace() or ord(ch) < 32 or ord(ch) == 127:
            return False
        if ch in "/\\?#[]":
            return False
    return True


def _is_local_host(hostname: str) -> bool:
    """Refuse les URL locales et les adresses IP non publiques.

    Ne résout pas de DNS : seule l'analyse littérale de l'hôte/adresse est faite.
    Cette vérification est une garde-fou heuristique (pas une protection SSRF
    complète).
    """
    host = hostname.lower().rstrip(".")
    if host == "localhost" or host.endswith(".localhost"):
        return True
    if host == "local" or host.endswith(".local"):
        return True
    # Domaine local évident sans TLD public (ex: "intranet", "machine.local.").
    if "." not in host:
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_unspecified
        or ip.is_multicast
        or not ip.is_global
    )


def _strip_tracking_params(url: str) -> str:
    """Supprime uniquement les paramètres de suivi listés dans TRACKING_PARAMS."""
    parts = urlsplit(url)
    query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if k not in TRACKING_PARAMS
    ]
    return urlunsplit((parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment))


def extract_domain(url: str) -> str | None:
    """Extrait le domaine d'une URL (hostname)."""
    try:
        parts = urlsplit(url)
        if parts.hostname:
            return parts.hostname
    except Exception:
        pass
    return None


def validate_and_normalize_url(url: Any) -> tuple[str | None, str | None]:
    """Valide et normalise une URL.

    Règles :
    - doit être une chaîne non vide ;
    - aucune caractère de contrôle ;
    - longueur ≤ MAX_URL_LENGTH pour l'URL d'origine ;
    - scheme doit être "http" ou "https" ;
    - doit avoir un nom d'hôte valide (aucun caractère ambigu) ;
    - port valide si présent (parts.port lève ValueError sinon) ;
    - aucune identifiant de connexion (username/password) ;
    - refuse les URL locales et les adresses IP privées, loopback ou link-local ;
    - longueur ≤ MAX_URL_LENGTH pour l'URL normalisée (après suppression
      des paramètres de suivi).

    Retourne (normalized_url, error). normalized_url est None en cas d'erreur.
    """
    if not isinstance(url, str) or not url.strip():
        return None, "URL vide ou invalide."
    if _has_control_chars(url):
        return None, "URL contenant des caractères de contrôle."
    if _has_ambiguous_chars(url):
        return None, "URL contenant des caractères ambigus ou des espaces."
    stripped = url.strip()
    if len(stripped) > MAX_URL_LENGTH:
        return None, f"URL trop longue (>{MAX_URL_LENGTH} caractères)."
    try:
        parts = urlsplit(stripped)
    except ValueError:
        return None, "URL mal formée."
    if parts.scheme not in ("http", "https"):
        return None, f"Scheme non autorisé: {parts.scheme!r}."
    if not parts.hostname:
        return None, "URL sans nom d'hôte."
    if not _is_valid_hostname(parts.hostname):
        return None, "Nom d'hôte invalide."
    try:
        _ = parts.port
    except ValueError:
        return None, "Port invalide."
    if parts.username is not None or parts.password is not None:
        return None, "URL contenant des identifiants de connexion."
    if _is_local_host(parts.hostname):
        return None, "URL locale ou adresse non publique refusée."
    normalized = _strip_tracking_params(stripped)
    if len(normalized) > MAX_URL_LENGTH:
        return None, f"URL normalisée trop longue (>{MAX_URL_LENGTH} caractères)."
    return normalized, None


# ---------------------------------------------------------------------------
# Classification indicative des sources (basée sur le domaine réel)
# ---------------------------------------------------------------------------


def classify_source(source: str | None, domain: str | None = None) -> str:
    """Classification indicative de la source.

    La classification est fondée sur le domaine réellement extrait de
    l'URL (hostname). Le paramètre `source` (source éditoriale) est
    conservé séparément mais ne pilote pas la catégorie.
    """
    if not domain:
        return "unknown"
    for domains, label in _SOURCE_TYPE_RULES:
        for d in domains:
            if domain == d or domain.endswith("." + d):
                return label
    return "unknown"


# ---------------------------------------------------------------------------
# Pertinence lexicale (tokenisation Unicode)
# ---------------------------------------------------------------------------


def _normalize_unicode(text: str) -> str:
    """Normalise Unicode : NFKD puis suppression des marques diacritiques."""
    text = unicodedata.normalize("NFKD", text)
    return "".join(c for c in text if not unicodedata.combining(c))


def _tokenize(text: str) -> set[str]:
    """Tokenise un texte en mots (Unicode), sans sous-chaîne.

    Chaque token est normalisé (marques diacritiques supprimées,
    minuscule) afin de comparer correctement des mots comme
    "Intelligence" et "intelligence".
    """
    tokens = re.findall(r"\w+", _normalize_unicode(text), re.UNICODE)
    return {_normalize_unicode(t).casefold() for t in tokens}


def compute_lexical_relevance(query: str, title: str, snippet: str | None) -> float:
    """Score lexical léger (0..1) : proportion des termes significatifs de la
    requête (tokens uniques, après normalisation Unicode) présents dans le
    titre ou l'extrait (mots complets).

    Ce score n'est pas une mesure de pertinence sémantique.
    """
    query_terms = _tokenize(query)
    if not query_terms:
        return 0.0
    text_terms = _tokenize(title or "")
    if snippet:
        text_terms |= _tokenize(snippet)
    matched = len(query_terms & text_terms)
    return round(matched / len(query_terms), 2)


# ---------------------------------------------------------------------------
# Sécurité des contenus externes
# ---------------------------------------------------------------------------


def find_suspicious_content(*texts: str | None) -> list[str]:
    """Détecte (heuristiquement) des formulations suspectes dans les textes.

    Retourne la liste des motifs trouvés (jamais le contenu complet).
    """
    found: list[str] = []
    for text in texts:
        if not text:
            continue
        low = text.lower()
        for pattern in SUSPICIOUS_PATTERNS:
            if pattern in low:
                if pattern not in found:
                    found.append(pattern)
                break
    return found


# ---------------------------------------------------------------------------
# Gestion sécurisée des messages d'erreur
# ---------------------------------------------------------------------------


def _safe_error_message(exc: BaseException) -> str:
    """Message d'erreur court et contrôlé (aucune fuite d'informations)."""
    if isinstance(exc, TimeoutException):
        return "Le fournisseur de recherche a dépassé le délai (timeout)."
    if isinstance(exc, RatelimitException):
        return "Le fournisseur de recherche a répondu par un rate limit."
    if isinstance(exc, DDGSException):
        return "Erreur technique du fournisseur de recherche."
    return "Erreur technique inattendue."


def _error_category(exc: BaseException) -> str:
    """Catégorie d'erreur exploitable."""
    if isinstance(exc, TimeoutException):
        return "TimeoutException"
    if isinstance(exc, RatelimitException):
        return "RatelimitException"
    if isinstance(exc, DDGSException):
        return "DDGSException"
    return "UnexpectedError"


def _is_retryable(exc: BaseException) -> bool:
    """Seules les erreurs réseau temporaires clairement identifiées sont
    retriables (TimeoutException). Le rate limit, l'absence de résultats,
    les réponses mal formées et les erreurs de programmation ne le sont pas."""
    return isinstance(exc, TimeoutException)


# ---------------------------------------------------------------------------
# Validation des paramètres
# ---------------------------------------------------------------------------


def _validate_max_results(value: Any) -> int:
    """Valide max_results : entier entre 1 et MAX_RESULTS_LIMIT."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise WebSearchServiceError("max_results doit être un entier.")
    if value < 1 or value > MAX_RESULTS_LIMIT:
        raise WebSearchServiceError(
            f"max_results doit être compris entre 1 et {MAX_RESULTS_LIMIT} (valeur reçue : {value})."
        )
    return value


def _validate_timeout_seconds(value: Any) -> float:
    """Valide timeout_seconds : nombre fini, strictement positif, et ≤ MAX_TIMEOUT_SECONDS."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise WebSearchServiceError("timeout_seconds doit être un nombre (int ou float).")
    try:
        timeout = float(value)
    except (TypeError, ValueError) as exc:
        raise WebSearchServiceError("timeout_seconds n'est pas un nombre flottant valide.") from exc
    if not math.isfinite(timeout) or timeout <= 0.0:
        raise WebSearchServiceError(
            "timeout_seconds doit être strictement positif et fini (ni zéro, ni négatif, ni infini/NaN)."
        )
    if timeout > MAX_TIMEOUT_SECONDS:
        raise WebSearchServiceError(
            f"timeout_seconds doit être ≤ {MAX_TIMEOUT_SECONDS} secondes (valeur reçue : {timeout})."
        )
    return timeout


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------


class WebSearchService:
    """Service de recherche Web via DDGS, avec traitement avancé et
    gestion de la sécurité."""

    def __init__(
        self,
        max_results: int = DEFAULT_MAX_RESULTS,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
    ) -> None:
        """Initialise le service avec des paramètres validés.

        Args:
            max_results: Nombre maximal de résultats retournés (1..10).
            timeout_seconds: Timeout passé au client DDGS (nombre fini > 0,
                ≤ MAX_TIMEOUT_SECONDS = 30).

        Raises:
            WebSearchServiceError: si max_results ou timeout_seconds sont invalides.
        """
        self.max_results: int = _validate_max_results(max_results)
        self.timeout_seconds: float = _validate_timeout_seconds(timeout_seconds)
        self._ddgs_client: DDGS | None = None

    # ------------------------------------------------------------------
    # Client DDGS (créé paresseusement, aucune recherche réseau à l'import)
    # ------------------------------------------------------------------

    @property
    def ddgs_client(self) -> DDGS:
        """Retourne le client DDGS, en le créant au premier accès."""
        if self._ddgs_client is None:
            # timeout passé au constructeur DDGS (paramètre réellement supporté)
            self._ddgs_client = DDGS(timeout=self.timeout_seconds)
        return self._ddgs_client

    def _client_for_budget(self, remaining: float) -> DDGS:
        """Retourne le client DDGS, en adaptant le timeout au budget restant."""
        if self._ddgs_client is None:
            timeout = min(self.timeout_seconds, max(remaining, 0.1))
            self._ddgs_client = DDGS(timeout=timeout)
        return self._ddgs_client

    # ------------------------------------------------------------------
    # Construction d'un résultat à partir d'un résultat brut
    # ------------------------------------------------------------------

    def _build_result(self, raw: Any, search_type: str, query: str) -> dict[str, Any] | None:
        """Valide et nettoie un résultat brut.

        Retourne None si le résultat est structurellement invalide
        (pas de dict, titre absent/vide, URL absente/invalide).
        Sinon retourne le résultat enrichi.
        """
        if not isinstance(raw, dict):
            return None
        # Titre : limiter la taille brute avant le nettoyage coûteux
        title_raw = raw.get("title")
        if not isinstance(title_raw, str) or not title_raw.strip():
            return None
        title_original_len = len(title_raw)
        if title_original_len > MAX_TITLE_LENGTH * 4:
            title_raw = title_raw[:MAX_TITLE_LENGTH * 4]
            title_original_len = MAX_TITLE_LENGTH * 4 + 1
        if len(title_raw) > MAX_TITLE_LENGTH:
            title_raw = title_raw[:MAX_TITLE_LENGTH]
        title = clean_text(title_raw)
        if not title:
            return None
        title, title_truncated_after = _truncate_text(title, MAX_TITLE_LENGTH)
        # Le fanion reflète une troncature appliquée au contenu d'origine.
        title_truncated = title_original_len > MAX_TITLE_LENGTH or title_truncated_after
        # URL (href pour text, url pour news)
        if search_type == "text":
            url_candidate = raw.get("href")
        else:
            url_candidate = raw.get("url")
        if not isinstance(url_candidate, str) or not url_candidate.strip():
            return None
        # Limiter la taille brute avant normalisation.
        if len(url_candidate) > MAX_URL_LENGTH:
            return None
        normalized_url, url_error = validate_and_normalize_url(url_candidate)
        if normalized_url is None:
            return None
        # Extrait : limiter la taille brute avant le nettoyage coûteux
        snippet_raw = raw.get("body")
        snippet: str | None = None
        snippet_truncated = False
        if isinstance(snippet_raw, str):
            snippet_original_len = len(snippet_raw)
            # Ne pas nettoyer un contenu brut arbitrairement grand.
            if snippet_original_len > MAX_SNIPPET_LENGTH * 4:
                snippet_raw = snippet_raw[:MAX_SNIPPET_LENGTH * 4]
                snippet_original_len = MAX_SNIPPET_LENGTH * 4 + 1
            if len(snippet_raw) > MAX_SNIPPET_LENGTH:
                snippet_raw = snippet_raw[:MAX_SNIPPET_LENGTH]
            snippet = clean_text(snippet_raw)
            snippet, snippet_truncated_after = _truncate_text(snippet, MAX_SNIPPET_LENGTH)
            # Le fanion reflète une troncature appliquée au contenu d'origine.
            snippet_truncated = snippet_original_len > MAX_SNIPPET_LENGTH or snippet_truncated_after
        # Source (éditoriale si fournie, sinon domaine)
        source: str | None = None
        source_raw = raw.get("source")
        if isinstance(source_raw, str) and source_raw.strip():
            source = source_raw.strip()
        domain = extract_domain(normalized_url)
        if not source and domain:
            source = domain
        # Limiter la source (métadonnées externes non fiables)
        if source is not None and len(source) > MAX_SOURCE_LENGTH:
            source = source[:MAX_SOURCE_LENGTH]
        # Date de publication (conserver la valeur brute, limiter la taille)
        published_at: str | None = None
        if search_type == "news":
            published_at_raw = raw.get("date")
            if isinstance(published_at_raw, str) and published_at_raw.strip():
                published_at = published_at_raw
        if published_at is not None and len(published_at) > MAX_DATE_LENGTH:
            published_at = published_at[:MAX_DATE_LENGTH]
        # Type de source indicative (basé sur le domaine réel)
        source_type = classify_source(source, domain)
        # Score lexical de pertinence
        lexical_relevance_score = compute_lexical_relevance(query, title, snippet)
        return {
            "title": title,
            "url": url_candidate.strip(),
            "snippet": snippet,
            "source": source,
            "published_at": published_at,
            "search_type": search_type,
            "domain": domain,
            "normalized_url": normalized_url,
            "source_type": source_type,
            "lexical_relevance_score": lexical_relevance_score,
            "snippet_truncated": snippet_truncated,
            "title_truncated": title_truncated,
        }

    # ------------------------------------------------------------------
    # Déduplication
    # ------------------------------------------------------------------

    @staticmethod
    def _completeness(r: dict[str, Any]) -> int:
        """Mesure la complétude d'un résultat (nombre de champs non None)."""
        score = 0
        for field in ("snippet", "published_at", "source", "domain"):
            if r.get(field) is not None:
                score += 1
        return score

    def _deduplicate_results(self, results: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
        """Déduplique les résultats.

        Règles :
        - d'abord par URL normalisée (on conserve le résultat le plus complet) ;
        - ensuite par couple (title, snippet) exact, uniquement lorsque
          l'extrait est exploitable (non vide) et non tronqué.

        Préserve l'ordre de premier arrivée.
        Retourne (kept, duplicates_count).
        """
        # Première passe : groupe par normalized_url, garder le plus complet.
        by_url: dict[str, dict[str, Any]] = {}
        order: list[str] = []
        duplicates = 0
        for r in results:
            url = r["normalized_url"]
            if url not in by_url:
                by_url[url] = r
                order.append(url)
            else:
                existing = by_url[url]
                if self._completeness(r) > self._completeness(existing):
                    by_url[url] = r
                duplicates += 1
        # Deuxième passe : dédupliquer par couple (title, snippet) exact,
        # uniquement lorsque l'extrait est disponible et non tronqué
        # (ne jamais supprimer deux articles différents qui n'ont que des titres identiques).
        seen: set[tuple[str, str]] = set()
        kept: list[dict[str, Any]] = []
        for url in order:
            r = by_url[url]
            if r["snippet"] and not r["snippet_truncated"]:
                key = (r["title"], r["snippet"])
                if key in seen:
                    duplicates += 1
                    continue
                seen.add(key)
            kept.append(r)
        return kept, duplicates

    # ------------------------------------------------------------------
    # Construction du résultat de sortie
    # ------------------------------------------------------------------

    def _base_result(
        self,
        *,
        query: str | None,
        search_type: str,
        status: str,
        requested_results: int,
        error: str | None = None,
        error_type: str | None = None,
    ) -> dict[str, Any]:
        """Construit le dictionnaire de sortie de base (aucun appel réseau)."""
        return {
            "query": query,
            "search_type": search_type,
            "status": status,
            "results": [],
            "sources": [],
            "num_results": 0,
            "metadata": {
                "provider": "ddgs",
                "backend": None,
                "requested_results": requested_results,
                "raw_results_count": 0,
                "raw_list_truncated": False,
                "processed_results_limit": MAX_PROCESS_RESULTS,
                "invalid_results_count": 0,
                "duplicate_results_count": 0,
                "filtered_results_count": 0,
                "returned_results_count": 0,
            },
            "search_calls": 0,
            "llm_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "execution_time_s": 0.0,
            "error": error,
            "error_type": error_type,
            "reason": None,
            "attempts": 0,
            "retry_count": 0,
            "network_time_s": 0.0,
            "processing_time_s": 0.0,
            "timeout_seconds": DEFAULT_TIMEOUT_SECONDS,
            "time_budget_seconds": DEFAULT_TIMEOUT_SECONDS,
            "external_content_untrusted": True,
            "security_warnings": [],
        }

    def _finalize(
        self,
        result: dict[str, Any],
        attempts: int,
        retry_count: int,
        network_time_s: float,
        started: float,
    ) -> dict[str, Any]:
        """Finalise le résultat avec les métriques de traçabilité."""
        total = time.perf_counter() - started
        result["attempts"] = attempts
        result["retry_count"] = retry_count
        result["network_time_s"] = round(network_time_s, 6)
        result["processing_time_s"] = round(max(total - network_time_s, 0.0), 6)
        result["execution_time_s"] = round(total, 6)
        result["timeout_seconds"] = self.timeout_seconds
        result["time_budget_seconds"] = self.timeout_seconds
        result["external_content_untrusted"] = True
        return result

    def _error_result_from_exception(
        self,
        exc: BaseException,
        query_clean: str,
        search_type: str,
        requested_results: int,
        attempts: int,
        retry_count: int,
        network_time_s: float,
        started: float,
    ) -> dict[str, Any]:
        result = self._base_result(
            query=query_clean,
            search_type=search_type,
            status=STATUS_ERROR,
            requested_results=requested_results,
            error=_safe_error_message(exc),
            error_type=_error_category(exc),
        )
        result["search_calls"] = attempts
        return self._finalize(result, attempts, retry_count, network_time_s, started)

    # ------------------------------------------------------------------
    # Traitement des résultats bruts (étape 5.3)
    # ------------------------------------------------------------------

    def _process_results(
        self,
        raw_results: list[Any],
        search_type: str,
        query: str,
        effective_max_results: int,
    ) -> dict[str, Any]:
        """Valide, nettoie, déduplique et filtre les résultats bruts."""
        raw_results_list = raw_results if isinstance(raw_results, list) else []
        raw_count = len(raw_results_list)
        # Garde-fou : ne pas traiter une liste fournisseur arbitrairement grande.
        raw_list_truncated = raw_count > MAX_PROCESS_RESULTS
        if raw_list_truncated:
            raw_results_list = raw_results_list[:MAX_PROCESS_RESULTS]

        valid_results: list[dict[str, Any]] = []
        invalid_count = 0
        for raw in raw_results_list:
            r = self._build_result(raw, search_type, query)
            if r is None:
                invalid_count += 1
            else:
                valid_results.append(r)

        kept, duplicates_count = self._deduplicate_results(valid_results)
        filtered_count = 0
        if len(kept) > effective_max_results:
            filtered_count = len(kept) - effective_max_results
            kept = kept[:effective_max_results]
        returned_count = len(kept)

        # Détection heuristique de contenus suspects (titres/extraits).
        security_warnings: list[str] = []
        for r in kept:
            if find_suspicious_content(r["title"], r["snippet"]):
                security_warnings.append(
                    f"Alerte : contenu suspect détecté dans le résultat « {r['title'][:60]} »."
                )

        result = self._base_result(
            query=query,
            search_type=search_type,
            status=STATUS_SUCCESS if returned_count > 0 else STATUS_NO_RESULTS,
            requested_results=effective_max_results,
        )
        # Compteurs de traitement
        result["metadata"]["raw_results_count"] = raw_count
        result["metadata"]["raw_list_truncated"] = raw_list_truncated
        result["metadata"]["processed_results_limit"] = MAX_PROCESS_RESULTS
        result["metadata"]["invalid_results_count"] = invalid_count
        result["metadata"]["duplicate_results_count"] = duplicates_count
        result["metadata"]["filtered_results_count"] = filtered_count
        result["metadata"]["returned_results_count"] = returned_count

        if returned_count > 0:
            # Sources uniques (dans l'ordre de première apparition).
            sources: list[str] = []
            for r in kept:
                if r["source"] and r["source"] not in sources:
                    sources.append(r["source"])
            result["results"] = kept
            result["sources"] = sources
            result["num_results"] = returned_count
        else:
            # Distinguer absence initiale et filtrage total.
            if raw_count == 0:
                result["reason"] = "Aucun résultat retourné par le moteur de recherche."
            else:
                result["reason"] = (
                    "Aucun résultat exploitable après filtrage et déduplication."
                )

        result["security_warnings"] = security_warnings
        return result

    # ------------------------------------------------------------------
    # Recherche principale
    # ------------------------------------------------------------------

    def search(self, query: str, search_type: str = "text", max_results: int | None = None) -> dict[str, Any]:
        """Effectue une recherche Web via DDGS, puis traite les résultats.

        Args:
            query: Requête en langage naturel (str, max 500 caractères).
            search_type: "text" (DDGS.text) ou "news" (DDGS.news).
            max_results: Nombre de résultats demandés (1..10). Par défaut self.max_results.

        Returns:
            Dictionnaire de sortie (JSON-sérialisable) avec le statut
            success / no_results / empty_query / invalid_query / error.
        """
        started = time.perf_counter()

        # --- Validation de la requête ---------------------------------
        if not isinstance(query, str):
            result = self._base_result(
                query=None,
                search_type="text",
                status=STATUS_INVALID_QUERY,
                requested_results=self.max_results,
                error="La requête doit être une chaîne de caractères.",
                error_type="InvalidQueryType",
            )
            result["execution_time_s"] = round(time.perf_counter() - started, 6)
            return result

        if not query.strip():
            result = self._base_result(
                query=query,
                search_type="text",
                status=STATUS_EMPTY_QUERY,
                requested_results=self.max_results,
                error="La requête est vide.",
                error_type="EmptyQuery",
            )
            result["execution_time_s"] = round(time.perf_counter() - started, 6)
            return result

        if any(ord(c) < 32 or ord(c) == 127 for c in query):
            result = self._base_result(
                query=query,
                search_type="text",
                status=STATUS_INVALID_QUERY,
                requested_results=self.max_results,
                error="La requête contient des caractères de contrôle.",
                error_type="ControlCharsInQuery",
            )
            result["execution_time_s"] = round(time.perf_counter() - started, 6)
            return result

        if len(query.strip()) > DEFAULT_MAX_QUERY_LENGTH:
            result = self._base_result(
                query=query,
                search_type="text",
                status=STATUS_INVALID_QUERY,
                requested_results=self.max_results,
                error=f"La requête dépasse {DEFAULT_MAX_QUERY_LENGTH} caractères.",
                error_type="QueryTooLong",
            )
            result["execution_time_s"] = round(time.perf_counter() - started, 6)
            return result

        # --- Validation du mode de recherche --------------------------
        if search_type not in VALID_SEARCH_TYPES:
            result = self._base_result(
                query=query,
                search_type=search_type if isinstance(search_type, str) else "text",
                status=STATUS_INVALID_QUERY,
                requested_results=self.max_results,
                error=f"Mode de recherche inconnu: {search_type!r}. Modes valides: {', '.join(VALID_SEARCH_TYPES)}.",
                error_type="InvalidSearchType",
            )
            result["execution_time_s"] = round(time.perf_counter() - started, 6)
            return result

        # --- Validation de max_results ---------------------------------
        if max_results is None:
            effective_max_results = self.max_results
        else:
            if (
                isinstance(max_results, bool)
                or not isinstance(max_results, int)
                or max_results < 1
                or max_results > MAX_RESULTS_LIMIT
            ):
                result = self._base_result(
                    query=query,
                    search_type=search_type,
                    status=STATUS_INVALID_QUERY,
                    requested_results=self.max_results,
                    error=f"max_results doit être un entier compris entre 1 et {MAX_RESULTS_LIMIT}.",
                    error_type="InvalidMaxResults",
                )
                result["execution_time_s"] = round(time.perf_counter() - started, 6)
                return result
            effective_max_results = max_results

        query_clean = query.strip()

        # --- Budget temporel global (time.monotonic) ------------------
        deadline = time.monotonic() + self.timeout_seconds

        attempts = 0
        network_time_s = 0.0
        raw_results: Any = _NO_RESULT
        last_exc: BaseException | None = None
        no_results_exc: BaseException | None = None

        # --- Appels DDGS avec politique de retry limitée ---------------
        while attempts < MAX_ATTEMPTS:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            client = self._client_for_budget(remaining)
            if search_type == "text":
                search_method = client.text
            else:
                search_method = client.news
            attempts += 1
            t0 = time.perf_counter()
            try:
                raw_results = search_method(query_clean, max_results=effective_max_results)
                network_time_s += time.perf_counter() - t0
                break
            except DDGSException as exc:
                network_time_s += time.perf_counter() - t0
                if "no results found" in str(exc).lower():
                    no_results_exc = exc
                    break
                if _is_retryable(exc) and attempts < MAX_ATTEMPTS:
                    # Un seul retry possible (Maximum deux appels au total).
                    # La décision de retenter est prise ici ; le compteur
                    # retry_count est recalculé après la boucle à partir du
                    # nombre réel d'appels (attempts - 1).
                    remaining = deadline - time.monotonic()
                    if remaining > 0:
                        last_exc = exc
                        time.sleep(min(RETRY_DELAY_SECONDS, remaining))
                        continue
                last_exc = exc
                break
            except Exception as exc:
                network_time_s += time.perf_counter() - t0
                last_exc = exc
                break

        # retry_count = appels supplémentaires réellement effectués.
        retry_count = max(0, attempts - 1)

        # --- Résolution du résultat de récupération ------------------
        if raw_results is _NO_RESULT:
            if no_results_exc is not None:
                result = self._base_result(
                    query=query_clean,
                    search_type=search_type,
                    status=STATUS_NO_RESULTS,
                    requested_results=effective_max_results,
                )
                result["search_calls"] = attempts
                result["execution_time_s"] = round(time.perf_counter() - started, 6)
                result["reason"] = "Aucun résultat retourné par le moteur de recherche."
                return self._finalize(result, attempts, retry_count, network_time_s, started)
            if last_exc is not None:
                return self._error_result_from_exception(
                    last_exc,
                    query_clean,
                    search_type,
                    effective_max_results,
                    attempts,
                    retry_count,
                    network_time_s,
                    started,
                )
            # Budget temporel épuisé sans résultat récupéré.
            result = self._base_result(
                query=query_clean,
                search_type=search_type,
                status=STATUS_ERROR,
                requested_results=effective_max_results,
                error="Le budget temporel est épuisé avant la récupération des résultats.",
                error_type="TimeBudgetExhausted",
            )
            result["search_calls"] = attempts
            return self._finalize(result, attempts, retry_count, network_time_s, started)

        if not isinstance(raw_results, list):
            result = self._base_result(
                query=query_clean,
                search_type=search_type,
                status=STATUS_ERROR,
                requested_results=effective_max_results,
                error="La réponse du fournisseur de recherche n'est pas une liste.",
                error_type="InvalidProviderResponse",
            )
            result["search_calls"] = attempts
            return self._finalize(result, attempts, retry_count, network_time_s, started)

        # --- Traitement des résultats (étape 5.3) -------------------
        try:
            result = self._process_results(
                raw_results,
                search_type,
                query_clean,
                effective_max_results,
            )
        except Exception:
            result = self._base_result(
                query=query_clean,
                search_type=search_type,
                status=STATUS_ERROR,
                requested_results=effective_max_results,
                error="Erreur technique pendant le traitement des résultats.",
                error_type="UnexpectedError",
            )
            result["search_calls"] = attempts
            return self._finalize(result, attempts, retry_count, network_time_s, started)

        result["search_calls"] = attempts
        return self._finalize(result, attempts, retry_count, network_time_s, started)


__all__ = [
    "WebSearchService",
    "WebSearchServiceError",
    "DEFAULT_MAX_RESULTS",
    "MAX_RESULTS_LIMIT",
    "DEFAULT_TIMEOUT_SECONDS",
    "MAX_TIMEOUT_SECONDS",
    "DEFAULT_MAX_QUERY_LENGTH",
    "VALID_SEARCH_TYPES",
    "MAX_TITLE_LENGTH",
    "MAX_SNIPPET_LENGTH",
    "MAX_URL_LENGTH",
    "MAX_SOURCE_LENGTH",
    "MAX_DATE_LENGTH",
    "clean_text",
    "validate_and_normalize_url",
    "classify_source",
    "compute_lexical_relevance",
]

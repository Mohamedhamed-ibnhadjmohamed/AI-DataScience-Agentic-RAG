"""Sécurité avancée des requêtes SQL pour le service SQLite (étape 4.6).

Défense en profondeur (sans exécuter de SQL réécrit par un parseur) :
1. Validation structurelle sur l'AST produit par SQLGlot (dialecte ``sqlite``) :
   la requête **originale** est ensuite exécutée telle quelle par SQLite.
2. Liste blanche des tables physiques (``domains``, ``algorithms``, ``applications``)
   dans la base ``main``, en distinguant CTE, sous-requêtes et alias.
3. Liste blanche explicite des fonctions SQL (scalar, agrégats et fonctions
   internes utilisées par les opérateurs SQL ``LIKE`` et ``GLOB``).
4. Politique ``set_authorizer()`` SQLite à refus par défaut, appliquée uniquement
   pour l'exécution de requêtes non fiables (après configuration interne).
5. Limites de ressources (moteur SQLite ``setlimit`` et budget de sortie Python).

Important : ces contrôles protègent l'intégrité de la base et les ressources SQL.
Ils ne constituent PAS à eux seuls une protection contre l'injection de prompt
au niveau du LLM (traitée aux étapes suivantes).
"""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Callable, Iterable
from typing import Any

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

# Tables métier physiques autorisées (dans la base principale ``main`` uniquement).
ALLOWED_TABLES: tuple[str, ...] = ("domains", "algorithms", "applications")

# Limites par défaut des ressources.
DEFAULT_MAX_QUERY_LENGTH: int = 10_000  # octets UTF-8
DEFAULT_MAX_VALUE_BYTES: int = 65_536  # 64 Kio par valeur texte/BLOB retournée
DEFAULT_MAX_RESULT_BYTES: int = 1_048_576  # 1 Mio de résultats (JSON) par requête
MAX_AST_NODES: int = 2_000  # borne sur le nombre de nœuds de l'AST

# Plafonds durs non contournables via les paramètres du constructeur.
HARD_MAX_QUERY_LENGTH: int = 100_000
HARD_MAX_VALUE_BYTES: int = 1_048_576  # 1 Mio
HARD_MAX_RESULT_BYTES: int = 16 * 1024 * 1024  # 16 Mio

# Limites moteur SQLite appliquées via Connection.setlimit().
SQLITE_MAX_COMPOUND_SELECT: int = 50  # nb max de termes UNION / INTERSECT / EXCEPT
SQLITE_MAX_FUNCTION_ARGS: int = 64  # nb max d'arguments d'une fonction SQL
SQLITE_MAX_VARIABLES: int = 999  # nb max de paramètres liés (?, :nom, ...)
SQLITE_MAX_EXPR_DEPTH: int = 200  # profondeur max d'une expression SQL
SQLITE_MAX_VDBE_OPS: int = 100_000  # taille max du programme compilé SQLite

# Fonctions SQL autorisées (noms runtime SQLite en minuscules).
# Justification de la liste blanche :
# - Agrégats purs : count, sum, avg, min, max (statistiques sans effet de bord).
# - Texte/nombre purs : lower, upper, length, round, abs, substr, substring,
#   trim, ltrim, rtrim, replace, instr, unicode (bornés par la taille de l'entrée).
# - Gestion de NULL / conditions pures : coalesce, ifnull, nullif, iif, typeof.
# - Opérateurs SQL internes : SQLite invoque 'like' et 'glob' via SQLITE_FUNCTION
#   pour les opérateurs SQL LIKE et GLOB (recherches textuelles paramétrées).
# Sont volontairement EXCLUES : load_extension, readfile/writefile, randomblob/
# zeroblob (allocations massives), hex/char/quote/printf/format (non nécessaires
# ou amplification), sqlite_version/sqlite_source_id/sqlite_compileoption_*
# (métadonnées moteur inutiles), json_* (inutiles pour ce schéma simple), et toute
# fonction table-valued (json_each, pragma_table_info, etc.).
ALLOWED_FUNCTION_NAMES: frozenset[str] = frozenset(
    {
        "count", "sum", "avg", "min", "max",
        "lower", "upper", "length", "round", "abs",
        "substr", "substring", "trim", "ltrim", "rtrim",
        "replace", "instr", "unicode",
        "coalesce", "ifnull", "nullif", "iif", "typeof",
        "like", "glob",
    }
)

# Classes AST SQLGlot correspondant aux appels de fonctions autorisés ci-dessus.
# (SQLGlot normalise IFNULL->Coalesce, SUBSTR->Substring, INSTR->StrPosition,
# TRIM/LTRIM/RTRIM->Trim et représente IIF par exp.If, aussi utilisé en interne
# pour les branches de CASE WHEN, purement conditionnel.)
_ALLOWED_FUNC_AST_TYPES: tuple[type, ...] = (
    exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max,
    exp.Lower, exp.Upper, exp.Length, exp.Round, exp.Abs,
    exp.Substring, exp.Trim, exp.Replace, exp.StrPosition, exp.Unicode,
    exp.Coalesce, exp.Nullif, exp.If, exp.Typeof,
)

# Dans SQLGlot, exp.Func est aussi une base commune de nœuds non fonctionnels :
# AND/OR (exp.Connector), EXISTS (exp.Predicate), CASE, CAST, COLLATE.
_NON_FUNCTION_AST_TYPES: tuple[type, ...] = (
    exp.Connector,
    exp.Predicate,
    exp.Case,
    exp.Cast,
    exp.Collate,
)

# Nœuds AST explicitement interdits où qu'ils apparaissent dans l'arbre.
_FORBIDDEN_AST_NAMES: tuple[str, ...] = (
    "Command", "DML", "DDL", "Pragma", "Attach", "Detach",
    "Transaction", "Commit", "Rollback", "Grant", "Revoke",
    "Execute", "ExecuteImmediate", "Into", "Lock", "TruncateTable",
    "Vacuum", "Analyze", "Reindex",
)
FORBIDDEN_AST_NODES: tuple[type, ...] = tuple(
    cls for name in _FORBIDDEN_AST_NAMES if (cls := getattr(exp, name, None)) is not None
)

# Collations SQLite intégrées sûres (utilisées uniquement si SQLite consulte l'authorizer).
ALLOWED_COLLATIONS: frozenset[str] = frozenset({"binary", "nocase", "rtrim"})

# Le module sqlite3 de Python n'expose pas toujours SQLITE_COLLATION : on ne doit
# jamais accéder directement à sqlite3.SQLITE_COLLATION dans le callback (sinon
# AttributeError attrapée par le filet fail-closed, masquant le motif du refus).
_SQLITE_COLLATION: int | None = getattr(sqlite3, "SQLITE_COLLATION", None)

# Seuls les codes d'action de l'authorizer (et non SQLITE_ERROR, SQLITE_LIMIT_*, ...).
_AUTHORIZER_ACTION_NAMES: frozenset[str] = frozenset(
    {
        "SQLITE_CREATE_INDEX", "SQLITE_CREATE_TABLE", "SQLITE_CREATE_TEMP_INDEX",
        "SQLITE_CREATE_TEMP_TABLE", "SQLITE_CREATE_TEMP_TRIGGER", "SQLITE_CREATE_TEMP_VIEW",
        "SQLITE_CREATE_TRIGGER", "SQLITE_CREATE_VIEW", "SQLITE_CREATE_VTABLE",
        "SQLITE_DELETE", "SQLITE_DROP_INDEX", "SQLITE_DROP_TABLE", "SQLITE_DROP_TEMP_INDEX",
        "SQLITE_DROP_TEMP_TABLE", "SQLITE_DROP_TEMP_TRIGGER", "SQLITE_DROP_TEMP_VIEW",
        "SQLITE_DROP_TRIGGER", "SQLITE_DROP_VIEW", "SQLITE_DROP_VTABLE",
        "SQLITE_INSERT", "SQLITE_PRAGMA", "SQLITE_READ", "SQLITE_SELECT",
        "SQLITE_TRANSACTION", "SQLITE_UPDATE", "SQLITE_ATTACH", "SQLITE_DETACH",
        "SQLITE_ALTER_TABLE", "SQLITE_REINDEX", "SQLITE_ANALYZE",
        "SQLITE_FUNCTION", "SQLITE_SAVEPOINT", "SQLITE_RECURSIVE",
    }
)

_ACTION_NAMES: dict[int, str] = {
    value: name
    for name, value in vars(sqlite3).items()
    if name in _AUTHORIZER_ACTION_NAMES and isinstance(value, int)
}


class SQLValidationError(ValueError):
    """Requête refusée par la validation SQL de sécurité (étape 4.6)."""


def validate_timeout_seconds(value: Any) -> float:
    """Valide un timeout de requête : nombre fini, strictement positif, non booléen."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("timeout_seconds doit être un nombre (int ou float), pas un booléen ou une chaîne.")
    try:
        timeout = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("timeout_seconds n'est pas un nombre flottant valide.") from exc
    if not math.isfinite(timeout) or timeout <= 0.0:
        raise ValueError("timeout_seconds doit être strictement positif et fini (ni nul, ni négatif, ni infini/NaN).")
    return timeout


def validate_bounded_int(value: Any, minimum: int, maximum: int, name: str) -> int:
    """Valide un entier de configuration dans ``[minimum, maximum]`` (bool refusé)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} doit être un entier (bool et flottant interdits).")
    if value < minimum or value > maximum:
        raise ValueError(f"{name} doit être compris entre {minimum} et {maximum} (valeur reçue : {value}).")
    return value


def validate_query(
    query: str,
    *,
    allowed_tables: Iterable[str] = ALLOWED_TABLES,
    max_query_length: int = DEFAULT_MAX_QUERY_LENGTH,
) -> str:
    """Valide structurellement une requête SQL et retourne le texte original (stripped).

    Ne réécrit jamais la requête : SQLite exécutera la chaîne retournée.
    Lève ``SQLValidationError`` en cas de refus.
    """
    if not isinstance(query, str) or not query.strip():
        raise SQLValidationError("La requête SQL est vide.")

    query_bytes_len = len(query.encode("utf-8"))
    if query_bytes_len > max_query_length:
        raise SQLValidationError(
            f"Requête trop longue : {query_bytes_len} octets UTF-8 (maximum autorisé : {max_query_length})."
        )

    normalized = query.strip()

    try:
        parsed = sqlglot.parse(normalized, read="sqlite")
    except SqlglotError as exc:
        # Principe de refus sécurisé : on n'exécute jamais une requête que le parseur
        # de validation n'a pas pu analyser complètement.
        detail = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        raise SQLValidationError(f"Syntaxe SQL invalide ou non analysable : {detail}") from exc
    except RecursionError as exc:
        raise SQLValidationError("Requête trop complexe ou trop profondément imbriquée.") from exc

    # SQLGlot renvoie parfois None (instruction vide après ';') ou exp.Semicolon
    # (séparateur suivi d'un commentaire). On ne tolère qu'une seule vraie instruction.
    statements = [
        node for node in parsed
        if node is not None and not isinstance(node, exp.Semicolon)
    ]
    if len(statements) != 1:
        raise SQLValidationError(
            f"Plusieurs instructions SQL détectées ({len(statements)}) : une seule requête est autorisée."
        )

    stmt = statements[0]
    if not isinstance(stmt, exp.Query):
        raise SQLValidationError(
            f"Instruction non autorisée ({type(stmt).__name__}) : seules les requêtes de lecture "
            "SELECT (avec ou sans WITH, sous-requêtes, jointures) sont autorisées."
        )

    # Parcours complet de l'AST (y compris CTE, sous-requêtes, WHERE, HAVING...).
    node_count = 0
    for node in stmt.walk():
        node_count += 1
        if node_count > MAX_AST_NODES:
            raise SQLValidationError(f"Requête trop complexe (plus de {MAX_AST_NODES} nœuds AST).")
        if isinstance(node, FORBIDDEN_AST_NODES):
            raise SQLValidationError(
                f"Élément SQL interdit détecté dans la requête ({type(node).__name__})."
            )

    _validate_functions(stmt)
    _validate_tables(stmt, {name.lower() for name in allowed_tables})
    return normalized


def _validate_functions(stmt: exp.Expression) -> None:
    """Vérifie que chaque appel de fonction relève de la liste blanche explicite."""
    for func in stmt.find_all(exp.Func):
        if isinstance(func, _NON_FUNCTION_AST_TYPES):
            continue
        if isinstance(func, exp.Anonymous):
            name = (func.name or "").lower()
            if name not in ALLOWED_FUNCTION_NAMES:
                raise SQLValidationError(f"Fonction SQL non autorisée : {func.name!r}.")
        elif type(func) not in _ALLOWED_FUNC_AST_TYPES:
            raise SQLValidationError(
                f"Fonction SQL non autorisée : {type(func).__name__} ({func.sql_name()})."
            )


def _validate_tables(stmt: exp.Expression, allowed_tables_lower: set[str]) -> None:
    """Contrôle les tables physiques en distinguant CTE, sous-requêtes et alias."""
    cte_names = {
        cte.alias_or_name.lower()
        for cte in stmt.find_all(exp.CTE)
        if cte.alias_or_name
    }

    for table in stmt.find_all(exp.Table):
        # Les fonctions table-valued (pragma_table_info(...), json_each(...)) ont un
        # noeud fonction dans table.this et non un simple identifiant : refus total.
        if not isinstance(table.this, exp.Identifier):
            raise SQLValidationError(
                "Fonctions table-valued non autorisées dans FROM/JOIN (seules des tables sont permises)."
            )

        name = table.name.lower()
        db_node = table.args.get("db")
        catalog_node = table.args.get("catalog")

        if catalog_node is not None:
            raise SQLValidationError(f"Qualification de catalogue non autorisée : {catalog_node!r}.")

        if db_node is not None:
            db_name = db_node.name if isinstance(db_node, exp.Identifier) else ""
            if db_name.lower() != "main":
                raise SQLValidationError(
                    f"Base/schéma non autorisé : {db_name or db_node!r} (seule la base 'main' est autorisée)."
                )

        # Référence à une CTE locale (non qualifiée par un schéma) : son corps a déjà
        # été parcouru par la boucle AST ; les tables physiques qu'elle lit sont vérifiées.
        if db_node is None and name in cte_names:
            continue

        if name not in allowed_tables_lower:
            raise SQLValidationError(
                f"Table non autorisée : {table.name!r}. "
                "Tables autorisées : domains, algorithms, applications."
            )


def make_query_authorizer(
    allowed_tables: Iterable[str] = ALLOWED_TABLES,
) -> tuple[Callable[[int, str | None, str | None, str | None, str | None], int], list[str]]:
    """Construit un callback ``set_authorizer`` à refus par défaut pour requête non fiable.

    Retourne ``(callback, refus)`` où ``refus`` accumule les motifs lisibles des
    refus pour permettre à l'appelant de produire une erreur structurée précise.
    Le callback n'émet jamais d'exception vers SQLite (qui les convertirait en
    erreur non maîtrisée) : toute erreur interne vaut refus (``SQLITE_DENY``).
    """
    allowed_set = {name.lower() for name in allowed_tables}
    refusals: list[str] = []

    def _deny(reason: str) -> int:
        refusals.append(reason)
        return sqlite3.SQLITE_DENY

    def _authorizer(
        action: int,
        arg1: str | None,
        arg2: str | None,
        dbname: str | None,
        source: str | None,
    ) -> int:
        try:
            if action == sqlite3.SQLITE_SELECT:
                return sqlite3.SQLITE_OK

            if action == sqlite3.SQLITE_RECURSIVE:
                # Autorisé pour WITH RECURSIVE en lecture (plafonné par timeout et limites).
                return sqlite3.SQLITE_OK

            if action == sqlite3.SQLITE_READ:
                table_name = (arg1 or "").lower()
                # Sur certains chemins d'optimisation COUNT(*), SQLite passe dbname=None
                # pour la base principale 'main'.
                schema = (dbname or "main").lower()
                if table_name in allowed_set and schema == "main":
                    return sqlite3.SQLITE_OK
                return _deny(
                    f"Lecture interdite sur la table {arg1!r} (base {schema}) ; "
                    "seules domains, algorithms, applications dans main sont lisibles."
                )

            if action == sqlite3.SQLITE_FUNCTION:
                # SQLite fournit le nom de la fonction dans arg2 (arg1 vaut None).
                func_name = (arg2 if arg2 is not None else arg1) or ""
                func_key = func_name.lower()
                if func_key in ALLOWED_FUNCTION_NAMES:
                    return sqlite3.SQLITE_OK
                return _deny(f"Fonction SQL refusée par l'authorizer : {func_key!r}.")

            if _SQLITE_COLLATION is not None and action == _SQLITE_COLLATION:
                coll_name = (arg1 or "binary").lower()
                if coll_name in ALLOWED_COLLATIONS:
                    return sqlite3.SQLITE_OK
                return _deny(f"Collation non autorisée : {coll_name!r}.")

            action_label = _ACTION_NAMES.get(action, str(action))
            return _deny(f"Opération SQLite interdite : {action_label} (cible={arg1!r}).")
        except Exception:
            return sqlite3.SQLITE_DENY

    return _authorizer, refusals


# Plancher du plafond moteur SQLITE_LIMIT_SQL_LENGTH : SQLite applique cette limite
# aussi aux instructions DDL (CREATE TABLE...) lues dans sqlite_master lors de la
# compilation du schéma interne. Un plafond moteur trop petit provoquerait une erreur
# "malformed database schema - string or blob too big". La limite applicative
# stricte (max_query_length, ex. 10 000 octets) reste appliquée par validate_query.
SQLITE_MIN_ENGINE_SQL_LENGTH: int = 32_768


def apply_sqlite_limits(conn: sqlite3.Connection, *, max_query_length: int) -> None:
    """Applique les plafonds moteur via ``Connection.setlimit`` (avant ``execute``)."""
    if not hasattr(conn, "setlimit"):
        return
    engine_sql_limit = max(int(max_query_length), SQLITE_MIN_ENGINE_SQL_LENGTH)
    conn.setlimit(sqlite3.SQLITE_LIMIT_SQL_LENGTH, engine_sql_limit)
    conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, HARD_MAX_VALUE_BYTES)
    conn.setlimit(sqlite3.SQLITE_LIMIT_COMPOUND_SELECT, SQLITE_MAX_COMPOUND_SELECT)
    conn.setlimit(sqlite3.SQLITE_LIMIT_FUNCTION_ARG, SQLITE_MAX_FUNCTION_ARGS)
    conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, SQLITE_MAX_VARIABLES)
    conn.setlimit(sqlite3.SQLITE_LIMIT_EXPR_DEPTH, SQLITE_MAX_EXPR_DEPTH)
    conn.setlimit(sqlite3.SQLITE_LIMIT_VDBE_OP, SQLITE_MAX_VDBE_OPS)


def truncate_cell_value(value: Any, max_bytes: int) -> tuple[Any, bool]:
    """Borne une valeur retournée et la rend sérialisable en JSON.

    Retourne ``(valeur, a_ete_tronquee)``. Les chaînes restent de l'UTF-8 valide
    même si la coupure tombe au milieu d'un caractère multi-octets ; les BLOB
    sont convertis en texte (après bornage) pour rester JSON-sérialisables.
    """
    if isinstance(value, str):
        encoded = value.encode("utf-8")
        if len(encoded) > max_bytes:
            return encoded[:max_bytes].decode("utf-8", errors="ignore"), True
        return value, False
    if isinstance(value, (bytes, bytearray)):
        raw = bytes(value)
        truncated = len(raw) > max_bytes
        return raw[:max_bytes].decode("utf-8", errors="replace"), truncated
    if isinstance(value, float) and not math.isfinite(value):
        return None, False
    return value, False


__all__ = [
    "ALLOWED_COLLATIONS",
    "ALLOWED_FUNCTION_NAMES",
    "ALLOWED_TABLES",
    "DEFAULT_MAX_QUERY_LENGTH",
    "DEFAULT_MAX_RESULT_BYTES",
    "DEFAULT_MAX_VALUE_BYTES",
    "HARD_MAX_QUERY_LENGTH",
    "HARD_MAX_RESULT_BYTES",
    "HARD_MAX_VALUE_BYTES",
    "MAX_AST_NODES",
    "SQLValidationError",
    "apply_sqlite_limits",
    "make_query_authorizer",
    "truncate_cell_value",
    "validate_bounded_int",
    "validate_query",
    "validate_timeout_seconds",
]

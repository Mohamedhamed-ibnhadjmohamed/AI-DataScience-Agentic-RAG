"""Service de lecture sécurisé pour la base SQLite IA/Data Science (étapes 4.5 et 4.6).

Ce module fournit une interface simple et en lecture seule vers
``data/sql/ai_knowledge.db``, réutilisable par le futur SQL Tool LangChain,
sans dépendre d'un LLM.

Défense en profondeur (étape 4.6) :
- ouverture URI SQLite ``mode=ro`` + ``uri=True`` (jamais de création de fichier) ;
- ``PRAGMA query_only = ON`` et ``PRAGMA foreign_keys = ON`` sur chaque connexion ;
- validation AST via ``sql_security.validate_query`` (SQLGlot dialecte SQLite) :
  uniquement des SELECT (avec ou sans WITH), liste blanche de tables physiques
  (dans ``main``) et de fonctions pures, une seule instruction, aucun PRAGMA ;
- exécution de la requête **originale** (jamais réécrite par le parseur) via
  ``cursor.execute()`` et paramètres liés (jamais ``executescript()``) ;
- ``set_authorizer()`` SQLite à refus par défaut pour chaque requête non fiable,
  activé après les PRAGMA internes et retiré en ``finally`` ;
- ``Connection.setlimit()`` + limites applicatives : lignes (<= 100), longueur SQL,
  taille par valeur, taille totale des résultats, timeout via progress handler ;
- fermeture systématique des curseurs et des connexions ; extensions SQLite
  jamais activées.

Ces protections visent l'intégrité SQL et les ressources ; la protection contre
l'injection de prompt au niveau du LLM est traitée aux étapes suivantes.
"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

try:  # Import en package (``src.sql_database``) ou direct (``sys.path`` contient ``src``).
    from .sql_security import (
        DEFAULT_MAX_QUERY_LENGTH,
        DEFAULT_MAX_RESULT_BYTES,
        DEFAULT_MAX_VALUE_BYTES,
        HARD_MAX_QUERY_LENGTH,
        HARD_MAX_RESULT_BYTES,
        HARD_MAX_VALUE_BYTES,
        SQLValidationError,
        apply_sqlite_limits,
        make_query_authorizer,
        truncate_cell_value,
        validate_bounded_int,
        validate_query,
        validate_timeout_seconds,
    )
    from .sql_security import ALLOWED_TABLES as ALLOWED_TABLES
except ImportError:  # pragma: no cover - selon le mode d'import du module
    from sql_security import (  # type: ignore[no-redef]
        ALLOWED_TABLES,
        DEFAULT_MAX_QUERY_LENGTH,
        DEFAULT_MAX_RESULT_BYTES,
        DEFAULT_MAX_VALUE_BYTES,
        HARD_MAX_QUERY_LENGTH,
        HARD_MAX_RESULT_BYTES,
        HARD_MAX_VALUE_BYTES,
        SQLValidationError,
        apply_sqlite_limits,
        make_query_authorizer,
        truncate_cell_value,
        validate_bounded_int,
        validate_query,
        validate_timeout_seconds,
    )

# Limites de lignes par défaut et plafond dur absolu.
DEFAULT_ROW_LIMIT: int = 100
MAX_ROW_LIMIT: int = 100

# Timeout par défaut (secondes) contrôlé via set_progress_handler (toujours > 0).
DEFAULT_TIMEOUT_SECONDS: float = 2.0
_PROGRESS_HANDLER_TICK: int = 10_000  # instructions VM SQLite entre deux contrôles

# Marqueurs des refus d'authorizer et des plafonds moteur SQLite.
_AUTHORIZER_ERROR_MARKERS = ("not authorized", "authorization denied", "prohibited")
_RESOURCE_LIMIT_MARKERS = (
    "query string is too large",
    "string or blob too big",
    "too many sql variables",
    "too many arguments on function",
    "too many terms in compound select",
    "expression tree is too large",
    "parser stack overflow",
)
_CORRUPT_DB_MARKERS = ("not a database", "file is encrypted", "database disk image is malformed")


class SQLDatabaseError(RuntimeError):
    """Erreur de configuration ou d'accès à la base (chemin, connexion, mode ro)."""


class QueryRejectedError(ValueError):
    """Requête ou argument refusé avant exécution."""


def get_database_path(db_path: str | Path | None = None) -> Path:
    """Retourne le chemin absolu de la base SQLite.

    Par défaut, résolu relativement à ce module :
    ``<racine_projet>/data/sql/ai_knowledge.db``. Un chemin personnalisé peut
    être fourni (utile pour les tests sur des bases temporaires).
    """
    if db_path is None:
        return Path(__file__).resolve().parent.parent / "data" / "sql" / "ai_knowledge.db"
    return Path(db_path).expanduser().resolve()


def _quote_identifier(identifier: str) -> str:
    """Échappe un identifiant SQLite pour les PRAGMA(table) internes."""
    return '"' + identifier.replace('"', '""') + '"'


def _is_read_only_error(exc: sqlite3.Error) -> bool:
    message = str(exc).lower()
    return any(marker in message for marker in ("attempt to write a readonly database", "readonly", "read-only"))


def _is_authorizer_error(exc: sqlite3.Error) -> bool:
    message = str(exc).lower()
    return any(marker in message for marker in _AUTHORIZER_ERROR_MARKERS)


def _is_resource_limit_error(exc: sqlite3.Error) -> bool:
    message = str(exc).lower()
    return any(marker in message for marker in _RESOURCE_LIMIT_MARKERS)


def _map_sqlite_database_error(
    exc: sqlite3.DatabaseError,
    authorizer_refusals: list[str],
    timeout_seconds: float,
) -> tuple[str, str, str]:
    """Convertit une ``sqlite3.DatabaseError`` en ``(status, error_type, message)``.

    Ordre important : refus authorizer / lecture seule / plafonds ressources
    (rejets de sécurité) distingués des erreurs d'exécution ou de timeout.
    """
    if authorizer_refusals or _is_authorizer_error(exc):
        reason = authorizer_refusals[0] if authorizer_refusals else str(exc)
        return (
            "rejected_query",
            "AuthorizerDenied",
            f"Requête refusée par l'authorizer SQLite : {reason}",
        )
    if _is_read_only_error(exc):
        return (
            "rejected_query",
            "ReadOnlyViolation",
            f"Requête refusée par SQLite (base ouverte en lecture seule) : {exc}",
        )
    if "interrupted" in str(exc).lower():
        return (
            "error",
            "QueryTimeoutError",
            f"Délai maximal d'exécution dépassé ({timeout_seconds:.3f} s). "
            "La requête a été interrompue.",
        )
    if _is_resource_limit_error(exc):
        return (
            "rejected_query",
            "ResourceLimitError",
            f"Limite de ressources SQL dépassée : {exc}",
        )
    if any(marker in str(exc).lower() for marker in _CORRUPT_DB_MARKERS):
        return (
            "error",
            type(exc).__name__,
            f"Base SQLite invalide ou corrompue : {exc}",
        )
    return ("error", type(exc).__name__, f"Erreur SQL SQLite : {exc}")


class SQLDatabase:
    """Service de lecture seule sécurisé sur la base SQLite de connaissances IA."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        default_limit: int = DEFAULT_ROW_LIMIT,
        max_limit: int = MAX_ROW_LIMIT,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        max_query_length: int = DEFAULT_MAX_QUERY_LENGTH,
        max_value_bytes: int = DEFAULT_MAX_VALUE_BYTES,
        max_result_bytes: int = DEFAULT_MAX_RESULT_BYTES,
    ) -> None:
        self.db_path = get_database_path(db_path)
        # max_limit est plafonné par la constante dure MAX_ROW_LIMIT (= 100) :
        # impossible de le dépasser via le constructeur.
        self.max_limit = validate_bounded_int(max_limit, 1, MAX_ROW_LIMIT, "max_limit")
        self.default_limit = validate_bounded_int(default_limit, 1, self.max_limit, "default_limit")
        self.timeout_seconds = validate_timeout_seconds(timeout_seconds)
        self.max_query_length = validate_bounded_int(
            max_query_length, 1, HARD_MAX_QUERY_LENGTH, "max_query_length"
        )
        self.max_value_bytes = validate_bounded_int(
            max_value_bytes, 1, HARD_MAX_VALUE_BYTES, "max_value_bytes"
        )
        self.max_result_bytes = validate_bounded_int(
            max_result_bytes, 1, HARD_MAX_RESULT_BYTES, "max_result_bytes"
        )

    @staticmethod
    def _validate_limit(value: int, max_limit: int, name: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} doit être un entier.")
        if value < 1:
            raise ValueError(f"{name} doit être >= 1.")
        if value > max_limit:
            raise ValueError(f"{name} ne peut pas dépasser {max_limit}.")
        return value

    def _ensure_database_exists(self) -> None:
        """Vérifie que le fichier base existe avant l'ouverture en mode ro."""
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"Base SQLite introuvable : {self.db_path}. "
                "Ce service n'ouvre que des bases existantes (jamais de création automatique)."
            )
        if not self.db_path.is_file():
            raise SQLDatabaseError(f"Le chemin de base n'est pas un fichier : {self.db_path}")

    @contextmanager
    def get_connection(self) -> Iterator[sqlite3.Connection]:
        """Ouvre une connexion SQLite en lecture seule pour l'usage interne (métadonnées).

        Les PRAGMA internes sont configurés ici AVANT tout authorizer de requête
        non fiable (qui n'est activé que dans ``execute_query``), ce qui préserve
        les fonctions internes de récupération du schéma. Les extensions SQLite
        ne sont jamais activées. La connexion est toujours fermée en sortie.
        """
        self._ensure_database_exists()
        db_uri = f"{self.db_path.as_uri()}?mode=ro"
        conn: sqlite3.Connection | None = None
        try:
            conn = sqlite3.connect(db_uri, uri=True, timeout=1.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA query_only = ON")
            conn.execute("PRAGMA foreign_keys = ON")
            query_only = conn.execute("PRAGMA query_only").fetchone()
            if not query_only or int(query_only[0]) != 1:
                raise SQLDatabaseError("Impossible d'activer PRAGMA query_only=ON (lecture seule).")
            yield conn
        except sqlite3.OperationalError as exc:
            lower = str(exc).lower()
            if "unable to open database file" in lower:
                if not self.db_path.exists():
                    raise FileNotFoundError(f"Base SQLite introuvable : {self.db_path}") from exc
                raise PermissionError(
                    f"Impossible d'ouvrir la base en lecture (permissions ou chemin invalide) : {self.db_path}"
                ) from exc
            if any(marker in lower for marker in _CORRUPT_DB_MARKERS):
                raise sqlite3.DatabaseError(
                    f"Base SQLite invalide ou corrompue : {self.db_path}. Détail: {exc}"
                ) from exc
            raise
        finally:
            if conn is not None:
                conn.close()

    def get_tables(self) -> list[str]:
        """Retourne la liste des tables métier autorisées présentes dans la base."""
        with self.get_connection() as conn:
            rows = conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
            existing = {str(row["name"]) for row in rows}
        return [name for name in ALLOWED_TABLES if name in existing]

    def _ensure_allowed_table(self, table_name: str) -> str:
        if not isinstance(table_name, str) or not table_name:
            raise ValueError("Le nom de table doit être une chaîne non vide.")
        if table_name not in ALLOWED_TABLES:
            raise ValueError(
                f"Table non autorisée: {table_name!r}. Tables autorisées: {', '.join(ALLOWED_TABLES)}"
            )
        if table_name not in self.get_tables():
            raise ValueError(f"Table inexistante dans la base: {table_name!r}.")
        return table_name

    def get_table_schema(self, table_name: str) -> dict[str, Any]:
        """Retourne le schéma détaillé d'une table autorisée (PRAGMA SQLite dynamiques)."""
        safe_table = self._ensure_allowed_table(table_name)
        quoted = _quote_identifier(safe_table)

        with self.get_connection() as conn:
            columns_rows = conn.execute(f"PRAGMA table_info({quoted})").fetchall()
            foreign_keys_rows = conn.execute(f"PRAGMA foreign_key_list({quoted})").fetchall()
            index_rows = conn.execute(f"PRAGMA index_list({quoted})").fetchall()

            unique_columns: set[str] = set()
            for idx in index_rows:
                if int(idx["unique"]) != 1:
                    continue
                index_name = str(idx["name"])
                idx_info = conn.execute(f"PRAGMA index_info({_quote_identifier(index_name)})").fetchall()
                if len(idx_info) == 1:
                    unique_columns.add(str(idx_info[0]["name"]))

        columns: list[dict[str, Any]] = []
        primary_keys: list[str] = []
        for row in columns_rows:
            col_name = str(row["name"])
            is_pk = int(row["pk"]) > 0
            if is_pk:
                primary_keys.append(col_name)
            columns.append(
                {
                    "name": col_name,
                    "type": str(row["type"] or ""),
                    "not_null": bool(int(row["notnull"]) == 1),
                    "default_value": row["dflt_value"],
                    "primary_key": is_pk,
                    "primary_key_order": int(row["pk"]),
                    "unique": col_name in unique_columns,
                }
            )

        foreign_keys: list[dict[str, Any]] = []
        for row in foreign_keys_rows:
            foreign_keys.append(
                {
                    "id": int(row["id"]),
                    "seq": int(row["seq"]),
                    "column": str(row["from"]),
                    "referenced_table": str(row["table"]),
                    "referenced_column": str(row["to"]),
                    "on_update": str(row["on_update"]),
                    "on_delete": str(row["on_delete"]),
                    "match": str(row["match"]),
                }
            )

        return {
            "name": safe_table,
            "columns": columns,
            "primary_key": primary_keys,
            "foreign_keys": foreign_keys,
        }

    def get_database_schema(self) -> dict[str, Any]:
        """Retourne le schéma complet de la base, exploitable pour le Text-to-SQL."""
        tables = [self.get_table_schema(name) for name in self.get_tables()]
        relations: list[dict[str, str]] = []
        for table in tables:
            for fk in table["foreign_keys"]:
                relations.append(
                    {
                        "from_table": table["name"],
                        "from_column": fk["column"],
                        "to_table": fk["referenced_table"],
                        "to_column": fk["referenced_column"],
                    }
                )
        return {
            "database_name": self.db_path.name,
            "database": str(self.db_path),
            "tables": tables,
            "relations": relations,
            "allowed_tables": list(ALLOWED_TABLES),
        }

    def get_prompt_context(self) -> dict[str, Any]:
        """Retourne un contexte métier dynamique et compact pour le Text-to-SQL.

        Les valeurs sont extraites de la base réelle (sans hardcode de réponses).
        Elles aident le LLM à utiliser les bonnes colonnes/valeurs existantes.
        """
        context: dict[str, Any] = {
            "database_name": self.db_path.name,
            "table_counts": {},
            "distinct_values": {},
            "join_hints": [
                "algorithms.domain_id -> domains.id",
                "applications.algorithm_id -> algorithms.id",
                "Pour compter les algorithmes par domaine: joindre domains et algorithms sur algorithms.domain_id = domains.id",
                "Pour trouver les applications d'un algorithme: joindre applications et algorithms sur applications.algorithm_id = algorithms.id",
                "Pour trouver les algorithmes d'un secteur: joindre algorithms et applications sur applications.algorithm_id = algorithms.id puis filtrer applications.sector",
            ],
            "value_hints": [
                "Utilise les valeurs exactes présentes dans la base pour les filtres textuels quand elles sont connues.",
                "Pour les comparaisons texte robustes, LOWER(colonne) = LOWER('valeur') est autorisé.",
                "Le secteur médical est stocké comme 'Santé' dans la colonne applications.sector.",
            ],
        }
        stats = self.get_database_statistics()
        context["table_counts"] = stats.get("statistics", {})

        def _distinct(query: str, key: str, limit: int = 50) -> list[Any]:
            res = self.execute_query(query, limit=limit)
            if res.get("status") not in {"success", "no_results"}:
                return []
            values = []
            for row in res.get("rows", []):
                if key in row:
                    values.append(row[key])
            return values

        context["distinct_values"] = {
            "domains.name": _distinct("SELECT name FROM domains ORDER BY name", "name"),
            "algorithms.name": _distinct("SELECT name FROM algorithms ORDER BY name", "name"),
            "algorithms.learning_type": _distinct("SELECT DISTINCT learning_type FROM algorithms ORDER BY learning_type", "learning_type"),
            "applications.sector": _distinct("SELECT DISTINCT sector FROM applications ORDER BY sector", "sector"),
            "algorithms.year_min_max": self.execute_query("SELECT MIN(year) AS min_year, MAX(year) AS max_year FROM algorithms").get("rows", []),
        }
        return context

    def get_database_statistics(self) -> dict[str, Any]:
        """Retourne les comptages réels des tables métier (lecture seule)."""
        stats: dict[str, int] = {}
        with self.get_connection() as conn:
            for table in self.get_tables():
                quoted = _quote_identifier(table)
                row = conn.execute(f"SELECT COUNT(*) AS count FROM {quoted}").fetchone()
                stats[table] = int(row["count"]) if row is not None else 0
        return {"status": "success", "database": str(self.db_path), "statistics": stats}

    @staticmethod
    def _unique_column_names(names: Sequence[str]) -> list[str]:
        """Génère des noms de colonnes uniques et déterministes.

        En cas de doublon (ex. jointures avec colonnes homonymes), un suffixe
        numérique est ajouté (``name_2``, ``name_3``...) sans perdre de données.
        """
        unique: list[str] = []
        used: set[str] = set()
        for raw_name in names:
            base = str(raw_name)
            candidate = base
            if candidate in used:
                suffix = 2
                while f"{base}_{suffix}" in used:
                    suffix += 1
                candidate = f"{base}_{suffix}"
            unique.append(candidate)
            used.add(candidate)
        return unique

    def execute_query(
        self,
        query: str,
        parameters: Sequence[Any] | Mapping[str, Any] | None = None,
        *,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """Exécute une requête SQL de lecture validée et retourne un résultat JSON.

        La chaîne SQL exécutée est la requête originale (jamais une reformulation
        du parseur AST). Les valeurs fournies via ``parameters`` sont liées par
        SQLite et ne sont jamais concaténées dans le texte SQL.
        """
        started = time.perf_counter()
        raw_query = query if isinstance(query, str) else ""
        normalized_query = raw_query.strip()

        def fail(status: str, error: str, error_type: str) -> dict[str, Any]:
            return self._result(
                status=status,
                query=normalized_query,
                error=error,
                error_type=error_type,
                started=started,
            )

        # 1) Validation applicative et AST avant toute ouverture de connexion.
        try:
            effective_limit = (
                self.default_limit
                if limit is None
                else self._validate_limit(limit, self.max_limit, "limit")
            )
            params = self._validate_parameters(parameters)
            validated_sql = validate_query(
                raw_query,
                allowed_tables=ALLOWED_TABLES,
                max_query_length=self.max_query_length,
            )
        except (SQLValidationError, ValueError) as exc:
            return fail("rejected_query", str(exc), type(exc).__name__)

        columns: list[str] = []
        rows: list[dict[str, Any]] = []
        truncated = False
        values_truncated = False
        truncation_reason: str | None = None
        total_bytes = 0
        deadline = 0.0  # initialisé juste avant cursor.execute
        authorizer_refusals: list[str] = []

        def _progress_handler() -> int:
            # Retour non nul => interruption immédiate de la requête par SQLite.
            return 1 if time.perf_counter() > deadline else 0

        try:
            with self.get_connection() as conn:
                # Plafonds moteur et authorizer posés APRÈS les PRAGMA internes.
                apply_sqlite_limits(conn, max_query_length=self.max_query_length)
                conn.set_progress_handler(_progress_handler, _PROGRESS_HANDLER_TICK)
                authorizer_cb, authorizer_refusals = make_query_authorizer(ALLOWED_TABLES)
                conn.set_authorizer(authorizer_cb)
                try:
                    deadline = time.perf_counter() + self.timeout_seconds
                    cursor = conn.cursor()
                    try:
                        cursor.execute(validated_sql, params)
                        if cursor.description is not None:
                            columns = self._unique_column_names(
                                [str(col[0]) for col in cursor.description]
                            )
                            for raw_row in cursor:
                                if len(rows) >= effective_limit:
                                    truncated = True
                                    truncation_reason = "row_limit"
                                    break
                                row_dict: dict[str, Any] = {}
                                for index, col_name in enumerate(columns):
                                    cell_value, was_cut = truncate_cell_value(
                                        raw_row[index], self.max_value_bytes
                                    )
                                    if was_cut:
                                        values_truncated = True
                                    row_dict[col_name] = cell_value

                                row_bytes = len(
                                    json.dumps(row_dict, ensure_ascii=False).encode("utf-8")
                                )
                                if total_bytes + row_bytes > self.max_result_bytes:
                                    truncated = True
                                    truncation_reason = "size_limit"
                                    break
                                total_bytes += row_bytes
                                rows.append(row_dict)
                        else:
                            columns = []
                            rows = []
                    finally:
                        cursor.close()
                finally:
                    conn.set_authorizer(None)
                    conn.set_progress_handler(None, 0)

        except (QueryRejectedError, SQLValidationError, ValueError) as exc:
            return fail("rejected_query", str(exc), type(exc).__name__)
        except FileNotFoundError as exc:
            return fail("error", str(exc), "DatabaseNotFoundError")
        except (PermissionError, SQLDatabaseError) as exc:
            return fail("error", str(exc), type(exc).__name__)
        except sqlite3.DatabaseError as exc:
            status, error_type, message = _map_sqlite_database_error(
                exc, authorizer_refusals, self.timeout_seconds
            )
            return fail(status, message, error_type)
        except sqlite3.Error as exc:
            return fail("error", f"Erreur SQLite : {exc}", type(exc).__name__)
        except OSError as exc:
            return fail("error", f"Erreur système lors de l'accès à la base : {exc}", type(exc).__name__)

        num_results = len(rows)
        # Une troncature de taille peut laisser 0 ligne conservée : ce n'est pas "no_results".
        any_truncated = truncated or values_truncated
        status = "success" if (num_results > 0 or any_truncated) else "no_results"

        result = self._result(
            status=status,
            query=normalized_query,
            columns=columns,
            rows=rows,
            num_results=num_results,
            truncated=any_truncated,
            started=started,
        )
        result["values_truncated"] = values_truncated

        messages: list[str] = []
        if truncation_reason == "row_limit":
            messages.append(
                f"Résultats tronqués à {effective_limit} ligne(s) (limite de sécurité). "
                "Affinez la requête ou utilisez LIMIT/OFFSET."
            )
        elif truncation_reason == "size_limit":
            messages.append(
                f"Résultats tronqués à {num_results} ligne(s) pour respecter la taille totale "
                f"maximale ({self.max_result_bytes} octets)."
            )
        if values_truncated:
            messages.append(
                f"Certaines valeurs ont été tronquées à {self.max_value_bytes} octets maximum."
            )
        if status == "no_results" and not messages:
            messages.append("Requête valide, aucun résultat retourné.")
        if messages:
            result["message"] = " ".join(messages)
        if truncation_reason is not None:
            result["truncation_reason"] = truncation_reason
        elif values_truncated:
            result["truncation_reason"] = "value_size"

        return result

    @staticmethod
    def _validate_parameters(parameters: Sequence[Any] | Mapping[str, Any] | None) -> Any:
        if parameters is None:
            return ()
        if isinstance(parameters, Mapping):
            return parameters
        if isinstance(parameters, Sequence) and not isinstance(parameters, (str, bytes, bytearray)):
            return parameters
        raise ValueError(
            "parameters doit être une séquence (liste ou tuple) ou un dictionnaire de paramètres liés, "
            "pas une chaîne de caractères ni un autre type."
        )

    @staticmethod
    def _result(
        *,
        status: str,
        query: str,
        columns: list[str] | None = None,
        rows: list[dict[str, Any]] | None = None,
        num_results: int = 0,
        truncated: bool = False,
        error: str | None = None,
        error_type: str | None = None,
        started: float,
    ) -> dict[str, Any]:
        """Construit un résultat structuré et JSON-sérialisable."""
        return {
            "status": status,
            "query": query,
            "columns": columns if columns is not None else [],
            "rows": rows if rows is not None else [],
            "num_results": num_results,
            "truncated": truncated,
            "execution_time_s": round(time.perf_counter() - started, 6),
            "error": error,
            "error_type": error_type,
        }


def format_schema_for_prompt(schema: dict[str, Any], context: dict[str, Any] | None = None) -> str:
    """Formate un schéma (issu de get_database_schema) en texte lisible pour un prompt.

    Important : n'expose jamais le chemin absolu de la base ; seul le nom
    logique est transmis au LLM.
    """
    raw_database = schema.get("database_name") or schema.get("database") or ""
    database_name = Path(str(raw_database)).name if str(raw_database) else ""
    lines: list[str] = [f"Base SQLite : {database_name}", "Tables :"]
    for table in schema.get("tables", []):
        lines.append(f"- {table['name']}")
        for col in table.get("columns", []):
            flags: list[str] = []
            if col.get("primary_key"):
                flags.append("PK")
            if col.get("not_null"):
                flags.append("NOT NULL")
            col_type = col.get("type") or ""
            suffix = f" ({', '.join(flags)})" if flags else ""
            lines.append(f"    - {col['name']} {col_type}{suffix}".rstrip())
        for fk in table.get("foreign_keys", []):
            lines.append(
                f"    - FK: {fk['column']} -> {fk['referenced_table']}({fk['referenced_column']})"
            )
    if schema.get("relations"):
        lines.append("Relations :")
        for rel in schema["relations"]:
            lines.append(
                f"- {rel['from_table']}.{rel['from_column']} -> {rel['to_table']}.{rel['to_column']}"
            )

    if context:
        counts = context.get("table_counts") or {}
        if counts:
            lines.append("Comptages réels (indicatifs, à vérifier par SQL si la question le demande) :")
            for table_name, count in counts.items():
                lines.append(f"- {table_name}: {count}")

        hints = context.get("join_hints") or []
        if hints:
            lines.append("Indications de jointure :")
            for hint in hints:
                lines.append(f"- {hint}")

        distinct_values = context.get("distinct_values") or {}
        if distinct_values:
            lines.append("Valeurs réelles utiles (extraites de la base) :")
            for key, values in distinct_values.items():
                if isinstance(values, list):
                    rendered = ", ".join(str(v) for v in values[:30])
                else:
                    rendered = str(values)
                lines.append(f"- {key}: {rendered}")

        value_hints = context.get("value_hints") or []
        if value_hints:
            lines.append("Règles métier pour les filtres :")
            for hint in value_hints:
                lines.append(f"- {hint}")
    return "\n".join(lines)


__all__ = [
    "ALLOWED_TABLES",
    "DEFAULT_MAX_QUERY_LENGTH",
    "DEFAULT_MAX_RESULT_BYTES",
    "DEFAULT_MAX_VALUE_BYTES",
    "DEFAULT_ROW_LIMIT",
    "DEFAULT_TIMEOUT_SECONDS",
    "MAX_ROW_LIMIT",
    "QueryRejectedError",
    "SQLDatabase",
    "SQLDatabaseError",
    "format_schema_for_prompt",
    "get_database_path",
]

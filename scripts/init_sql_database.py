#!/usr/bin/env python3
"""Initialisation et vérification de la base SQLite persistante (étape 4.4).

Ce script crée ou ouvre non destructivement ``data/sql/ai_knowledge.db``,
applique ``schema.sql`` et ``seed.sql`` (sans jamais modifier ces fichiers),
puis contrôle l'intégrité, les clés étrangères et la conformité exacte des
données par rapport à une base de référence temporaire construite à partir de
``schema.sql`` et ``seed.sql``.

Il utilise exclusivement la bibliothèque standard Python (module ``sqlite3``
pour tout ce qui touche à SQLite) et fonctionne sur Windows, Linux et macOS.
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
import tempfile
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

# Tables métier attendues, listées dans un ordre déterministe.
BUSINESS_TABLES: tuple[str, ...] = ("domains", "algorithms", "applications")

# Clés étrangères attendues : (table, colonne source, table cible, colonne cible).
EXPECTED_FOREIGN_KEYS: tuple[tuple[str, str, str, str], ...] = (
    ("algorithms", "domain_id", "domains", "id"),
    ("applications", "algorithm_id", "algorithms", "id"),
)


class DatabaseInitializationError(RuntimeError):
    """Erreur survenue lors de la création ou de l'alimentation SQL."""


class DatabaseValidationError(DatabaseInitializationError):
    """Erreur de validation : intégrité, clés étrangères ou contenu divergent."""


def get_project_root() -> Path:
    """Détermine la racine du projet à partir de l'emplacement du script.

    Le script se trouvant dans ``<racine>/scripts/init_sql_database.py``, la
    racine est le parent du dossier ``scripts``. Aucun chemin absolu propre à un
    système d'exploitation ni dépendance au répertoire courant n'est utilisé.
    """
    return Path(__file__).resolve().parent.parent


def read_sql_file(sql_path: Path) -> str:
    """Vérifie l'existence d'un fichier SQL et le lit avec l'encodage UTF-8.

    Lève :
        FileNotFoundError: si le fichier SQL est absent.
        PermissionError: si le fichier ne peut pas être lu (droits d'accès).
        DatabaseInitializationError: si le contenu est vide ou non UTF-8.
    """
    if not sql_path.is_file():
        raise FileNotFoundError(f"Fichier SQL introuvable : {sql_path}")

    try:
        sql_text = sql_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise DatabaseInitializationError(
            f"Fichier SQL invalide (encodage UTF-8 requis) : {sql_path} ({exc})"
        ) from exc

    if not sql_text.strip():
        raise DatabaseInitializationError(f"Le fichier SQL est vide : {sql_path}")

    return sql_text


def get_database_statistics(conn: sqlite3.Connection) -> dict[str, int]:
    """Calcule les nombres réels d'enregistrements des trois tables métier."""
    statistics: dict[str, int] = {}
    for table in BUSINESS_TABLES:
        row = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
        statistics[table] = int(row[0])
    return statistics


def _fetch_table_rows(
    conn: sqlite3.Connection, table: str
) -> list[tuple[Any, ...]]:
    """Lit toutes les lignes d'une table métier, triées par clé primaire ``id``."""
    cursor = conn.execute(f"SELECT * FROM {table} ORDER BY id")
    return [tuple(row) for row in cursor.fetchall()]


def _read_all_data(
    conn: sqlite3.Connection,
) -> dict[str, list[tuple[Any, ...]]]:
    """Retourne le contenu complet des trois tables métier."""
    return {table: _fetch_table_rows(conn, table) for table in BUSINESS_TABLES}


def _rollback_if_needed(conn: sqlite3.Connection) -> bool:
    """Effectue un rollback uniquement si une transaction est active.

    Retourne ``True`` si un rollback a réellement été exécuté, ``False`` sinon.
    Ne masque pas une éventuelle erreur de rollback en cours de traitement d'une
    exception initiale (appelé dans les blocs ``except`` protégés le cas échéant).
    """
    if conn.in_transaction:
        conn.rollback()
        return True
    return False


def _apply_sql_scripts(
    conn: sqlite3.Connection, schema_sql: str, seed_sql: str
) -> None:
    """Active les clés étrangères puis exécute ``schema.sql`` et ``seed.sql``.

    Point important sur les transactions :
    ``sqlite3.Connection.executescript`` valide implicitement toute transaction
    en attente avant d'exécuter le script. Il ne faut donc PAS supposer qu'un
    ``BEGIN`` externe englobe atomiquement ``executescript``. Ici, ``seed.sql``
    possède son propre ``BEGIN TRANSACTION ... COMMIT``. Si une erreur survient
    avant son ``COMMIT``, la transaction reste ouverte : on l'annule alors
    explicitement via ``rollback`` afin de ne conserver aucun INSERT partiel.
    """
    conn.execute("PRAGMA foreign_keys = ON")

    try:
        try:
            conn.executescript(schema_sql)
        except sqlite3.Error as exc:
            raise DatabaseInitializationError(
                f"Échec de l'exécution de schema.sql : {exc}"
            ) from exc

        try:
            conn.executescript(seed_sql)
        except sqlite3.Error as exc:
            try:
                rolled_back = _rollback_if_needed(conn)
            except sqlite3.Error:
                rolled_back = False
            detail = (
                "Transaction en cours annulée (rollback effectué)."
                if rolled_back
                else "Aucune transaction active à annuler (ou déjà annulée par SQLite)."
            )
            raise DatabaseInitializationError(
                f"Échec de l'exécution de seed.sql : {exc} {detail}"
            ) from exc

        # Filet de sécurité si un script laissait une transaction ouverte sans erreur.
        if conn.in_transaction:
            conn.commit()
    except Exception:
        try:
            _rollback_if_needed(conn)
        except sqlite3.Error:
            pass
        raise


def validate_database(
    conn: sqlite3.Connection,
    reference_data: dict[str, list[tuple[Any, ...]]] | None = None,
) -> dict[str, Any]:
    """Vérifie l'intégrité, les clés étrangères et (optionnellement) le contenu.

    Contrôles réalisés (toute anomalie lève ``DatabaseValidationError``) :
    1. ``PRAGMA foreign_keys`` actif sur la connexion.
    2. Présence des trois tables métier (``domains``, ``algorithms``, ``applications``).
    3. Présence des clés étrangères attendues dans la définition du schéma.
    4. ``PRAGMA integrity_check`` retourne exactement ``ok``.
    5. ``PRAGMA foreign_key_check`` ne retourne aucune violation.
    6. Si ``reference_data`` est fourni : comparaison intégrale (ligne par ligne,
       triée par ``id``) des trois tables avec les données de référence.

    Cette fonction est strictement en lecture seule sur les données métier :
    elle ne corrige, ne supprime et n'écrase jamais une donnée divergente.
    """
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        fk_pragma = conn.execute("PRAGMA foreign_keys").fetchone()
        if not fk_pragma or int(fk_pragma[0]) != 1:
            raise DatabaseValidationError(
                "PRAGMA foreign_keys n'est pas activé sur la connexion SQLite."
            )

        existing_tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        missing_tables = [t for t in BUSINESS_TABLES if t not in existing_tables]
        if missing_tables:
            raise DatabaseValidationError(
                f"Tables métier absentes de la base : {', '.join(missing_tables)}"
            )

        # PRAGMA foreign_key_list renvoie : id, seq, table, from, to, on_update, on_delete, match.
        for table, from_col, ref_table, to_col in EXPECTED_FOREIGN_KEYS:
            fk_list = conn.execute(f"PRAGMA foreign_key_list({table})").fetchall()
            found = any(
                fk[2] == ref_table and fk[3] == from_col and fk[4] == to_col
                for fk in fk_list
            )
            if not found:
                raise DatabaseValidationError(
                    f"Clé étrangère attendue absente dans le schéma : "
                    f"{table}.{from_col} -> {ref_table}.{to_col}"
                )

        integrity_rows = conn.execute("PRAGMA integrity_check").fetchall()
        if not (len(integrity_rows) == 1 and integrity_rows[0][0] == "ok"):
            details = "; ".join(str(r[0]) for r in integrity_rows[:10])
            raise DatabaseValidationError(
                f"Échec de PRAGMA integrity_check : {details or 'résultat vide'}"
            )

        fk_violations = conn.execute("PRAGMA foreign_key_check").fetchall()
        if fk_violations:
            raise DatabaseValidationError(
                f"Violations de clés étrangères détectées ({len(fk_violations)}) : "
                f"{fk_violations[:5]}"
            )

        statistics = get_database_statistics(conn)

        content_matches = True
        if reference_data is not None:
            divergences: list[str] = []
            for table in BUSINESS_TABLES:
                actual_rows = _fetch_table_rows(conn, table)
                expected_rows = reference_data[table]
                if actual_rows != expected_rows:
                    divergences.append(
                        f"{table} (référence : {len(expected_rows)} ligne(s), "
                        f"base : {len(actual_rows)} ligne(s) ou valeurs différentes)"
                    )
            if divergences:
                content_matches = False
                raise DatabaseValidationError(
                    "Divergence du contenu par rapport à la base de référence "
                    f"(schema.sql + seed.sql) : {'; '.join(divergences)}. "
                    "Les données existantes divergentes ne sont ni corrigées "
                    "de force ni supprimées."
                )
    except sqlite3.Error as exc:
        raise DatabaseValidationError(
            "Erreur SQLite pendant la validation (base illisible ou corrompue ?) : "
            f"{type(exc).__name__}: {exc}"
        ) from exc

    return {
        "foreign_keys_enabled": True,
        "business_tables_present": list(BUSINESS_TABLES),
        "expected_foreign_keys_present": True,
        "integrity_check": "ok",
        "foreign_key_violations": 0,
        "content_matches_reference": content_matches,
        "statistics": statistics,
    }


def _build_reference_data(
    schema_sql: str, seed_sql: str, temp_dir: Path
) -> dict[str, list[tuple[Any, ...]]]:
    """Crée une base de référence temporaire et en extrait le contenu métier.

    Cette étape valide également la syntaxe SQL et l'exécution de ``seed.sql``
    avant toute ouverture en écriture d'une base existante.
    """
    ref_path = temp_dir / "reference.db"
    with closing(sqlite3.connect(ref_path, timeout=30.0)) as conn:
        _apply_sql_scripts(conn, schema_sql, seed_sql)
        validate_database(conn, reference_data=None)
        return _read_all_data(conn)


def _create_new_database(
    db_path: Path,
    schema_sql: str,
    seed_sql: str,
    reference_data: dict[str, list[tuple[Any, ...]]],
) -> None:
    """Construit une nouvelle base dans un fichier temporaire puis la publie.

    Le fichier temporaire est créé dans le répertoire cible (même volume) afin
    de pouvoir publier la base validée par un lien atomique (``os.link``).
    ``os.link`` échoue avec ``FileExistsError`` si ``db_path`` existe déjà :
    une base existante ne peut donc jamais être écrasée par cette publication.
    """
    fd, tmp_name = tempfile.mkstemp(
        dir=db_path.parent, prefix=".ai_knowledge_build_", suffix=".tmp"
    )
    os.close(fd)  # sqlite3 rouvrira ce chemin normalement (compatible Windows).
    tmp_path = Path(tmp_name)

    try:
        with closing(sqlite3.connect(tmp_path, timeout=30.0)) as conn:
            _apply_sql_scripts(conn, schema_sql, seed_sql)
            validate_database(conn, reference_data)
        # La connexion est fermée et les transactions validées : le fichier est complet.

        try:
            os.link(tmp_path, db_path)
        except FileExistsError as exc:
            raise DatabaseInitializationError(
                f"Publication refusée : la base cible existe déjà ({db_path}). "
                "Aucun écrasement effectué."
            ) from exc
        except OSError as exc:
            raise DatabaseInitializationError(
                f"Impossible de publier la base temporaire vers {db_path} : {exc}"
            ) from exc
    finally:
        # Nettoyage exclusif des fichiers temporaires de construction (jamais db_path).
        for candidate in (
            tmp_path,
            Path(f"{tmp_path}-journal"),
            Path(f"{tmp_path}-wal"),
            Path(f"{tmp_path}-shm"),
        ):
            try:
                candidate.unlink(missing_ok=True)
            except OSError:
                pass


def _initialize_existing_database(
    db_path: Path,
    schema_sql: str,
    seed_sql: str,
    reference_data: dict[str, list[tuple[Any, ...]]],
) -> None:
    """Ouvre et complète non destructivement une base existante, puis la valide.

    - Ouverture en mode ``rw`` (URI) : ne crée jamais un fichier s'il disparaît.
    - ``integrity_check`` exécuté avant toute écriture pour refuser une base corrompue.
    - ``schema.sql`` (CREATE IF NOT EXISTS) et ``seed.sql`` (ON CONFLICT DO NOTHING)
      ne suppriment ni ne mettent à jour les lignes préexistantes.
    - Comparaison finale avec la référence : toute divergence provoque une erreur
      explicite sans toucher aux lignes divergentes.
    """
    try:
        with closing(
            sqlite3.connect(f"{db_path.as_uri()}?mode=rw", uri=True, timeout=30.0)
        ) as conn:
            conn.execute("PRAGMA foreign_keys = ON")
            integrity_rows = conn.execute("PRAGMA integrity_check").fetchall()
            if not (len(integrity_rows) == 1 and integrity_rows[0][0] == "ok"):
                raise DatabaseValidationError(
                    f"La base existante est corrompue (integrity_check : {integrity_rows[:5]})."
                )
            _apply_sql_scripts(conn, schema_sql, seed_sql)
            validate_database(conn, reference_data)
    except DatabaseInitializationError as exc:
        raise type(exc)(
            f"{exc} Base existante conservée (aucune suppression ni écrasement) : {db_path}"
        ) from exc
    except sqlite3.Error as exc:
        raise DatabaseValidationError(
            f"La base existante n'a pas pu être ouverte ou lue (invalide ou corrompue ?) : "
            f"{type(exc).__name__}: {exc}. Base existante conservée : {db_path}"
        ) from exc


def initialize_database(
    db_path: Path,
    schema_path: Path,
    seed_path: Path,
) -> dict[str, Any]:
    """Crée ou ouvre non destructivement la base SQLite, l'alimente et la vérifie.

    Stratégie retenue :
    1. Vérification et lecture UTF-8 de ``schema.sql`` et ``seed.sql`` avant
       toute opération sur la base cible.
    2. Construction d'une base de référence temporaire (``tempfile``) à partir de
       ces scripts : un SQL invalide échoue ici, sans toucher à la base cible.
    3. Création du répertoire de destination si nécessaire.
    4. Si la base cible n'existe pas : construction et validation complète dans
       un fichier temporaire local, puis publication atomique sans écrasement.
       Si la base existe : ouverture non destructive, scripts appliqués avec
       rollback en cas d'erreur, sans jamais supprimer ni réinitialiser le fichier.
    5. Validation finale sur la base à son emplacement définitif (réouverte après
       fermeture de la connexion d'écriture) et calcul de sa taille réelle.
    """
    db_path = db_path.expanduser().resolve()
    schema_path = schema_path.expanduser().resolve()
    seed_path = seed_path.expanduser().resolve()

    schema_sql = read_sql_file(schema_path)
    seed_sql = read_sql_file(seed_path)

    with tempfile.TemporaryDirectory(prefix="ai_knowledge_ref_") as ref_tmp:
        reference_data = _build_reference_data(schema_sql, seed_sql, Path(ref_tmp))

        db_path.parent.mkdir(parents=True, exist_ok=True)

        created = False
        if not db_path.exists():
            _create_new_database(db_path, schema_sql, seed_sql, reference_data)
            created = True
        else:
            _initialize_existing_database(
                db_path, schema_sql, seed_sql, reference_data
            )

    # Vérification finale sur le fichier publié, après fermeture puis réouverture.
    with closing(sqlite3.connect(db_path, timeout=30.0)) as conn:
        conn.execute("PRAGMA foreign_keys = ON")
        final_validation = validate_database(conn, reference_data)

    size_bytes = db_path.stat().st_size
    if size_bytes <= 0:
        raise DatabaseValidationError(
            f"La base SQLite générée a une taille nulle (0 octet) : {db_path}"
        )

    return {
        "db_path": db_path,
        "size_bytes": size_bytes,
        "created": created,
        "statistics": final_validation["statistics"],
        "validation": final_validation,
    }


def _format_summary(result: dict[str, Any]) -> str:
    """Formate le résumé lisible affiché à l'utilisateur en cas de succès."""
    stats = result["statistics"]
    validation = result["validation"]
    action = (
        "base créée et initialisée"
        if result["created"]
        else "base existante vérifiée et complétée sans écrasement"
    )
    lines = [
        "=" * 66,
        "Initialisation de la base SQLite persistante (étape 4.4)",
        "=" * 66,
        f"Statut final                 : SUCCÈS ({action})",
        f"Chemin de la base            : {result['db_path']}",
        f"Taille réelle (octets)       : {result['size_bytes']}",
        "-" * 66,
        "Nombre réel d'enregistrements :",
        f"  - Domaines (domains)         : {stats['domains']}",
        f"  - Algorithmes (algorithms)   : {stats['algorithms']}",
        f"  - Applications (applications): {stats['applications']}",
        "-" * 66,
        "Résultats des contrôles :",
        "  - PRAGMA foreign_keys = ON    : activé (1)",
        f"  - Tables métier présentes     : {', '.join(validation['business_tables_present'])}",
        "  - Clés étrangères du schéma   : conformes aux clés attendues",
        f"  - PRAGMA integrity_check      : {validation['integrity_check']}",
        f"  - PRAGMA foreign_key_check    : {validation['foreign_key_violations']} violation(s) (OK)",
        "  - Comparaison base référence  : contenu strictement identique",
        "=" * 66,
    ]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Point d'entrée du script. Retourne 0 en cas de succès, 1 en cas d'échec.

    Les options facultatives permettent notamment de tester le script sur des
    fichiers et bases temporaires sans jamais toucher aux vrais fichiers du projet.
    Par défaut (sans argument), les chemins sont déduits de ``get_project_root()``.
    """
    sql_dir = get_project_root() / "data" / "sql"

    parser = argparse.ArgumentParser(
        description=(
            "Crée (ou ouvre non destructivement), alimente et vérifie la base "
            "SQLite persistante data/sql/ai_knowledge.db."
        )
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=sql_dir / "ai_knowledge.db",
        help="Chemin de la base SQLite cible (défaut : <racine>/data/sql/ai_knowledge.db).",
    )
    parser.add_argument(
        "--schema-path",
        type=Path,
        default=sql_dir / "schema.sql",
        help="Chemin du fichier schema.sql (défaut : <racine>/data/sql/schema.sql).",
    )
    parser.add_argument(
        "--seed-path",
        type=Path,
        default=sql_dir / "seed.sql",
        help="Chemin du fichier seed.sql (défaut : <racine>/data/sql/seed.sql).",
    )
    args = parser.parse_args(argv)

    try:
        result = initialize_database(args.db_path, args.schema_path, args.seed_path)
    except FileNotFoundError as exc:
        print(f"ERREUR [fichier SQL absent] : {exc}", file=sys.stderr)
        return 1
    except PermissionError as exc:
        print(f"ERREUR [permission refusée] : {exc}", file=sys.stderr)
        return 1
    except DatabaseValidationError as exc:
        print(f"ERREUR [validation / intégrité] : {exc}", file=sys.stderr)
        return 1
    except DatabaseInitializationError as exc:
        print(f"ERREUR [initialisation SQL] : {exc}", file=sys.stderr)
        return 1
    except sqlite3.Error as exc:
        print(
            f"ERREUR [connexion / moteur SQLite] : {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1
    except OSError as exc:
        print(
            f"ERREUR [système de fichiers] : {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return 1

    print(_format_summary(result))
    return 0


if __name__ == "__main__":
    sys.exit(main())

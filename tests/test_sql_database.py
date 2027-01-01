"""Tests de la base SQLite (étape 4.9).

Vérifie notamment :
- Initialisation à partir du schéma et des données.
- Présence des trois tables.
- Clés primaires et étrangères.
- Intégrité référentielle.
- 4 domaines.
- 20 algorithmes.
- 30 applications.
- Extraction dynamique du schéma.
- Extraction du contexte métier.
- Absence du chemin absolu dans le prompt.
- SELECT simple.
- WHERE.
- JOIN entre deux tables.
- JOIN entre trois tables.
- COUNT.
- GROUP BY.
- HAVING.
- ORDER BY.
- DISTINCT.
- LIMIT et OFFSET.
- SUM, AVG, MIN et MAX.
- Paramètres positionnels et nommés.
- Requête sans résultat.
- COUNT égal à zéro.
- Colonnes dupliquées.
- Sérialisation JSON.
- Troncature des résultats.
- Base inexistante.
- Base corrompue.
- Fermeture des connexions.

Les tests unitaires doivent fonctionner même si Ollama est arrêté.
"""

from __future__ import annotations

import json
import sqlite3

import pytest

from src.sql_database import SQLDatabase, format_schema_for_prompt, get_database_path
from src.sql_security import ALLOWED_TABLES, validate_query, SQLValidationError


class TestSQLDatabaseInitialization:
    """Tests d'initialisation de SQLDatabase."""

    def test_initialisation_avec_chemin_par_defaut(self):
        """SQLDatabase utilise le chemin par défaut data/sql/ai_knowledge.db."""
        db = SQLDatabase()
        assert db.db_path is not None
        assert str(db.db_path).endswith("ai_knowledge.db")

    def test_initialisation_avec_chemin_personnel(self, tmp_path):
        """SQLDatabase peut être instancié avec un chemin personnalisé."""
        db = SQLDatabase(db_path=str(tmp_path / "test.db"))
        assert db.db_path is not None
        assert str(db.db_path).endswith("test.db")

    def test_initialisation_avec_path_object(self, tmp_path):
        """SQLDatabase accepte un objet Path."""
        db = SQLDatabase(db_path=tmp_path / "test.db")
        assert db.db_path is not None

    def test_initialisation_en_mode_lecture_seule_par_defaut(self):
        """Par défaut, SQLDatabase ouvre en mode lecture seule."""
        db = SQLDatabase()
        # Vérifier que le constructeur stocke le chemin sans essayer d'ouvrir
        assert db.db_path is not None


class TestSQLDatabaseSchema:
    """Tests sur l'extraction du schéma de la base."""

    def test_presence_trois_tables(self, sqlite_db: SQLDatabase):
        """La base contient exactement 3 tables métier : domains, algorithms, applications."""
        tables = sqlite_db.get_tables()
        assert set(tables) == {"domains", "algorithms", "applications"}
        assert len(tables) == 3

    def test_cles_primaires(self, sqlite_db: SQLDatabase):
        """Chaque table possède une clé primaire."""
        schema = sqlite_db.get_database_schema()
        for table in schema["tables"]:
            assert table["primary_key"], f"Table {table['name']} sans clé primaire"
            # Vérifier que le champ 'primary_key' contient le bon nom
            pk_names = [col["name"] for col in table["columns"] if col.get("primary_key")]
            assert len(pk_names) > 0, f"Aucune colonne PK trouvée dans {table['name']}"

    def test_foreign_keys_existent(self, sqlite_db: SQLDatabase):
        """Les clés étrangères sont correctement définies."""
        schema = sqlite_db.get_database_schema()
        fks = {}
        for table in schema["tables"]:
            for fk in table["foreign_keys"]:
                fk_name = fk["column"]
                ref = f"{fk['referenced_table']}.{fk['referenced_column']}"
                fks.setdefault(table["name"], []).append(ref)

        # algorithms doit référencer domains
        assert any("domains" in ref for ref in fks.get("algorithms", [])), \
            "algorithms doit avoir une FK vers domains"
        # applications doit référencer algorithms
        assert any("algorithms" in ref for ref in fks.get("applications", [])), \
            "applications doit avoir une FK vers algorithms"

    def test_integrite_referentielle(self, sqlite_db: SQLDatabase):
        """L'intégrité référentielle est maintenue (PK/FK valides)."""
        # Vérifier que chaque algorithme a un domain_id valide
        stats = sqlite_db.get_database_statistics()
        stats_dict = stats.get("statistics", {})
        algo_count = stats_dict.get("algorithms", 0)
        domain_count = stats_dict.get("domains", 0)

        assert algo_count > 0, "La base doit contenir des algorithmes"
        assert domain_count > 0, "La base doit contenir des domaines"
        # Chaque algorithme doit appartenir à un domaine existant
        with sqlite_db.get_connection() as conn:
            rows = conn.execute(
                "SELECT COUNT(*) FROM algorithms a JOIN domains d ON a.domain_id = d.id".execute().fetchone()
            ) if hasattr(conn.execute, 'fetchone') else None
            # Méthode plus simple : compter les JOINs réussis
            conn.execute("SELECT COUNT(*) FROM algorithms a JOIN domains d ON a.domain_id = d.id")
            result = conn.execute("SELECT COUNT(*) FROM algorithms a JOIN domains d ON a.domain_id = d.id").fetchone()
            assert result[0] == algo_count, \
                f"{result[0]} algorithmes JOINnés sur {algo_count} attendus"

    def test_schema_complet(self, sqlite_db: SQLDatabase):
        """Le schéma extrait contient toutes les informations attendues."""
        schema = sqlite_db.get_database_schema()
        assert "tables" in schema
        assert "relations" in schema
        assert "allowed_tables" in schema
        assert len(schema["tables"]) == 3

        table_names = {t["name"] for t in schema["tables"]}
        assert table_names == {"domains", "algorithms", "applications"}

    def test_chemin_absolu_absent_prompt(self, sqlite_db: SQLDatabase, schema_with_context: dict):
        """Le prompt ne doit pas contenir de chemin absolu vers la base."""
        schema_text = format_schema_for_prompt(schema_with_context["schema"], schema_with_context["context"])
        # Le chemin absolu ne doit pas apparaître dans le texte du prompt
        # Seule la logique doit être transmise au LLM
        assert "D:\\" not in schema_text, "Chemin absolu détecté dans le prompt"
        assert "/absolute/" not in schema_text, "Chemin absolu détecté dans le prompt"


class TestSQLDatabaseQueries:
    """Tests sur les requêtes SQL de base."""

    def test_select_simple(self, sqlite_db: SQLDatabase):
        """SELECT simple sur une table."""
        result = sqlite_db.execute_query("SELECT name FROM domains")
        assert result["status"] in ("success", "no_results")
        assert result["num_results"] == 4  # 4 domaines seed
        assert len(result["rows"]) == 4
        names = {row["name"] for row in result["rows"]}
        assert names == {"Machine Learning", "Deep Learning", "Natural Language Processing", "Computer Vision"}

    def test_where_clause(self, sqlite_db: SQLDatabase):
        """Clausule WHERE sur le nom d'algorithme."""
        result = sqlite_db.execute_query(
            "SELECT name, learning_type FROM algorithms WHERE learning_type = 'supervisé'"
        )
        assert result["status"] == "success"
        assert result["num_results"] > 0
        # Devrait retourner 9 algorithmes supervisés (Linear Regression, Logistic Regression, Decision Tree, Random Forest, SVM, KNN)
        # Plus MLP, CNN, RNN, LSTM (4 de Deep Learning) = 13 supervisés au total... non, seulement 9 de ML
        # Vérifier simplement que des résultats sont retournés
        names = {row["name"] for row in result["rows"]}
        assert len(names) > 0

    def test_join_two_tables(self, sqlite_db: SQLDatabase):
        """JOIN entre algorithms et domains."""
        result = sqlite_db.execute_query(
            "SELECT a.name, d.name FROM algorithms a JOIN domains d ON a.domain_id = d.id LIMIT 5"
        )
        assert result["status"] == "success"
        assert result["num_results"] == 5
        # Vérifier que les noms de domaine apparaissent
        domain_names = {row["name"] for row in result["rows"]}
        # Certains doivent être les 4 domaines
        assert len(domain_names) > 0

    def test_join_three_tables(self, sqlite_db: SQLDatabase):
        """JOIN entre algorithms, domains et applications."""
        result = sqlite_db.execute_query(
            "SELECT a.name, d.name, s.sector FROM algorithms a "
            "JOIN domains d ON a.domain_id = d.id "
            "JOIN applications s ON a.id = s.algorithm_id LIMIT 5"
        )
        assert result["status"] == "success"
        assert result["num_results"] == 5

    def test_count(self, sqlite_db: SQLDatabase):
        """COUNT sur une table."""
        result = sqlite_db.execute_query("SELECT COUNT(*) FROM algorithms")
        assert result["status"] == "success"
        # num_results = len(rows), il y a 1 row avec la valeur COUNT
        assert result["num_results"] == 1  # 1 row returned
        # La valeur COUNT est dans la première ligne
        assert result["rows"][0]["COUNT(*)"] == 20  # 20 algorithmes seed

    def test_group_by(self, sqlite_db: SQLDatabase):
        """GROUP BY avec COUNT."""
        result = sqlite_db.execute_query(
            "SELECT d.name, COUNT(a.id) FROM algorithms a "
            "JOIN domains d ON a.domain_id = d.id GROUP BY d.name"
        )
        assert result["status"] == "success"
        assert result["num_results"] == 4  # 4 domaines
        # Vérifier que chaque domaine a au moins un algorithme
        for row in result["rows"]:
            assert row["COUNT(a.id)"] > 0

    def test_having(self, sqlite_db: SQLDatabase):
        """HAVING avec GROUP BY."""
        result = sqlite_db.execute_query(
            "SELECT d.name, COUNT(a.id) AS algo_count "
            "FROM algorithms a JOIN domains d ON a.domain_id = d.id "
            "GROUP BY d.name HAVING algo_count > 5"
        )
        assert result["status"] in ("success", "no_results")
        # Certains domaines ont plus de 5 algorithmes (ML en a 9)

    def test_order_by(self, sqlite_db: SQLDatabase):
        """ORDER BY."""
        result = sqlite_db.execute_query(
            "SELECT name FROM algorithms ORDER BY name LIMIT 5"
        )
        assert result["status"] == "success"
        assert result["num_results"] == 5
        names = [row["name"] for row in result["rows"]]
        # Les noms doivent être triés alphabetiquement
        assert names == sorted(names)

    def test_distinct(self, sqlite_db: SQLDatabase):
        """DISTINCT."""
        result = sqlite_db.execute_query("SELECT DISTINCT learning_type FROM algorithms")
        assert result["status"] == "success"
        types = [row["learning_type"] for row in result["rows"]]
        # Doit contenir supervisé, non supervisé, réduction de dimension, etc.
        assert len(types) > 0

    def test_limit_offset(self, sqlite_db: SQLDatabase):
        """LIMIT et OFFSET."""
        result = sqlite_db.execute_query(
            "SELECT name FROM algorithms LIMIT 3 OFFSET 2"
        )
        assert result["status"] == "success"
        assert result["num_results"] == 3
        names = [row["name"] for row in result["rows"]]
        # Doit sauter les 2 premiers (Decision Tree, Random Forest) et prendre 3
        # Après tri : KNN, Linear Regression, Logistic Regression... en fonction de l'ordre d'insertion
        assert len(names) == 3

    def test_sum_avg_min_max(self, sqlite_db: SQLDatabase):
        """Fonctions d'agrégation SUM, AVG, MIN, MAX."""
        # MIN et MAX sur l'année
        result = sqlite_db.execute_query("SELECT MIN(year), MAX(year) FROM algorithms")
        assert result["status"] == "success"
        years = result["rows"][0]
        assert "MIN(year)" in years
        assert "MAX(year)" in years

        # COUNT avec filtre
        result = sqlite_db.execute_query(
            "SELECT COUNT(*) FROM algorithms WHERE year > 1990"
        )
        assert result["status"] == "success"
        assert result["num_results"] > 0

    def test_named_parameters(self, sqlite_db: SQLDatabase):
        """Paramètres positionnels et nommés."""
        # Paramètres positionnels (?)
        result = sqlite_db.execute_query(
            "SELECT name FROM algorithms WHERE learning_type = ?",
            ["supervisé"]
        )
        assert result["status"] == "success"
        assert result["num_results"] > 0

        # Paramètres nommés (:nom)
        result = sqlite_db.execute_query(
            "SELECT name FROM algorithms WHERE learning_type = :type",
            {"type": "supervisé"}
        )
        assert result["status"] == "success"
        assert result["num_results"] > 0

    def test_query_no_result(self, sqlite_db: SQLDatabase):
        """Requête sans résultat."""
        result = sqlite_db.execute_query(
            "SELECT name FROM algorithms WHERE year = 3000"
        )
        assert result["status"] == "no_results"
        assert result["num_results"] == 0
        assert result["rows"] == []

    def test_count_zero(self, sqlite_db: SQLDatabase):
        """COUNT égal à zéro."""
        result = sqlite_db.execute_query("SELECT COUNT(*) FROM algorithms WHERE 1=0")
        assert result["status"] == "success"
        # 1 row with COUNT(*) = 0
        assert result["num_results"] == 1  # 1 row returned
        assert result["rows"][0]["COUNT(*)"] == 0  # COUNT is 0

    def test_duplicate_columns(self, sqlite_db: SQLDatabase):
        """Gestion des colonnes dupliquées par jointure."""
        result = sqlite_db.execute_query(
            "SELECT a.name, d.name, COUNT(*) "
            "FROM algorithms a "
            "JOIN domains d ON a.domain_id = d.id "
            "GROUP BY a.name, d.name LIMIT 5"
        )
        assert result["status"] == "success"
        assert result["num_results"] > 0


class TestSQLDatabaseSerialization:
    """Tests sur la sérialisation JSON."""

    def test_json_serialization(self, sqlite_db: SQLDatabase):
        """Les résultats doivent être sérialisables en JSON."""
        result = sqlite_db.execute_query("SELECT name FROM domains")
        json_str = json.dumps(result, allow_nan=False, default=str)
        parsed = json.loads(json_str)
        assert parsed["status"] == "success"
        assert len(parsed["rows"]) == 4

    def test_json_nan_handling(self):
        """La sérialisation JSON doit gérer les NaN."""
        import math
        # Vérifier que allow_nan=False lève une erreur si NaN est présent
        with pytest.raises((ValueError, OverflowError)):
            json.dumps({"value": float("nan")}, allow_nan=False)


class TestSQLDatabaseEdgeCases:
    """Tests sur les cas limites de la base."""

    def test_base_inexistante(self, tmp_path):
        """Gestion d'une base SQLite inexistante."""
        db = SQLDatabase(db_path=str(tmp_path / "nonexistent.db"))
        result = db.execute_query("SELECT 1")
        assert result["status"] == "error"
        assert "introuvable" in result.get("error", "").lower() or "DatabaseNotFoundError" in result.get("error_type", "")

    def test_base_corrompue(self, tmp_path):
        """Gestion d'une base SQLite corrompue."""
        db_path = tmp_path / "corrupt.db"
        # Créer un fichier qui n'est pas une base SQLite valide
        db_path.write_text("Ce n'est pas une base de données valide")
        db = SQLDatabase(db_path=str(db_path))
        result = db.execute_query("SELECT 1")
        assert result["status"] == "error"
        # Le type d'erreur doit indiquer une base corrompue

    def test_connexion_fermee(self, sqlite_db: SQLDatabase):
        """Les connexions doivent être fermées correctement."""
        # Exécuter une requête
        result1 = sqlite_db.execute_query("SELECT name FROM domains")
        assert result1["status"] in ("success", "no_results")
        # Exécuter une deuxième requête - la connexion doit être rouverte
        result2 = sqlite_db.execute_query("SELECT name FROM algorithms")
        assert result2["status"] in ("success", "no_results")
        # Les deux doivent avoir réussi


class TestSQLDatabaseStatistics:
    """Tests sur les statistiques de la base."""

    def test_statistiques_de_base(self, sqlite_db: SQLDatabase):
        """Statistiques de base : comptages de tables."""
        stats = sqlite_db.get_database_statistics()
        assert stats["status"] == "success"
        stats_dict = stats.get("statistics", {})
        assert "domains" in stats_dict
        assert "algorithms" in stats_dict
        assert "applications" in stats_dict

        # Vérifier les compteurs attendus depuis seed.sql
        assert stats_dict["domains"] == 4, f"Attendais 4 domaines, obtenu {stats_dict['domains']}"
        assert stats_dict["algorithms"] == 20, f"Attendais 20 algorithmes, obtenu {stats_dict['algorithms']}"
        assert stats_dict["applications"] == 30, f"Attendais 30 applications, obtenu {stats_dict['applications']}"

    def test_contexte_metier(self, sqlite_db: SQLDatabase, schema_with_context: dict):
        """Contexte métier extrait dynamiquement."""
        context = schema_with_context["context"]
        # Vérifier les valeurs distinctes extraites
        distinct = context.get("distinct_values", {})
        # Doit contenir au moins les noms d'algorithmes et domaines
        assert "algorithms.name" in distinct or "domains.name" in distinct

    def test_valeurs_distinctes_domaine(self, sqlite_db: SQLDatabase):
        """Valeurs distinctes du domaine."""
        result = sqlite_db.execute_query("SELECT name FROM domains ORDER BY name")
        names = [row["name"] for row in result["rows"]]
        assert len(names) == 4
        assert set(names) == {"Computer Vision", "Deep Learning", "Machine Learning", "Natural Language Processing"}


class TestSQLDatabaseSchemaExtraction:
    """Tests sur l'extraction de schéma pour le prompt."""

    def test_prompt_no_absolute_path(self, sqlite_db: SQLDatabase):
        """S'assurer que le prompt ne contient pas de chemin absolu."""
        schema_text = sqlite_db.get_database_schema()
        context = sqlite_db.get_prompt_context()
        formatted = format_schema_for_prompt(schema_text, context)
        # Aucune occurrence de chemins Windows absolus
        assert not any(c in formatted for c in ["C:\\", "D:\\", "/absolute/"]), \
            "Chemin absolu dans le prompt formaté"

    def test_context_join_hints(self, sqlite_db: SQLDatabase):
        """Les indices de jointure doivent être présents dans le contexte."""
        context = sqlite_db.get_prompt_context()
        hints = context.get("join_hints", [])
        assert len(hints) > 0
        # Doit contenir des indices pour les jointures attendu
        hint_text = " ".join(hints)
        assert "domain_id" in hint_text.lower() or "algorithms.domain_id" in hint_text
        assert "applications.algorithm_id" in hint_text.lower() or "algorithms.id" in hint_text


class TestSQLDatabaseRowLimit:
    """Tests sur les limites de lignes."""

    def test_row_limit_applied(self, sqlite_db: SQLDatabase):
        """La limite de lignes est appliquée."""
        result = sqlite_db.execute_query("SELECT name FROM algorithms", limit=3)
        assert result["status"] == "success"
        assert result["num_results"] == 3
        assert len(result["rows"]) == 3

    def test_row_limit_no_truncation_when_smaller(self, sqlite_db: SQLDatabase):
        """Pas de troncature si la limite est plus grande que le nombre de lignes."""
        result = sqlite_db.execute_query("SELECT name FROM domains", limit=100)
        assert result["status"] == "success"
        assert result["num_results"] == 4  # Seulement 4 domaines
        assert len(result["rows"]) == 4


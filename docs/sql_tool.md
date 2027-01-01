# SQL Retrieval
Le module `src/tools/sql_tool.py` expose `sql_search(question)`. Le service Text-to-SQL
génère une requête à partir du schéma SQLite, la vérifie avec SQLGlot et l'exécute via
une connexion en lecture seule et un authorizer SQLite. Les tables sont domains,
algorithms et applications, liées par clés étrangères. La base contient 4, 20 et 30
enregistrements respectivement. Les applications sont des exemples pédagogiques.

```powershell
python scripts/init_sql_database.py
python -m pytest tests/test_sql_database.py tests/test_sql_security.py -v
```

Les requêtes d'écriture, les instructions multiples, les tables système et les fonctions
hors liste autorisée sont refusées. Une exécution SQL réussie ne garantit pas la
pertinence sémantique de la requête générée. Les tests Text-to-SQL et les essais
réels avec Ollama restent à rejouer; ne pas assimiler la sécurité à une précision de 100 %.

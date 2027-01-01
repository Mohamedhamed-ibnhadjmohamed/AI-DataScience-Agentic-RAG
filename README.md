# AI-DataScience-Agentic-RAG — guide de démarrage de la version intégrée

> **État de validation :** code de l'architecture Single-Agent, trois outils,
> réflexion bornée, mémoire de session, interface et protocole comparatif présents.
> Contrôle de syntaxe et reconstruction SQLite réussis. La version intégrée doit
> encore être validée avec Ollama sur votre ordinateur ; aucun résultat comparatif
> final réel n'a été inventé. Les résultats de la phase 6 initiale sont conservés.

## Installation Windows (PowerShell)

Ouvrir ce dossier extrait, puis lancer :

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
ollama list
```

Si les modèles ne sont pas présents : `ollama pull qwen3:1.7b` et
`ollama pull nomic-embed-text`. Démarrer Ollama avec son application ou
`ollama serve` dans une autre fenêtre si le service est arrêté.
Les versions de dépendances sont celles du projet fourni (Python 3.13.14).
Aucun environnement virtuel n'est livré dans le ZIP.

```powershell
.\.venv\Scripts\python.exe scripts/init_sql_database.py
.\.venv\Scripts\python.exe -m scripts.prepare_corpus
.\.venv\Scripts\python.exe -m streamlit run app_agentic.py
```

Ouvrir l'adresse locale affichée par Streamlit. `app_agentic.py` est l'interface
intégrée ; `app.py` est l'interface historique conservée. Les modes documents,
multi-sources et baseline utilisent le même index actif `database_agentic/`.
L'index historique `database/` (380 chunks, dont 199 hors manifeste) est
conservé mais **doit être exclu de la comparaison**.

## Validation et évaluation

```powershell
.\.venv\Scripts\python.exe -m pytest -m unit -v
.\.venv\Scripts\python.exe -m pytest tests/test_sql_database.py tests/test_sql_security.py tests/test_text_to_sql.py tests/test_sql_tool.py -v
.\.venv\Scripts\python.exe -m evaluation.comparative.run --limit 1
.\.venv\Scripts\python.exe -m evaluation.comparative.run
```

Dans `evaluation/comparative/results/<horodatage>/results.csv`, compléter les
notes manuelles à partir des réponses brutes et des références, puis relancer
`python -m evaluation.comparative.plots "evaluation/comparative/results/<horodatage>/results.csv"`.
Le dossier de chaque campagne contient des mesures réelles et non des valeurs
simulées. Le test de mémoire s'effectue aussi via deux questions successives
dans une même session (ex. « Explique le Transformer selon le PDF » puis
« Quel est le rôle de son mécanisme d'attention ? »).
Voir `RAPPORT.md` pour l'analyse et les réserves, `docs/architecture.md`
pour le schéma, et `docs/validation_finale.md` pour la checklist.

## Publication GitHub
L'archive privée contient les PDF fournis par l'auteur du projet. Les trois
PDF actifs ne sont pas autorisés explicitement à la redistribution selon le
manifeste. Ne pas les publier ni l'index contenant leur texte sans autorisation.
Les chemins et références sources sont dans `data/corpus_manifest.json` et
`data/SOURCES.md`. Ne pas publier .env, les environnements virtuels, ou les
traces contenant des informations privées. Aucun commit/push n'a été effectué.

---

# Documentation historique (phases précédentes)

# Assistant IA & Data Science – RAG

## 1. Présentation du projet

L’Assistant IA & Data Science est une application locale de **Retrieval-Augmented Generation (RAG)** qui répond à des questions sur le Machine Learning, le Deep Learning et le NLP à partir d’un corpus PDF indexé localement.

Le système :

1. récupère les passages pertinents dans ChromaDB ;
2. construit un prompt fondé sur ces passages ;
3. génère une réponse avec un LLM local via Ollama ;
4. affiche les sources utilisées (nom du PDF et page).

La version actuelle du dépôt utilise le **corpus actif Option A** : 3 documents, 36 pages (181 chunks avec `CHUNK_SIZE=800` et `CHUNK_OVERLAP=120`).

Deux composants coexistent à l’issue de la **Phase 3** :

- le **pipeline RAG classique (baseline figée, Phase 2)** utilisé par l’interface Streamlit (`app.py` → `src/llm_service.py` → `src/retriever.py`), conservé à l’identique pour servir de référence de comparaison (`TOP_K=4`, `SIMILARITY_THRESHOLD=0.65`) ;
- le **Document Retrieval Tool `document_search` (Phase 3)** (`src/tools/document_tool.py`), un outil **LangChain** (`StructuredTool`) qui encapsule ce même retriever sans le modifier ni appeler le LLM de génération, et renvoie des passages, scores, métadonnées et références structurés en JSON, prêts pour un futur agent LangChain / LangGraph (Phases ultérieures, non implémentées ici).

## 2. Objectifs du projet

- Fournir des réponses fondées sur des documents locaux.
- Construire un pipeline RAG modulaire : chargement, nettoyage, découpage, embeddings, récupération et génération.
- Exposer le pipeline via une interface Streamlit simple.
- Afficher les sources et un mode diagnostic pour inspecter les passages récupérés.
- Encapsuler la recherche documentaire en un **outil LangChain réutilisable** (`document_search`) avec schéma Pydantic explicite, gestion d’erreurs et sortie JSON exploitable par un agent (Tool Use / Tool Calling), sans modifier la baseline.
- Fournir une fiche-réponse académique au format PDF (fiche du projet d’origine, non présente dans cette copie de travail du dépôt).

## 3. Fonctionnalités principales

- Chargement des PDF via PyMuPDF.
- Nettoyage du texte et découpage avec `RecursiveCharacterTextSplitter`.
- Embeddings locaux via Ollama (`nomic-embed-text`).
- Index vectoriel persistant dans ChromaDB (distance cosinus).
- Récupération sémantique top-k avec seuil de similarité.
- Génération de réponses via Ollama (`qwen3:1.7b`) dans le RAG classique (Streamlit).
- Interface de chat Streamlit avec historique et bouton d’effacement.
- Affichage des sources `PDF + page`.
- Mode diagnostic activable depuis la barre latérale.
- **Outil LangChain `document_search` (Phase 3)** :
  - schéma d’entrée Pydantic strict (`DocumentSearchInput`, seul champ `question`, `top_k` et `threshold` non modifiables par l’appelant) ;
  - réutilisation exacte de `retriever.search_similar_chunks` et `retriever.filter_relevant_chunks` (`TOP_K=4`, seuil `0.65` non surchargés) ;
  - filtre de provenance limité aux PDF de `data/corpus_manifest.json` (`machine_learning.pdf`, `deep_learning.pdf`, `nlp.pdf`) ;
  - sortie JSON structurée complète (statut, passages, références dédupliquées avec URL officielles du manifeste, similarités et distances, compteurs, temps d’exécution, erreur éventuelle) ;
  - distinction explicite entre succès (`success`), absence de résultat pertinent au-dessus du seuil (`no_relevant_results`), question vide (`empty_question`) et erreur technique (`error` avec `is_technical_error=true`), sans jamais lever d’exception non gérée ;
  - compatible `.invoke()` (dict ou chaîne) et protocole Tool Calling (`tool_call` → `ToolMessage` JSON), ainsi que `.ainvoke()`.

## 4. Technologies utilisées

Versions épinglées dans `requirements.txt` (toutes vérifiées installées et cohérentes via `pip check`) :

- Python 3.11+ (testé avec Python 3.13.14)
- Streamlit `1.68.0`
- PyMuPDF `2.2`
- LangChain `1.7.1` (orchestration d’outils / framework agentique)
- langchain-core `1.9.8` (`StructuredTool`, `BaseTool`, `ToolMessage`)
- LangChain Text Splitters `1.2.0`
- LangGraph `1.3.6` (installé comme dépendance requise par `langchain==1.7.1` et pour les phases agentiques ultérieures ; **aucun graphe LangGraph n’est exécuté en Phase 3**)
- Pydantic `2.14.4` (schéma d’entrée de l’outil)
- Ollama `0.6.5` (client Python ; serveur local testé en `0.40.15`)
- ChromaDB `1.5.9`
- python-dotenv `1.2.4`
- pytest `9.2.0` (marqueurs `unit` et `integration`)

## 5. Architecture RAG et Document Tool

### 5.1 Pipeline RAG classique (baseline figée, utilisée par Streamlit)

1. Lire `data/corpus_manifest.json` pour identifier les PDF actifs.
2. Charger les PDF avec PyMuPDF.
3. Nettoyer et découper le texte en chunks avec métadonnées.
4. Générer les embeddings avec Ollama.
5. Stocker les vecteurs dans ChromaDB.
6. Embedding de la question puis récupération des top-k passages.
7. Filtrage selon `SIMILARITY_THRESHOLD`.
8. Construction du contexte et du prompt avec libellés source/page.
9. Génération de la réponse finale via Ollama (avec refus pré-LLM si aucun passage ne dépasse le seuil).
10. Affichage de la réponse, des sources et du diagnostic optionnel.

Le point d’entrée d’indexation est `src/index_corpus.py`.

### 5.2 Outil de recherche documentaire `document_search` (Phase 3)

`document_search` encapsule uniquement les étapes 6 et 7 (récupération + filtrage), **sans** les étapes 8 à 10 (pas de prompt de génération, pas d’appel à `qwen3:1.7b`) :

```text
question (str)
   │
   ▼
Validation Pydantic DocumentSearchInput (extra="forbid")  ──► rejet ──► status="error", error_type="ValidationError"
   │
   ▼
Question vide ou espaces ? ────────────────────────────────► oui ────► status="empty_question" (retriever non appelé)
   │ non
   ▼
retriever.search_similar_chunks(question)   [top_k=None → TOP_K=4 de .env]
   │
   ▼
Allowlist data/corpus_manifest.json         [exclut tout PDF hors manifeste]
   │
   ▼
retriever.filter_relevant_chunks(...)       [threshold=None → SIMILARITY_THRESHOLD=0.65 de .env]
   │
   ▼
Dict JSON structuré (status, passages, sources, scores, metadata, error, execution_time_*)
   ├── appel .invoke({"question": ...})  → dict Python
   └── appel tool_call                   → ToolMessage(content = JSON sérialisé)
```

Détails complets (contrat champ par champ, exemples JSON réels verbatim, tableaux de résultats) : voir **`docs/document_tool.md`**.

## 6. Structure actuelle du dépôt

Arborescence réelle de cette copie de travail à l’issue de la Phase 3 (hors `.venv/`, `venv/` et `__pycache__/`, ignorés par Git) :

```text
AI-DataScience-Agentic-RAG/
├── .vscode/
│   └── settings.json
├── data/
│   ├── SOURCES.md
│   ├── corpus_manifest.json
│   └── *.pdf                         # PDF locaux (3 PDF du manifeste + data_science.pdf), ignorés par git
├── database/                         # Ancien index ChromaDB local (380 vecteurs), ignoré par git — non utilisé en Phase 3
├── docs/
│   └── document_tool.md              # Documentation détaillée du Document Tool (présent sur disque, non commité)
├── screenshots/                      # 8 captures PNG suivies par Git (dont 01_interface_accueil.png)
├── src/
│   ├── tools/
│   │   ├── __init__.py               # Créé en Phase 3 (non commité)
│   │   └── document_tool.py          # Créé en Phase 3 : outil LangChain document_search (non commité)
│   ├── __init__.py
│   ├── context_builder.py
│   ├── document_loader.py
│   ├── embedding_service.py
│   ├── evaluator.py
│   ├── index_corpus.py
│   ├── llm_service.py
│   ├── retriever.py
│   ├── text_processor.py
│   └── vector_store.py
├── tests/
│   └── test_document_tool.py         # Créé en Phase 3 : 22 tests unitaires + 23 tests d'intégration (non commité)
├── .env                              # Local uniquement, ignoré par git (jamais modifié en Phase 3)
├── .env.example
├── .gitignore
├── app.py
├── pytest.ini                        # Créé en Phase 3 : pythonpath, marqueurs unit / integration (non commité)
├── README.md                         # Mis à jour en Phase 3 (non commité)
└── requirements.txt                  # Mis à jour en Phase 3 : ajout langchain, langchain-core, langgraph, pydantic (non commité)
```

Remarques sur l’état de versionnement (conformément à la consigne de ne faire **aucun `git commit`** pendant la phase) :

- Les fichiers marqués « non commité » existent bien sur disque et sont testés, mais restent volontairement non commités dans l’index Git en attente de validation.
- Le dossier `evaluation/` et le fichier `Fiche_reponse_Mini_projet_RAG.pdf` (qui appartient au dépôt d’origine) ne sont **pas présents** dans cette copie de travail et n’ont pas été copiés.
- `src/retriever.py`, `src/llm_service.py`, `src/evaluator.py`, `src/vector_store.py`, `app.py` et `.env` sont **strictement inchangés** (`git diff` vide).

## 7. Prérequis

- Windows + PowerShell
- Python 3.11+
- Ollama installé et démarré localement
- Modèles Ollama :
  - `nomic-embed-text`
  - `qwen3:1.7b`

## 8. Installation

Depuis la racine du projet :

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Le fichier `.env` n’est jamais versionné.

## 9. Configuration Ollama

Installer puis démarrer Ollama, puis télécharger les modèles :

```powershell
ollama pull nomic-embed-text
ollama pull qwen3:1.7b
ollama list
```

Paramètres par défaut fournis dans `.env.example` :

```text
OLLAMA_BASE_URL=http://localhost:11434
LLM_MODEL=qwen3:1.7b
EMBEDDING_MODEL=nomic-embed-text

CHUNK_SIZE=800
CHUNK_OVERLAP=120
TOP_K=4
SIMILARITY_THRESHOLD=0.65

CHROMA_PERSIST_DIRECTORY=database
CHROMA_COLLECTION_NAME=ai_datascience_documents
```

### Utilisation d’un index ChromaDB isolé sans modifier `.env` ni toucher `database/`

`CHROMA_PERSIST_DIRECTORY` est lu à chaque appel par `src/vector_store.py` (`os.getenv` après `load_dotenv()` appelé **sans** `override=True`). Une variable définie **au niveau du processus PowerShell** est donc prioritaire sur `.env` et sur `.env.example` :

```powershell
# Définir uniquement pour le processus courant (et les processus enfants qu'il lance) :
$env:CHROMA_PERSIST_DIRECTORY = "C:\chemin\vers\index_isole_181"
```

- L’index isolé de référence utilisé pendant la Phase 3 contient **181 chunks issus exclusivement des 3 PDF du manifeste** (36 pages), contre 380 vecteurs dans l’ancien dossier `database/` (qui inclut un PDF hors corpus Option A).
- **Précaution absolue** : ne jamais lancer de script de test, de non-régression ou d’indexation sans avoir défini `CHROMA_PERSIST_DIRECTORY` au niveau processus vers l’index isolé si l’on souhaite éviter toute ouverture en écriture de `database/`.
- Les tests d’intégration de la Phase 3 intègrent un garde-fou : ils sont automatiquement ignorés (`skip`) si `CHROMA_PERSIST_DIRECTORY` est absente ou pointe vers `database/`.

## 10. Corpus documentaire actif

Les métadonnées sont décrites dans :

- `data/corpus_manifest.json`
- `data/SOURCES.md`

Corpus actif : **3 documents, 36 pages** (conforme à la cible 15–40 pages).

| Document | Thème | Pages | Source |
|---|---|---:|---|
| `machine_learning.pdf` — *A Few Useful Things to Know about Machine Learning* (Pedro Domingos) | Machine Learning | 10 | https://homes.cs.washington.edu/~pedrod/papers/cacm12.pdf |
| `deep_learning.pdf` — *An Introduction to Convolutional Neural Networks* (Keiron O’Shea, Ryan Nash) | Deep Learning | 11 | https://arxiv.org/pdf/1511.08458.pdf |
| `nlp.pdf` — *Attention Is All You Need* (Vaswani et al.) | NLP / Transformer | 15 | https://arxiv.org/pdf/1706.03762.pdf |

Remarques :

- Les PDF sont ignorés par git (`data/*.pdf`) : ils doivent être téléchargés localement depuis les URL indiquées dans `data/SOURCES.md`.
- Seuls les documents listés dans `data/corpus_manifest.json` sont indexés.
- D’autres PDF peuvent rester présents localement dans `data/` sans faire partie du corpus actif.
- Aucune licence de redistribution n’est inventée ; les informations disponibles sont celles de `data/SOURCES.md`.

## 11. Indexer et lancer l’application

1. Indexer le corpus (attention : écrit dans la collection désignée par `CHROMA_PERSIST_DIRECTORY`, qui vaut `database` dans `.env` par défaut ; pour construire un **nouvel index isolé** sans toucher `database/`, suivre la procédure sécurisée avec garde-fou de `docs/document_tool.md`, section 7) :

```powershell
.\.venv\Scripts\python.exe -m src.index_corpus
```

2. Lancer Streamlit :

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

3. Ouvrir l’URL affichée par Streamlit, généralement `http://localhost:8501`.

Commande courte si l’environnement `.venv` est déjà activé :

```powershell
python -m src.index_corpus
streamlit run app.py
```

## 12. Commandes de vérification utiles

Afficher les PDF présents dans `data/`, leur taille et leur nombre de pages :

```powershell
.\.venv\Scripts\python.exe -c "import pathlib, pymupdf; [print(f'{p.name:35} {p.stat().st_size/1024/1024:7.2f} MB  {len(pymupdf.open(p)):>4} pages') for p in sorted(pathlib.Path('data').glob('*.pdf'))]"
```

Afficher la collection ChromaDB réelle :

```powershell
@'
from src.vector_store import get_collection, get_collection_count
col = get_collection()
res = col.get(include=["metadatas", "embeddings"])
metas = res.get("metadatas", []) or []
embs = res.get("embeddings", [])
by = {}
for m in metas:
    s = (m or {}).get("source", "?")
    by[s] = by.get(s, 0) + 1
dim = len(embs[0]) if embs and embs[0] is not None else "N/A"
print(f"Collection : {col.name}")
print(f"Metadata   : {col.metadata}")
print(f"Vecteurs   : {get_collection_count(col)}")
print(f"Dimension  : {dim}")
print("Par source : " + ", ".join(f"{k}={v}" for k, v in sorted(by.items())))
'@ | .\.venv\Scripts\python.exe -
```

Appeler l’outil `document_search` (en lecture seule sur l’index isolé) :

```powershell
$env:CHROMA_PERSIST_DIRECTORY = "C:\chemin\vers\index_isole_181"
@'
import json
from src.tools.document_tool import document_search

# 1. Appel direct -> dict Python
result = document_search.invoke({"question": "Qu'est-ce que le Machine Learning ?"})
print(result["status"], result["num_results"], result["sources"], round(result["execution_time_s"], 3))

# 2. Protocole Tool Calling (compatible ToolNode LangGraph) -> ToolMessage
msg = document_search.invoke({
    "name": "document_search",
    "args": {"question": "How does scaled dot-product attention work?"},
    "id": "call_demo_1",
    "type": "tool_call",
})
payload = json.loads(msg.content)
print(type(msg).__name__, msg.tool_call_id, payload["status"], payload["num_results"])
'@ | .\.venv\Scripts\python.exe -B -
```

## 13. Tests

La suite de tests de la Phase 3 est dans **`tests/test_document_tool.py`**, configurée par **`pytest.ini`** (`pythonpath = .`, marqueurs `unit` et `integration`). Elle distingue strictement deux catégories :

### 13.1 Tests unitaires simulés (`unit` — 22 tests)

- Aucun accès réel à ChromaDB, Ollama ou au LLM : `src.retriever.search_similar_chunks` est simulé (`unittest.mock.patch`) et une fixture autouse **bloque activement** `chromadb.PersistentClient`, `vector_store.get_chroma_client`, `vector_store.get_collection`, `retriever.get_embedding`, `ollama.Client.embed`, `ollama.Client.chat`, `llm_service.generate_answer` et `llm_service.generate_rag_response` (toute tentative lève `AssertionError`).
- Exécutables **sans ChromaDB, sans Ollama démarré et même sans `CHROMA_PERSIST_DIRECTORY`** (vérifié expérimentalement, SHA-256 de `database/` inchangés avant/après).
- Couvrent : structure `StructuredTool`/`BaseTool` et schéma JSON Pydantic (`additionalProperties: false`), réutilisation du retriever sans surcharge de `top_k`/`threshold`, rejet des sources hors manifeste (`data_science.pdf` à 0,97/0,99 inclus), distinction `no_relevant_results` vs `error` technique, `empty_question` sans appel retriever, capture d’exceptions (`RuntimeError`, `ConnectionError`, `ValueError`), invocation LangChain (`.invoke(dict)`, `.invoke(str)`, `tool_call` → `ToolMessage`, `.ainvoke`), blocage de l’injection de paramètres baseline (`top_k`, `threshold`, `similarity_threshold` → `ValidationError`), non-invention d’une page absente, indépendance au répertoire courant (`chdir`).

Commande :

```powershell
$env:PYTHONIOENCODING = "utf-8"
Remove-Item Env:\CHROMA_PERSIST_DIRECTORY -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -B -m pytest tests/test_document_tool.py -m "unit" -v -p no:cacheprovider
```

Résultat réellement mesuré sur le code final livré : **22 passed, 23 deselected in 3.09s**, **0 warning** (des passes précédentes de mise au point avaient donné 22 passed en 2,33 s puis 2,08 s).

### 13.2 Tests d’intégration réels (`integration` — 23 tests)

- Exécutent réellement **ChromaDB** (index isolé de 181 chunks, lecture seule) et **Ollama** (`nomic-embed-text` pour l’embedding des questions) via l’interface LangChain `document_search.invoke(...)`.
- Prérequis : serveur Ollama démarré avec `nomic-embed-text`, index isolé existant (181 chunks) et `CHROMA_PERSIST_DIRECTORY` définie **au niveau processus** vers cet index. Si cette variable est absente, pointe vers `database/` ou ne contient pas `chroma.sqlite3`, les tests d’intégration sont **ignorés (`skipped`) proprement** pour protéger `database/`.
- Vérifient pour chaque passage retourné son existence exacte dans ChromaDB (`collection.get(where={"$and": [...]})` sur `source`, `page`, `chunk_index`), l’égalité stricte du texte et des métadonnées avec la base, l’exactitude de `title` et `source_url` par rapport au manifeste, la provenance 100 % 3 PDF (0 `data_science.pdf`), et l’équivalence exacte avec `filter_relevant_chunks(search_similar_chunks(q))` sur T1 à T5.

Commandes :

```powershell
$env:PYTHONIOENCODING = "utf-8"
$env:CHROMA_PERSIST_DIRECTORY = "C:\chemin\vers\index_isole_181"   # adapter au chemin local de l'index isolé
$env:TOP_K = "4"
$env:SIMILARITY_THRESHOLD = "0.65"

# Uniquement les tests d'intégration :
.\.venv\Scripts\python.exe -B -m pytest tests/test_document_tool.py -m "integration" -v -p no:cacheprovider

# Suite complète (45 tests unitaires + intégration) :
.\.venv\Scripts\python.exe -B -m pytest tests/test_document_tool.py -v -p no:cacheprovider
```

Résultats réellement mesurés sur le code final livré (Ollama `0.40.15`, `pytest==9.2.0`, Python `3.13.14`) :

- `-m "integration"` : **23 passed, 22 deselected in 74.18s** ;
- suite complète (`unit` + `integration`) : **45 passed in 72.90s**, **0 warning** ;
- vérification du garde-fou anti-`database/` (exécutée réellement) : `-m "integration"` sans `CHROMA_PERSIST_DIRECTORY` → **23 skipped, 22 deselected** (`CHROMA_PERSIST_DIRECTORY non défini...`), et avec `CHROMA_PERSIST_DIRECTORY=database` → **23 skipped, 22 deselected** (`...exécution refusée.`), sans aucune ouverture de `database/` (SHA-256 et `mtime` des fichiers inchangés, aucun fichier `-wal`/`-shm`).

### 13.3 Résultats réels sur les 10 cas exigés et T1–T5

Mesures issues d’appels réels à `document_search.invoke({"question": ...})` sur l’index isolé (sauf le cas 10, qui est explicitement une simulation d’erreur) :

| Cas | Statut obtenu | Pertinents | Meilleures similarités brutes (top 4) | Sources principales retournées |
|---|---|---:|---|---|
| 1. Simple ML (`Qu'est-ce que le Machine Learning ?`) | `success` | 1 | 0.6756, 0.6210, 0.6051, 0.6032 | `machine_learning.pdf` p.1 |
| 2. Simple CNN (`Quel est le rôle de la couche de convolution dans un CNN ?`) | `success` | 3 | 0.7169, 0.6706, 0.6523, 0.6403 | `deep_learning.pdf` p.5, p.9, p.8 |
| 3. Transformers (T3) | `success` | 4 | 0.7756, 0.7408, 0.7383, 0.7355 | `nlp.pdf` p.5, p.2, p.10, p.3 |
| 4. Multi-passages (query/key/value) | `success` | 4 | 0.8389, 0.7964, 0.7642, 0.7625 | `nlp.pdf` p.4 (4 chunks distincts regroupés en 1 référence) |
| 5. Multi-documents (CNN + Transformer) | `success` | 4 | 0.8231, 0.7889, 0.7711, 0.7623 | `nlp.pdf` p.2, `nlp.pdf` p.1, `deep_learning.pdf` p.5, `deep_learning.pdf` p.9 |
| 6. Reformulée (`Why do models that memorize training examples fail to generalize...`) | `success` | 4 | 0.7557, 0.7177, 0.7079, 0.7043 | `machine_learning.pdf` p.3, p.6, p.9 ; `nlp.pdf` p.2 |
| 7. Hors périmètre (capitale de l’Australie ; recette du bambalouni testée aussi) | `no_relevant_results` | 0 | 0.3866, 0.3862, 0.3836, 0.3799 | aucune (`error=null`) |
| 8. Vide (`""` et `"   "`) | `empty_question` | 0 | `[]` (retriever non appelé, vérifié par spy) | aucune (`error_type="EmptyQuestion"`, ~2,6 ms) |
| 9. Sans résultat pertinent au seuil (= T5, surapprentissage en français) | `no_relevant_results` | 0 | 0.5959, 0.5825, 0.5640, 0.5501 | aucune (`error=null`, `is_technical_error=false`) |
| 10. Erreur retriever / ChromaDB simulée (testée aussi via `get_chroma_client` et `get_embedding` à travers le vrai retriever) | `error` | 0 | `[]` | `[]` (`is_technical_error=true`, `RuntimeError` / `ConnectionError` capturés, ~2,1 ms) |

Réutilisation de **T1 à T5** de la Phase 2 (chaînes exactes) : T1 `success` (1 passage), T2 `success` (4 passages, scores identiques à la Phase 2 `[0.7705, 0.7222, 0.699, 0.6919]`), T3 `success` (4 passages), T4 `success` (4 passages, sims `[0.7487, 0.7094, 0.7074, 0.7061]`), T5 `no_relevant_results` (0 passage, sims `[0.5959, 0.5825, 0.564, 0.5501]`). Les latences réelles de recherche de l’outil (embedding inclus, sans LLM de génération) sont en moyenne de **2,753 s** (médiane 2,723 s, min 2,585 s, max 3,314 s sur 14 recherches).

**Non-régression du RAG classique après installation de LangChain/LangGraph (vérifiée par exécution réelle)** :

- `git diff` vide sur `src/retriever.py`, `src/llm_service.py`, `src/evaluator.py`, `src/vector_store.py`, `app.py` et `.env` ; `pip check` → `No broken requirements found.` ; aucune version d’un paquet préexistant modifiée par l’installation de `langchain==1.7.1` et `langgraph==1.3.6` (6 paquets ajoutés, 0 supprimé, 0 mis à jour).
- `evaluator.evaluate_retrieval` sur T1 : `hit_rate_at_k=1.0`, `recall_at_k=1.0`, `mrr=1.0`, `error=None`.
- `llm_service.generate_rag_response` sur hors périmètre (capitale de l’Australie) : refus pré-LLM en **2,73 s**, `has_sufficient_context=False`, `sources=[]`, `error=None`.
- `llm_service.generate_rag_response` sur T1 (vrai appel `qwen3:1.7b`) : réponse générée et nettoyée en **111,70 s**, `has_sufficient_context=True`, `error=None`, `sources=[{"source": "machine_learning.pdf", "page": 1}]`.
- Streamlit `AppTest.from_file("app.py")` (avec `CHROMA_PERSIST_DIRECTORY` isolé au processus) : rendu initial sans exception (`Passages indexés = 181`, `Ollama : Connecté`) et question hors périmètre affichant correctement le message de refus dans l’historique, **0 exception**.
- Intégrité de `database/` : SHA-256 des 5 fichiers et dates de modification des fichiers (`2026-12-12 17:57:31`) strictement inchangés.

Exemples JSON complets verbatim (succès, aucun résultat pertinent, question vide, erreur technique, `ToolMessage`) et tableau détaillé des 10 cas avec temps en ms : voir **`docs/document_tool.md`**, sections 8 et 9.

## 14. Captures d’écran

Le dossier `screenshots/` contient la capture versionnée `01_interface_accueil.png`. Des captures supplémentaires peuvent être présentes localement pour la remise.

## 15. Limites

- La base ChromaDB locale n’est pas versionnée ; il faut indexer le corpus avant les questions (dans un index isolé via `CHROMA_PERSIST_DIRECTORY` pour les travaux de phase).
- Le corpus actif couvre explicitement Machine Learning, Deep Learning et NLP. Il ne contient pas de document dédié à la Data Science dans l’Option A (`data/data_science.pdf` reste sur disque mais n’est ni indexé dans l’index isolé ni autorisé par l’outil).
- Les documents sont en anglais. Les questions formulées avec des termes techniques anglais donnent de meilleurs résultats. **Pour la comparaison académique avec la baseline, `SIMILARITY_THRESHOLD=0.65` et `TOP_K=4` restent volontairement figés** (ne pas les ajuster dans `.env` pendant l’évaluation comparative).
- Limites mesurées du retriever baseline (héritées telles quelles par `document_search`, documentées et non masquées) :
  - **faux refus FR → EN dus au seuil `0.65`** : des questions françaises portant sur des notions bien présentes dans le corpus obtiennent des similarités inférieures à `0.65` (T5 sur l’overfitting : meilleur score `0.5959` ; question sur le partage des poids des CNN en français : `0.6004`) et renvoient donc `no_relevant_results`. L’outil ne reformule pas et n’abaisse pas le seuil : la reformulation relèvera du futur agent ;
  - **segmentation (`CHUNK_SIZE=800`, `CHUNK_OVERLAP=120` par page)** : titres orphelins en fin de page (ex. `deep_learning.pdf` p.5 chunk 92 classé 1er à `0.7169` sur la question CNN simple) et phrases coupées ;
  - **concentration top-k sur une même page** (absence de diversité MMR) : cas multi-passages = 4 chunks tous issus de `nlp.pdf` p.4 ; T4 = 3 passages sur 4 de `machine_learning.pdf` p.8 (d’où l’intérêt de la déduplication de `sources`) ;
  - **pièges lexicaux proches non filtrés** : une question citant une entité absente mais proche du vocabulaire du corpus peut dépasser `0.65` (ex. score BLEU de GPT-4, qui fait remonter les tableaux BLEU de l’article Transformer à ~0,66–0,71 bien que GPT-4 n’y figure pas). `status="success"` signifie « similarité cosinus ≥ 0,65 », pas « la réponse exacte est garantie dans le passage » ;
  - **dépendance aux services locaux pour `document_search`** : Ollama (`nomic-embed-text`) et ChromaDB doivent être disponibles (l’outil renvoie `status="error"`, `is_technical_error=true` sans planter en cas de panne).
- Les autorisations de redistribution des PDF ne sont pas explicitement confirmées ; les PDF ne sont pas versionnés.
- La qualité et la vitesse des réponses du RAG classique dépendent de la machine et des modèles Ollama locaux (en Phase 2, `qwen3:1.7b` générait à ~4,93 tok/s avec environ 170 s médian par réponse complète sur cette machine, alors que `document_search` seul ne fait aucune génération LLM et prend ~2,75 s en moyenne).
- L’interface Streamlit ne contient pas de bouton d’indexation automatique et n’appelle pas encore `document_search` (elle utilise le RAG classique baseline, inchangé).

## 16. Phase 6 — Single Agent LangChain / LangGraph (implémenté)

La Phase 6 ajoute un **Single Agent** autonome (sans modifier le RAG classique ni réimplémenter les outils) :

- `src/agent/` : `config.py`, `llm.py`, `state.py`, `prompts.py`, `nodes.py`, `graph.py`, `agent.py`.
- Graphe LangGraph réel : `START -> agent -> (tool_execution -> agent)* -> finalize|controlled_stop -> END`.
- Choix des outils **dynamique par le LLM** (`document_search`, `sql_search`, `web_search`) ; aucun routage par mots-clés.
- Validation Pydantic des arguments avant exécution ; rejet des champs interdits (`scores/page/chunk/metadata/...`) sans exécution.
- Distinction statut transport LangChain / statut métier JSON ; recherche sans résultat ≠ preuve.
- Limites configurables : 5 itérations, 6 appels outils, 2 corrections, récursion LangGraph dérivée.
- Métriques : appels LLM agent vs internes outil (SQL), tokens partiels/complets, durées, trace.

Commandes :

```bat
.venv\Scripts\python.exe -m src.agent.agent --question "..."
.venv\Scripts\python.exe -m pytest tests/test_agent_state.py tests/test_agent_nodes.py tests/test_agent_graph.py tests/test_agent.py tests/test_agent_llm.py -m "unit" -v
```

Résultats réels (voir `docs/single_agent.md` et `evaluation/single_agent/results/20270101T113832Z/`) :
- Tests unitaires agent : **127 passed** (mockés, sans Ollama/Internet/ChromaDB réel).
- Non-régression : `test_document_tool.py`+`test_web_tool.py` (unit) **72 passed** ; `test_sql_database.py` **37 passed**.
- T1-T8 réels (1 exécution chacun) : T3/T7/T8 conformes ; T6 correct sur le fond (no_results Astronomie) mais statut `partial` ; T1/T2 échec de sélection outil (tool call texte non structuré, limitation Qwen3 1.7B) ; T4/T5 partiels (un seul outil, `no_relevant_results`, pas d'enchaînement multi-source).

## 17. Améliorations et suites prévues (Phase 7+)


Éléments futurs, subordonnés à la validation explicite de la phase courante :

- **Phases agentiques suivantes** : implémentation de SQL Retrieval, Web Search (`ddgs` — non installé à ce stade), agent unique LangGraph utilisant `document_search` (notamment pour **reformuler** en termes anglais les questions aboutissant à `no_relevant_results` avant un second appel), puis architecture Multi-Agent et bonus prévus par le sujet.
- **Reconstruction d’index portable** : fournir un script/commande dédié régénérant l’index isolé des 3 PDF indépendamment des chemins absolus Windows de la machine de développement (l’index isolé actuel réside dans un dossier temporaire local).
- **Extension des tests** : ajouter les tests unitaires et d’intégration des futurs outils et de l’agent, ainsi que l’évaluation comparative chiffrée agent vs baseline RAG (réutilisant les résultats Phase 2 déjà figés).
- Ajouter un bouton d’indexation dans l’interface (vers un index choisi explicitement, jamais par défaut sur `database/`).
- Ajouter une évaluation humaine plus large, la mémoire conversationnelle et un workflow CI.

## 18. Auteur

- **Mohamed Hamed Ibn Hadj Mohamed**
- Master SDIA — Projet NLP / RAG (2025-2026)

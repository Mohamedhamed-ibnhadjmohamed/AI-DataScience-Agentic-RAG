# Document Retrieval Tool (`document_search`) — Phase 3

Ce document décrit l'outil LangChain `document_search` implémenté dans `src/tools/document_tool.py` : son rôle, son fonctionnement, son schéma d'entrée Pydantic, sa structure de sortie JSON, sa réutilisation exacte du retriever de la baseline, la commande des tests, les résultats réellement mesurés et ses limites.

## 1. Périmètre et position dans le projet

- **Phase 2 (terminée et validée)** : pipeline RAG classique (`search_similar_chunks` → `filter_relevant_chunks` → construction du prompt → `qwen3:1.7b` via `llm_service.generate_rag_response`) évalué comme **baseline figée**.
- **Phase 3 (présente étape)** : encapsulation du retriever documentaire en un **outil LangChain officiel** (`StructuredTool`, sous-classe de `BaseTool`) nommé `document_search`, testé unitairement avec simulations et en intégration réelle (ChromaDB + Ollama).
- **Hors périmètre à ce stade** (non implémenté) : SQL Retrieval, Web Search (`ddgs`), agent unique LangGraph, Multi-Agent et les 3 bonus. Aucun graphe LangGraph n'est construit en Phase 3. `langgraph==1.3.6` est installé et épinglé dès maintenant parce que `langchain==1.7.1` l'exige (`langgraph>=1.3.2,<1.4.0`) et qu'il est prévu parmi les technologies confirmées du projet.

Principe fondamental de séparation des responsabilités : **l'outil récupère des passages et leurs sources, il ne rédige aucune réponse et n'appelle jamais le LLM de génération** (`src.llm_service` n'est ni importé ni utilisé par `document_tool.py`). Seul le modèle d'embeddings `nomic-embed-text` est sollicité (via le retriever existant) pour vectoriser la question.

## 2. Tool Use et Tool Calling : pourquoi cet outil ?

### Du RAG classique à l'agent documentaire

Dans le RAG classique de la Phase 2, l'enchaînement est fixe : toute question déclenche exactement une recherche vectorielle, un filtrage à `0.65`, puis une génération LLM (sauf refus pré-LLM). Le système ne peut ni décider de ne pas chercher, ni reformuler une requête infructueuse, ni croiser plusieurs recherches successives.

En encapsulant la recherche dans un outil LangChain :

- **Tool Use (utilisation d'outils)** : l'outil expose une interface normalisée (`name`, `description`, schéma d'arguments Pydantic `args_schema`, méthodes `.invoke()` / `.ainvoke()`). Un futur agent pourra découvrir cet outil, comprendre quand l'utiliser grâce à sa description, l'appeler et interpréter son résultat structuré.
- **Tool Calling (appel d'outil par le LLM)** : dans les architectures agentiques (LangGraph / `ToolNode` en phase ultérieure), le LLM n'exécute pas le code lui-même : il émet une intention structurée `{"name": "document_search", "args": {"question": "..."}, "id": "call_..."}` (`type: "tool_call"`). LangChain exécute alors la fonction et renvoie un message `ToolMessage` portant le même `tool_call_id`, dont le contenu (`content`) est réinjecté dans la conversation du LLM.

L'outil `document_search` supporte **déjà dès la Phase 3** les deux modes, vérifiés par des tests réels :

1. **Appel direct Python / test** : `document_search.invoke({"question": "..."})` → retourne directement le `dict` Python structuré.
2. **Protocole Tool Calling (compatible LangGraph `ToolNode`)** : `document_search.invoke({"name": "document_search", "args": {"question": "..."}, "id": "call_1", "type": "tool_call"})` → retourne un `ToolMessage` dont `content` est la chaîne JSON complète du même dictionnaire (`json.loads(msg.content)` le reconstitue fidèlement).

> **Note pratique vérifiée sous `langchain-core==1.9.8`** : `StructuredTool` n'est pas callable avec la syntaxe fonctionnelle `document_search(question="...")` (celle-ci lève `TypeError: 'StructuredTool' object is not callable`). Utiliser `document_search.invoke({"question": "..."})`, `await document_search.ainvoke({"question": "..."})` ou la fonction métier pure `run_document_search(question)`.

### Perspective Phase 4+ (non implémentée ici)

Grâce aux statuts explicites et aux champs `has_sufficient_context` et `scores.raw_top_k_similarities`, un futur agent pourra distinguer une panne (`is_technical_error=True`) d'une absence de résultat au-dessus du seuil (`no_relevant_results`) et décider — c'est lui qui le fera, pas l'outil — de reformuler la question (par exemple en anglais technique) avant de rappeler `document_search`.

## 3. Fichiers, classes et fonctions implémentés

| Fichier | Élément | Rôle |
|---|---|---|
| `src/tools/__init__.py` | exports `TOOL_NAME`, `DocumentSearchInput`, `document_search`, `run_document_search` | Point d'entrée propre du paquet `src.tools` |
| `src/tools/document_tool.py` | `TOOL_NAME = "document_search"`, `VALID_STATUSES`, `TOOL_DESCRIPTION` | Nom officiel de l'outil, statuts autorisés, description métier fournie au LLM |
| `src/tools/document_tool.py` | `DocumentSearchInput(BaseModel)` | Schéma d'entrée Pydantic explicite (`extra="forbid"`) |
| `src/tools/document_tool.py` | `run_document_search(question: str) -> dict[str, Any]` | Cœur métier : orchestration retriever + garde-fou corpus + structuration + gestion d'erreurs + chronométrage ; ne lève jamais d'exception |
| `src/tools/document_tool.py` | `document_search` (`StructuredTool.from_function(...)`) | Objet outil LangChain officiel exposant `run_document_search` |
| `src/tools/document_tool.py` | `_handle_input_validation_error(exc)` | Convertit les rejets du schéma Pydantic (`handle_validation_error`) dans le même contrat JSON structuré |
| `src/tools/document_tool.py` | `_load_manifest_index`, `_extract_source_name`, `_extract_page`, `_extract_chunk_index`, `_format_reference`, `_build_sources`, `_base_payload` | Helpers internes de lecture du manifeste, de normalisation sans invention et de déduplication des sources |
| `tests/test_document_tool.py` | 22 tests unitaires (`@pytest.mark.unit`) + 23 tests d'intégration (`@pytest.mark.integration`) | Vérification avec simulations et sur index réel |
| `pytest.ini` | marqueurs `unit` / `integration`, `pythonpath = .` | Configuration pytest reproductible depuis la racine |

### Pourquoi `StructuredTool.from_function` et non `@tool` ?

Les deux mécanismes sont officiels dans LangChain. Expérimentalement, sous `langchain-core==1.9.8` :

- `@tool` (depuis `langchain.tools` ou `langchain_core.tools`) n'accepte **pas** le paramètre `handle_validation_error` (`TypeError: tool() got an unexpected keyword argument 'handle_validation_error'`).
- `StructuredTool.from_function(func=..., name=..., description=..., args_schema=..., handle_validation_error=..., return_direct=False)` accepte l'ensemble de ces paramètres, produit un vrai `StructuredTool` (`isinstance(document_search, BaseTool) == True`) et permet que même une erreur de schéma Pydantic soit renvoyée dans notre contrat JSON complet au lieu d'une simple chaîne de texte.

`StructuredTool` est importé depuis `langchain_core.tools` (module officiel du paquet `langchain-core`, qui est une dépendance obligatoire de `langchain==1.7.1` et dont la version `1.9.8` est explicitement épinglée dans `requirements.txt` car directement importée par notre code ; `langchain.tools` en 1.7.1 réexporte `tool` et `BaseTool` mais pas `StructuredTool`).

## 4. Paramètres d'entrée

Un seul paramètre est accepté :

| Paramètre | Type | Obligatoire | Description | Contraintes |
|---|---|---|---|---|
| `question` | `string` | oui | Question en langage naturel à rechercher dans les 3 PDF du corpus (Machine Learning, Deep Learning/CNN, NLP/Transformer). Des termes techniques en anglais améliorent la pertinence car les PDF sont en anglais. | Non vide pour lancer une recherche ; toute clé supplémentaire est interdite (`extra="forbid"`) |

Schéma JSON exposé aux LLM via `document_search.get_input_schema().model_json_schema()` (propriétés vérifiées par test) :

```json
{
  "properties": {
    "question": {
      "description": "Question en langage naturel à rechercher dans les 3 PDF du corpus (Machine Learning, Deep Learning/CNN, NLP/Transformer). Doit être non vide.",
      "title": "Question",
      "type": "string"
    }
  },
  "required": ["question"],
  "additionalProperties": false,
  "title": "DocumentSearchInput",
  "type": "object"
}
```

**Pourquoi `top_k` et `threshold` ne sont-ils pas des paramètres de l'outil ?**
Pour protéger la baseline figée (`TOP_K=4`, `SIMILARITY_THRESHOLD=0.65`) contre toute modification par un LLM ou un appelant externe. Toute tentative de passer `top_k`, `threshold` ou `similarity_threshold` échoue à la validation Pydantic et retourne `status="error"`, `error_type="ValidationError"`, `is_technical_error=False`, **sans appeler ChromaDB ni Ollama**.

**Pourquoi ne pas utiliser `min_length=1` dans Pydantic ?**
Afin que les chaînes vides (`""`, `"   "`) soient traitées par la logique métier et renvoient le statut explicite et uniforme `empty_question` (en ~2 ms, sans appel au retriever), plutôt qu'une erreur de validation générique.

## 5. Réutilisation du retriever (sans réécriture)

L'outil encapsule le retriever existant sans modifier une seule ligne de `src/retriever.py`, `src/llm_service.py` ou `src/evaluator.py` :

1. **Lecture seule de la configuration baseline** : `retriever._get_retrieval_config(None, None)` résout `TOP_K` (`4`) et `SIMILARITY_THRESHOLD` (`0.65`) exactement comme le RAG classique (`.env` lu via `load_dotenv()` sans `override=True`, variables du processus prioritaires). Leurs valeurs effectives sont inscrites dans `scores.top_k` et `scores.similarity_threshold` pour tous les appels qui entrent dans `run_document_search` (`success`, `no_relevant_results`, `empty_question` et erreurs techniques). Pour une `ValidationError` interceptée par LangChain avant l'entrée dans la fonction, `_base_payload` inscrit par défaut les constantes de baseline `retriever.DEFAULT_TOP_K` (`4`) et `retriever.DEFAULT_SIMILARITY_THRESHOLD` (`0.65`).
2. **Recherche vectorielle** : `retriever.search_similar_chunks(question)` est appelé avec **un seul argument positionnel** (`top_k` reste `None` → résolution `.env` = 4). Le retriever réalise l'embedding de la question avec `nomic-embed-text` via Ollama puis interroge ChromaDB (`distance` cosinus).
3. **Garde-fou de périmètre corpus (allowlist)** : la liste officielle des PDF est lue depuis `data/corpus_manifest.json`, résolu par `_PROJECT_ROOT = Path(__file__).resolve().parents[2]` (chemin dérivé de l'emplacement du code source : **aucun chemin Windows absolu codé en dur** et **indépendance au répertoire courant CWD**, testée en changeant le CWD pendant les tests). Seuls les résultats dont `source` appartient à `{machine_learning.pdf, deep_learning.pdf, nlp.pdf}` sont conservés. Les autres (par exemple `data_science.pdf` s'il était présent dans un index, un fichier inconnu ou une source manquante) sont exclus avant le calcul de pertinence et comptés dans `metadata.out_of_corpus_excluded_count`.
4. **Filtrage par le seuil baseline** : `retriever.filter_relevant_chunks(in_corpus_results)` est appelé **sans argument `threshold`** (`threshold=None` → `.env` = `0.65`). Il retient les passages tels que `similarity >= 0.65`. Le nombre de candidats du périmètre écartés sous le seuil est compté dans `metadata.below_threshold_excluded_count`.

**Ordre des filtres et équivalence avec la baseline** :
Sur un index contenant exclusivement les 3 PDF (notre index isolé de 181 chunks), `out_of_corpus_excluded_count` vaut toujours `0` et la sortie de l'outil est **strictement identique, passage par passage** (texte, source, page, `chunk_index`), à `filter_relevant_chunks(search_similar_chunks(question))` : cela est vérifié explicitement pour T1 à T5 dans les tests d'intégration. Si un jour un appelant branchait l'outil sur un index contenant des PDF étrangers, la liste blanche protégerait la provenance sans jamais modifier `top_k` ni le seuil.

**Invariant comptable vérifié par les tests** (pour `success` et `no_relevant_results`) :

```text
metadata.out_of_corpus_excluded_count + metadata.below_threshold_excluded_count + num_results == metadata.raw_chunks_count
```

## 6. Structure de sortie et signification des scores

### 6.1 Contrat JSON complet (identique pour tous les statuts)

| Champ | Type | Contenu / signification |
|---|---|---|
| `tool_name` | `string` | Toujours `"document_search"` |
| `question` | `string \| null` | Question reçue sous forme de chaîne (`null` lorsque l'entrée est rejetée par le schéma Pydantic avant exécution de la fonction : `question` manquante, `null` ou de type invalide comme un entier `123`, car `_handle_input_validation_error` construit alors la réponse sans question validée) |
| `status` | `string` | Statut de recherche parmi `success`, `no_relevant_results`, `empty_question`, `error` |
| `message` | `string` | Explication lisible en français du statut (adaptée au futur LLM appelant) |
| `has_sufficient_context` | `boolean` | `true` uniquement si `status == "success"` (convention alignée sur `llm_service.generate_rag_response`) |
| `is_technical_error` | `boolean` | `true` uniquement en cas d'erreur technique (panne ChromaDB, Ollama embeddings, manifeste illisible...) ; `false` pour un résultat vide, une question vide ou une erreur d'entrée utilisateur/schéma |
| `passages` | `array` | Passages pertinents retenus, triés par distance croissante (similarité décroissante) |
| `sources` | `array` | Références bibliographiques dédupliquées par `(source, page)` issues **uniquement des passages pertinents retournés** |
| `num_results` | `integer` | Nombre de passages pertinents retournés (`len(passages)`) |
| `scores` | `object` | Paramètres et signification des scores + diagnostic des scores bruts (voir 6.3) |
| `metadata` | `object` | Métadonnées de l'appel et compteurs d'exclusion (voir 6.4) |
| `error` | `string \| null` | Message d'erreur (`null` pour `success` et `no_relevant_results` ; message explicatif pour `empty_question`, `ValidationError` et erreurs techniques) |
| `error_type` | `string \| null` | Type technique de l'erreur (`RuntimeError`, `ConnectionError`, `EmptyQuestion`, `ValidationError`, etc.) |
| `execution_time_s` | `number` | Temps total d'exécution mesuré avec `time.perf_counter()` en secondes (arrondi à 4 décimales), y compris en cas d'erreur ou de retour anticipé (`empty_question`), grâce au bloc `finally`. Vaut `0.0` uniquement lorsque la fonction n'est pas appelée (rejet `ValidationError` intercepté en amont par LangChain) |
| `execution_time_ms` | `number` | Même durée exprimée en millisecondes |

Chaque élément de `passages` contient :

- `rank` (`int`, à partir de 1) ;
- `text` (`str`, texte brut exact du chunk stocké dans ChromaDB) ;
- `source` (`str`, nom du fichier PDF parmi les 3 du manifeste) ;
- `page` (`int`, numéro de page issu des métadonnées ChromaDB) ;
- `chunk_index` (`int`, indice du chunk issu des métadonnées ChromaDB) ;
- `similarity` (`float`, similarité cosinus non arrondie) et `distance` (`float`, distance cosinus ChromaDB) ;
- `reference` (`str`, libellé prêt à afficher, ex. `"machine_learning.pdf | page 1 | chunk 0"`) ;
- `metadata` (`dict`, copie exacte des métadonnées stockées dans ChromaDB).

Chaque élément de `sources` contient :

- `source` (`str`) et `page` (`int`) : couple dédupliqué, jamais inventé (si la métadonnée `page` est absente d'un résultat simulé/corrompu, aucune page fictive n'est fabriquée et l'entrée n'est pas ajoutée à `sources`) ;
- `chunk_indices` (`list[int]`) : indices des passages retenus sur cette page ;
- `reference` (`str`, ex. `"machine_learning.pdf | page 1"`) ;
- `title` (`str`) et `source_url` (`str`) : titre et URL officielle lus **exclusivement** dans `data/corpus_manifest.json` (jamais d'URL devinée).

### 6.2 Les 4 statuts et la distinction des situations

| `status` | Signification | `has_sufficient_context` | `is_technical_error` | `error` | `passages` / `sources` |
|---|---|---|---|---|---|
| `success` | Recherche réussie, ≥ 1 passage du corpus atteint le seuil `0.65` | `true` | `false` | `null` | remplis (cohérents) |
| `no_relevant_results` | Recherche technique réussie, mais **aucun passage pertinent** au-dessus du seuil (question hors périmètre **ou** information présente mais sous le seuil 0,65, ex. T5) | `false` | `false` | `null` | `[]` / `[]` (scores bruts consultables dans `scores.raw_top_k_similarities`) |
| `empty_question` | Question vide ou composée uniquement d'espaces (aucun appel au retriever, à ChromaDB ou à Ollama) | `false` | `false` | message explicite (`error_type="EmptyQuestion"`) | `[]` / `[]` |
| `error` (technique) | Erreur de ChromaDB, d'embedding Ollama ou du retriever (exception capturée, aucune propagation bloquante) | `false` | `true` | message de l'exception | `[]` / `[]` |
| `error` (`ValidationError`) | Entrée non conforme au schéma (`question` manquante/non string ou paramètre supplémentaire interdit) | `false` | `false` | détail de validation (`error_type="ValidationError"`) | `[]` / `[]` |

### 6.3 Signification des scores (`scores`)

- `distance_metric` : `"cosine"`. ChromaDB retourne une **distance cosinus** : **plus la distance est petite (proche de 0), plus le vecteur du passage est proche de celui de la question**.
- `similarity_formula` : `"similarity = 1 - distance"` (formule exacte de `retriever._distance_to_similarity`). La **similarité cosinus** suit le sens intuitif : **plus elle est grande (proche de 1), plus le passage est similaire sémantiquement à la question**.
- Seuil baseline : un passage est retenu si et seulement si `similarity >= similarity_threshold` (`0.65`), ce qui correspond à `distance <= 0.35`.
- `top_k` (`4`) et `similarity_threshold` (`0.65`) rappellent les paramètres effectifs utilisés.
- `raw_top_k_similarities` (`list[float]`, arrondies à 4 décimales) : similarités des `k` candidats **bruts** retournés par `search_similar_chunks` avant filtrage de pertinence. C'est un champ de **diagnostic** essentiel : en cas de `no_relevant_results`, il montre à l'appelant de combien les meilleurs candidats sont passés sous le seuil (exemple T5 : `[0.5959, 0.5825, 0.564, 0.5501]` — l'overfitting est pourtant traité dans le PDF ML, mais le seuil 0,65 bloque tout). Ne jamais confondre ces candidats bruts avec les passages pertinents de `passages`.

### 6.4 `metadata`

`manifest_path` (`"data/corpus_manifest.json"`), `allowed_documents` (liste triée des 3 PDF autorisés, lue depuis le manifeste pour toute question non vide ; vaut `[]` sur `empty_question` — car le retriever et le manifeste ne sont pas sollicités inutilement —, sur `ValidationError` et si la lecture du manifeste elle-même échoue), `retriever_function` (`"src.retriever.search_similar_chunks"`), `filter_function` (`"src.retriever.filter_relevant_chunks"`), `baseline_parameters_modified` (`false`), `llm_generation_called` (`false`), `raw_chunks_count` (nombre brut de candidats du retriever), `out_of_corpus_excluded_count`, `below_threshold_excluded_count`.

### 6.5 Interprétation côté LangGraph / Tool Calling (`ToolMessage`)

Deux niveaux de statut coexistent quand on invoque via un `tool_call` (à connaître impérativement pour la Phase 4) :

1. `ToolMessage.status` (`"success"` ou `"error"`) indique le **statut de transport de l'outil côté LangChain** — valeurs vérifiées par exécution directe :
   - `"success"` dès que `run_document_search` retourne normalement son dictionnaire : c'est le cas pour `status` métier `success`, `no_relevant_results`, `empty_question` **et même `error` métier/technique** (puisque l'outil a absorbé l'exception au lieu de la laisser se propager à LangChain) ;
   - `"error"` uniquement lorsque LangChain intercepte lui-même une `ValidationError` avant d'exécuter la fonction (notre `handle_validation_error` renvoie quand même le dictionnaire JSON complet, sérialisé dans `ToolMessage.content`, avec `error_type="ValidationError"` et `is_technical_error=false`).
2. Le **statut métier fiable** pour l'agent est celui de `json.loads(tool_message.content)["status"]`, accompagné de `has_sufficient_context` et `is_technical_error`.

L'objet `ToolMessage` obtenu est directement compatible avec un futur graphe LangGraph (`ToolNode` / état `messages`), sans adaptation supplémentaire.

## 7. Commandes de tests et index isolé

### Pourquoi un index isolé via `CHROMA_PERSIST_DIRECTORY` ?

Le dossier historique `database/` du dépôt contient une ancienne indexation de 380 vecteurs (incluant un document hors corpus Option A, `data_science.pdf`). Pour ne jamais l'ouvrir, le modifier ni le mélanger avec le corpus officiel de 3 PDF (36 pages, **181 chunks**), toutes les campagnes d'intégration utilisent un **index ChromaDB isolé** pointé par la variable d'environnement `CHROMA_PERSIST_DIRECTORY` **au niveau du processus** (`.env` n'est pas modifié : `python-dotenv` est appelé sans `override=True`, donc une variable déjà présente dans l'environnement du processus est prioritaire).

Les tests d'intégration de `tests/test_document_tool.py` possèdent une sécurité intégrée : si `CHROMA_PERSIST_DIRECTORY` n'est pas défini ou pointe vers `<racine>/database`, ils sont **ignorés (`skipped`) proprement** plutôt que d'ouvrir `database/`.

Les tests unitaires, eux, sont exécutables **même sans ChromaDB ni Ollama démarrés** et même sans `CHROMA_PERSIST_DIRECTORY` : une fixture autouse bloque `chromadb.PersistentClient`, `vector_store.get_chroma_client`, `vector_store.get_collection`, `retriever.get_embedding`, `ollama.Client.embed`, `ollama.Client.chat`, `llm_service.generate_answer` et `llm_service.generate_rag_response` (toute tentative lève immédiatement `AssertionError`).

### Commandes PowerShell (depuis la racine du projet)

Tests unitaires uniquement (simulations, aucun service requis) :

```powershell
$env:PYTHONIOENCODING = "utf-8"
Remove-Item Env:\CHROMA_PERSIST_DIRECTORY -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -B -m pytest tests/test_document_tool.py -m "unit" -v -p no:cacheprovider
```

Tests d'intégration réels (nécessitent Ollama démarré avec `nomic-embed-text` et un index isolé de 181 chunks) :

```powershell
$env:PYTHONIOENCODING = "utf-8"
# Définir le chemin de l'index isolé au niveau du processus (adapter à la machine locale) :
$env:CHROMA_PERSIST_DIRECTORY = "C:\chemin\vers\index_isole"
.\.venv\Scripts\python.exe -B -m pytest tests/test_document_tool.py -m "integration" -v -p no:cacheprovider
```

Toute la suite de la Phase 3 (45 tests) :

```powershell
$env:CHROMA_PERSIST_DIRECTORY = "C:\chemin\vers\index_isole"
.\.venv\Scripts\python.exe -B -m pytest tests/test_document_tool.py -v -p no:cacheprovider
```

Construire un **nouvel** index isolé à partir du manifeste officiel (3 PDF) sans jamais toucher `database/` est possible avec `src.index_corpus`, à condition de respecter trois précautions (vérifiées dans le code de `src/index_corpus.py`) :

1. `src/index_corpus.py` appelle `add_documents(...)` sur la collection résolue via `CHROMA_PERSIST_DIRECTORY` (`.env` vaut `database` par défaut) **sans vider la collection** : il faut donc impérativement définir `CHROMA_PERSIST_DIRECTORY` au niveau processus vers un **dossier nouveau et vide**, et ne jamais le lancer sans cette variable ;
2. `_load_manifest_documents` résout les chemins `data/...` du manifeste par rapport à `Path.cwd()` : il faut lancer la commande **depuis la racine du projet** ;
3. Pour verrouiller l'opération, exécuter le script Python suivant qui refuse tout chemin pointant vers `database/` ou déjà contenant un `chroma.sqlite3` :

```powershell
# Depuis la racine du projet :
$env:CHROMA_PERSIST_DIRECTORY = Join-Path $env:LOCALAPPDATA "AI-DataScience-Agentic-RAG\chroma_isolated_181"
@'
import os
from pathlib import Path

target = Path(os.environ["CHROMA_PERSIST_DIRECTORY"]).resolve()
legacy = (Path.cwd() / "database").resolve()
assert target != legacy, f"Refus absolu d'écrire dans {legacy}"
assert not (target / "chroma.sqlite3").exists(), (
    f"{target} contient déjà une base ChromaDB : choisir un dossier vide pour éviter toute duplication."
)
print("Construction d'un nouvel index isolé dans :", target)
from src.index_corpus import main
main()
'@ | .\.venv\Scripts\python.exe -B -
```

Lors de la Phase 3, l'index isolé officiel utilisé pour toutes les mesures est `C:\Users\mhbm\AppData\Local\Temp\opencode\phase2_chroma_isolated` (181 chunks des 3 PDF uniquement, construit en Phase 2 et conservé en lecture seule). Comme ce chemin absolu Windows appartient à un dossier temporaire propre à la machine de développement, une **reconstruction d'index reproductible et indépendante des chemins absolus Windows** (script dédié paramétrable ou index régénéré localement à partir du manifeste) est prévue dans une étape ultérieure, sans modifier le périmètre de la Phase 3.

## 8. Résultats réellement obtenus

Environnement réel : Windows 11, Python **3.13.14**, `.venv`, Ollama **0.40.15**, `nomic-embed-text`, `qwen3:1.7b` (pour le seul test de non-régression du RAG classique), `pytest==9.2.0`, `langchain==1.7.1`, `langchain-core==1.9.8`, `langgraph==1.3.6`, `pydantic==2.14.4`, `chromadb==1.5.9`.

Résultats pytest mesurés (`-p no:cacheprovider`, aucun warning) :

| Commande / périmètre | Résultat réel sur le code final livré | Durée mesurée | Accès réels |
|---|---|---|---|
| `pytest tests/test_document_tool.py -m "unit" -v -p no:cacheprovider` (sans `CHROMA_PERSIST_DIRECTORY`) | **22 passed, 23 deselected** | **3,09 s** (`in 3.09s`), **0 warning** | Aucun (100 % simulé + garde-fou bloquant tout accès externe) |
| `pytest tests/test_document_tool.py -m "integration" -v -p no:cacheprovider` (index isolé) | **23 passed, 22 deselected** | **74,18 s** (`in 74.18s`), **0 warning** | ChromaDB réel (181 chunks) + embeddings Ollama réels |
| `pytest tests/test_document_tool.py -v -p no:cacheprovider` (suite complète, index isolé) | **45 passed** | **72,90 s** (`in 72.90s`), **0 warning** | Unitaires simulés + intégration réels |

Vérifications complémentaires réelles du garde-fou de sécurité des tests d’intégration (exécutées pour prouver que `database/` ne peut pas être ouvert par pytest) :

- `-m "integration"` **sans** `CHROMA_PERSIST_DIRECTORY` au niveau processus (`.env` contenant `CHROMA_PERSIST_DIRECTORY=database`) → `23 skipped, 22 deselected in 1.97s`, motif `CHROMA_PERSIST_DIRECTORY non défini au niveau processus : tests d'intégration ignorés pour protéger database/.` ;
- `-m "integration"` avec `CHROMA_PERSIST_DIRECTORY=database` explicitement défini → `23 skipped, 22 deselected in 1.95s`, motif `CHROMA_PERSIST_DIRECTORY pointe vers database/ : exécution refusée.` ;
- dans les deux cas, `database/` est resté strictement intact (mêmes 5 fichiers, SHA-256 identiques, `LastWriteTime` fichiers `2026-12-12 17:57:31`, aucun fichier `chroma.sqlite3-wal`/`shm` créé). Point d’attention pytest corrigé pendant la mise au point : le contrôle est appelé **à l’intérieur de la fixture `collection` avant `vector_store.get_collection()`** (et non uniquement dans une fixture autouse de portée fonction), car une fixture `scope="module"` est instanciée par pytest avant les fixtures autouse de portée fonction.

Latences des recherches réelles de l'outil (échantillon de 14 recherches non mockées non vides des 10 cas + T1–T5, embedding `nomic-embed-text` + requête ChromaDB inclus) :
- moyenne **2,753 s**, médiane **2,723 s**, minimum **2,585 s**, maximum **3,314 s** ;
- une question vide (`empty_question`) prend **2,6 ms** et une erreur retriever simulée **2,1 ms** (pas d'appel réseau).

### 8.1 Les 10 cas exigés (+ 1 variante documentée), exécutés réellement

Tous les résultats ci-dessous proviennent d'appels réels à `document_search.invoke({"question": ...})` sur l'index isolé de 181 chunks, à l'exception du cas 10 qui est **par nature une simulation d'erreur** clairement identifiée.

| ID | Cas testé (requête réelle) | Statut obtenu | Pertinents (`num_results`) | Similarités brutes top-k (4 déc.) | Sources retenues (`source`, `page`) | Temps (`ms`) |
|---|---|---|---:|---|---|---:|
| `cas_01_simple_ml` | Question simple ML : `"Qu'est-ce que le Machine Learning ?"` | `success` | 1 | 0.6756, 0.6210, 0.6051, 0.6032 | `machine_learning.pdf` p.1 (chunk 0) | 3314,0 |
| `cas_02_simple_cnn` | Question simple CNN : `"Quel est le rôle de la couche de convolution dans un CNN ?"` | `success` | 3 | 0.7169, 0.6706, 0.6523, 0.6403 | `deep_learning.pdf` p.5 (92), p.9 (105), p.8 (104) | 2591,7 |
| `cas_03_transformers` | Question Transformers : `"How does the Transformer use self-attention and positional encoding?"` | `success` | 4 | 0.7756, 0.7408, 0.7383, 0.7355 | `nlp.pdf` p.5 (138), p.2 (128), p.10 (165), p.3 (130) | 2695,4 |
| `cas_04_multi_passages` | Multi-passages : `"How are query, key and value vectors computed in scaled dot-product attention?"` | `success` | 4 | 0.8389, 0.7964, 0.7642, 0.7625 | `nlp.pdf` p.4 (chunks 133, 134, 135, 136 → **1 référence dédupliquée** portant les 4 `chunk_indices`) | 2681,6 |
| `cas_05_multi_documents` | Multi-documents : `"How do convolutional neural networks reduce parameters through weight sharing, and how does the Transformer use multi-head attention to process sequences in parallel?"` | `success` | 4 | 0.8231, 0.7889, 0.7711, 0.7623 | `nlp.pdf` p.2 (126), `nlp.pdf` p.1 (119), `deep_learning.pdf` p.5 (90), `deep_learning.pdf` p.9 (105) — **2 PDF distincts cités** | 2734,2 |
| `cas_06_reformulee` | Reformulée (paraphrase de la généralisation sans le mot « overfitting ») : `"Why do models that memorize training examples fail to generalize to unseen examples?"` | `success` | 4 | 0.7557, 0.7177, 0.7079, 0.7043 | `machine_learning.pdf` p.3 (10), p.6 (40), `nlp.pdf` p.2 (124), `machine_learning.pdf` p.9 (60) | 2585,3 |
| `cas_06b_reformulee_fr` | *Variante informative* : même idée de partage des poids reformulée en français : `"Pourquoi un réseau convolutif partage-t-il les poids de ses filtres au lieu d'apprendre des poids indépendants ?"` | `no_relevant_results` | 0 | 0.6004, 0.5916, 0.5885, 0.5552 | aucune (`error=null`, `is_technical_error=false`) | 2778,7 |
| `cas_07_hors_perimetre` | Hors périmètre : `"Quelle est la capitale de l'Australie et quel est son nombre d'habitants ?"` (+ variante « recette du bambalouni » testée en pytest) | `no_relevant_results` | 0 | 0.3866, 0.3862, 0.3836, 0.3799 (bambalouni : 0.4098, 0.4039, 0.4028, 0.3998) | `[]` (`error=null`) | 2756,1 |
| `cas_08_vide` | Question vide : `""` (et `"   "` en pytest) | `empty_question` | 0 | `[]` (retriever jamais appelé, vérifié par spy) | `[]` (`error_type="EmptyQuestion"`) | 2,6 |
| `cas_09_sans_resultat_pertinent` | Sans résultat pertinent au-dessus du seuil (= **T5**) : `"Qu’est-ce que l’overfitting (surapprentissage) selon Pedro Domingos ?"` | `no_relevant_results` | 0 | 0.5959, 0.5825, 0.5640, 0.5501 (toutes < 0,65) | `[]` (`error=null`, `is_technical_error=false`) | 2712,0 |
| `cas_10_erreur_retriever` | Erreur simulée du retriever / ChromaDB (`search_similar_chunks` lève `RuntimeError`) — testé aussi en cas 10b (`ConnectionError` au niveau `get_chroma_client` à travers le vrai `vector_store` et le vrai `retriever`) et 10c (panne `get_embedding` Ollama via le vrai retriever) | `error` | 0 | `[]` | `[]` (`is_technical_error=true`, `error_type="RuntimeError"` ou `"ConnectionError"`, aucune exception propagée) | 2,1 |

Vérifications complémentaires effectuées en intégration sur **chaque** passage retourné par ces tests :
- **Provenance 100 % conforme** : 0 occurrence de `data_science.pdf` ou de tout document hors manifeste ;
- **Exactitude des métadonnées et références prouvée contre ChromaDB** : pour chaque passage, requête directe `collection.get(where={"$and": [{"source": ...}, {"page": ...}, {"chunk_index": ...}]})` → exactement 1 document trouvé, texte strictement identique à `passages[i].text` et dictionnaire `metadata` strictement identique ; `source_url` et `title` de `sources` strictement égaux à ceux du manifeste ; `sources` ne contient que des couples `(source, page)` présents dans `passages`, sans doublon ;
- Test supplémentaire `cas_03b` (`"Why are positional encodings added to input embeddings in the Transformer?"`) : `success`, passage en `nlp.pdf` **page 6** retrouvé (alors que T3 ne faisait pas remonter la page 6) — montrant l'apport d'une formulation plus ciblée ;
- Tests des interfaces LangChain réelles : `.invoke(dict)`, `.invoke(str)`, `.invoke(tool_call)` (`ToolMessage`), `.ainvoke(...)` et exécution après `chdir` hors racine du projet.

### 8.2 Réutilisation de T1 à T5 de la Phase 2 et non-régression du retriever

Les requêtes T1–T5 de la Phase 2 ont été réutilisées **à l'identique** (mêmes chaînes Unicode, apostrophes typographiques incluses) et comparées aux valeurs enregistrées lors de la Phase 2 :

| Réf. | Question | Statut outil | Pertinents | Similarités top-k (identiques à la Phase 2) | Références exactes retournées |
|---|---|---|---:|---|---|
| **T1** | `Qu'est-ce que le Machine Learning ?` | `success` | 1 | 0.6756, 0.6210, 0.6051, 0.6032 | `machine_learning.pdf` p.1 (chunks `[0]`) |
| **T2** | `Quel est le rôle de la couche de convolution (convolutional layer) dans un CNN, d’après O’Shea et Nash ?` | `success` | 4 | 0.7705, 0.7222, 0.6990, 0.6919 | `deep_learning.pdf` p.5 (`[92]`), p.9 (`[105]`), p.1 (`[77]`), p.8 (`[104]`) |
| **T3** | `How does the Transformer use self-attention and positional encoding?` | `success` | 4 | 0.7756, 0.7408, 0.7383, 0.7355 | `nlp.pdf` p.5 (`[138]`), p.2 (`[128]`), p.10 (`[165]`), p.3 (`[130]`) |
| **T4** | `Why might a machine learning model perform well on training data but poorly on new data?` | `success` | 4 | 0.7487, 0.7094, 0.7074, 0.7061 | `machine_learning.pdf` p.8 (`[51, 50, 49]`), p.7 (`[42]`) |
| **T5** | `Qu’est-ce que l’overfitting (surapprentissage) selon Pedro Domingos ?` | `no_relevant_results` | 0 | 0.5959, 0.5825, 0.5640, 0.5501 | aucune (sous le seuil 0,65) |

Pour chacun des 5 cas, le test appelle aussi directement `retriever.search_similar_chunks(q)` et `retriever.filter_relevant_chunks(raw)` : les top-k similarités arrondies (4 décimales), les sources/pages retenues et la liste complète `(source, page, chunk_index, text)` sont **identiques** à celles de `document_search`. La baseline de récupération est strictement non régressée.

### 8.3 Non-régression globale du RAG classique après installation de LangChain / LangGraph

- `git diff` sur `src/retriever.py`, `src/llm_service.py`, `src/evaluator.py`, `src/vector_store.py`, `app.py` et `.env` : **vide** (fichiers strictement intacts).
- `pip install -r requirements.txt` (exit code **0**) et `pip check` (`No broken requirements found.`, exit code **0**).
- Versions conservées à l'identique pour tout l'existant : `streamlit==1.68.0`, `pymupdf==2.2`, `langchain-text-splitters==1.2.0`, `chromadb==1.5.9`, `ollama==0.6.5`, `python-dotenv==1.2.4`, `pytest==9.2.0`, `pydantic==2.14.4` (déjà présent).
- `evaluator.evaluate_retrieval(T1, [{"source": "machine_learning.pdf", "page": 1}])` : `hit_rate_at_k=1.0`, `recall_at_k=1.0`, `mrr=1.0`, `error=None`.
- `llm_service.generate_rag_response("Quelle est la capitale de l'Australie et quel est son nombre d'habitants ?")` : refus pré-LLM en **2,73 s**, `has_sufficient_context=False`, `sources=[]`, `error=None`, `4` chunks bruts récupérés, `0` filtré.
- `llm_service.generate_rag_response("Qu'est-ce que le Machine Learning ?")` (vrai appel `qwen3:1.7b` via Ollama) : succès en **111,70 s**, `has_sufficient_context=True`, `error=None`, `sources=[{"source": "machine_learning.pdf", "page": 1}]`, `4` chunks récupérés / `1` filtré, texte de réponse nettoyé (aucun bloc `<think>` résiduel).
- Streamlit `AppTest.from_file("app.py")` (avec `CHROMA_PERSIST_DIRECTORY` isolé au processus) : rendu initial sans exception, métrique `Passages indexés = 181`, boîte de succès `Ollama : Connecté` ; soumission de la question hors périmètre « capitale de l'Australie » → réponse de refus affichée dans l'historique (`len(messages) == 2`, message assistant correct), **0 exception**.
- Intégrité de `database/` : SHA-256 des 5 fichiers et horodatages de modification des fichiers (`2026-12-12 17:57:31`) **inchangés** à l'issue de toute la Phase 3. (`data/data_science.pdf` également conservé sur disque, jamais supprimé.)

## 9. Exemples réels de sorties (JSON verbatim issus de l'exécution)

Les quatre blocs suivants sont copiés tels quels depuis les sorties JSON réelles sauvegardées de la campagne (aucun texte tronqué ni champ réécrit).

### 9.1 Succès — Question simple ML (`cas_01_simple_ml`)

Entrée : `document_search.invoke({"question": "Qu'est-ce que le Machine Learning ?"})`

```json
{
  "tool_name": "document_search",
  "question": "Qu'est-ce que le Machine Learning ?",
  "status": "success",
  "message": "1 passage(s) pertinent(s) retrouvé(s) dans les documents du corpus (similarité cosinus >= 0.65).",
  "has_sufficient_context": true,
  "is_technical_error": false,
  "passages": [
    {
      "rank": 1,
      "text": "78 communications of the acm | october 2012 | vol. 55 | no. 10\nreview articles\nMachine learning systems automatically learn\nprograms from data. This is often a very attractive\nalternative to manually constructing them, and in the\nlast decade the use of machine learning has spread\nrapidly throughout computer science and beyond.\nMachine learning is used in Web search, spam filters,\nrecommender systems, ad placement, credit scoring,\nfraud detection, stock trading, drug design, and many\nother applications. A recent report from the McKinsey\nGlobal Institute asserts that machine learning (a.k.a.\ndata mining or predictive analytics) will be the driver\nof the next big wave of innovation.15 Several fine\ntextbooks are available to interested practitioners and",
      "source": "machine_learning.pdf",
      "page": 1,
      "chunk_index": 0,
      "similarity": 0.6756413578987122,
      "distance": 0.32435864210128784,
      "reference": "machine_learning.pdf | page 1 | chunk 0",
      "metadata": {
        "source": "machine_learning.pdf",
        "chunk_index": 0,
        "page": 1
      }
    }
  ],
  "sources": [
    {
      "source": "machine_learning.pdf",
      "page": 1,
      "chunk_indices": [
        0
      ],
      "reference": "machine_learning.pdf | page 1",
      "title": "A Few Useful Things to Know about Machine Learning",
      "source_url": "https://homes.cs.washington.edu/~pedrod/papers/cacm12.pdf"
    }
  ],
  "num_results": 1,
  "scores": {
    "top_k": 4,
    "similarity_threshold": 0.65,
    "distance_metric": "cosine",
    "similarity_formula": "similarity = 1 - distance",
    "score_meaning": "similarity est la similarité cosinus (1 - distance cosinus ChromaDB) : plus elle est élevée (proche de 1), plus le passage est proche sémantiquement de la question. Un passage n'est retenu que si similarity >= similarity_threshold. La distance ChromaDB suit le sens inverse : plus elle est petite, plus le passage est proche (distance = 1 - similarity).",
    "raw_top_k_similarities": [
      0.6756,
      0.621,
      0.6051,
      0.6032
    ]
  },
  "metadata": {
    "manifest_path": "data/corpus_manifest.json",
    "allowed_documents": [
      "deep_learning.pdf",
      "machine_learning.pdf",
      "nlp.pdf"
    ],
    "retriever_function": "src.retriever.search_similar_chunks",
    "filter_function": "src.retriever.filter_relevant_chunks",
    "baseline_parameters_modified": false,
    "llm_generation_called": false,
    "raw_chunks_count": 4,
    "out_of_corpus_excluded_count": 0,
    "below_threshold_excluded_count": 3
  },
  "error": null,
  "error_type": null,
  "execution_time_s": 3.314,
  "execution_time_ms": 3313.978
}
```

*(Note : le texte du chunk commence par l'en-tête de page et se termine sur la coupure imposée par `CHUNK_SIZE=800` sans recouvrement utile ici : c'est le texte réel stocké en base par le découpage de la baseline, non altéré par l'outil.)*

### 9.2 Aucun résultat pertinent au-dessus du seuil (`cas_09_sans_resultat_pertinent`, T5)

Entrée : `document_search.invoke({"question": "Qu’est-ce que l’overfitting (surapprentissage) selon Pedro Domingos ?"})`

```json
{
  "tool_name": "document_search",
  "question": "Qu’est-ce que l’overfitting (surapprentissage) selon Pedro Domingos ?",
  "status": "no_relevant_results",
  "message": "Aucun passage pertinent trouvé dans les documents du corpus : aucun passage ne dépasse le seuil de similarité (0.65) parmi les 4 passage(s) du périmètre examiné. L'information demandée est absente ou insuffisante dans le corpus documentaire au regard du critère de pertinence actuel.",
  "has_sufficient_context": false,
  "is_technical_error": false,
  "passages": [],
  "sources": [],
  "num_results": 0,
  "scores": {
    "top_k": 4,
    "similarity_threshold": 0.65,
    "distance_metric": "cosine",
    "similarity_formula": "similarity = 1 - distance",
    "score_meaning": "similarity est la similarité cosinus (1 - distance cosinus ChromaDB) : plus elle est élevée (proche de 1), plus le passage est proche sémantiquement de la question. Un passage n'est retenu que si similarity >= similarity_threshold. La distance ChromaDB suit le sens inverse : plus elle est petite, plus le passage est proche (distance = 1 - similarity).",
    "raw_top_k_similarities": [
      0.5959,
      0.5825,
      0.564,
      0.5501
    ]
  },
  "metadata": {
    "manifest_path": "data/corpus_manifest.json",
    "allowed_documents": [
      "deep_learning.pdf",
      "machine_learning.pdf",
      "nlp.pdf"
    ],
    "retriever_function": "src.retriever.search_similar_chunks",
    "filter_function": "src.retriever.filter_relevant_chunks",
    "baseline_parameters_modified": false,
    "llm_generation_called": false,
    "raw_chunks_count": 4,
    "out_of_corpus_excluded_count": 0,
    "below_threshold_excluded_count": 4
  },
  "error": null,
  "error_type": null,
  "execution_time_s": 2.712,
  "execution_time_ms": 2711.974
}
```

### 9.3 Question vide (`cas_08_vide`)

Entrée : `document_search.invoke({"question": ""})`

```json
{
  "tool_name": "document_search",
  "question": "",
  "status": "empty_question",
  "message": "La question est vide. Merci de fournir une question en langage naturel non vide.",
  "has_sufficient_context": false,
  "is_technical_error": false,
  "passages": [],
  "sources": [],
  "num_results": 0,
  "scores": {
    "top_k": 4,
    "similarity_threshold": 0.65,
    "distance_metric": "cosine",
    "similarity_formula": "similarity = 1 - distance",
    "score_meaning": "similarity est la similarité cosinus (1 - distance cosinus ChromaDB) : plus elle est élevée (proche de 1), plus le passage est proche sémantiquement de la question. Un passage n'est retenu que si similarity >= similarity_threshold. La distance ChromaDB suit le sens inverse : plus elle est petite, plus le passage est proche (distance = 1 - similarity).",
    "raw_top_k_similarities": []
  },
  "metadata": {
    "manifest_path": "data/corpus_manifest.json",
    "allowed_documents": [],
    "retriever_function": "src.retriever.search_similar_chunks",
    "filter_function": "src.retriever.filter_relevant_chunks",
    "baseline_parameters_modified": false,
    "llm_generation_called": false,
    "raw_chunks_count": 0,
    "out_of_corpus_excluded_count": 0,
    "below_threshold_excluded_count": 0
  },
  "error": "La question est vide. Merci de saisir une question.",
  "error_type": "EmptyQuestion",
  "execution_time_s": 0.0026,
  "execution_time_ms": 2.591
}
```

### 9.4 Erreur technique simulée du retriever / ChromaDB (`cas_10_erreur_retriever`)

Entrée : `document_search.invoke({"question": "Qu'est-ce que le Machine Learning ?"})` avec `src.retriever.search_similar_chunks` simulé pour lever `RuntimeError("Erreur lors de l'accès à la collection ChromaDB: simulation d'indisponibilité du service vectoriel")`.

```json
{
  "tool_name": "document_search",
  "question": "Qu'est-ce que le Machine Learning ?",
  "status": "error",
  "message": "Erreur technique lors de la recherche documentaire dans ChromaDB (détail : Erreur lors de l'accès à la collection ChromaDB: simulation d'indisponibilité du service vectoriel). Vérifiez l'accès à ChromaDB et au serveur Ollama (génération des embeddings).",
  "has_sufficient_context": false,
  "is_technical_error": true,
  "passages": [],
  "sources": [],
  "num_results": 0,
  "scores": {
    "top_k": 4,
    "similarity_threshold": 0.65,
    "distance_metric": "cosine",
    "similarity_formula": "similarity = 1 - distance",
    "score_meaning": "similarity est la similarité cosinus (1 - distance cosinus ChromaDB) : plus elle est élevée (proche de 1), plus le passage est proche sémantiquement de la question. Un passage n'est retenu que si similarity >= similarity_threshold. La distance ChromaDB suit le sens inverse : plus elle est petite, plus le passage est proche (distance = 1 - similarity).",
    "raw_top_k_similarities": []
  },
  "metadata": {
    "manifest_path": "data/corpus_manifest.json",
    "allowed_documents": [
      "deep_learning.pdf",
      "machine_learning.pdf",
      "nlp.pdf"
    ],
    "retriever_function": "src.retriever.search_similar_chunks",
    "filter_function": "src.retriever.filter_relevant_chunks",
    "baseline_parameters_modified": false,
    "llm_generation_called": false,
    "raw_chunks_count": 0,
    "out_of_corpus_excluded_count": 0,
    "below_threshold_excluded_count": 0
  },
  "error": "Erreur lors de l'accès à la collection ChromaDB: simulation d'indisponibilité du service vectoriel",
  "error_type": "RuntimeError",
  "execution_time_s": 0.0021,
  "execution_time_ms": 2.143
}
```

### 9.5 Sortie réelle via le protocole Tool Calling (`ToolMessage`)

Invocation réelle :

```python
document_search.invoke({
    "name": "document_search",
    "args": {"question": "Qu'est-ce que le Machine Learning ?"},
    "id": "call_phase3_demo_001",
    "type": "tool_call",
})
```

Valeurs réellement mesurées sur l'objet retourné :

- `type(msg).__name__` → `"ToolMessage"`
- `msg.name` → `"document_search"`
- `msg.tool_call_id` → `"call_phase3_demo_001"`
- `msg.status` → `"success"` (transport LangChain OK)
- `len(msg.content)` → `2721` caractères (JSON complet du dictionnaire de la section 9.1 ; les temps `execution_time_*` varient naturellement d'un appel à l'autre)
- Début réel de `msg.content` (extrait de 400 premiers caractères) :

```text
{"tool_name": "document_search", "question": "Qu'est-ce que le Machine Learning ?", "status": "success", "message": "1 passage(s) pertinent(s) retrouvé(s) dans les documents du corpus (similarité cosinus >= 0.65).", "has_sufficient_context": true, "is_technical_error": false, "passages": [{"rank": 1, "text": "78 communications of the acm | october 2012 | vol. 55 | no. 10
review articles
Machine 
```

`json.loads(msg.content)` redonne exactement la structure JSON complète.

## 10. Limites connues (héritées de la baseline ou inhérentes à l'étape)

Ces limites sont **documentées sans être contournées** en modifiant le retriever ou les paramètres de la baseline :

1. **Sensibilité linguistique FR → EN et seuil fixe `0.65`** : les 3 PDF sont en anglais et la question est vectorisée telle quelle par `nomic-embed-text`. Des questions françaises pertinentes peuvent échouer à dépasser `0.65` alors que la réponse est dans le corpus :
   - T5 (`Qu’est-ce que l’overfitting (surapprentissage) selon Pedro Domingos ?`) → meilleure similarité `0.5959`, `no_relevant_results` (alors que le surapprentissage est traité dans `machine_learning.pdf` p.4–5) ;
   - variante 6b (partage des poids en français) → meilleure similarité `0.6004`, `no_relevant_results`.
   L'outil reste fidèle au retriever baseline (il ne reformule ni n'abaisse le seuil en douce) ; la reformulation multi-étapes est précisément la valeur ajoutée attendue du futur agent en Phase 4+.
2. **Qualité de segmentation (`CHUNK_SIZE=800`, `CHUNK_OVERLAP=120`, découpage par page)** :
   - titres ou fragments orphelins de fin de page (ex. cas 2 : le chunk `deep_learning.pdf` p.5 `chunk_index=92` obtient la similarité la plus haute `0.7169` bien qu'il s'agisse d'un bloc tronqué autour d'un intitulé — limite déjà observée en Phase 2 sur T2) ;
   - passages parfois coupés en pleine phrase (le texte est fourni tel quel, sans reconstitution de contexte adjacent).
3. **Concentration top-k sur une même page (`TOP_K=4`, sans diversité MMR)** : en cas 4, les 4 passages proviennent tous de `nlp.pdf` p.4 (chunks 133–136) ; sur T4, 3 passages sur 4 viennent de `machine_learning.pdf` p.8. Les sources sont dédupliquées proprement, mais la diversité des pages est limitée par le retriever baseline.
4. **Absence de filtrage des « pièges lexicaux » sémantiquement proches** : une question citant un sujet proche mais absent du corpus peut quand même obtenir des scores > 0,65 (exemple Phase 2 : le score BLEU exact de GPT-4 sur WMT 2014 fait remonter les tableaux BLEU de `nlp.pdf` à ~0,66–0,71 bien que GPT-4 soit absent de l'article). `status="success"` signifie « similarité cosinus ≥ seuil », **pas garantie absolue que la réponse exacte figure dans le texte** : la lecture critique du texte des passages reste nécessaire (et relèvera de l'agent en phase ultérieure).
5. **Dépendances de disponibilité locales** : l'outil nécessite un serveur Ollama joignable avec le modèle `nomic-embed-text` (pour vectoriser la question) et une base ChromaDB valide et non vide pointée par `CHROMA_PERSIST_DIRECTORY`/`CHROMA_COLLECTION_NAME`. En cas d'indisponibilité, l'outil ne plante pas mais retourne `status="error"` (`is_technical_error=true`) — l'appelant (futur agent ou UI) doit gérer ce cas.
6. **Pas de filtre par document/date ni de recherche lexicale exacte** : volontairement limité à la recherche vectorielle top-k de la baseline sur le corpus complet des 3 PDF (un seul argument `question` pour empêcher toute dérive de paramètres).

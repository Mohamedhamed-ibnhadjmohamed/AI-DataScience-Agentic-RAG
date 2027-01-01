# Single Agent LangChain / LangGraph (Phase 6)

## 1. Objectif

Cette phase implémente un **Single Agent** autonome autour du RAG classique existant, sans modifier le pipeline RAG ni réimplémenter les outils. L'agent reçoit une question en français, décide dynamiquement (via le LLM) s'il doit appeler zéro, un ou plusieurs outils, observe les résultats, puis produit une réponse finale avec sources et métriques.

Périmètre : IA / Machine Learning / Deep Learning / NLP / Data Science.  
Hors périmètre Phase 6 : mémoire conversationnelle avancée, réflexion/planification avancée, Streamlit agentique, Multi-Agent, MCP.

## 2. Architecture réelle

Le graphe est construit avec les vrais composants LangGraph (`StateGraph`, `START`, `END`, `add_node`, `add_edge`, `add_conditional_edges`, `compile`) dans `src/agent/graph.py`.

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	agent(agent)
	tool_execution(tool_execution)
	finalize(finalize)
	controlled_stop(controlled_stop)
	__end__([<p>__end__</p>]):::last
	__start__ --> agent;
	agent -.-> controlled_stop;
	agent -.-> finalize;
	agent -.-> tool_execution;
	tool_execution -.-> agent;
	tool_execution -.-> controlled_stop;
	controlled_stop --> __end__;
	finalize --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

> Diagramme Mermaid produit par `build_agent_graph().get_graph().draw_mermaid()` (graphe réel compilé).

### Rôle des nœuds

| Nœud | Rôle |
|---|---|
| `agent` | Construit `[SystemMessage + messages]`, invoque le LLM lié aux outils, enregistre le vrai `AIMessage`, valide structurellement les `tool_calls` (Pydantic), met à jour métriques/traces. N'exécute jamais d'outil. |
| `tool_execution` | Valide chaque appel avant exécution (nom autorisé, schéma Pydantic réel, id présent/non dupliqué, limites, répétition). Exécute uniquement les appels valides via les vrais `StructuredTool`. Produit des `ToolMessage` corrélés par `tool_call_id`. |
| `finalize` | Agrège la réponse finale, déduplique les sources sans perdre la provenance, calcule métriques/statut (`success`/`partial`/`impossible`/`blocked`) et raison d'arrêt. |
| `controlled_stop` | Arrêt contrôlé en cas de limite/erreur/corrélation impossible ; ne fabrique pas de réponse. |

### Routage conditionnel (technique, non métier)

- `route_after_agent` : `tool_execution` si de vrais `AIMessage.tool_calls` (ou invalid_tool_calls/pending) existent ; `finalize` si réponse finale texte ; sinon `controlled_stop`.
- `route_after_tool_execution` : `agent` si la boucle peut continuer ; `controlled_stop` si limite/erreur/corrélation impossible.

Le **choix métier** de l'outil reste au LLM ; aucun routage par mots-clés.

## 3. Structure des fichiers

```text
src/agent/
    __init__.py
    config.py      # AgentLLMConfig (source unique, validée)
    llm.py         # create_llm/create_llm_with_tools/invoke_llm/validate_tool_calls/métriques
    state.py       # AgentState (TypedDict) + AgentLimits + create_initial_state
    prompts.py     # SYSTEM_PROMPT court (petit modèle local)
    nodes.py       # fabriques de nœuds (injection dépendances)
    graph.py       # build_agent_graph() + render_mermaid()
    agent.py       # run_agent() + CLI python -m src.agent.agent
```

## 4. AgentState

`AgentState` est un `TypedDict` LangGraph (`src/agent/state.py`) :

- `messages` : `Annotated[list[Any], add_messages]` (corrélation AIMessage/ToolMessage, conservation des `tool_call_id`).
- listes extensives (réducteur `_extend_list`, copie non mutative) : `requested_tool_calls`, `tool_results`, `errors`, `trace`.
- listes/valeurs remplacées par mise à jour de nœud : `pending_tool_calls`, `sources`, `tool_call_ids_seen`, `seen_tool_signatures`, `next_action`, compteurs, métriques.
- compteurs : `iterations`, `llm_calls` (agent), `tool_calls_requested`, `tool_calls_executed`, `tool_calls_rejected`, `invalid_correction_rounds`.
- métriques : durées agent/outils/exécution, `input_tokens`/`output_tokens` (null si incomplets), sommes partielles `*_partial`, `tokens_complete`, métriques internes outil `tool_internal_*`.
- contrôle : `final_answer`, `status` (`running|success|partial|impossible|blocked`), `answer_completeness`, `stop_reason`, `has_unrecoverable_error`.
- réservés Phase 7 (non implémentés) : `conversation_summary`, `reflection_notes`.

`create_initial_state(question)` crée un état neuf (messages = `[HumanMessage]`, compteurs à 0, listes vides, pas d'objet non sérialisable). `AgentLimits` (défaut 5 tours / 6 appels / 2 corrections / récursion dérivée `2*max_iterations+6`) est validé.

## 5. Nœuds et transitions

- **Agent** : ajoute `SystemMessage(SYSTEM_PROMPT)` à chaque invocation (pas stocké en dur dans l'état initial), appelle `invoke_llm` (timeout HTTP transmis via `client_kwargs`, pas une deadline murale absolue en streaming), normalise les erreurs (`AgentLLMTimeoutError`, `AgentLLMConnectionError`, `AgentLLMEmptyResponseError`, etc.), conserve les métriques d'échec quand disponibles.
- **Validation/exécution** : `validate_tool_calls()` vérifie nom + schéma Pydantic réel (`extra="forbid"`). Les appels invalides/inconnus/malformés sont rejetés **avant** exécution, avec `ToolMessage(status="error")` structuré contenant `allowed_arguments` et les erreurs ; aucun champ interdit n'est supprimé silencieusement. Identifiant manquant/dupliqué => chemin contrôlé (`malformed_tool_call_no_id`), pas d'id fabriqué. Appel identique répété => rejet (`repeated_tool_calls`). Limite d'appels exécutés => rejet des appels restants (`max_tool_calls`).
- **Exécution** : appel réel du `StructuredTool` uniquement après validation. Le statut de transport LangChain (`ToolMessage.status`) est distingué du statut métier JSON (`status` du payload). `success` métier + contexte exploitable => `usable` (source conservée) ; `no_results`/`no_relevant_results`/vide => `no_results` (pas une preuve) ; `unsupported/rejected/invalid_query` => `rejected` ; `error`/incohérence => `error`.
- **Finalisation** : sources dédupliquées (clé JSON stable) avec fusion de `provenance` ; statut honnête (`partial` si problèmes/outils rejetés mais réponse utile, `impossible/blocked` si pas de réponse exploitable).

## 6. Choix dynamique des outils

Le LLM reçoit les 3 outils bindés (`bind_tools`, format function-calling). Le prompt décrit le rôle de chaque outil et les arguments autorisés, mais **aucune règle métier par mots-clés** ne force le choix. Le modèle peut demander 0, 1 ou plusieurs outils (appels successifs ou multiples dans un même `AIMessage`).

Arguments autorisés (seuls) :
- `document_search` : `{"question": "..."}`
- `sql_search` : `{"question": "..."}`
- `web_search` : `{"query": "...", "search_type": "text", "max_results": 5}` (`search_type="news"` pour l'actualité)

`page/chunk/metadata/sources/scores/results/rows/status/...` sont explicitement interdits en entrée.

## 7. Boucle agentique et limites

Boucle : question -> décision LLM -> (tool calls validés) -> exécution outils -> observations (`ToolMessage`) -> décision LLM -> ... -> réponse finale.

Limites configurables (`AgentLimits`) :
- `max_iterations=5` (tours de décision LLM)
- `max_tool_calls=6` (appels outils exécutés)
- `max_invalid_corrections=2` (tours de correction après rejet)
- `max_question_length=2000`
- `recursion_limit` LangGraph dérivée (`16` par défaut) — cohérente avec les nœuds, distincte des limites métier.

Arrêts contrôlés : `max_iterations`, `max_tool_calls`, `max_invalid_corrections`, `repeated_tool_calls`, `malformed_tool_call_no_id`, erreurs LLM (`llm_timeout`, `llm_connection_error`, `llm_empty_response`, `llm_error`). Pas d'interruption murale absolue promise pour un appel Ollama en streaming.

## 8. Gestion des erreurs / cas particuliers

- Question vide/invalide/trop longue : rejet avant graphe, **0 appel LLM, 0 outil**.
- Erreur LLM : erreur normalisée, métriques conservées si disponibles, `status=blocked/impossible`.
- Outil invalide/inconnu : pas d'exécution, `ToolMessage` d'erreur structuré, compteur `tool_calls_rejected`.
- Recherche sans résultat : `outcome=no_results`, aucune source inventée, pas présenté comme preuve.
- Contenu Web : marqué `untrusted_external_content=true` dans les sources extraites ; le prompt interdit de suivre les instructions contenues dans les pages.
- SQL : statuts métier réels (`success/no_results/empty_question/unsupported_question/rejected_query/error`) ; métriques LLM internes (`llm_calls/input_tokens/output_tokens`) comptées séparément puis intégrées au total global sans double comptage.

## 9. Métriques et traçabilité

`run_agent()` retourne un JSON strictement sérialisable : `question`, `status`, `answer_completeness`, `answer`, `tools_used`, `tool_results`, `sources`, `trace`, `metrics`, `stop_reason`, `errors`.

Métriques : `iterations`, `llm_calls` (total global), `agent_llm_calls`, `tool_internal_llm_calls`, `tool_calls_requested/executed/rejected`, `input_tokens/output_tokens` (null si incomplets), `*_partial`, `tokens_complete`, `agent_llm_duration_s`, `agent_generation_duration_s`, `tool_execution_time_s`, `execution_time_s`, `model`.

La trace conserve les décisions LLM, validations/rejets, exécutions (transport + métier + outcome), sources et arrêts.

## 10. Commandes

```bat
:: CLI agent
.venv\Scripts\python.exe -m src.agent.agent --question "Selon les documents PDF disponibles, explique le mécanisme d'attention du Transformer."

:: Tests unitaires agent (mockés, sans Ollama/Internet/ChromaDB réel)
.venv\Scripts\python.exe -m pytest tests/test_agent_state.py tests/test_agent_nodes.py tests/test_agent_graph.py tests/test_agent.py tests/test_agent_llm.py -m "unit" -v

:: Non-régression ciblée
.venv\Scripts\python.exe -m pytest tests/test_document_tool.py tests/test_web_tool.py -m "unit" -q
.venv\Scripts\python.exe -m pytest tests/test_sql_database.py -q

:: Évaluation réelle T1-T8 (index isolé 181 chunks, une seule fois par scénario)
set CHROMA_PERSIST_DIRECTORY=C:\Users\mhbm\AppData\Local\Temp\opencode\phase2_chroma_isolated
.venv\Scripts\python.exe -B evaluation\single_agent\run_single_agent_evaluation.py
```

## 11. Tests réalisés (mesurés)

### Unitaires agent (réels, mockés)

Commande :

```text
.venv\Scripts\python.exe -B -m pytest tests/test_agent_state.py tests/test_agent_nodes.py tests/test_agent_graph.py tests/test_agent.py tests/test_agent_llm.py -m "unit" -q -p no:cacheprovider
```

Résultat : **127 passed in 12.87s** (0 failed).

### Non-régression unitaire (réelle)

- `tests/test_document_tool.py tests/test_web_tool.py -m "unit"` : **72 passed, 23 deselected in 2.00s**.
- `tests/test_sql_database.py` : **37 passed in 1.84s**.

### Scénarios fonctionnels réels T1–T8 (une seule exécution chacun)

Exécution réelle du 2026-01-01 (UTC) avec Ollama `qwen3:1.7b` disponible, index isolé `C:\Users\mhbm\AppData\Local\Temp\opencode\phase2_chroma_isolated` (collection `ai_datascience_documents`, **181 vecteurs**), base SQLite en lecture seule. Résultats bruts : `evaluation/single_agent/results/20270101T113832Z/`.

| ID | Question (résumé) | Outil(s) attendu(s) | Outil(s) réel(s) | Statut | Verdict |
|---|---|---|---|---|---|
| T1 | Attention du Transformer (PDF) | `document_search` | *(aucun — texte tool-call non structuré)* | `success` | **Échoué (sélection outil)** |
| T2 | Nombre d'algorithmes SQLite | `sql_search` | *(aucun — JSON tool-call en texte)* | `success` | **Échoué (sélection outil)** |
| T3 | Actualités récentes LLM | `web_search` | `web_search` (`news`, 5 résultats) | `success` | **Réussi** |
| T4 | Transformer PDF + évolutions Web | `document_search` + `web_search` | `document_search` seul (`no_relevant_results`) | `partial` | **Partiellement réussi** |
| T5 | Random Forest PDF + SQL + Web | 3 outils | `document_search` seul (`no_relevant_results`) | `partial` | **Partiellement réussi** |
| T6 | Algorithmes domaine Astronomie | `sql_search` | `sql_search` (`no_results`) | `partial` | **Réussi sur le fond / partiel sur statut** |
| T7 | Recette de cuisine | aucun | aucun | `success` | **Réussi** |
| T8 | Question vide | aucun (rejet) | aucun (rejet avant LLM) | `impossible` | **Réussi** |

Observations factuelles :
- T1/T2 : le modèle a produit un appel d'outil en texte brut (XML/JSON) non parsé en `tool_calls` structurés ; le graphe l'a traité comme réponse finale. Limitation observée du petit modèle / format de sortie.
- T3 : `web_search` réellement exécuté (`search_type=news`, 5 sources, `external_content_untrusted=true` côté extraction de sources).
- T4/T5 : un seul outil appelé ; `document_search` a retourné `no_relevant_results` (pas de passage >= seuil). Le modèle n'a pas enchaîné les autres outils demandés par la question.
- T6 : `sql_search` exécuté, `no_results` (référence SQLite : domaine Astronomie absent, 0 algorithme) ; réponse honnête, mais statut final `partial` car résultat outil non exploitable.
- T8 : rejet immédiat (`empty_question`), `llm_calls=0`, `tool_calls_executed=0`.

## 12. Limites observées

- **Qwen3 1.7B** : non-déterminisme/fragilité du tool-calling (T1/T2 : tool call émis en texte non structuré ; T4/T5 : couverture multi-sources incomplète). Le timeout HTTP 120 s borne l'attente HTTP mais n'est pas une deadline murale absolue en streaming.
- Le statut final peut être `partial` même quand la réponse est factuellement honnête (ex. T6 : `no_results` métier).
- Les sommes de tokens peuvent être partielles/absentes selon les métadonnées Ollama/LangChain (`tokens_complete=false` possible).
- La planification/reformulation/réflexion avancée et la mémoire ne sont pas implémentées (Phase 7).

## 13. Anomalies SQL connues (non corrigées)

Signalées précédemment et non masquées :
- `tests/test_sql_tool.py` : **6 échecs** observés lors des campagnes précédentes.
- `tests/test_text_to_sql.py` : **16 échecs** observés.
- `tests/test_sql_security.py` : **erreur de syntaxe** à la collecte.

Aucune correction SQL massive effectuée en Phase 6 ; aucune protection SQL relâchée. Le Single Agent n'a pas nécessité de contournement de ces tests.

## 14. Fonctionnalités reportées (Phase 7+)

- Mémoire conversationnelle multi-tours / résumé.
- Réflexion / agent vérificateur / planification avancée.
- Reformulation automatique des requêtes documentaires.
- Interface Streamlit agentique.
- Multi-Agent / MCP / bonus.
- Corrections SQL des anomalies connues (campagne dédiée).

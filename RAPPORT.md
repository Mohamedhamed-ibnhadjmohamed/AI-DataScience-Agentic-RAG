# Mini-projet Agentic IA — Assistant multi-sources IA & Data Science

Module : Prompt Engineering & Agentic IA — 5e année Génie Informatique DS  
Année universitaire 2026/2027 — Dr Ing Rihab LAAJILI

**Version intégrée — rapport de développement et de validation partielle.**
Les résultats historiques sont ceux fournis dans l'archive; les nouveaux modules
n'ont pas encore été exécutés avec Ollama. Les mesures de comparaison finale
doivent être ajoutées après la campagne locale.

## 1. Problématique et objectif

Un RAG classique récupère des passages de documents indépendamment de la nature
de la question. Il ne peut pas directement interroger une base relationnelle
ni rechercher des informations actualisées. Le projet développe un assistant
spécialisé qui sélectionne dynamiquement ses sources, enchaîne des recherches
et rend explicites les preuves et les limites de ses réponses.

## 2. Architecture

L'architecture Single-Agent est retenue car elle répond au cahier des charges
avec un seul modèle local, plus adapté à des ressources matérielles limitées.
Le graphe LangGraph porte la question, les messages, les observations, les
compteurs, les sources et les erreurs. LangChain expose les trois outils via
StructuredTool. L'agent Qwen3:1.7b sélectionne les outils et leurs arguments.

```mermaid
flowchart LR
    U[Streamlit] --> A[Agent LangGraph]
    A --> D[PDF / Chroma]
    A --> S[SQLite]
    A --> W[DDGS]
    D --> A
    S --> A
    W --> A
    A --> R[Reflection]
    R -->|Recherche supplémentaire| A
    R --> F[Réponse et sources]
```

Détails et garde-fous : `docs/architecture.md`. Le RAG classique reste dans
ses modules initiaux et l'interface compare les modes. La mémoire conserve
les trois échanges précédents, limitée à la session en cours.

## 3. Sources

| Source | Technologie | Contenu |
|---|---|---|
| Documents | ChromaDB, nomic-embed-text | 3 PDF, 36 pages, 181 chunks attendus |
| SQL | SQLite, SQLGlot, Text-to-SQL | domains (4), algorithms (20), applications (30) |
| Web | DDGS texte et actualités | Titres, extraits, URLs, dates si disponibles |

Les sources documentaires sont les articles de Domingos, O'Shea et Nash, et
Vaswani et al. Le manifeste contient les références et conditions de distribution.
Le corpus historique de 380 chunks est conservé à part, exclu du benchmark.
La base relationnelle représente des connaissances et exemples pédagogiques,
non un inventaire d'applications industrielles vérifiées.

## 4. Sécurité et traçabilité

Le SQL généré passe par la validation AST, une liste blanche de tables et
fonctions, une exécution SQLite en lecture seule ainsi que des limites de
ressources. Les arguments d'outils sont contrôlés par Pydantic; les appels
dupliqués sont bornés. Les résultats Web sont des données non fiables.
Le contrôle de réponse vérifie la présence de preuves, et les URLs explicites
doivent être présentes parmi les sources observées. Le contrôle LLM reste
heuristique, notamment pour les faits et pages de PDF. Les traces consignent
décisions, statuts, observations et mesures réellement collectées.

## 5. Résultats historiques et contrôles de cette livraison

La reconstruction SQL à partir des scripts a été exécutée dans un dossier
temporaire : intégrité OK, zéro violation de clés étrangères, 4/20/30 lignes,
contenu conforme à la référence du script. Les fichiers Python compilent.
Une erreur de syntaxe dans test_sql_security.py a été corrigée.

Les essais d'origine du Web ont porté sur 18 requêtes réseau :
13 succès, 5 recherches vides, aucune erreur technique consignée,
latence moyenne 1,726 s. Les graphiques d'origine sont disponibles dans
`evaluation/web/results/20270101T102534Z/figures/`.

### Single-Agent avant l'ajout de Reflection (essais fournis)

| Cas | Outils effectivement utilisés | Durée (s) | Appels LLM | Tokens entrée/sortie | Diagnostic |
|---|---|---:|---:|---|---|
| T1 PDF | aucun | 79,48 | 1 | 2103/73 | appel XML affiché au lieu d'exécution |
| T2 SQL | aucun | 17,32 | 1 | 2101/33 | appel JSON affiché |
| T3 Web | Web | 351,11 | 2 | 7347/552 | recherche réellement effectuée |
| T4 PDF + Web | PDF | 70,09 | 2 | 4733/143 | couverture insuffisante |
| T5 3 sources | PDF | 112,60 | 2 | 4739/275 | couverture insuffisante |
| T6 SQL absent | SQL | 148,99 | 3 | 6032/114 | résultat partiel |
| T7 hors domaine | aucun | 24,93 | 1 | 2098/60 | refus à contrôler |
| T8 vide | aucun | 0,00 | 0 | N/D | entrée rejetée |

Ces données sont tirées de `evaluation/single_agent/results/20270101T113832Z/`.
La moyenne historique de 100,56 s sur huit cas inclut un cas vide. Elle ne
représente pas le temps moyen final ni une preuve de supériorité sur le baseline.
Les statuts success des cas T1/T2 sont trompeurs : aucun outil n'a été exécuté.
L'agent augmenté vise spécifiquement ces défauts par la normalisation bornée
des appels textuels, la réflexion et la reformulation. Son efficacité reste à mesurer.

## 6. Analyse comparative

Le script `evaluation/comparative/run.py` exécute des questions communes avec
le baseline et l'agent. D1–D4 comparent les systèmes sur sources documentaires
identiques; SQL/Web/multi mesurent la valeur ajoutée des autres sources.
Le script mesure temps, appels LLM (dont les appels internes SQL et Reflection),
tokens d'entrée/sortie disponibles, et sources consultées. Il enregistre les
réponses brutes et produit des graphiques. Une grille manuelle mesure qualité,
exactitude, pertinence, hallucinations et fidélité des citations.

| Indicateur | Baseline | Agent documents | Agent multi-sources |
|---|---|---|---|
| Qualité/exactitude/pertinence | À mesurer | À mesurer | À mesurer |
| Hallucinations | À annoter | À annoter | À annoter |
| Temps, appels LLM et tokens | À mesurer | À mesurer | À mesurer |
| Couverture questions complexes | À évaluer | À évaluer | À évaluer |

Les données historiques n'ont pas de campagne baseline appariée dans cette
archive; aucune amélioration quantitative ne peut donc être affirmée.
Les options de génération diffèrent entre la baseline historique et l'agent,
ce qui doit être signalé comme limite de comparabilité. L'agent offre une
couverture potentielle plus large, au prix d'appels supplémentaires, d'une
latence plus élevée et d'une surface d'erreur plus étendue.

## 7. Limites, conclusion et perspectives

Le petit modèle local peut omettre des outils, ignorer des sous-questions ou
produire des citations inexactes. Les recherches DDGS ne sont pas garanties.
La vérification de l'agent est une heuristique et non une preuve de vérité.
Les tests fonctionnels finaux et la campagne comparative locale sont nécessaires
avant déclaration de conformité complète. Les bonus MCP, agent supplémentaire
et architecture alternative ne sont pas réalisés dans cette livraison, car
l'architecture Single-Agent suffit aux exigences obligatoires.

Les perspectives comprennent un modèle plus performant à matériel compatible,
des évaluations répétées, une validation fine des citations, et une architecture
multi-agent comparée expérimentalement.

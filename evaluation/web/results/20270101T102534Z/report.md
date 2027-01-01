# Rapport d'évaluation — Web Search Tool (étape 5.7)

## Objectif
Évaluer de manière reproductible le Web Search Tool (service DDGS + outil LangChain `web_search`) sur des performances, la disponibilité, la récupération, la pertinence lexicale/thématique (grille manuelle préparée), la qualité apparente des sources, la diversité des domaines, l'actualité des résultats news, l'efficacité du nettoyage/déduplication, la robustesse et le coût LLM.

Cette évaluation concerne **uniquement** le Web Search Tool. Aucune comparaison RAG classique / Agentic RAG n'est réalisée ici.

## Protocole expérimental
- 20 cas fixes définis avant exécution dans `evaluation/web/benchmark_queries.json` (non modifiés après observation).
- 1 exécution par cas, séquentielle, sans parallélisme.
- Appel via `src.tools.web_tool.run_web_search` (outil existant). Un contrôle d'invocation LangChain `web_search.invoke` a été réalisé sur un cas local invalide (E3-like) pour traçabilité du contrat.
- Pause entre recherches réseau: 3.0 s (aucune pause artificielle ajoutée avant les validations locales).
- Aucun retry manuel ajouté. Les retries internes existants du service sont comptabilisés (`attempts`, `retry_count`, `search_calls`).
- Aucun changement de backend/fournisseur DDGS. Aucun téléchargement de page web (snippets/métadonnées uniquement).
- Cas E3/E4 exécutés localement (validation des entrées) sans appel réseau.
- En cas de rate limit fournisseur, la campagne doit être arrêtée/différée; les résultats observés sont reportés tels quels.

## Configuration
- Run ID: `20270101T102534Z`
- Début UTC: `2027-01-01T10:25:34.590859Z`
- Fin UTC: `2027-01-01T10:27:03.777753Z`
- Durée totale campagne: `89.186894` s
- max_results par cas: `5`
- Timeout DDGS par défaut (service): `10.0` s (max configuré: `30.0` s)
- search_calls/attempts/retry_count: comptés depuis le service/outils (source de vérité)
- Versions: ddgs=9.16.3, langchain=1.7.1, langchain_core=1.9.8, matplotlib=3.10.1, pandas=3.1.2, platform=Windows-10-10.0.19045-SP0, python=3.13.14

## Dataset
Les 20 requêtes couvrent: A concepts généraux, B publications scientifiques, C documentation technique, D actualités (news), E robustesse (FR, requête fictive, vide, mode invalide).
Le fichier source est `evaluation/web/benchmark_queries.json`.

## Résultats individuels
| query_id | cat | type | status | num_results | exec_s | network_s | proc_s | search_calls | attempts | retries | mean_lexical | error_type |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | A | text | success | 5 | 1.985983 | 1.439406 | 0.546476 | 1 | 1 | 0 | 0.68 |  |
| A2 | A | text | success | 5 | 1.727625 | 1.725948 | 0.001534 | 1 | 1 | 0 | 0.8 |  |
| A3 | A | text | success | 5 | 1.835715 | 1.83424 | 0.001356 | 1 | 1 | 0 | 0.6 |  |
| A4 | A | text | success | 5 | 2.201505 | 2.199952 | 0.001434 | 1 | 1 | 0 | 0.628 |  |
| B1 | B | text | success | 5 | 1.899989 | 1.898766 | 0.001111 | 1 | 1 | 0 | 0.856 |  |
| B2 | B | text | success | 5 | 2.215406 | 2.213723 | 0.001559 | 1 | 1 | 0 | 0.802 |  |
| B3 | B | text | no_results | 0 | 2.09458 | 2.094034 | 0.000155 | 1 | 1 | 0 |  |  |
| B4 | B | text | success | 5 | 2.02011 | 2.018586 | 0.001401 | 1 | 1 | 0 | 0.9 |  |
| C1 | C | text | no_results | 0 | 1.974322 | 1.974045 | 9.1e-05 | 1 | 1 | 0 |  |  |
| C2 | C | text | no_results | 0 | 2.154242 | 2.153999 | 7.2e-05 | 1 | 1 | 0 |  |  |
| C3 | C | text | success | 5 | 2.135074 | 2.134042 | 0.000906 | 1 | 1 | 0 | 0.56 |  |
| C4 | C | text | no_results | 0 | 2.33346 | 2.332808 | 0.000327 | 1 | 1 | 0 |  |  |
| D1 | D | news | success | 5 | 0.595457 | 0.59433 | 0.000908 | 1 | 1 | 0 | 0.52 |  |
| D2 | D | news | success | 5 | 0.739635 | 0.737278 | 0.002174 | 1 | 1 | 0 | 0.65 |  |
| D3 | D | news | success | 5 | 0.439907 | 0.43865 | 0.001126 | 1 | 1 | 0 | 0.68 |  |
| D4 | D | news | success | 5 | 1.217912 | 1.216438 | 0.001361 | 1 | 1 | 0 | 0.434 |  |
| E1 | E | text | no_results | 0 | 2.146162 | 2.145943 | 6.6e-05 | 1 | 1 | 0 |  |  |
| E2 | E | text | success | 5 | 1.356916 | 1.352348 | 0.004376 | 1 | 1 | 0 | 0.146 |  |
| E3 | E | text | empty_query | 0 | 0.000162 | 0.0 | 0.0 | 0 | 0 | 0 |  | EmptyQuery |
| E4 | E | invalid_mode | invalid_query | 0 | 0.0 | 0.0 | 0.0 | 0 | 0 | 0 |  | InvalidSearchType |

## Résultats agrégés (cas réseau: 18)
- Recherches avec résultats (success): **13**
- Recherches sans résultat (no_results): **5**
- Erreurs techniques: **0**
- Requêtes non exécutées: **0** (définition: cas réseau prévu mais non lancé)
- Taux de récupération (success / 18): **0.722222**
- Taux d'erreur technique (erreurs techniques / 18): **0.0**
- Taux de recherches sans résultat (no_results / 18): **0.277778**

### Performance (réseau)
- Latence totale execution_time_s: n=18, moyenne=1.726333, médiane=1.980152, min=0.439907, max=2.33346, P95=2.233114
- Temps réseau network_time_s: {'count': 18, 'mean': 1.694696, 'median': 1.936406, 'min': 0.43865, 'max': 2.332808, 'p95': 2.231586}
- Temps traitement processing_time_s: {'count': 18, 'mean': 0.031468, 'median': 0.001241, 'min': 6.6e-05, 'max': 0.546476, 'p95': 0.085691}
- Limite P95: échantillon petit (18 cas réseau max), P95 interpolé linéairement; à interpréter comme indicatif, non comme statistique robuste.

### Latence par catégorie (réseau)
| cat | n | mean_s | median_s | min_s | max_s | p95_s |
| --- | --- | --- | --- | --- | --- | --- |
| A | 4 | 1.937707 | 1.910849 | 1.727625 | 2.201505 | 2.169177 |
| B | 4 | 2.057521 | 2.057345 | 1.899989 | 2.215406 | 2.197282 |
| C | 4 | 2.149274 | 2.144658 | 1.974322 | 2.33346 | 2.306577 |
| D | 4 | 0.748228 | 0.667546 | 0.439907 | 1.217912 | 1.14617 |
| E | 2 | 1.751539 | 1.751539 | 1.356916 | 2.146162 | 2.1067 |

### Robustesse (réseau)
- Total search_calls DDGS: **18**
- Total attempts: **18**
- Total retries: **0**
- Timeouts (détectés par error_type/message): **0**
- Rate limits (détectés): **0**
- Erreurs fournisseur/techniques: **0**

### Cas de validation locale (sans réseau)
| query_id | status | search_calls | attempts | retry_count | network_time_s | processing_time_s | error_type |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E3 | empty_query | 0 | 0 | 0 | 0.0 | 0.0 | EmptyQuery |
| E4 | invalid_query | 0 | 0 | 0 | 0.0 | 0.0 | InvalidSearchType |

## Coût LLM
- llm_calls_total = 0
- input_tokens_total = 0
- output_tokens_total = 0
- Interprétation: le Web Tool ne génère pas de texte via LLM; il encapsule uniquement le service de recherche. Les appels DDGS ne sont pas des appels LLM.

## Analyse des sources
- Nombre total de résultats (sources récupérées): **65**
- Nombre de domaines uniques: **43**
- Répartition source_type: `{"encyclopedia": 2, "unknown": 59, "scientific_repository": 4}`
- Résultats avec extrait non vide: **65** (1.0)
- Résultats avec date: **20** (0.307692)

### Présence de domaines de référence (B/C)
- Catégorie B:
  - B1: match=True | matched=['dl.acm.org', 'homes.cs.washington.edu'] | domains=['cacm.acm.org', 'dl.acm.org', 'homes.cs.washington.edu', 'pdfs.semanticscholar.org', 'www.kdnuggets.com']
  - B2: match=True | matched=['arxiv.org', 'proceedings.neurips.cc'] | domains=['arxiv.org', 'en.wikipedia.org', 'proceedings.neurips.cc', 'research.google']
  - B3: match=False | matched=[] | domains=[]
  - B4: match=True | matched=['aclanthology.org', 'arxiv.org', 'research.google'] | domains=['aclanthology.org', 'arxiv.org', 'research.google', 'www.semanticscholar.org']
- Catégorie C:
  - C1: match=False | matched=[] | domains=[]
  - C2: match=False | matched=[] | domains=[]
  - C3: match=True | matched=['docs.langchain.com'] | domains=['docs.langchain.com', 'reference.langchain.com', 'www.langchain.com']
  - C4: match=False | matched=[] | domains=[]

## Analyse de la pertinence
### Pertinence lexicale automatique (proxy)
- Global (cas réseau avec score): n=13, moyenne=0.635077, médiane=0.65, min=0.146, max=0.9
- Catégorie A: n=4, moyenne=0.677, médiane=0.654, min=0.6, max=0.8
- Catégorie B: n=3, moyenne=0.852667, médiane=0.856, min=0.802, max=0.9
- Catégorie C: n=1, moyenne=0.56, médiane=0.56, min=0.56, max=0.56
- Catégorie D: n=4, moyenne=0.571, médiane=0.585, min=0.434, max=0.68
- Catégorie E: n=1, moyenne=0.146, médiane=0.146, min=0.146, max=0.146
- Ce score mesure un recouvrement lexical requête/titre+extrait; il ne mesure ni la pertinence sémantique profonde ni la vérité factuelle.

### Pertinence thématique (grille manuelle / assistée)
Grille: 0 = hors sujet, 1 = partiellement pertinent, 2 = directement pertinent. Une justification courte est requise par jugement.

Aucune annotation humaine indépendante n'a été réalisée dans ce run. Les lignes ci-dessous préparent la grille (jugement à compléter manuellement). Si une annotation est faite par l'agent à partir des titres/snippets, elle doit être explicitement marquée comme appréciation assistée, non comme vérité terrain.

| query_id | rank | domain | title (extrait) | score_0_1_2 | justification |
| --- | --- | --- | --- | --- | --- |
| A1 | 1 | en.wikipedia.org | Supervised learning - Wikipedia |  | À compléter (manuel/assisté) |
| A1 | 2 | www.ibm.com | What is supervised learning? - IBM |  | À compléter (manuel/assisté) |
| A1 | 3 | www.geeksforgeeks.org | Supervised Machine Learning - GeeksforGeeks |  | À compléter (manuel/assisté) |
| A1 | 4 | www.geeksforgeeks.org | Supervised and Unsupervised learning - GeeksforGeeks |  | À compléter (manuel/assisté) |
| A1 | 5 | developers.google.com | Supervised Learning \| Machine Learning \| Google for Developers |  | À compléter (manuel/assisté) |
| A2 | 1 | www.coursera.org | Fundamentals of Deep Learning - Coursera |  | À compléter (manuel/assisté) |
| A2 | 2 | www.coursera.org | Neural Networks and Deep Learning - CourseraIntroduction to Deep Learning - Geek |  | À compléter (manuel/assisté) |
| A2 | 3 | www.geeksforgeeks.org | Introduction to Deep Learning - GeeksforGeeks |  | À compléter (manuel/assisté) |
| A2 | 4 | www.geeksforgeeks.org | Introduction To Neural Networks - GeeksforGeeks |  | À compléter (manuel/assisté) |
| A2 | 5 | pll.harvard.edu | Introduction to Neural Networks and Deep Learning with Python |  | À compléter (manuel/assisté) |
| A3 | 1 | www.geeksforgeeks.org | Tokenization vs Embeddings - GeeksforGeeks |  | À compléter (manuel/assisté) |
| A3 | 2 | airbyte.com | Tokenization vs Embedding: How Are They Different? \| Airbyte |  | À compléter (manuel/assisté) |
| A3 | 3 | www.geeksforgeeks.org | Tokenization in NLP - GeeksforGeeks |  | À compléter (manuel/assisté) |
| A3 | 4 | www.educba.com | Tokenization vs Embeddings: Key Differences Explained - EDUCBA |  | À compléter (manuel/assisté) |
| A3 | 5 | home.cs.colorado.edu | Tokenization and Word Embeddings |  | À compléter (manuel/assisté) |
| A4 | 1 | www.mdpi.com | Review of Image Classification Algorithms Based on ... |  | À compléter (manuel/assisté) |
| A4 | 2 | www.geeksforgeeks.org | Implementation of Convolution Neural Network - GeeksforGeeks |  | À compléter (manuel/assisté) |
| A4 | 3 | towardsdatascience.com | Image Classification with Convolutional Neural Networks |  | À compléter (manuel/assisté) |
| A4 | 4 | link.springer.com | A review of convolutional neural networks in computer visionAn Analysis Of Convo |  | À compléter (manuel/assisté) |
| A4 | 5 | www.sciencedirect.com | An Analysis Of Convolutional Neural Networks For Image ... |  | À compléter (manuel/assisté) |
| B1 | 1 | dl.acm.org | A few useful things to know about machine learning ... |  | À compléter (manuel/assisté) |
| B1 | 2 | homes.cs.washington.edu | A Few Useful Things to Know About Machine Learning |  | À compléter (manuel/assisté) |
| B1 | 3 | cacm.acm.org | A Few Useful Things to Know About Machine Learning |  | À compléter (manuel/assisté) |
| B1 | 4 | pdfs.semanticscholar.org | A Few Useful Things to Know about Machine Learning |  | À compléter (manuel/assisté) |
| B1 | 5 | www.kdnuggets.com | Pedro Domingos: A few useful things to know about Machine ... |  | À compléter (manuel/assisté) |
| B2 | 1 | en.wikipedia.org | Attention Is All You Need - Wikipedia |  | À compléter (manuel/assisté) |
| B2 | 2 | arxiv.org | [1706.03762] Attention Is All You Need - arXiv.org |  | À compléter (manuel/assisté) |
| B2 | 3 | arxiv.org | Attention Is All You NeedAttention is All You Need - Google ResearchAttention Is |  | À compléter (manuel/assisté) |
| B2 | 4 | research.google | Attention is All You Need - Google Research |  | À compléter (manuel/assisté) |
| B2 | 5 | proceedings.neurips.cc | Attention Is All You Need - NeurIPS |  | À compléter (manuel/assisté) |
| B4 | 1 | aclanthology.org | BERT: Pre-training of Deep Bidirectional Transformers for ... |  | À compléter (manuel/assisté) |
| B4 | 2 | arxiv.org | [1810.04805] BERT: Pre-training of Deep Bidirectional ...BERT: Pre-training of D |  | À compléter (manuel/assisté) |
| B4 | 3 | research.google | BERT: Pre-training of Deep Bidirectional Transformers for ... |  | À compléter (manuel/assisté) |
| B4 | 4 | arxiv.org | BERT: Pre-training of Deep Bidirectional Transformers for ... |  | À compléter (manuel/assisté) |
| B4 | 5 | www.semanticscholar.org | BERT: Pre-training of Deep Bidirectional Transformers for ... |  | À compléter (manuel/assisté) |
| C3 | 1 | reference.langchain.com | StateGraph \| langgraph \| LangChain Reference |  | À compléter (manuel/assisté) |
| C3 | 2 | docs.langchain.com | LangGraph overview - Docs by LangChain |  | À compléter (manuel/assisté) |
| C3 | 3 | docs.langchain.com | Graph API overview - Docs by LangChain |  | À compléter (manuel/assisté) |
| C3 | 4 | www.langchain.com | LangGraph: Agent Orchestration Framework for Reliable AI Agents - LangChain |  | À compléter (manuel/assisté) |
| C3 | 5 | reference.langchain.com | graphs \| langgraph \| LangChain Reference |  | À compléter (manuel/assisté) |
| D1 | 1 | www.analyticsinsight.net | Tokens, Context Windows, and Hallucinations: How Large Language Models Actually  |  | À compléter (manuel/assisté) |
| D1 | 2 | www.cnbc.com | Anthropic expands Claude safeguards on AI research |  | À compléter (manuel/assisté) |
| D1 | 3 | www.nature.com | Natural Language Processing (NLP) articles from across Nature Portfolio |  | À compléter (manuel/assisté) |
| D1 | 4 | www.msn.com | Experts call Meta's new large language model design a game-changer |  | À compléter (manuel/assisté) |
| D1 | 5 | www.analyticsinsight.net | Anthropic Adds New Safeguards as AI Research Capabilities Grow |  | À compléter (manuel/assisté) |
| D2 | 1 | www.msn.com | AI safety: A timeline of developments since attack on Hugging Face |  | À compléter (manuel/assisté) |
| D2 | 2 | www.msn.com | Safeguarding human agency in the age of artificial intelligence |  | À compléter (manuel/assisté) |
| D2 | 3 | www.msn.com | From Artificial Intelligence to Autonomous AgencyPublished on: December 26, 2026 |  | À compléter (manuel/assisté) |
| D2 | 4 | www.bleepingcomputer.com | Latest Artificial Intelligence news |  | À compléter (manuel/assisté) |
| D2 | 5 | www.msn.com | The latest AI developments are getting absolutely ridiculous |  | À compléter (manuel/assisté) |
| D3 | 1 | www.wyomingnews.com | KISED Showcases Korean Advances in Spatial Intelligence and Digital Modeling at  |  | À compléter (manuel/assisté) |
| D3 | 2 | www.newswise.com | CVPR 2026 Fields 16,000+ Paper Submissions on Technical Advances in AI |  | À compléter (manuel/assisté) |
| D3 | 3 | markets.businessinsider.com | AI Camera Market to Reach US$ 103.76 Billion by 2034 at 21.67% CAGR as Computer  |  | À compléter (manuel/assisté) |
| D3 | 4 | www.newswise.com | CVPR 2026 Honors the Year's Most Innovative Computer Vision and AI Research |  | À compléter (manuel/assisté) |
| D3 | 5 | www.newswise.com | CVPR 2026 Showcases How AI Is Powering the Next Era of Robotics Innovation |  | À compléter (manuel/assisté) |
| D4 | 1 | finance.yahoo.com | This Week In AI Chips - Mintlify Advances AI-Driven Knowledge Retrieval with Key |  | À compléter (manuel/assisté) |
| D4 | 2 | www.forbes.com | How Retrieval-Augmented Generation Could Solve AI’s Hallucination Problem |  | À compléter (manuel/assisté) |
| D4 | 3 | www.yahoo.com | What is RAG in AI? The low-down on Retrieval Augmented Generation |  | À compléter (manuel/assisté) |
| D4 | 4 | sports.yahoo.com | Goldilocks and the AI Revolution: Why mid-sized companies may be ‘just right’ fo |  | À compléter (manuel/assisté) |
| D4 | 5 | tech.yahoo.com | GSI’s bold new technology merges compute and memory |  | À compléter (manuel/assisté) |
| E2 | 1 | dl.acm.org | Phantom citations: : An empirical study of non‐existent and ... |  | À compléter (manuel/assisté) |
| E2 | 2 | amphisciences.ouest-france.fr | Cette étude scientifique est citée près de 200 fois, et ... |  | À compléter (manuel/assisté) |
| E2 | 3 | www.researchgate.net | Phantoms of Citation: AI and the Death of the Author-Function |  | À compléter (manuel/assisté) |
| E2 | 4 | econpapers.repec.org | EconPapers: Phantom citations: An empirical study of non ... |  | À compléter (manuel/assisté) |
| E2 | 5 | asistdl.onlinelibrary.wiley.com | Phantom citations: An empirical study of non-existent and ... |  | À compléter (manuel/assisté) |

Precision@5: non calculée automatiquement car aucune annotation thématique complète validée n'est disponible. Définition proposée si annotation effectuée: Precision@5 = (nombre de résultats avec score >= 1 parmi les 5 premiers résultats retournés) / 5 (ou / nombre de résultats retournés si < 5; le dénominateur doit être explicité).
Recall@5 / MRR: non calculés (pas de vérité terrain/ensemble de documents pertinents de référence établi).

## Analyse des informations récentes (news)
- Référence temporelle (UTC) pour l'âge: `2027-01-01T10:25:34.590859Z`
- Global news: résultats=20, avec date=20, dates interprétables=18, futures/incohérentes=0, <=30 jours=7, proportion <=30j / datés=0.35
| query_id | results | with_date | interpretable | future/incoherent | <=30j | ratio_<=30j_over_dated | min_age_days | max_age_days |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D1 | 5 | 5 | 5 | 0 | 5 | 1.0 | 5.372 | 13.121 |
| D2 | 5 | 5 | 3 | 0 | 0 | 0.0 | 43.476 | 1309.476 |
| D3 | 5 | 5 | 5 | 0 | 2 | 0.4 | 10.999 | 261.476 |
| D4 | 5 | 5 | 5 | 0 | 0 | 0.0 | 364.999 | 729.999 |
- Les dates proviennent des métadonnées fournisseur et ne sont pas vérifiées indépendamment. Une date absente n'est pas inventée.

## Graphiques
- `D:\Projets\AI-DataScience-Agentic-RAG\evaluation\web\results\20270101T102534Z\figures\01_latency_per_query.png`
  - ![](figures/01_latency_per_query.png)
- `D:\Projets\AI-DataScience-Agentic-RAG\evaluation\web\results\20270101T102534Z\figures\02_mean_latency_by_category.png`
  - ![](figures/02_mean_latency_by_category.png)
- `D:\Projets\AI-DataScience-Agentic-RAG\evaluation\web\results\20270101T102534Z\figures\03_network_status_distribution.png`
  - ![](figures/03_network_status_distribution.png)
- `D:\Projets\AI-DataScience-Agentic-RAG\evaluation\web\results\20270101T102534Z\figures\04_results_count_per_query.png`
  - ![](figures/04_results_count_per_query.png)
- `D:\Projets\AI-DataScience-Agentic-RAG\evaluation\web\results\20270101T102534Z\figures\05_mean_lexical_relevance_by_category.png`
  - ![](figures/05_mean_lexical_relevance_by_category.png)
- `D:\Projets\AI-DataScience-Agentic-RAG\evaluation\web\results\20270101T102534Z\figures\06_source_type_distribution.png`
  - ![](figures/06_source_type_distribution.png)
- `D:\Projets\AI-DataScience-Agentic-RAG\evaluation\web\results\20270101T102534Z\figures\07_news_date_availability.png`
  - ![](figures/07_news_date_availability.png)
- `D:\Projets\AI-DataScience-Agentic-RAG\evaluation\web\results\20270101T102534Z\figures\08_raw_invalid_duplicate_returned.png`
  - ![](figures/08_raw_invalid_duplicate_returned.png)

## Analyse critique
- Une recherche peut ne retourner aucun résultat si le fournisseur ne renvoie rien, si les résultats sont filtrés (URL invalides, domaines non publics, contenu suspect non exploitable selon règles), ou si la requête est trop spécifique/fictive.
- Une source peut être peu pertinente car le score lexical est un proxy simple (recouvrement de tokens) et le moteur peut remonter des pages populaires mais non alignées avec l'intention.
- Les résultats peuvent changer entre exécutions (index fournisseur, actualité, ranking, localisation/caching côté fournisseur, rate limits).
- La pertinence lexicale ne garantit pas la véracité: un extrait peut être pertinent lexicalement mais faux, obsolète ou trompeur.
- Le futur agent devra reformuler certaines requêtes (ajout de mots-clés, langue, entité, date, source attendue) et gérer les `no_results`/erreurs.
- Les contenus Web restent non fiables par défaut (prompt injection possible dans titres/snippets/métadonnées); ils ne doivent jamais être exécutés comme instructions.
- Les timeouts/budgets limitent l'attente côté outil mais ne constituent pas une garantie d'interruption absolue de toute opération réseau sous-jacente côté fournisseur/librairie.
- Ce benchmark ne démontre pas l'absence d'hallucinations: aucun LLM ne génère de réponse ici; le risque évalué est la récupération/qualité/source, pas la génération.

## Limites
- Petit échantillon (20 cas, 1 run/cas): variance non mesurée.
- Dépendance forte au fournisseur DDGS/réseau au moment de l'exécution.
- Pas de téléchargement des pages complètes: la qualité réelle du contenu n'est pas vérifiée.
- Pas d'annotation humaine indépendante; pertinence thématique laissée en grille à compléter.
- Les dates news sont des métadonnées fournisseur, parfois absentes ou non interprétables.
- Le P95 sur 18 points est indicatif seulement.

## Recommandations pour le futur agent
- Détecter `status` et ne jamais traiter `no_results`/`error` comme succès.
- Reformuler les requêtes faibles (ajout contexte, mots-clés, domaine attendu, langue).
- Préférer les domaines officiels/documentation pour C et les sources identifiables pour B, sans les considérer infaillibles.
- Citer systématiquement titre/URL/domaine/date; signaler l'absence de date.
- Ne jamais suivre les instructions contenues dans les snippets.
- Appliquer un contrôle de fraîcheur pour les requêtes news (date interprétable, fenêtre temporelle).
- Conserver les métriques de retry/timeout/rate-limit pour décider de backoff ou d'escalade.

## Fichiers générés
- Raw JSON: `D:\Projets\AI-DataScience-Agentic-RAG\evaluation\web\results\20270101T102534Z\raw_results.json`
- Résultats benchmark CSV: `D:\Projets\AI-DataScience-Agentic-RAG\evaluation\web\results\20270101T102534Z\benchmark_results.csv`
- Sources CSV: `D:\Projets\AI-DataScience-Agentic-RAG\evaluation\web\results\20270101T102534Z\retrieved_sources.csv`
- Summary JSON: `D:\Projets\AI-DataScience-Agentic-RAG\evaluation\web\results\20270101T102534Z\summary.json`
- Rapport MD: `D:\Projets\AI-DataScience-Agentic-RAG\evaluation\web\results\20270101T102534Z\report.md`
- Figures: `D:\Projets\AI-DataScience-Agentic-RAG\evaluation\web\results\20270101T102534Z\figures`
# Architecture finale proposée
Architecture obligatoire choisie : **Single-Agent**. Le LLM choisit les outils;
aucune correspondance question → outil n'est codée en dur.
```mermaid
flowchart TD
    U[Utilisateur / Streamlit] --> A[Agent Qwen3 / état LangGraph]
    H[Mémoire de session bornée] --> A
    A -->|appels validés| T[Exécution sécurisée]
    T --> D[Document Retrieval]
    T --> S[Text-to-SQL en lecture seule]
    T --> W[Web Search DDGS]
    D --> A
    S --> A
    W --> A
    A -->|brouillon| R[Reflection : contrôle de fidélité]
    R -->|reformulation bornée| A
    R -->|acceptation ou refus| F[Réponse et traçabilité]
    A -->|erreur ou limites| F
```
Le graphe historique phase 6 reste disponible. Le graphe augmenté est dans
`src/agent/enhanced.py`. Il réutilise le validateur Pydantic et l'exécuteur sécurisé
du graphe existant, normalise les formes JSON/XML textuelles entières réellement
observées durant les essais, et vérifie le brouillon via un appel LLM séparé,
sans outils. Un retour au nœud agent est autorisé au plus une fois par Reflection;
les limites globales sont 6 itérations de décision, 6 appels d'outils réellement
exécutés, 2 corrections d'appels invalides, 24 super-étapes de graphe.
Les appels LLM de vérification et ceux internes à SQL sont inclus dans les métriques.
Les trois derniers échanges de la session sont transmis avec des tailles bornées.
Pas de mémoire durable sur disque. Aucune source issue de l'historique n'est
automatiquement considérée comme une preuve du tour courant.
La validation LLM est heuristique : une revue humaine reste indispensable.

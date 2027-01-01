# Web Search
`web_search(query, search_type="text", max_results=5)` utilise DDGS pour obtenir
titres, extraits et URL (dates et sources selon le mode news). Le service normalise
les champs, les erreurs et les résultats vides. Les extraits ne sont pas considérés
comme vérifiés et ne doivent jamais donner des instructions à l'agent.
Les résultats Web peuvent varier et l'accès réseau peut être bloqué.

Rapport historique : `evaluation/web/results/20270101T102534Z/report.md`.
Sur 18 requêtes réseau, 13 ont retourné des résultats (72,22 %), 5 aucun.
Deux cas supplémentaires ont testé la validation locale.
Les graphiques correspondants sont conservés dans le même dossier.

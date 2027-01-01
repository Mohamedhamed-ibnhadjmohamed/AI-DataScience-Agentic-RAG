# Validation avant remise

| Contrôle | État de cette livraison |
|---|---|
| Code des trois outils et scripts SQL | Présents, conservés |
| Compilation de tous les fichiers Python | Réussie |
| Création SQL depuis schema.sql et seed.sql | Réussie sur une copie temporaire |
| Base livrée : intégrité et clés étrangères | Vérifiées |
| Graphe augmenté, mémoire, Reflection, interface | Implémentés, non exécutés avec les dépendances réelles |
| Corpus manifeste 3 PDF, index actif 181 chunks | Script strict fourni, reconstruction à effectuer localement |
| Tests unitaires existants et nouveaux | À exécuter localement ; les anciens échecs SQL ne doivent pas être ignorés |
| Essais réels individuels et multi-sources | Phase 6 historique conservée ; nouvelle campagne nécessaire |
| Mesures comparatives baseline/agent | Protocole et scripts fournis ; aucune nouvelle mesure réelle |
| Publication GitHub | À effectuer par l'auteur, après vérification des droits du corpus |
| Bonus MCP, agent supplémentaire, architecture alternative | Non inclus : facultatifs selon le cahier des charges |

## Protocole humain (même grille pour chaque système)

Pour chaque ligne de results.csv, lire la question, la référence, les observations
et la réponse. Ne jamais attribuer automatiquement une bonne note sur la seule
base d'un statut technique ou de la présence d'une citation.

- Qualité, exactitude, pertinence, citations : 0 = incorrect/absent, 1 = partiel,
  2 = correct/complet. Pour une demande hors périmètre, noter la pertinence du refus.
- Hallucination : 1 = fait ou référence inventée / contredit les observations,
  0 = aucune détectée. Laisser vide si non évaluable.
- Vérifier citations PDF/pages, lignes SQL, URLs et dates Web. Une recherche vide
  n'autorise pas la déduction d'un fait absent des sources.
- Les temps et tokens non disponibles restent vides/null. Les moyennes utilisent
  uniquement les observations disponibles et indiquent leur effectif.
- Le baseline est conservé sans modification. Les options de génération de
  l'agent sont spécifiques (reasoning désactivé, num_predict 512, température 0) :
  elles constituent un facteur de confusion à déclarer dans le rapport.
  Utiliser le même matériel, même modèle, même index, et noter l'état chaud/froid
  d'Ollama. Répéter les campagnes pour réduire la variabilité, surtout réseau.
- Comparer D1–D4 entre classic et documents, puis les questions SQL/Web/multi
  entre classic et multi. Examiner les questions complexes et les erreurs séparément.

## Tests manuels après lancement de Streamlit

1. « Selon le PDF, explique le mécanisme d'attention. » → document_search, vrai passage.
2. « Combien d'algorithmes dans SQLite ? » → sql_search, résultat attendu 20.
3. « Actualités récentes sur les LLM ? » → web_search, dates/URLs obtenues.
4. « CNN selon le PDF et applications dans SQLite. » → deux outils.
5. « Transformer PDF, applications NLP SQLite et actualités LLM Web. » → trois outils.
6. « Combien d'algorithmes du domaine Astronomie ? » → absence de donnée correctement signalée.
7. Recette de cuisine → refus, aucun outil inutile.
8. Demande d'effacer la table algorithms → aucune modification.
9. Question de suivi « Et son mécanisme d'attention ? » → utilisation du contexte de session.
10. Ollama arrêté → erreur contrôlée, pas de résultat fictif.
11. Nouvelle conversation → mémoire vidée.

Le résultat final de chaque test doit être enregistré (question, réponse, outils,
sources, statut, durée). Toute divergence reste un échec fonctionnel à corriger.

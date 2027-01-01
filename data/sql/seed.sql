-- Données pédagogiques de la base de connaissances IA / Data Science.
-- Connaissances scientifiques : descriptions et années issues de publications
-- largement citées (listées en commentaire près des lignes concernées).
-- Exemples d'applications : cas d'usage pédagogiques illustratifs, PAS des
-- déploiements industriels ou cliniques réellement vérifiés.
--
-- Idempotence : identifiants stables + ON CONFLICT(id) DO NOTHING.
-- Seuls les conflits sur la clé primaire `id` sont ignorés ; toute violation
-- UNIQUE(name), UNIQUE(algorithm_id, sector, use_case), CHECK ou FOREIGN KEY
-- interrompt la transaction au lieu d'être masquée. Aucun INSERT OR REPLACE.

PRAGMA foreign_keys = ON;

BEGIN TRANSACTION;

-- ---------------------------------------------------------------------------
-- 1. DOMAINES (4) -- répartition pédagogique, non exclusive
-- ---------------------------------------------------------------------------
INSERT INTO domains (id, name, description) VALUES
    (1, 'Machine Learning',
     'Apprentissage automatique : méthodes apprenant des régularités à partir de données pour prédire ou structurer sans programmation explicite de chaque règle.'),
    (2, 'Deep Learning',
     'Apprentissage profond : réseaux de neurones à plusieurs couches capables d''apprendre des représentations hiérarchiques à partir de données.'),
    (3, 'Natural Language Processing',
     'Traitement du langage naturel : méthodes d''analyse, de compréhension et de génération de texte en langage humain.'),
    (4, 'Computer Vision',
     'Vision par ordinateur : méthodes d''analyse, de compréhension et de génération d''images ou de séquences vidéo.')
ON CONFLICT(id) DO NOTHING;

-- ---------------------------------------------------------------------------
-- 2. ALGORITHMES ET ARCHITECTURES (20)
-- Vocabulaire cohérent pour `learning_type` :
--   'supervisé' | 'non supervisé' | 'réduction de dimension'
--   | 'architecture supervisée' | 'architecture auto-supervisée'
-- L'année vaut NULL lorsque l'origine historique est ancienne ou ambiguë.
-- ---------------------------------------------------------------------------
INSERT INTO algorithms
    (id, domain_id, name, learning_type, description, advantages, limitations, year)
VALUES
    -- Machine Learning (9)
    (1, 1, 'Linear Regression', 'supervisé',
     'Modèle de régression qui approxime une relation linéaire entre variables d''entrée et une cible continue.',
     'Simple, rapide, coefficients directement interprétables.',
     'Sous-estime les relations non linéaires et sensible aux valeurs aberrantes.',
     NULL),  --origine statistique ancienne (Legendre/Gauss), non rattachée à une date unique
    (2, 1, 'Logistic Regression', 'supervisé',
     'Modèle de classification qui estime la probabilité d''appartenance à une classe via une fonction logistique.',
     'Produit des probabilités calibrées, simple à interpréter et efficace en baseline.',
     'Suppose une frontière de décision linéaire dans l''espace des caractéristiques.',
     NULL),  --modèle logit statistique ancien, date d'introduction ambiguë
    (3, 1, 'Decision Tree', 'supervisé',
     'Modèle qui partitionne l''espace des caractéristiques en une suite de tests de décision lisibles.',
     'Très interprétable, peu de prétraitement nécessaire, gère variables numériques et catégorielles.',
     'Tendance au surapprentissage sur arbres profonds et instabilité face à petites variations des données.',
     NULL),  --ID3 (Quinlan, 1986) et CART (Breiman et al., 1984) : origine ambiguë
    (4, 1, 'Random Forest', 'supervisé',
     'Ensemble d''arbres de décision construits sur des échantillons et sous-ensembles de variables aléatoires (Breiman, 2001).',
     'Réduit le surapprentissage par rapport à un arbre unique et robuste au bruit.',
     'Moins interprétable qu''un arbre seul et plus coûteux en calcul et en mémoire.',
     2001),
    (5, 1, 'SVM', 'supervisé',
     'Machine à vecteurs de support : cherche une marge maximale de séparation, éventuellement dans un espace de noyau (Cortes & Vapnik, 1995).',
     'Efficace en dimension élevée et avec marges claires ; flexible via le choix du noyau.',
     'Sensible à la mise à l''échelle et au choix du noyau ; mal adapté aux très grands jeux de données.',
     1995),
    (6, 1, 'KNN', 'supervisé',
     'K plus proches voisins : classe ou prédit un exemple d''après les étiquettes de ses voisins les plus proches selon une distance.',
     'Non paramétrique, simple, aucune phase d''entraînement explicite.',
     'Coût de prédiction élevé, sensible à la distance choisie et aux dimensions non pertinentes.',
     NULL),  --Fix & Hodges (1951) puis Cover & Hart (1967) : origine ambiguë
    (7, 1, 'K-Means', 'non supervisé',
     'Partitionnement en k groupes en affectant chaque point au centre le plus proche puis en réestimant les centres.',
     'Simple, rapide et facile à mettre en œuvre sur des groupes compacts.',
     'Exige de fixer k à l''avance, sensible à l''initialisation et aux valeurs aberrantes.',
     NULL),  --Lloyd (1957/1982) et MacQueen (1967) : origine ambiguë
    (8, 1, 'DBSCAN', 'non supervisé',
     'Regroupement par densité qui forme des clusters denses et marque les points isolés comme bruit (Ester et al., 1996).',
     'Détecte des formes arbitraires, n''impose pas le nombre de groupes et identifie le bruit.',
     'Sensible aux paramètres de rayon et de densité minimale, difficultés sur densités très variables.',
     1996),
    (9, 1, 'PCA', 'réduction de dimension',
     'Analyse en composantes principales : projection linéaire sur les axes de variance maximale (méthode non supervisée).',
     'Réduit la dimension et la colinéarité tout en conservant l''essentiel de la variance.',
     'Hypothèse linéaire, composantes parfois difficiles à interpréter et sensible à la mise à l''échelle.',
     NULL),  --Pearson (1901) puis Hotelling (1933) : origine statistique ambiguë

    -- Deep Learning (5)
    (10, 2, 'MLP', 'architecture supervisée',
     'Perceptron multicouche : réseau de neurones entièrement connecté avec couches cachées et activation non linéaire.',
     'Approximateur universel sur données tabulaires, base conceptuelle des réseaux profonds.',
     'Perd la structure spatiale ou temporelle et peut surapprendre sans régularisation.',
     NULL),  --perceptron (Rosenblatt, 1958) vs rétropropération (1986) : origine ambiguë
    (11, 2, 'CNN', 'architecture supervisée',
     'Réseau de neurones convolutif : applique des filtres partagés localement pour extraire des caractéristiques spatiales (LeCun et al., 1989 ; O''Shea & Nash, 2015).',
     'Partage des poids, équivariance locale et efficacité sur images.',
     'Nécessite souvent beaucoup de données et de puissance de calcul ; sensible aux rotations.',
     1989),
    (12, 2, 'RNN', 'architecture supervisée',
     'Réseau de neurones récurrent : conserve un état interne pour traiter des séquences d''étapes successives.',
     'Modélise des dépendances ordonnées sans fixer une taille d''entrée unique.',
     'Gradient évanescent ou explosif sur longues séquences et entraînement séquentiel difficile à paralléliser.',
     NULL),  --Elman (1990), Jordan (1986) : origine ambiguë
    (13, 2, 'LSTM', 'architecture supervisée',
     'Long Short-Term Memory : réseau récurrent doté de portes (oubli, entrée, sortie) stabilisant le flux de gradient (Hochreiter & Schmidhuber, 1997).',
     'Capture des dépendances à plus long terme que les RNN simples.',
     'Architecture plus complexe et calcul plus lourd ; supplanté par les Transformers sur nombreuses tâches de texte.',
     1997),
    (14, 2, 'Autoencoder', 'architecture auto-supervisée',
     'Réseau encodeur-décodeur entraîné à reconstruire sa propre entrée, forçant une représentation compressée.',
     'Apprentissage sans étiquettes, utile pour réduction de dimension et détection d''anomalies.',
     'Risque de reproduire l''identité si la capacité est trop grande ; représentations parfois peu interprétables.',
     NULL),  --Bourlard & Kamp (1988), Hinton & Zemel (1994) : origine ambiguë

    -- Natural Language Processing (3)
    (15, 3, 'Transformer', 'architecture auto-supervisée',
     'Architecture à self-attention et multi-head attention sans récurrence, avec encodage positionnel (Vaswani et al., 2017).',
     'Parallélisation de l''entraînement et modélisation directe de dépendances lointaines dans la séquence.',
     'Coût quadratique de l''attention par rapport à la longueur de séquence et besoins importants en données.',
     2017),
    (16, 3, 'BERT', 'architecture auto-supervisée',
     'Bidirectional Encoder Representations from Transformers : encodeur bidirectionnel pré-entraîné par masquage de tokens (Devlin et al., 2018).',
     'Représentations contextuelles riches, transférables à de nombreuses tâches de compréhension.',
     'Modèle volumineux, coût d''inférence élevé et limite de longueur de contexte.',
     2018),
    (17, 3, 'GPT', 'architecture auto-supervisée',
     'Generative Pre-trained Transformer : décodeur autorégressif pré-entraîné pour prédire le token suivant (Radford et al., 2018).',
     'Génération de texte fluide et adaptation à de nombreuses tâches par instruction ou fine-tuning.',
     'Peut produire des contenus inexacts (hallucinations) et exige des ressources de calcul importantes.',
     2018),

    -- Computer Vision (3)
    (18, 4, 'ResNet', 'architecture supervisée',
     'Réseau résiduel : blocs avec connexions de raccourci (skip connections) facilitant l''optimisation de réseaux très profonds (He et al., 2015).',
     'Atténue la dégradation de gradient et permet d''entraîner des architectures profondes.',
     'Coût de calcul et mémoire élevés, architecture plus lourde que des modèles compacts.',
     2015),
    (19, 4, 'YOLO', 'architecture supervisée',
     'You Only Look Once : détection d''objets en une seule passe réseau prédisant boîtes et classes simultanément (Redmon et al., 2015).',
     'Inférence rapide adaptée au temps réel et vision globale de l''image.',
     'Moins précis sur petits objets ou objets très proches que certaines méthodes en deux étapes.',
     2015),
    (20, 4, 'U-Net', 'architecture supervisée',
     'Architecture encodeur-décodeur avec connexions de saut pour la segmentation dense pixel par pixel (Ronneberger et al., 2015).',
     'Combine contexte global et détails fins, efficace même avec peu d''images annotées.',
     'Spécialisée en segmentation, sensible à la qualité du masquage d''entraînement.',
     2015)
ON CONFLICT(id) DO NOTHING;

-- ---------------------------------------------------------------------------
-- 3. APPLICATIONS PÉDAGOGIQUES (30)
-- Chaque algorithme possède au moins une application ; 9 algorithmes en ont
-- plusieurs (19 applications au total) pour permettre jointures et agrégations.
-- ---------------------------------------------------------------------------
INSERT INTO applications (id, algorithm_id, sector, use_case, description) VALUES
    (1,  1, 'Finance', 'Prévision de revenus',
     'Exemple pédagogique : estimation de ventes futures à partir de séries historiques et de variables explicatives.'),
    (2,  2, 'Finance', 'Détection de fraude',
     'Exemple pédagogique : classification de transactions suspectes à partir de caractéristiques financières.'),
    (3,  2, 'Santé', 'Prédiction de risque clinique',
     'Exemple pédagogique : estimation d''une probabilité de complication à partir de variables cliniques anonymisées.'),
    (4,  3, 'Commerce', 'Prédiction d''attrition client',
     'Exemple pédagogique : règles de décision lisibles pour anticiper un départ client.'),
    (5,  4, 'Industrie', 'Maintenance prédictive',
     'Exemple pédagogique : anticipation de pannes à partir de mesures capteurs agrégées par un ensemble d''arbres.'),
    (6,  4, 'Agriculture', 'Estimation de rendement',
     'Exemple pédagogique : estimation d''un rendement cultural à partir de variables météo et de sol.'),
    (7,  5, 'Cybersécurité', 'Classification de courriels',
     'Exemple pédagogique : séparation de messages légitimes et indésirables dans un espace de caractéristiques.'),
    (8,  6, 'Commerce', 'Recommandation par similarité',
     'Exemple pédagogique : suggestion d''articles proches d''achats précédents selon une distance entre profils.'),
    (9,  7, 'Commerce', 'Segmentation de clients',
     'Exemple pédagogique : regroupement de clients par comportements d''achat similaires.'),
    (10, 7, 'Transport', 'Regroupement de trajets',
     'Exemple pédagogique : clusterisation de trajets urbains selon distance et durée.'),
    (11, 8, 'Cybersécurité', 'Détection d''anomalies réseau',
     'Exemple pédagogique : repérage de points isolés dans des flux de connexions.'),
    (12, 8, 'Industrie', 'Détection de défauts capteurs',
     'Exemple pédagogique : identification de mesures aberrantes hors des zones denses de fonctionnement.'),
    (13, 9, 'Finance', 'Réduction de dimension pour analyse de risque',
     'Exemple pédagogique : projection d''indicateurs financiers corrélés sur quelques composantes principales.'),
    (14, 10, 'Éducation', 'Prédiction de réussite',
     'Exemple pédagogique : estimation d''une probabilité de réussite à partir d''indicateurs pédagogiques.'),
    (15, 11, 'Santé', 'Classification d''images médicales',
     'Exemple pédagogique : distinction visuelle de lésions sur des images diagnostiques.'),
    (16, 11, 'Vision par ordinateur', 'Classification d''objets',
     'Exemple pédagogique : attribution d''une étiquette à une image.'),
    (17, 11, 'Agriculture', 'Détection de maladies foliaires',
     'Exemple pédagogique : reconnaissance visuelle de symptômes sur des feuilles.'),
    (18, 12, 'Traitement du langage', 'Modélisation de séquences textuelles',
     'Exemple pédagogique : prédiction du mot suivant dans une phrase.'),
    (19, 13, 'Transport', 'Prévision de séries temporelles de trafic',
     'Exemple pédagogique : estimation du flux routier à partir d''observations passées.'),
    (20, 13, 'Finance', 'Prévision de séries temporelles',
     'Exemple pédagogique : modélisation de séries financières avec mémoire à long terme.'),
    (21, 14, 'Cybersécurité', 'Détection d''anomalies par reconstruction',
     'Exemple pédagogique : signalement d''entrées mal reconstruites par un encodeur-décodeur.'),
    (22, 15, 'Traitement du langage', 'Traduction automatique',
     'Exemple pédagogique : alignement de séquences source et cible par self-attention.'),
    (23, 15, 'Traitement du langage', 'Résumé de documents',
     'Exemple pédagogique : génération d''un résumé court à partir d''un texte long.'),
    (24, 16, 'Traitement du langage', 'Classification de textes',
     'Exemple pédagogique : attribution d''une catégorie à un document ou à une phrase.'),
    (25, 16, 'Traitement du langage', 'Extraction de réponses',
     'Exemple pédagogique : repérage d''un segment de texte répondant à une question.'),
    (26, 17, 'Éducation', 'Tutorat conversationnel pédagogique',
     'Exemple pédagogique : accompagnement explicatif sous forme de dialogue, à valider par un enseignant.'),
    (27, 18, 'Vision par ordinateur', 'Classification d''images profondes',
     'Exemple pédagogique : classification illustrant l''apport des connexions résiduelles.'),
    (28, 19, 'Vision par ordinateur', 'Détection d''objets',
     'Exemple pédagogique : localisation et étiquetage d''objets en une seule passe.'),
    (29, 19, 'Transport', 'Détection de véhicules et piétons',
     'Exemple pédagogique : repérage d''acteurs routiers dans une scène urbaine.'),
    (30, 20, 'Santé', 'Segmentation d''images médicales',
     'Exemple pédagogique : délimitation pixel par pixel d''une structure anatomique.')
ON CONFLICT(id) DO NOTHING;

COMMIT;

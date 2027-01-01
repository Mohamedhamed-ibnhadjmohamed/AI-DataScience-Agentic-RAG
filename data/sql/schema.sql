-- Schéma relationnel SQLite de la base de connaissances IA / Data Science.
-- Indépendant de ChromaDB : aucune dépendance au pipeline documentaire RAG.
-- Relations : domains 1:N algorithms 1:N applications.

-- Activation obligatoire des clés étrangères pour chaque connexion qui charge ce script.
PRAGMA foreign_keys = ON;

-- Domaines de l'intelligence artificielle (ex. Machine Learning, Deep Learning,
-- Natural Language Processing, Computer Vision).
CREATE TABLE IF NOT EXISTS domains (
    id          INTEGER PRIMARY KEY,
    name        TEXT NOT NULL UNIQUE CHECK (length(trim(name)) > 0),
    description TEXT NOT NULL CHECK (length(trim(description)) > 0)
);

-- Algorithmes et architectures IA rattachés à un domaine.
-- `learning_type` reste volontairement libre ( TEXT NON VIDE, sans liste fermée )
-- car un algorithme ou une architecture peut relever de plusieurs paradigmes.
CREATE TABLE IF NOT EXISTS algorithms (
    id            INTEGER PRIMARY KEY,
    domain_id     INTEGER NOT NULL,
    name          TEXT NOT NULL UNIQUE CHECK (length(trim(name)) > 0),
    learning_type TEXT NOT NULL CHECK (length(trim(learning_type)) > 0),
    description   TEXT NOT NULL CHECK (length(trim(description)) > 0),
    advantages    TEXT NOT NULL CHECK (length(trim(advantages)) > 0),
    limitations   TEXT NOT NULL CHECK (length(trim(limitations)) > 0),
    year          INTEGER CHECK (year IS NULL OR year > 0),
    FOREIGN KEY (domain_id) REFERENCES domains(id) ON DELETE RESTRICT ON UPDATE RESTRICT
);

-- Exemples d'applications concrets d'un algorithme.
-- UNIQUE (algorithm_id, sector, use_case) évite les doublons pour un même algorithme.
CREATE TABLE IF NOT EXISTS applications (
    id           INTEGER PRIMARY KEY,
    algorithm_id INTEGER NOT NULL,
    sector       TEXT NOT NULL CHECK (length(trim(sector)) > 0),
    use_case     TEXT NOT NULL CHECK (length(trim(use_case)) > 0),
    description  TEXT NOT NULL CHECK (length(trim(description)) > 0),
    UNIQUE (algorithm_id, sector, use_case),
    FOREIGN KEY (algorithm_id) REFERENCES algorithms(id) ON DELETE RESTRICT ON UPDATE RESTRICT
);

-- Index sur les clés étrangères (accélère les jointures et les contrôles ON DELETE RESTRICT)
-- et sur les colonnes de filtrage fréquentes.
-- Aucun index redondant avec les index automatiques des contraintes UNIQUE
-- (domains.name, algorithms.name, applications.(algorithm_id, sector, use_case)).
CREATE INDEX IF NOT EXISTS idx_algorithms_domain_id ON algorithms(domain_id);
CREATE INDEX IF NOT EXISTS idx_algorithms_learning_type ON algorithms(learning_type);
CREATE INDEX IF NOT EXISTS idx_algorithms_year ON algorithms(year);
CREATE INDEX IF NOT EXISTS idx_applications_algorithm_id ON applications(algorithm_id);
CREATE INDEX IF NOT EXISTS idx_applications_sector ON applications(sector);

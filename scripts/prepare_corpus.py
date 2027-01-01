"""Reconstruction stricte du corpus de référence, sans écraser l'index historique."""
import json
import os
from pathlib import Path
from dotenv import load_dotenv
from src.document_loader import load_pdf
from src.text_processor import split_documents
from src.vector_store import get_collection, add_documents

ROOT = Path(__file__).resolve().parents[1]
FILES = {"machine_learning.pdf", "deep_learning.pdf", "nlp.pdf"}


def prepare():
    load_dotenv(ROOT / ".env")
    os.chdir(ROOT)
    configured = Path(os.environ.get("CHROMA_PERSIST_DIRECTORY", "database_agentic")).resolve()
    if configured == (ROOT / "database").resolve():
        raise RuntimeError("L'index historique est protégé. Configurez database_agentic dans .env.")
    os.environ["CHROMA_PERSIST_DIRECTORY"] = str(configured)
    manifest = json.loads((ROOT / "data/corpus_manifest.json").read_text(encoding="utf-8"))
    paths = [ROOT / entry["filename"] for entry in manifest["documents"]]
    if len(paths) != 3 or {p.name for p in paths} != FILES or any(not p.is_file() for p in paths):
        raise RuntimeError("Les trois PDF exacts du manifeste sont requis; aucun fallback.")
    docs = [doc for path in paths for doc in load_pdf(path)]
    chunks = split_documents(docs)
    if len(docs) != 36 or len(chunks) != 181:
        raise RuntimeError(f"Corpus différent de la référence: {len(docs)} pages, {len(chunks)} chunks.")
    collection = get_collection()
    if collection.count():
        previous = collection.get(include=["metadatas"])["metadatas"]
        if collection.count() != 181 or {m["source"] for m in previous} != FILES:
            raise RuntimeError("Index cible incompatible. Choisissez un nouveau dossier vide dans .env.")
        print("Index existant compatible : 181 chunks. Aucun écrasement.")
        return
    add_documents(chunks, collection)
    assert collection.count() == 181
    print(f"Index créé : {configured} — 36 pages / 181 chunks.")


if __name__ == "__main__":
    prepare()

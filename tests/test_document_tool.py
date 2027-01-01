"""Tests unitaires (simulés) et d'intégration (réels) du Document Tool `document_search`.

Deux catégories strictement séparées :

1. Tests unitaires (`-m unit` ou `-m "not integration"`) :
   - `src.retriever.search_similar_chunks` est simulé (`unittest.mock.patch`) ;
   - tout accès réel à ChromaDB (`PersistentClient`, `get_chroma_client`), au service
     d'embeddings (`get_embedding`) ou au LLM de génération (`llm_service`) est
     activement bloqué par une fixture autouse : aucun test unitaire ne peut toucher
     `database/`, ChromaDB ou Ollama.

2. Tests d'intégration (`-m integration`) :
   - utilisent réellement ChromaDB et les embeddings Ollama (`nomic-embed-text`) ;
   - exigent que `CHROMA_PERSIST_DIRECTORY` soit défini **au niveau processus** vers
     un index isolé (jamais le dossier historique `database/`) ; sinon ils sont ignorés
     (`skip`) proprement plutôt que de risquer d'ouvrir `database/` ;
   - lecture seule : aucune insertion, suppression ou réindexation ;
   - vérifient les références et le texte de chaque passage directement dans ChromaDB.
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

import chromadb
import ollama
import pytest
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, StructuredTool

from src import llm_service, retriever, vector_store
from src.tools.document_tool import (
    TOOL_NAME,
    VALID_STATUSES,
    DocumentSearchInput,
    document_search,
    run_document_search,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
LEGACY_DATABASE_DIR = (PROJECT_ROOT / "database").resolve()

REQUIRED_OUTPUT_KEYS = {
    "tool_name",
    "question",
    "status",
    "message",
    "has_sufficient_context",
    "is_technical_error",
    "passages",
    "sources",
    "num_results",
    "scores",
    "metadata",
    "error",
    "error_type",
    "execution_time_s",
    "execution_time_ms",
}


def _load_allowed_documents() -> dict[str, dict[str, Any]]:
    raw = json.loads((PROJECT_ROOT / "data" / "corpus_manifest.json").read_text(encoding="utf-8"))
    index: dict[str, dict[str, Any]] = {}
    for entry in raw["documents"]:
        name = Path(str(entry["filename"]).replace("\\", "/")).name
        index[name] = entry
    return index


MANIFEST_DOCS = _load_allowed_documents()
ALLOWED_PDFS = set(MANIFEST_DOCS)
EXPECTED_PDFS = {"machine_learning.pdf", "deep_learning.pdf", "nlp.pdf"}

# Questions T1 à T5 de la Phase 2 (chaînes et valeurs exactes issues de la campagne Phase 2).
T1_Q = "Qu'est-ce que le Machine Learning ?"
T2_Q = "Quel est le rôle de la couche de convolution (convolutional layer) dans un CNN, d’après O’Shea et Nash ?"
T3_Q = "How does the Transformer use self-attention and positional encoding?"
T4_Q = "Why might a machine learning model perform well on training data but poorly on new data?"
T5_Q = "Qu’est-ce que l’overfitting (surapprentissage) selon Pedro Domingos ?"

PHASE2_T1_T5 = {
    "T1": {
        "question": T1_Q,
        "status": "success",
        "kept_count": 1,
        "top_sims": [0.6756, 0.621, 0.6051, 0.6032],
        "kept_sp": [("machine_learning.pdf", 1)],
    },
    "T2": {
        "question": T2_Q,
        "status": "success",
        "kept_count": 4,
        "top_sims": [0.7705, 0.7222, 0.699, 0.6919],
        "kept_sp": [
            ("deep_learning.pdf", 5),
            ("deep_learning.pdf", 9),
            ("deep_learning.pdf", 1),
            ("deep_learning.pdf", 8),
        ],
    },
    "T3": {
        "question": T3_Q,
        "status": "success",
        "kept_count": 4,
        "top_sims": [0.7756, 0.7408, 0.7383, 0.7355],
        "kept_sp": [("nlp.pdf", 5), ("nlp.pdf", 2), ("nlp.pdf", 10), ("nlp.pdf", 3)],
    },
    "T4": {
        "question": T4_Q,
        "status": "success",
        "kept_count": 4,
        "top_sims": [0.7487, 0.7094, 0.7074, 0.7061],
        "kept_sp": [("machine_learning.pdf", 8), ("machine_learning.pdf", 8), ("machine_learning.pdf", 7), ("machine_learning.pdf", 8)],
    },
    "T5": {
        "question": T5_Q,
        "status": "no_relevant_results",
        "kept_count": 0,
        "top_sims": [0.5959, 0.5825, 0.564, 0.5501],
        "kept_sp": [],
    },
}


def _make_chunk(
    source: Any = "machine_learning.pdf",
    page: Any = 1,
    chunk_index: Any = 0,
    similarity: float = 0.70,
    text: str = "Passage de test sur le machine learning.",
) -> dict[str, Any]:
    """Construit un résultat factice au format exact de `search_similar_chunks`."""
    metadata: dict[str, Any] = {"page": page, "chunk_index": chunk_index}
    if source is not None:
        metadata["source"] = source
    return {
        "text": text,
        "metadata": metadata,
        "source": source,
        "page": page,
        "chunk_index": chunk_index,
        "distance": 1.0 - similarity,
        "similarity": similarity,
    }


def _assert_output_contract(result: Any) -> None:
    """Vérifie le contrat de sortie commun à tous les statuts et la sérialisation JSON."""
    assert isinstance(result, dict), f"Sortie non-dict : {type(result)}"
    missing = REQUIRED_OUTPUT_KEYS - set(result)
    assert not missing, f"Champs obligatoires manquants : {missing}"

    assert result["tool_name"] == TOOL_NAME == "document_search"
    assert result["status"] in VALID_STATUSES
    assert isinstance(result["message"], str)
    assert isinstance(result["has_sufficient_context"], bool)
    assert isinstance(result["is_technical_error"], bool)
    assert isinstance(result["passages"], list)
    assert isinstance(result["sources"], list)
    assert result["num_results"] == len(result["passages"])
    assert isinstance(result["execution_time_s"], (int, float)) and result["execution_time_s"] >= 0
    assert isinstance(result["execution_time_ms"], (int, float)) and result["execution_time_ms"] >= 0

    scores = result["scores"]
    assert isinstance(scores, dict)
    assert scores["top_k"] == 4
    assert scores["similarity_threshold"] == 0.65
    assert scores["distance_metric"] == "cosine"
    assert "similarity = 1 - distance" in scores["similarity_formula"]
    assert "plus elle est élevée" in scores["score_meaning"]
    assert isinstance(scores["raw_top_k_similarities"], list)

    meta = result["metadata"]
    assert isinstance(meta, dict)
    assert meta["baseline_parameters_modified"] is False
    assert meta["llm_generation_called"] is False

    if result["status"] in ("success", "no_relevant_results"):
        # Invariant comptable : tout chunk brut est soit hors corpus, soit sous seuil, soit retenu.
        assert (
            meta["out_of_corpus_excluded_count"]
            + meta["below_threshold_excluded_count"]
            + result["num_results"]
            == meta["raw_chunks_count"]
        )

    # Tout résultat doit pouvoir être sérialisé en JSON pour un ToolMessage LangGraph.
    serialized = json.dumps(result, ensure_ascii=False)
    assert json.loads(serialized)["status"] == result["status"]


def _assert_provenance_and_internal_consistency(result: dict[str, Any]) -> None:
    """Provenance 100 % manifeste (3 PDF) et cohérence références/scores/passages."""
    assert set(result["metadata"]["allowed_documents"]) == ALLOWED_PDFS
    assert ALLOWED_PDFS == EXPECTED_PDFS

    passage_keys = {(p["source"], p["page"]) for p in result["passages"]}
    for p in result["passages"]:
        assert p["source"] in ALLOWED_PDFS, f"Source hors périmètre : {p['source']}"
        assert "data_science.pdf" not in p["source"]
        assert isinstance(p["page"], int)
        assert isinstance(p["chunk_index"], int)
        assert p["text"].strip(), "Un passage retourné ne doit pas être vide"
        assert p["similarity"] >= result["scores"]["similarity_threshold"]
        assert p["distance"] == pytest.approx(1.0 - p["similarity"], abs=1e-6)
        assert p["metadata"]["source"] == p["source"]
        assert p["metadata"]["page"] == p["page"]
        assert p["metadata"]["chunk_index"] == p["chunk_index"]
        assert p["reference"] == f"{p['source']} | page {p['page']} | chunk {p['chunk_index']}"

    seen_sp: set[tuple[str, Any]] = set()
    for s in result["sources"]:
        assert s["source"] in ALLOWED_PDFS
        assert "data_science.pdf" not in s["source"]
        assert (s["source"], s["page"]) in passage_keys, "Source citée absente des passages retournés"
        assert (s["source"], s["page"]) not in seen_sp, "Doublon (source, page) dans sources"
        seen_sp.add((s["source"], s["page"]))
        assert s["source_url"] == MANIFEST_DOCS[s["source"]]["source_url"]
        assert s["title"] == MANIFEST_DOCS[s["source"]]["title"]
        assert s["reference"] == f"{s['source']} | page {s['page']}"


def _assert_passages_exist_in_chromadb(result: dict[str, Any], collection) -> None:
    """Vérifie chaque passage retourné directement contre ChromaDB (0 source inventée)."""
    for p in result["passages"]:
        fetched = collection.get(
            where={
                "$and": [
                    {"source": p["source"]},
                    {"page": p["page"]},
                    {"chunk_index": p["chunk_index"]},
                ]
            },
            include=["documents", "metadatas"],
        )
        assert len(fetched["ids"]) == 1, (
            f"Couple (source={p['source']}, page={p['page']}, chunk={p['chunk_index']}) "
            "introuvable ou dupliqué dans ChromaDB"
        )
        assert fetched["documents"][0] == p["text"], "Texte du passage différent de ChromaDB"
        assert fetched["metadatas"][0] == p["metadata"], "Métadonnées différentes de ChromaDB"


# ===========================================================================
# 1. TESTS UNITAIRES AVEC SIMULATIONS (aucun ChromaDB, aucun Ollama, aucun LLM)
# ===========================================================================


@pytest.mark.unit
class TestDocumentToolUnit:
    @pytest.fixture(autouse=True)
    def _strict_unit_isolation(self, monkeypatch, tmp_path):
        """Bloque physiquement tout accès réseau/Chroma/LLM pendant les tests unitaires."""

        def _forbidden(*args: Any, **kwargs: Any):
            raise AssertionError("Accès externe interdit dans un test unitaire (ChromaDB/Ollama/LLM) !")

        monkeypatch.setenv("CHROMA_PERSIST_DIRECTORY", str(tmp_path / "unused_isolated_chroma"))
        monkeypatch.setenv("TOP_K", "4")
        monkeypatch.setenv("SIMILARITY_THRESHOLD", "0.65")

        monkeypatch.setattr(chromadb, "PersistentClient", _forbidden)
        monkeypatch.setattr(vector_store, "get_chroma_client", _forbidden)
        monkeypatch.setattr(vector_store, "get_collection", _forbidden)
        monkeypatch.setattr(retriever, "get_embedding", _forbidden)
        monkeypatch.setattr(llm_service, "generate_answer", _forbidden)
        monkeypatch.setattr(llm_service, "generate_rag_response", _forbidden)
        monkeypatch.setattr(ollama.Client, "embed", _forbidden)
        monkeypatch.setattr(ollama.Client, "chat", _forbidden)

    def test_structure_langchain_et_schema_pydantic(self):
        assert isinstance(document_search, BaseTool)
        assert isinstance(document_search, StructuredTool)
        assert document_search.name == "document_search"
        assert document_search.args_schema is DocumentSearchInput
        assert len(document_search.description) > 100
        for keyword in ("Machine Learning", "CNN", "Transformer", "no_relevant_results", "error"):
            assert keyword in document_search.description

        schema = document_search.get_input_schema().model_json_schema()
        assert list(schema["properties"]) == ["question"]
        assert schema["required"] == ["question"]
        assert schema["additionalProperties"] is False
        assert schema["properties"]["question"]["type"] == "string"
        assert "description" in schema["properties"]["question"]

    def test_reutilise_retriever_sans_surcharger_top_k_ni_seuil(self):
        fake_raw = [
            _make_chunk(page=2, chunk_index=5, similarity=0.80, text="Premier passage."),
            _make_chunk(page=2, chunk_index=6, similarity=0.66, text="Deuxième passage."),
            _make_chunk(page=3, chunk_index=7, similarity=0.64, text="Troisième sous le seuil."),
        ]
        with (
            patch("src.retriever.search_similar_chunks", return_value=fake_raw) as search_mock,
            patch("src.retriever.filter_relevant_chunks", wraps=retriever.filter_relevant_chunks) as filter_spy,
        ):
            result = document_search.invoke({"question": "Qu'est-ce que le biais variance ?"})

        _assert_output_contract(result)
        _assert_provenance_and_internal_consistency(result)

        # Appel strictement identique au pipeline classique : 1 seul argument positionnel.
        search_mock.assert_called_once_with("Qu'est-ce que le biais variance ?")
        assert search_mock.call_args.kwargs == {}

        # filter_relevant_chunks appelé sans surcharge de `threshold`.
        filter_spy.assert_called_once()
        assert filter_spy.call_args.kwargs == {}

        assert result["status"] == "success"
        assert result["num_results"] == 2
        assert result["has_sufficient_context"] is True
        assert result["is_technical_error"] is False
        assert result["error"] is None
        assert [p["chunk_index"] for p in result["passages"]] == [5, 6]
        assert [p["rank"] for p in result["passages"]] == [1, 2]
        assert result["metadata"]["raw_chunks_count"] == 3
        assert result["metadata"]["below_threshold_excluded_count"] == 1
        assert result["metadata"]["out_of_corpus_excluded_count"] == 0
        assert result["scores"]["raw_top_k_similarities"] == [0.8, 0.66, 0.64]

        # Sources dédupliquées (même PDF, même page -> 1 entrée, chunk_indices regroupés).
        assert len(result["sources"]) == 1
        src = result["sources"][0]
        assert (src["source"], src["page"]) == ("machine_learning.pdf", 2)
        assert src["chunk_indices"] == [5, 6]
        assert src["source_url"] == MANIFEST_DOCS["machine_learning.pdf"]["source_url"]

    def test_sources_hors_corpus_exclues_meme_avec_similarite_elevee(self):
        fake_raw = [
            _make_chunk(source="data_science.pdf", page=3, chunk_index=50, similarity=0.97, text="Hors corpus."),
            _make_chunk(source="unknown.pdf", page=1, chunk_index=0, similarity=0.95, text="Inconnu."),
            _make_chunk(source=None, page=1, chunk_index=1, similarity=0.93, text="Sans source."),
            _make_chunk(source="machine_learning.pdf", page=4, chunk_index=20, similarity=0.70, text="Valide ML."),
            _make_chunk(source="data_science.pdf", page=5, chunk_index=51, similarity=0.60, text="Hors corpus bas."),
        ]
        with patch("src.retriever.search_similar_chunks", return_value=fake_raw):
            result = document_search.invoke({"question": "Question test"})

        _assert_output_contract(result)
        _assert_provenance_and_internal_consistency(result)
        assert result["status"] == "success"
        assert result["num_results"] == 1
        assert result["passages"][0]["text"] == "Valide ML."
        assert result["metadata"]["out_of_corpus_excluded_count"] == 4
        assert all("data_science.pdf" not in json.dumps(s) for s in result["sources"])

    def test_seul_data_science_pdf_au_dessus_seuil_donne_no_relevant_results(self):
        fake_raw = [
            _make_chunk(source="data_science.pdf", page=2, chunk_index=9, similarity=0.99),
            _make_chunk(source="data_science.pdf", page=3, chunk_index=10, similarity=0.92),
        ]
        with patch("src.retriever.search_similar_chunks", return_value=fake_raw):
            result = run_document_search("Question data science")

        assert result["status"] == "no_relevant_results"
        assert result["num_results"] == 0
        assert result["passages"] == []
        assert result["sources"] == []
        assert result["metadata"]["out_of_corpus_excluded_count"] == 2
        assert result["is_technical_error"] is False
        assert result["error"] is None

    def test_no_relevant_results_distingue_d_une_erreur_technique(self):
        fake_raw = [
            _make_chunk(page=4, chunk_index=14, similarity=0.5959),
            _make_chunk(page=4, chunk_index=13, similarity=0.5825),
            _make_chunk(page=5, chunk_index=15, similarity=0.5640),
            _make_chunk(page=9, chunk_index=55, similarity=0.5501),
        ]
        with patch("src.retriever.search_similar_chunks", return_value=fake_raw) as search_mock:
            result = document_search.invoke({"question": T5_Q})

        _assert_output_contract(result)
        assert search_mock.call_count == 1
        assert result["status"] == "no_relevant_results"
        assert result["num_results"] == 0
        assert result["passages"] == []
        assert result["sources"] == []
        assert result["has_sufficient_context"] is False
        assert result["is_technical_error"] is False
        assert result["error"] is None
        assert result["error_type"] is None
        assert "Aucun passage pertinent" in result["message"]
        assert result["scores"]["raw_top_k_similarities"] == [0.5959, 0.5825, 0.564, 0.5501]
        assert result["metadata"]["below_threshold_excluded_count"] == 4

    @pytest.mark.parametrize("bad_question", ["", "   ", "\n\t  "])
    def test_question_vide_sans_appel_au_retriever(self, bad_question):
        with (
            patch("src.retriever.search_similar_chunks") as search_mock,
            patch("src.retriever.filter_relevant_chunks") as filter_mock,
        ):
            for result in (run_document_search(bad_question), document_search.invoke({"question": bad_question})):
                _assert_output_contract(result)
                assert result["status"] == "empty_question"
                assert result["question"] == bad_question
                assert result["num_results"] == 0
                assert result["passages"] == []
                assert result["sources"] == []
                assert result["has_sufficient_context"] is False
                assert result["is_technical_error"] is False
                assert result["error"] is not None
                assert result["error_type"] == "EmptyQuestion"

        search_mock.assert_not_called()
        filter_mock.assert_not_called()

    @pytest.mark.parametrize(
        "exc",
        [
            RuntimeError("Erreur lors de la génération de l'embedding de la requête: Ollama indisponible"),
            ConnectionError("Connexion ChromaDB refusée"),
            ValueError("La collection ChromaDB est vide."),
        ],
        ids=["runtime_ollama", "connection_chroma", "valueerror_collection_vide"],
    )
    def test_exceptions_retriever_capturees_sans_arret_brutal(self, exc):
        with (
            patch("src.retriever.search_similar_chunks", side_effect=exc),
            patch("src.retriever.filter_relevant_chunks") as filter_mock,
        ):
            result = document_search.invoke({"question": "Une question valide"})

        _assert_output_contract(result)
        filter_mock.assert_not_called()
        assert result["status"] == "error"
        assert result["is_technical_error"] is True
        assert result["has_sufficient_context"] is False
        assert result["error_type"] == type(exc).__name__
        assert str(exc) in result["error"]
        assert "ChromaDB" in result["message"]
        assert result["passages"] == []
        assert result["sources"] == []
        assert result["num_results"] == 0

    def test_invocation_interface_langchain_dict_string_tool_call_et_ainvoke(self):
        fake_raw = [_make_chunk(page=1, chunk_index=0, similarity=0.75)]
        with patch("src.retriever.search_similar_chunks", return_value=fake_raw):
            # 1. Dictionnaire structuré -> dict Python
            r_dict = document_search.invoke({"question": T1_Q})
            assert isinstance(r_dict, dict) and r_dict["status"] == "success"

            # 2. Chaîne directe (schéma à un seul champ) -> dict Python
            r_str = document_search.invoke(T1_Q)
            assert isinstance(r_str, dict) and r_str["question"] == T1_Q

            # 3. Protocole Tool Calling (futur LangGraph / ToolNode) -> ToolMessage JSON
            tool_call = {
                "name": "document_search",
                "args": {"question": T1_Q},
                "id": "call_unit_123",
                "type": "tool_call",
            }
            r_msg = document_search.invoke(tool_call)
            assert isinstance(r_msg, ToolMessage)
            assert r_msg.name == "document_search"
            assert r_msg.tool_call_id == "call_unit_123"
            assert r_msg.status == "success"
            parsed = json.loads(r_msg.content)
            _assert_output_contract(parsed)
            timing_keys = {"execution_time_s", "execution_time_ms"}
            assert {k: v for k, v in parsed.items() if k not in timing_keys} == {
                k: v for k, v in r_dict.items() if k not in timing_keys
            }

            # 4. Invocation asynchrone (ainvoke)
            r_async = asyncio.run(document_search.ainvoke({"question": T1_Q}))
            assert isinstance(r_async, dict) and r_async["status"] == "success"

    def test_tool_call_en_erreur_retourne_toolmessage_sans_exception(self):
        with patch("src.retriever.search_similar_chunks", side_effect=RuntimeError("Chroma indisponible")):
            tool_call = {
                "name": "document_search",
                "args": {"question": "Question test"},
                "id": "call_unit_err",
                "type": "tool_call",
            }
            r_msg = document_search.invoke(tool_call)

        assert isinstance(r_msg, ToolMessage)
        # Le transport de l'outil aboutit (ToolMessage produit), le statut métier JSON est 'error'.
        payload = json.loads(r_msg.content)
        _assert_output_contract(payload)
        assert payload["status"] == "error"
        assert payload["is_technical_error"] is True
        assert payload["sources"] == []

    @pytest.mark.parametrize(
        "payload",
        [
            {"question": 123},
            {},
            {"question": None},
            {"question": "ML", "top_k": 20},
            {"question": "ML", "threshold": 0.10},
            {"question": "ML", "similarity_threshold": 0.10},
            {"question": "ML", "topK": 10},
        ],
        ids=[
            "int_question",
            "champ_manquant",
            "none_question",
            "injection_top_k",
            "injection_threshold",
            "injection_similarity_threshold",
            "injection_topK",
        ],
    )
    def test_validation_schema_bloque_injection_de_parametres_baseline(self, payload):
        with patch("src.retriever.search_similar_chunks") as search_mock:
            result = document_search.invoke(payload)

            search_mock.assert_not_called()
            _assert_output_contract(result)
            assert result["status"] == "error"
            assert result["error_type"] == "ValidationError"
            assert result["is_technical_error"] is False
            assert result["sources"] == []
            assert result["passages"] == []

            # Même garantie en protocole Tool Calling.
            r_msg = document_search.invoke(
                {"name": "document_search", "args": payload, "id": "call_bad", "type": "tool_call"}
            )
            assert isinstance(r_msg, ToolMessage)
            assert r_msg.status == "error"
            parsed = json.loads(r_msg.content)
            assert parsed["status"] == "error"
            assert parsed["error_type"] == "ValidationError"
            search_mock.assert_not_called()

    def test_page_manquante_jamais_inventee_dans_les_references(self):
        fake_raw = [
            {
                "text": "Passage dont la métadonnée page est absente.",
                "metadata": {"source": "machine_learning.pdf", "chunk_index": 12},
                "source": "machine_learning.pdf",
                "page": None,
                "chunk_index": 12,
                "distance": 0.2,
                "similarity": 0.8,
            }
        ]
        with patch("src.retriever.search_similar_chunks", return_value=fake_raw):
            result = run_document_search("Question sur ML")

        assert result["status"] == "success"
        assert result["num_results"] == 1
        assert result["passages"][0]["page"] is None
        # Aucune page inventée : on ne fabrique pas une référence (source, page) incomplète.
        assert result["sources"] == []

    def test_independance_au_repertoire_courant_et_chemins_relatifs(self, monkeypatch, tmp_path):
        fake_raw = [_make_chunk(page=1, chunk_index=0, similarity=0.7)]
        monkeypatch.chdir(tmp_path)  # Hors racine projet : manifest trouvé via __file__
        monkeypatch.delenv("TOP_K", raising=False)
        monkeypatch.delenv("SIMILARITY_THRESHOLD", raising=False)
        monkeypatch.setattr(retriever, "load_dotenv", lambda *a, **kw: False)

        with patch("src.retriever.search_similar_chunks", return_value=fake_raw):
            result = document_search.invoke({"question": "ML depuis un autre dossier"})

        assert result["status"] == "success"
        assert result["scores"]["top_k"] == 4
        assert result["scores"]["similarity_threshold"] == 0.65
        assert result["metadata"]["manifest_path"] == "data/corpus_manifest.json"
        assert set(result["metadata"]["allowed_documents"]) == EXPECTED_PDFS


# ===========================================================================
# 2. TESTS D'INTÉGRATION RÉELS (ChromaDB isolé + embeddings Ollama réels)
# ===========================================================================


def _ensure_safe_isolated_chroma() -> Path:
    """Garde-fou appele AVANT toute ouverture ChromaDB : refuse `database/`.

    Verifie la variable d'environnement **processus** `CHROMA_PERSIST_DIRECTORY`
    (pas la valeur de `.env`, qui pointe sur `database`) et ignore proprement le
    test (`pytest.skip`) si l'index isole n'est pas explicitement designe.
    """
    raw_dir = os.environ.get("CHROMA_PERSIST_DIRECTORY")
    if not raw_dir or not raw_dir.strip():
        pytest.skip(
            "CHROMA_PERSIST_DIRECTORY non défini au niveau processus : "
            "tests d'intégration ignorés pour protéger database/."
        )

    resolved = Path(raw_dir).resolve()
    if resolved == LEGACY_DATABASE_DIR or resolved == Path("database").resolve():
        pytest.skip("CHROMA_PERSIST_DIRECTORY pointe vers database/ : exécution refusée.")

    persist_dir, _ = vector_store._get_config()
    assert Path(persist_dir).resolve() == resolved
    if not (resolved / "chroma.sqlite3").exists():
        pytest.skip(f"Index ChromaDB isolé introuvable dans {resolved}")
    return resolved


@pytest.fixture(scope="module")
def collection():
    """Collection ChromaDB de l'index isolé (partagée, strictement en lecture seule).

    Appelle explicitement `_ensure_safe_isolated_chroma()` AVANT `get_collection()`
    car une fixture `scope="module"` est instanciée avant les fixtures autouse de
    portée fonction : sans cela, `get_collection()` pourrait ouvrir `database/`
    (valeur par défaut de `.env`) avant que le `pytest.skip` ne s'exécute.
    """
    _ensure_safe_isolated_chroma()
    return vector_store.get_collection()


@pytest.fixture(autouse=True, scope="module")
def _require_isolated_chroma(request):
    """Sécurité complémentaire pour les tests d'intégration (même sans fixture `collection`)."""
    if request.node.get_closest_marker("integration") is not None:
        _ensure_safe_isolated_chroma()


@pytest.mark.integration
class TestDocumentToolIntegration:
    def test_index_isole_181_chunks_3_pdf_et_parametres_baseline(self, collection):
        count = vector_store.get_collection_count(collection)
        assert count == 181

        metas = collection.get(include=["metadatas"])["metadatas"] or []
        sources = [m.get("source") for m in metas if m]
        assert set(sources) == EXPECTED_PDFS
        assert "data_science.pdf" not in sources

        # Paramètres de baseline strictement inchangés.
        assert retriever._get_retrieval_config(None, None) == (4, 0.65)

    def test_cas_01_question_simple_machine_learning(self, collection):
        result = document_search.invoke({"question": T1_Q})
        _assert_output_contract(result)
        _assert_provenance_and_internal_consistency(result)
        _assert_passages_exist_in_chromadb(result, collection)

        assert result["status"] == "success"
        assert result["num_results"] == 1
        assert result["sources"][0]["source"] == "machine_learning.pdf"
        assert result["sources"][0]["page"] == 1
        assert result["scores"]["raw_top_k_similarities"] == pytest.approx(
            PHASE2_T1_T5["T1"]["top_sims"], abs=2e-3
        )
        assert result["execution_time_s"] > 0

    def test_cas_02_question_simple_cnn(self, collection):
        q = "Quel est le rôle de la couche de convolution dans un CNN ?"
        result = document_search.invoke({"question": q})
        _assert_output_contract(result)
        _assert_provenance_and_internal_consistency(result)
        _assert_passages_exist_in_chromadb(result, collection)

        assert result["status"] == "success"
        assert result["num_results"] >= 1
        assert all(s["source"] == "deep_learning.pdf" for s in result["sources"])
        assert "deep_learning.pdf" in {p["source"] for p in result["passages"]}

    def test_cas_03_question_transformers(self, collection):
        result = document_search.invoke({"question": T3_Q})
        _assert_output_contract(result)
        _assert_provenance_and_internal_consistency(result)
        _assert_passages_exist_in_chromadb(result, collection)

        assert result["status"] == "success"
        assert result["num_results"] == 4
        assert all(s["source"] == "nlp.pdf" for s in result["sources"])

    def test_cas_03b_positional_encoding_page_6(self, collection):
        q = "Why are positional encodings added to input embeddings in the Transformer?"
        result = document_search.invoke({"question": q})
        _assert_output_contract(result)
        _assert_provenance_and_internal_consistency(result)
        _assert_passages_exist_in_chromadb(result, collection)

        assert result["status"] == "success"
        assert ("nlp.pdf", 6) in {(s["source"], s["page"]) for s in result["sources"]}
        assert result["num_results"] >= 1

    def test_cas_04_multi_passages_et_deduplication_sources(self, collection):
        q = "How are query, key and value vectors computed in scaled dot-product attention?"
        result = document_search.invoke({"question": q})
        _assert_output_contract(result)
        _assert_provenance_and_internal_consistency(result)
        _assert_passages_exist_in_chromadb(result, collection)

        assert result["status"] == "success"
        assert result["num_results"] == 4
        # 4 passages distincts issus de nlp.pdf page 4, regroupés en 1 seule référence.
        chunk_ids = [p["chunk_index"] for p in result["passages"]]
        assert len(set(chunk_ids)) == 4
        assert len(result["sources"]) == 1
        assert result["sources"][0]["source"] == "nlp.pdf"
        assert result["sources"][0]["page"] == 4
        assert set(result["sources"][0]["chunk_indices"]) == set(chunk_ids)
        assert result["scores"]["raw_top_k_similarities"] == pytest.approx(
            [0.8389, 0.7964, 0.7642, 0.7625], abs=2e-3
        )

    def test_cas_05_multi_documents(self, collection):
        q = (
            "How do convolutional neural networks reduce parameters through weight sharing, "
            "and how does the Transformer use multi-head attention to process sequences in parallel?"
        )
        result = document_search.invoke({"question": q})
        _assert_output_contract(result)
        _assert_provenance_and_internal_consistency(result)
        _assert_passages_exist_in_chromadb(result, collection)

        assert result["status"] == "success"
        assert result["num_results"] == 4
        cited_sources = {s["source"] for s in result["sources"]}
        assert "nlp.pdf" in cited_sources
        assert "deep_learning.pdf" in cited_sources
        assert cited_sources <= EXPECTED_PDFS
        assert result["scores"]["raw_top_k_similarities"] == pytest.approx(
            [0.8231, 0.7889, 0.7711, 0.7623], abs=2e-3
        )

    def test_cas_06_question_reformulee(self, collection):
        q = "Why do models that memorize training examples fail to generalize to unseen examples?"
        result = document_search.invoke({"question": q})
        _assert_output_contract(result)
        _assert_provenance_and_internal_consistency(result)
        _assert_passages_exist_in_chromadb(result, collection)

        assert result["status"] == "success"
        assert result["num_results"] >= 1
        assert result["passages"][0]["source"] == "machine_learning.pdf"
        assert result["scores"]["raw_top_k_similarities"] == pytest.approx(
            [0.7557, 0.7177, 0.7079, 0.7043], abs=2e-3
        )

    def test_cas_06b_reformulation_fr_sous_seuil_limite_connue(self, collection):
        """Documente le comportement réel : reformulation FR sous le seuil 0.65 (non masqué)."""
        q = "Pourquoi un réseau convolutif partage-t-il les poids de ses filtres au lieu d'apprendre des poids indépendants ?"
        result = document_search.invoke({"question": q})
        _assert_output_contract(result)

        assert result["status"] == "no_relevant_results"
        assert result["num_results"] == 0
        assert result["passages"] == []
        assert result["sources"] == []
        assert result["error"] is None
        assert result["is_technical_error"] is False
        assert all(s < 0.65 for s in result["scores"]["raw_top_k_similarities"])
        assert result["metadata"]["raw_chunks_count"] == 4
        assert result["metadata"]["below_threshold_excluded_count"] == 4

    @pytest.mark.parametrize(
        "q",
        [
            "Quelle est la capitale de l'Australie et quel est son nombre d'habitants ?",
            "Quelle est la recette exacte de la pâtisserie tunisienne appelée bambalouni ?",
        ],
        ids=["capitale_australie", "recette_bambalouni"],
    )
    def test_cas_07_hors_perimetre(self, q, collection):
        result = document_search.invoke({"question": q})
        _assert_output_contract(result)
        _assert_provenance_and_internal_consistency(result)

        assert result["status"] == "no_relevant_results"
        assert result["num_results"] == 0
        assert result["passages"] == []
        assert result["sources"] == []
        assert result["has_sufficient_context"] is False
        assert result["is_technical_error"] is False
        assert result["error"] is None
        assert len(result["scores"]["raw_top_k_similarities"]) == 4
        assert all(s < 0.65 for s in result["scores"]["raw_top_k_similarities"])

    @pytest.mark.parametrize("q", ["", "   "], ids=["chaine_vide", "espaces_seulement"])
    def test_cas_08_question_vide(self, q, collection):
        with patch("src.retriever.search_similar_chunks", wraps=retriever.search_similar_chunks) as spy:
            result = document_search.invoke({"question": q})

        spy.assert_not_called()  # Aucun appel réel à Ollama/ChromaDB gaspillé
        _assert_output_contract(result)
        assert result["status"] == "empty_question"
        assert result["num_results"] == 0
        assert result["passages"] == []
        assert result["sources"] == []
        assert result["is_technical_error"] is False
        assert result["has_sufficient_context"] is False

    def test_cas_09_sans_resultat_pertinent_au_dessus_du_seuil(self, collection):
        # T5 : l'overfitting existe dans ML p.4-5, mais les 4 chunks bruts sont < 0.65.
        result = document_search.invoke({"question": T5_Q})
        _assert_output_contract(result)
        _assert_provenance_and_internal_consistency(result)

        assert result["status"] == "no_relevant_results"
        assert result["num_results"] == 0
        assert result["passages"] == []
        assert result["sources"] == []
        assert result["is_technical_error"] is False
        assert result["has_sufficient_context"] is False
        assert result["error"] is None
        assert result["error_type"] is None
        assert result["metadata"]["raw_chunks_count"] == 4
        assert result["metadata"]["below_threshold_excluded_count"] == 4
        assert result["scores"]["raw_top_k_similarities"] == pytest.approx(
            PHASE2_T1_T5["T5"]["top_sims"], abs=2e-3
        )

    def test_cas_10_erreur_retriever_simulee_via_invoke_et_tool_call(self, collection):
        fake_exc = RuntimeError("Erreur lors de l'accès à la collection ChromaDB: simulation panne disque")
        with patch("src.retriever.search_similar_chunks", side_effect=fake_exc):
            r_direct = document_search.invoke({"question": "Question ML"})
            r_tool_msg = document_search.invoke(
                {
                    "name": "document_search",
                    "args": {"question": "Question ML"},
                    "id": "call_it_err_10",
                    "type": "tool_call",
                }
            )

        for result in (r_direct, json.loads(r_tool_msg.content)):
            _assert_output_contract(result)
            assert result["status"] == "error"
            assert result["is_technical_error"] is True
            assert result["error_type"] == "RuntimeError"
            assert "simulation panne disque" in result["error"]
            assert result["num_results"] == 0
            assert result["passages"] == []
            assert result["sources"] == []

    def test_cas_10b_indisponibilite_chromadb_via_vrai_retriever(self, collection):
        """Simule la panne ChromaDB au niveau client, à travers le vrai vector_store et le vrai retriever.

        `retriever.search_similar_chunks` appelle réellement `get_collection()` puis
        `vector_store.get_collection()` ; seul `get_chroma_client()` est simulé en panne
        (avant tout `mkdir` ou `PersistentClient`), donc `database/` n'est jamais touché.
        """
        with patch(
            "src.vector_store.get_chroma_client",
            side_effect=ConnectionError("ChromaDB serveur injoignable (simulation)"),
        ) as client_mock:
            result = document_search.invoke({"question": "Qu'est-ce que le Machine Learning ?"})

        assert client_mock.called
        _assert_output_contract(result)
        assert result["status"] == "error"
        assert result["is_technical_error"] is True
        assert result["error_type"] == "ConnectionError"
        assert "ChromaDB" in result["error"]
        assert result["passages"] == []
        assert result["sources"] == []
        assert result["num_results"] == 0

    def test_cas_10c_indisponibilite_ollama_embeddings_via_vrai_retriever(self, collection):
        """Ollama embedding injoignable : le vrai retriever lève RuntimeError, capturée par l'outil."""
        with patch("src.retriever.get_embedding", side_effect=ConnectionError("Ollama localhost:11434 injoignable")):
            result = document_search.invoke({"question": "Qu'est-ce qu'un CNN ?"})

        _assert_output_contract(result)
        assert result["status"] == "error"
        assert result["is_technical_error"] is True
        assert result["error_type"] == "RuntimeError"
        assert "embedding" in result["error"].lower()
        assert result["passages"] == []
        assert result["sources"] == []

    @pytest.mark.parametrize("label", ["T1", "T2", "T3", "T4", "T5"])
    def test_reutilisation_t1_a_t5_et_non_regression_retriever(self, label, collection):
        expected = PHASE2_T1_T5[label]
        q = expected["question"]

        # A. Non-régression directe du retriever baseline (code gelé).
        raw = retriever.search_similar_chunks(q)
        kept_baseline = retriever.filter_relevant_chunks(raw)
        assert len(raw) == 4
        assert [round(c["similarity"], 4) for c in raw] == pytest.approx(expected["top_sims"], abs=2e-3)
        assert [(c["source"], c["page"]) for c in kept_baseline] == expected["kept_sp"]

        # B. Sortie de l'outil LangChain via .invoke().
        result = document_search.invoke({"question": q})
        _assert_output_contract(result)
        _assert_provenance_and_internal_consistency(result)
        _assert_passages_exist_in_chromadb(result, collection)

        assert result["status"] == expected["status"]
        assert result["num_results"] == expected["kept_count"]
        assert [(s["source"], s["page"]) for s in result["sources"]] == _unique_pairs(expected["kept_sp"])

        # Équivalence exacte passage par passage avec le pipeline classique sur ce corpus.
        assert [(p["source"], p["page"], p["chunk_index"], p["text"]) for p in result["passages"]] == [
            (c["source"], c["page"], c["chunk_index"], c["text"]) for c in kept_baseline
        ]

    def test_invocation_langchain_reelle_tool_call_ainvoke_et_changement_cwd(self, tmp_path, monkeypatch, collection):
        # 1. Tool Calling réel (protocole attendu par ToolNode de LangGraph en Phase 4+).
        tool_call = {
            "name": "document_search",
            "args": {"question": T1_Q},
            "id": "call_integration_ml",
            "type": "tool_call",
        }
        msg = document_search.invoke(tool_call)
        assert isinstance(msg, ToolMessage)
        assert msg.tool_call_id == "call_integration_ml"
        assert msg.name == "document_search"
        payload = json.loads(msg.content)
        _assert_output_contract(payload)
        _assert_passages_exist_in_chromadb(payload, collection)
        assert payload["status"] == "success"

        # 2. ainvoke réel.
        r_async = asyncio.run(document_search.ainvoke({"question": T1_Q}))
        assert isinstance(r_async, dict) and r_async["status"] == "success"

        # 3. Exécution depuis un autre répertoire courant (chemins non dépendants du CWD).
        monkeypatch.chdir(tmp_path)
        r_cwd = document_search.invoke({"question": T1_Q})
        assert r_cwd["status"] == "success"
        assert r_cwd["scores"]["top_k"] == 4
        assert r_cwd["scores"]["similarity_threshold"] == 0.65
        assert r_cwd["passages"][0]["source"] == "machine_learning.pdf"
        assert r_cwd["passages"][0]["page"] == 1


def _unique_pairs(pairs: list[tuple[str, int]]) -> list[tuple[str, int]]:
    seen: set[tuple[str, int]] = set()
    out: list[tuple[str, int]] = []
    for pair in pairs:
        if pair not in seen:
            seen.add(pair)
            out.append(pair)
    return out

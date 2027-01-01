"""Outil LangChain `document_search` de recherche documentaire dans ChromaDB.

Cet outil encapsule sans le réécrire le retriever classique (`src.retriever`) afin
de le rendre réutilisable par un futur agent LangChain / LangGraph (Tool Use).

Principes de conception (séparation des responsabilités) :
- L'outil effectue uniquement de la récupération documentaire : il n'appelle
  jamais le LLM de génération (`llm_service`) et ne rédige pas de réponse.
- Les paramètres de la baseline (`TOP_K=4`, `SIMILARITY_THRESHOLD=0.65`) ne sont
  ni modifiés ni exposés comme arguments de l'outil : le LLM ne peut pas les changer.
- Les sources retournées proviennent exclusivement des 3 PDF listés dans
  `data/corpus_manifest.json`. Aucun nom de fichier, numéro de page, numéro de chunk
  ou URL n'est inventé en l'absence de métadonnées vérifiables.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from src import retriever


TOOL_NAME = "document_search"

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_MANIFEST_RELATIVE_PATH = "data/corpus_manifest.json"
_MANIFEST_PATH = _PROJECT_ROOT / _MANIFEST_RELATIVE_PATH

VALID_STATUSES = ("success", "no_relevant_results", "empty_question", "error")

TOOL_DESCRIPTION = (
    "Recherche sémantique dans la base documentaire locale ChromaDB composée "
    "exclusivement de 3 articles PDF du corpus : machine_learning.pdf (Machine "
    "Learning, biais-variance, overfitting/surapprentissage, données d'entraînement), "
    "deep_learning.pdf (Deep Learning, réseaux de neurones convolutifs CNN, couche de "
    "convolution, filtres, pooling) et nlp.pdf (NLP, Transformer, self-attention, "
    "multi-head attention, query/key/value, positional encoding). "
    "À utiliser pour retrouver des passages de ces documents lorsqu'une question "
    "porte sur le Machine Learning, le Deep Learning/CNN ou le NLP/Transformer, "
    "avec des sources exactes (nom du PDF, page, numéro de chunk, score de similarité "
    "cosinus et distance) et leurs références bibliographiques réelles. "
    "Entrée : une question complète en langage naturel (des termes techniques en "
    "anglais améliorent la pertinence car les PDF sont rédigés en anglais). "
    "Ne pas utiliser pour l'actualité, des données chiffrées en base SQL ou des "
    "questions sans rapport avec ces trois documents. "
    "L'outil ne rédige pas de réponse finale : il retourne un objet structuré "
    "(status, passages, sources, scores, metadata). Interpréter status comme suit : "
    "'success' = passages pertinents trouvés ; 'no_relevant_results' = aucun passage "
    "pertinent au-dessus du seuil (information absente ou insuffisante dans le corpus, "
    "ce n'est pas une erreur technique) ; 'empty_question' = question vide ; 'error' = "
    "erreur technique (ChromaDB ou service d'embeddings indisponible). Ne jamais "
    "inventer de source si status n'est pas 'success'."
)


class DocumentSearchInput(BaseModel):
    """Schéma d'entrée explicite de l'outil `document_search`.

    Seul `question` est accepté (`extra="forbid"`) afin d'empêcher tout appelant
    (humain ou LLM) de passer `top_k` ou `threshold` et de modifier la baseline.
    `min_length` n'est volontairement pas imposé ici pour que les chaînes vides
    (`""`, `"   "`) soient traitées par l'outil et renvoient le statut structuré
    `empty_question` au lieu d'une erreur de schéma générique.
    """

    model_config = ConfigDict(extra="forbid")

    question: str = Field(
        ...,
        description=(
            "Question en langage naturel à rechercher dans les 3 PDF du corpus "
            "(Machine Learning, Deep Learning/CNN, NLP/Transformer). "
            "Doit être non vide."
        ),
    )


def _load_manifest_index() -> dict[str, dict[str, Any]]:
    """Charge l'index des documents autorisés depuis le manifeste du corpus.

    Returns:
        Dictionnaire `{nom_fichier_pdf: descripteur_manifeste}` limité aux
        documents du manifeste (3 PDF).

    Raises:
        RuntimeError: Si le manifeste est absent, illisible ou sans document.
    """
    try:
        raw = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Impossible de lire le manifeste du corpus ({_MANIFEST_RELATIVE_PATH}) : {exc}"
        ) from exc

    documents: dict[str, dict[str, Any]] = {}
    for entry in raw.get("documents") or []:
        if not isinstance(entry, dict):
            continue
        filename = entry.get("filename")
        if not filename:
            continue
        # Normalise les séparateurs '/' ou '\\' de façon multiplateforme.
        name = Path(str(filename).replace("\\", "/")).name.strip()
        if name:
            documents[name] = entry

    if not documents:
        raise RuntimeError(
            f"Aucun document déclaré dans le manifeste ({_MANIFEST_RELATIVE_PATH})."
        )
    return documents


def _extract_source_name(item: dict[str, Any]) -> str | None:
    """Extrait le nom de fichier source d'un résultat du retriever sans l'inventer."""
    metadata = item.get("metadata")
    meta_source = metadata.get("source") if isinstance(metadata, dict) else None
    raw_source = item.get("source", meta_source)
    if raw_source is None:
        raw_source = meta_source
    if not isinstance(raw_source, str) or not raw_source.strip():
        return None
    return raw_source.strip()


def _extract_page(item: dict[str, Any]) -> Any:
    """Retourne le numéro de page issu des métadonnées (converti en int si entier)."""
    metadata = item.get("metadata")
    if isinstance(metadata, dict) and "page" in metadata:
        value = metadata.get("page")
    else:
        value = item.get("page")
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    return value


def _extract_chunk_index(item: dict[str, Any]) -> Any:
    """Retourne l'indice de chunk issu des métadonnées (converti en int si entier)."""
    metadata = item.get("metadata")
    if isinstance(metadata, dict) and "chunk_index" in metadata:
        value = metadata.get("chunk_index")
    else:
        value = item.get("chunk_index")
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    return value


def _format_reference(source: str, page: Any, chunk_index: Any = None) -> str:
    """Construit un libellé de référence à partir des seules valeurs présentes."""
    parts = [source]
    if page is not None and page != "":
        parts.append(f"page {page}")
    if chunk_index is not None and chunk_index != "":
        parts.append(f"chunk {chunk_index}")
    return " | ".join(parts)


def _build_sources(passages: list[dict[str, Any]], manifest_index: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Déduplique les références (document, page) en conservant l'ordre des passages.

    Seuls les couples `(source, page)` complets sont inclus (convention de
    `llm_service._extract_sources`). Les informations bibliographiques (titre,
    URL officielle) proviennent exclusivement du manifeste local.
    """
    sources: list[dict[str, Any]] = []
    positions: dict[tuple[str, str], int] = {}

    for passage in passages:
        source = passage["source"]
        page = passage["page"]
        chunk_index = passage["chunk_index"]

        # Ne jamais fabriquer une référence page incomplète.
        if not source or page is None or page == "":
            continue

        key = (source, str(page))
        if key not in positions:
            doc_meta = manifest_index.get(source) or {}
            entry: dict[str, Any] = {
                "source": source,
                "page": page,
                "chunk_indices": [],
                "reference": _format_reference(source, page),
                "title": doc_meta.get("title"),
                "source_url": doc_meta.get("source_url"),
            }
            positions[key] = len(sources)
            sources.append(entry)
        else:
            entry = sources[positions[key]]

        if chunk_index is not None and chunk_index not in entry["chunk_indices"]:
            entry["chunk_indices"].append(chunk_index)

    return sources


def _base_payload(
    question: Any,
    top_k: int = retriever.DEFAULT_TOP_K,
    threshold: float = retriever.DEFAULT_SIMILARITY_THRESHOLD,
) -> dict[str, Any]:
    """Construit le squelette complet du dictionnaire de sortie (contrat constant)."""
    safe_question = question if isinstance(question, str) else (None if question is None else str(question))
    return {
        "tool_name": TOOL_NAME,
        "question": safe_question,
        "status": "error",
        "message": "",
        "has_sufficient_context": False,
        "is_technical_error": False,
        "passages": [],
        "sources": [],
        "num_results": 0,
        "scores": {
            "top_k": top_k,
            "similarity_threshold": threshold,
            "distance_metric": "cosine",
            "similarity_formula": "similarity = 1 - distance",
            "score_meaning": (
                "similarity est la similarité cosinus (1 - distance cosinus ChromaDB) : "
                "plus elle est élevée (proche de 1), plus le passage est proche sémantiquement "
                "de la question. Un passage n'est retenu que si similarity >= similarity_threshold. "
                "La distance ChromaDB suit le sens inverse : plus elle est petite, plus le "
                "passage est proche (distance = 1 - similarity)."
            ),
            "raw_top_k_similarities": [],
        },
        "metadata": {
            "manifest_path": _MANIFEST_RELATIVE_PATH,
            "allowed_documents": [],
            "retriever_function": "src.retriever.search_similar_chunks",
            "filter_function": "src.retriever.filter_relevant_chunks",
            "baseline_parameters_modified": False,
            "llm_generation_called": False,
            "raw_chunks_count": 0,
            "out_of_corpus_excluded_count": 0,
            "below_threshold_excluded_count": 0,
        },
        "error": None,
        "error_type": None,
        "execution_time_s": 0.0,
        "execution_time_ms": 0.0,
    }


def run_document_search(question: str) -> dict[str, Any]:
    """Exécute la recherche documentaire structurée sans jamais lever d'exception.

    Fonction cœur métier appelée par l'outil LangChain `document_search`.
    Réutilise `retriever.search_similar_chunks` et `retriever.filter_relevant_chunks`
    avec leurs paramètres par défaut (baseline figée : TOP_K et SIMILARITY_THRESHOLD).

    Args:
        question: Question en langage naturel.

    Returns:
        Dictionnaire JSON-sérialisable respectant le contrat de sortie du Document Tool.
        Les statuts possibles sont :
        - `"success"` : au moins un passage pertinent (similarité >= seuil, source du manifeste) ;
        - `"no_relevant_results"` : recherche réussie mais aucun passage pertinent
          (résultats insuffisants/absents ; `error` reste `None`) ;
        - `"empty_question"` : question vide ou composée d'espaces (aucun appel retriever) ;
        - `"error"` : erreur technique (ChromaDB, Ollama embeddings, configuration...).
    """
    start_time = time.perf_counter()
    payload = _base_payload(question)

    try:
        # Résolution de la configuration effective de la baseline (lecture seule).
        top_k, threshold = retriever._get_retrieval_config(None, None)
        payload["scores"]["top_k"] = top_k
        payload["scores"]["similarity_threshold"] = threshold

        if not isinstance(question, str) or not question.strip():
            payload.update(
                {
                    "status": "empty_question",
                    "message": "La question est vide. Merci de fournir une question en langage naturel non vide.",
                    "has_sufficient_context": False,
                    "is_technical_error": False,
                    "error": "La question est vide. Merci de saisir une question.",
                    "error_type": "EmptyQuestion",
                }
            )
            return payload

        manifest_index = _load_manifest_index()
        allowed_documents = sorted(manifest_index)
        payload["metadata"]["allowed_documents"] = allowed_documents

        # Appel strictement identique au pipeline RAG classique (sans surcharge de paramètres).
        raw_results = retriever.search_similar_chunks(question)
        payload["metadata"]["raw_chunks_count"] = len(raw_results)
        payload["scores"]["raw_top_k_similarities"] = [
            round(float(item["similarity"]), 4)
            for item in raw_results
            if isinstance(item.get("similarity"), (int, float))
        ]

        # Garde-fou de périmètre : uniquement des passages rattachés à un PDF du manifeste.
        in_corpus_results: list[dict[str, Any]] = []
        out_of_corpus_count = 0
        for item in raw_results:
            source_name = _extract_source_name(item)
            if source_name is not None and source_name in manifest_index:
                in_corpus_results.append(item)
            else:
                out_of_corpus_count += 1

        payload["metadata"]["out_of_corpus_excluded_count"] = out_of_corpus_count

        # Filtrage par le seuil de similarité de la baseline (0.65 via .env, non modifié).
        relevant_results = retriever.filter_relevant_chunks(in_corpus_results)
        payload["metadata"]["below_threshold_excluded_count"] = (
            len(in_corpus_results) - len(relevant_results)
        )

        passages: list[dict[str, Any]] = []
        for rank, item in enumerate(relevant_results, start=1):
            source_name = _extract_source_name(item)
            page = _extract_page(item)
            chunk_index = _extract_chunk_index(item)
            similarity = float(item["similarity"])
            raw_distance = item.get("distance")
            distance = float(raw_distance) if raw_distance is not None else None
            raw_metadata = item.get("metadata")
            metadata_copy = dict(raw_metadata) if isinstance(raw_metadata, dict) else {}

            passages.append(
                {
                    "rank": rank,
                    "text": item.get("text") or "",
                    "source": source_name,
                    "page": page,
                    "chunk_index": chunk_index,
                    "similarity": similarity,
                    "distance": distance,
                    "reference": _format_reference(source_name, page, chunk_index),
                    "metadata": metadata_copy,
                }
            )

        sources = _build_sources(passages, manifest_index)
        payload["passages"] = passages
        payload["sources"] = sources
        payload["num_results"] = len(passages)

        if passages:
            payload["status"] = "success"
            payload["message"] = (
                f"{len(passages)} passage(s) pertinent(s) retrouvé(s) dans les documents du corpus "
                f"(similarité cosinus >= {threshold})."
            )
            payload["has_sufficient_context"] = True
            payload["is_technical_error"] = False
            payload["error"] = None
        else:
            payload["status"] = "no_relevant_results"
            payload["message"] = (
                "Aucun passage pertinent trouvé dans les documents du corpus : "
                f"aucun passage ne dépasse le seuil de similarité ({threshold}) parmi les "
                f"{len(in_corpus_results)} passage(s) du périmètre examiné. "
                "L'information demandée est absente ou insuffisante dans le corpus documentaire "
                "au regard du critère de pertinence actuel."
            )
            payload["has_sufficient_context"] = False
            payload["is_technical_error"] = False
            payload["error"] = None

    except Exception as exc:
        # Aucune exception ne doit interrompre brutalement l'application appelante.
        error_message = str(exc).strip() or type(exc).__name__
        payload["status"] = "error"
        payload["message"] = (
            "Erreur technique lors de la recherche documentaire dans ChromaDB "
            f"(détail : {error_message}). Vérifiez l'accès à ChromaDB et au serveur Ollama "
            "(génération des embeddings)."
        )
        payload["passages"] = []
        payload["sources"] = []
        payload["num_results"] = 0
        payload["has_sufficient_context"] = False
        payload["is_technical_error"] = True
        payload["error"] = error_message
        payload["error_type"] = type(exc).__name__

    finally:
        elapsed_s = time.perf_counter() - start_time
        payload["execution_time_s"] = round(elapsed_s, 4)
        payload["execution_time_ms"] = round(elapsed_s * 1000.0, 3)

    return payload


def _handle_input_validation_error(exc: ValidationError) -> dict[str, Any]:
    """Convertit une erreur de schéma d'entrée Pydantic en sortie structurée standard.

    Utilisé par LangChain (`handle_validation_error`) lorsque l'appelant transmet
    par exemple un type non-string pour `question`, un champ manquant ou un champ
    supplémentaire interdit (`top_k`, `threshold`, etc.).
    """
    details: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(part) for part in err.get("loc", ())) or "input"
        details.append(f"{loc}: {err.get('msg', 'valeur invalide')}")
    detail_text = "; ".join(details) if details else str(exc)

    payload = _base_payload(question=None)
    payload.update(
        {
            "status": "error",
            "message": (
                "Entrée invalide pour l'outil document_search (schéma attendu : "
                f"un seul champ 'question' de type chaîne de caractères). Détail : {detail_text}"
            ),
            "has_sufficient_context": False,
            "is_technical_error": False,
            "error": f"ValidationError: {detail_text}",
            "error_type": "ValidationError",
        }
    )
    return payload


document_search = StructuredTool.from_function(
    func=run_document_search,
    name=TOOL_NAME,
    description=TOOL_DESCRIPTION,
    args_schema=DocumentSearchInput,
    handle_validation_error=_handle_input_validation_error,
    return_direct=False,
)


__all__ = [
    "TOOL_NAME",
    "TOOL_DESCRIPTION",
    "VALID_STATUSES",
    "DocumentSearchInput",
    "document_search",
    "run_document_search",
]

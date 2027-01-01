"""Benchmark reproductible. Exécuter depuis la racine après préparation du corpus."""
import argparse
import csv
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from dotenv import load_dotenv
from src import llm_service
from src.agent.enhanced import run_assistant
from src.vector_store import get_collection
from src.agent.config import AgentLLMConfig

ROOT = Path(__file__).resolve().parents[2]


def baseline(question):
    # Instrumentation externe au pipeline historique : aucun changement de paramètres.
    calls, tokens = [], []
    original = llm_service._get_client
    class Client:
        def chat(self, *args, **kwargs):
            calls.append(1)
            response = original().chat(*args, **kwargs)
            tokens.append((getattr(response, "prompt_eval_count", None),
                           getattr(response, "eval_count", None)))
            return response
    with patch.object(llm_service, "_get_client", return_value=Client()):
        result = llm_service.generate_rag_response(question)
    complete = len(tokens) == len(calls) and all(a is not None and b is not None for a,b in tokens)
    result["metrics"] = {"llm_calls": len(calls), "input_tokens": sum(a for a,b in tokens) if complete else None,
                         "output_tokens": sum(b for a,b in tokens) if complete else None}
    result["tools_used"] = ["document_search"] if result.get("filtered_chunks") else []
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, help="Sous-ensemble de vérification, pas benchmark complet")
    args = parser.parse_args()
    os.chdir(ROOT)
    load_dotenv(ROOT/".env")
    os.environ.setdefault("CHROMA_PERSIST_DIRECTORY", str(ROOT/"database_agentic"))
    collection = get_collection()
    meta = collection.get(include=["metadatas"])["metadatas"]
    if collection.count() != 181 or {m["source"] for m in meta} != {"machine_learning.pdf","deep_learning.pdf","nlp.pdf"}:
        raise SystemExit("Index incorrect : lancez python -m scripts.prepare_corpus")
    if AgentLLMConfig.from_env().model != os.getenv("LLM_MODEL", "qwen3:1.7b"):
        raise SystemExit("Le modèle des deux systèmes doit être identique.")
    questions = json.loads((Path(__file__).parent/"questions.json").read_text(encoding="utf-8"))
    if args.limit:
        questions = questions[:args.limit]
    target = Path(__file__).parent/"results"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    target.mkdir(parents=True)
    rows, raw = [], []
    for item in questions:
        # Baseline et agent documentaire sur D1-D4, baseline et multi-sources partout.
        modes = ["classic", "multi"] + (["documents"] if item["category"] == "documents" else [])
        for mode in modes:
            start = time.perf_counter()
            try:
                result = baseline(item["question"]) if mode == "classic" else run_assistant(item["question"], document_only=mode=="documents")
            except Exception as exc:
                result = {"status":"error","error":type(exc).__name__,"metrics":{},"sources":[]}
            seconds = time.perf_counter()-start
            m = result.get("metrics", {})
            used = result.get("tools_used", [])
            row = dict(id=item["id"], category=item["category"], mode=mode,
                       seconds=round(seconds, 3), llm_calls=m.get("llm_calls"),
                       input_tokens=m.get("input_tokens"), output_tokens=m.get("output_tokens"),
                       status=result.get("status") or ("error" if result.get("error") else "generated" if result.get("has_sufficient_context") else "abstention"),
                       sources=len(result.get("sources") or []),
                       tool_coverage=int(set(item["expected_tools"]).issubset(used)),
                       quality_0_to_2="", accuracy_0_to_2="", relevance_0_to_2="", hallucination_0_or_1="", citation_0_to_2="")
            rows.append(row)
            raw.append({"case":item,"mode":mode,"result":result,"seconds":seconds})
            (target/"raw.json").write_text(json.dumps(raw,ensure_ascii=False,indent=2,default=str),encoding="utf-8")
            with (target/"results.csv").open("w", encoding="utf-8-sig", newline="") as f:
                writer=csv.DictWriter(f,fieldnames=list(row))
                writer.writeheader(); writer.writerows(rows)
            print(item["id"], mode, row["status"], row["seconds"], flush=True)
    print("Résultats :", target)
    from evaluation.comparative.plots import summarize
    summarize(target/"results.csv")

if __name__ == "__main__":
    main()

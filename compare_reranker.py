"""Compare hybrid retrieval with and without the local cross-encoder."""
import argparse
import json
import os
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv
from langsmith import tracing_context

from compare_search import source_name


def ranking_metrics(hits, expected):
    expected = {source_name(s) for s in expected}
    sources = [source_name(doc.metadata["source"]) for doc, _ in hits]
    rank = next((i for i, source in enumerate(sources, 1) if source in expected), None)
    return {"source_hit_at_k": float(rank is not None), "source_hit_at_1": float(rank == 1),
            "chunk_mrr": 1 / rank if rank else 0.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, default=Path("../doyle/rag_eval.local.jsonl"))
    parser.add_argument("--output", type=Path, default=Path(".local-rag/reranker_comparison.json"))
    parser.add_argument("--expansion", choices=["off", "rules", "llm"], default="rules",
                        help="LLM expansion may incur API charges")
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if not 1 <= args.k <= 50 or (args.limit is not None and args.limit < 1):
        parser.error("Use k between 1 and 50 and a positive limit")
    load_dotenv(Path.cwd() / ".env", override=False)
    from rag_service.evaluation import load_examples
    from rag_service.local_rag import get_store
    from rag_service.reranking import DEFAULT_MODEL, candidate_count, get_reranker, rerank_chunks

    examples = load_examples(args.examples)[:args.limit]
    count = max(args.k, candidate_count())
    rows = []
    try:
        with tracing_context(enabled=False):
            store = get_store()
            start = perf_counter()
            get_reranker(os.getenv("RAG_RERANK_MODEL", DEFAULT_MODEL), os.getenv("RAG_RERANK_DEVICE", "cpu"))
            load_seconds = perf_counter() - start
            for example in examples:
                question = example["question"]
                start = perf_counter()
                candidates = store.search(question, count, mode="hybrid", expansion=args.expansion, rerank=False)
                retrieval_seconds = perf_counter() - start
                start = perf_counter()
                ranked = rerank_chunks(question, candidates, args.k)
                rerank_seconds = perf_counter() - start
                rows.append({"question": question,
                             "baseline": ranking_metrics(candidates[:args.k], example["sources"]),
                             "reranked": ranking_metrics(ranked, example["sources"]),
                             "retrieval_seconds": retrieval_seconds, "rerank_seconds": rerank_seconds})
        summary = {stage: {key: sum(row[stage][key] for row in rows) / len(rows)
                           for key in rows[0][stage]} for stage in ("baseline", "reranked")}
        summary["mean_retrieval_seconds"] = sum(r["retrieval_seconds"] for r in rows) / len(rows)
        summary["mean_rerank_seconds"] = sum(r["rerank_seconds"] for r in rows) / len(rows)
        report = {"k": args.k, "candidates": count, "count": len(rows), "expansion": args.expansion,
                  "model": os.getenv("RAG_RERANK_MODEL", DEFAULT_MODEL),
                  "rerank_weight": float(os.getenv("RAG_RERANK_WEIGHT", "0.6")),
                  "model_load_seconds": load_seconds, "summary": summary, "results": rows}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2))
        print("Saved:", args.output)
    finally:
        if get_store.cache_info().currsize:
            get_store().close()
            get_store.cache_clear()


if __name__ == "__main__":
    main()

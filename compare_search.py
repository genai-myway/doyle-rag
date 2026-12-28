"""Compare dense and hybrid retrieval against the existing Doyle examples."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv
from langsmith import tracing_context


def source_name(path):
    return Path(path.replace("\\", "/")).name.casefold()


def metrics(hits, expected):
    sources = list(dict.fromkeys(source_name(doc.metadata["source"]) for doc, _ in hits))
    expected = {source_name(s) for s in expected}
    matches = expected.intersection(sources)
    rank = next((i for i, s in enumerate(sources, 1) if s in expected), None)
    return {"source_hit_rate": float(bool(matches)), "source_recall": len(matches) / len(expected),
            "source_precision": len(matches) / len(sources) if sources else 0.0,
            "source_mrr": 1 / rank if rank else 0.0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, default=Path("../doyle/rag_eval.local.jsonl"))
    parser.add_argument("--output", type=Path, default=Path(".local-rag/hybrid_comparison.json"))
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if not 1 <= args.k <= 50 or (args.limit is not None and args.limit < 1):
        parser.error("Use k between 1 and 50 and a positive limit")
    load_dotenv(Path.cwd() / ".env", override=False)
    from rag_service.evaluation import load_examples
    from rag_service.local_rag import get_store

    examples = load_examples(args.examples)[:args.limit]
    results = []
    try:
        with tracing_context(enabled=False):
            store = get_store()
            for example in examples:
                row = {"question": example["question"]}
                for mode in ("dense", "hybrid"):
                    start = perf_counter()
                    hits = store.search(example["question"], args.k, mode=mode, expansion="off", rerank=False)
                    row[mode] = {**metrics(hits, example["sources"]),
                                 "seconds": perf_counter() - start}
                results.append(row)
        summary = {mode: {key: sum(row[mode][key] for row in results) / len(results)
                          for key in results[0][mode]} for mode in ("dense", "hybrid")}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"k": args.k, "count": len(results), "summary": summary,
                                           "results": results}, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
        print(json.dumps(summary, indent=2))
        print("Saved:", args.output)
    finally:
        if get_store.cache_info().currsize:
            get_store().close()
            get_store.cache_clear()


if __name__ == "__main__":
    main()

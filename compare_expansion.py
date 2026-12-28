"""Compare hybrid retrieval with and without query expansion."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv
from langsmith import tracing_context

from compare_search import metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, default=Path("../doyle/rag_eval.local.jsonl"))
    parser.add_argument("--output", type=Path, default=Path(".local-rag/expansion_comparison.json"))
    parser.add_argument("--expansion", choices=["rules", "llm"], default="rules",
                        help="LLM mode calls the configured model and may incur charges")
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
                for mode in ("off", args.expansion):
                    start = perf_counter()
                    hits = store.search(example["question"], args.k, mode="hybrid", expansion=mode, rerank=False)
                    row[mode] = {**metrics(hits, example["sources"]), "seconds": perf_counter() - start}
                results.append(row)
        summary = {mode: {key: sum(row[mode][key] for row in results) / len(results)
                          for key in results[0][mode]} for mode in ("off", args.expansion)}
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

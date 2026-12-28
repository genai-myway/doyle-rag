"""Inspect the chunks retrieved for one local question per reference document."""
import argparse
import json
from pathlib import Path

from dotenv import load_dotenv
from langsmith import tracing_context


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--examples", type=Path, default=Path("retrieval_examples.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("retrieval_results.json"))
    parser.add_argument("-k", type=int, default=5, help="Chunks to retrieve per question")
    parser.add_argument("--expansion", choices=["off", "rules", "llm"], default="rules",
                        help="LLM mode calls the configured model and may incur charges")
    parser.add_argument("--no-rerank", action="store_true", help="Inspect the pre-reranking results")
    args = parser.parse_args()
    if not 1 <= args.k <= 50:
        parser.error("-k must be between 1 and 50")

    load_dotenv(Path.cwd() / ".env", override=False)
    from rag_service.local_rag import get_store, retrieve

    examples = [json.loads(line) for line in args.examples.read_text(encoding="utf-8").splitlines()
                if line.strip()]
    results = []
    try:
        with tracing_context(enabled=False):
            for example in examples:
                hits = retrieve(example["question"], args.k, expansion=args.expansion, rerank=False if args.no_rerank else None)
                results.append({"question": example["question"],
                                "expected_source": example["expected_source"],
                                "chunks": [{"rank": rank, "score": hit["score"],
                                            "text": hit["text"], "metadata": hit["metadata"]}
                                           for rank, hit in enumerate(hits, 1)]})
        args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Saved {len(results)} questions and their retrieved chunks to {args.output}")
    finally:
        if get_store.cache_info().currsize:
            get_store().close()
            get_store.cache_clear()


if __name__ == "__main__":
    main()

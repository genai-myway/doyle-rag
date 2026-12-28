"""Local document ingestion and LangSmith-traced question answering."""
import argparse
import json
import os
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-trace", action="store_true", help="Disable LangSmith tracing for this run")
    sub = parser.add_subparsers(dest="command", required=True)
    ingest = sub.add_parser("ingest", help="Index a local directory recursively")
    ingest.add_argument("directory")
    ingest.add_argument("--force", action="store_true")
    sub.add_parser("enrich", help="Refresh document metadata and vectors for indexed chunks")
    for name in ("query", "ask"):
        cmd = sub.add_parser(name)
        cmd.add_argument("question")
        cmd.add_argument("-k", type=int, default=5)
        if name == "ask":
            cmd.add_argument("--single-pass", action="store_true", help="Use the original retrieval and generation flow")
    args = parser.parse_args()

    from dotenv import load_dotenv
    from langsmith import tracing_context

    load_dotenv(Path.cwd() / ".env", override=False)
    enabled = not args.no_trace and os.getenv("LANGSMITH_TRACING", "false").lower() in {"true", "1", "yes", "on"}
    if enabled and not os.getenv("LANGSMITH_API_KEY"):
        parser.error("Set LANGSMITH_API_KEY in .env or use --no-trace")
    from . import local_rag

    try:
        with tracing_context(enabled=enabled, project_name=os.getenv("LANGSMITH_PROJECT", "doyle-local-rag")):
            if args.command == "ingest":
                result = local_rag.ingest(args.directory, args.force)
            elif args.command == "enrich":
                result = local_rag.get_store().enrich_existing()
            elif args.command == "query":
                result = local_rag.retrieve(args.question, args.k)
            else:
                ask = local_rag.single_pass_ask if args.single_pass else local_rag.ask
                result = ask(args.question, args.k)
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except Exception as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    finally:
        if local_rag.get_store.cache_info().currsize:
            local_rag.get_store().close()
            local_rag.get_store.cache_clear()
        if enabled:
            from langchain_core.tracers.langchain import wait_for_all_tracers
            wait_for_all_tracers()


if __name__ == "__main__":
    main()

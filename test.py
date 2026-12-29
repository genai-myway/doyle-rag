"""Run Amazon Bedrock Converse examples for comparison with local RAG."""
import argparse
import json
import sys
from pathlib import Path
import boto3
from botocore.exceptions import BotoCoreError, ClientError

from rag_service.bedrock_example import ask


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question", nargs="?", help="Question to ask")
    parser.add_argument("--model-id", default="openai.gpt-oss-120b-1:0")
    parser.add_argument("--region", help="AWS region (defaults to the AWS SDK configuration)")
    parser.add_argument("--profile", help="AWS profile name")
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--context-file", type=Path, help="UTF-8 text of retrieved excerpts")
    parser.add_argument("--examples", type=Path, help="JSONL file with a question per row")
    args = parser.parse_args()
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive")
    if args.examples and (args.question or args.context_file):
        parser.error("Use --examples alone; each row may include a context string")
    try:
        if args.examples:
            rows = []
            for number, line in enumerate(args.examples.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if (not isinstance(row, dict) or not isinstance(row.get("question"), str)
                        or not row["question"].strip() or not isinstance(row.get("context", ""), str)):
                    raise ValueError(f"Invalid question or context on line {number}")
                rows.append((row["question"], row.get("context", "")))
            if not rows:
                raise ValueError("Examples file is empty")
        else:
            context = args.context_file.read_text(encoding="utf-8") if args.context_file else ""
            rows = [(args.question or "In one sentence, what is Amazon Bedrock?", context)]
        session = boto3.Session(profile_name=args.profile, region_name=args.region)
        client = session.client("bedrock-runtime")
        for question, context in rows:
            result = ask(client, args.model_id, question, args.max_tokens, context)
            if args.examples:
                print(json.dumps(result, ensure_ascii=False), flush=True)
            else:
                print(result["answer"] or "(No text returned)")
                usage = result["usage"]
                print(f"\n[{usage['inputTokens']} in, {usage['outputTokens']} out, "
                      f"{result['latency_seconds']}s]")
    except (BotoCoreError, ClientError, OSError, ValueError) as exc:
        print(f"Bedrock example failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

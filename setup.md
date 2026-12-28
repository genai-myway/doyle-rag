# Local setup

## Prerequisites

Install Python 3.12, [uv](https://docs.astral.sh/uv/getting-started/installation/)
and [Ollama](https://ollama.com/). Start Ollama before indexing or querying.
The local dependencies include PyTorch and Docling. Initial model downloads
can take time and disk space.

Run these commands from the project directory

```sh
uv sync --locked --extra local
ollama pull nomic-embed-text
```

## Configure

```sh
cp .env.example .env
```

Edit `.env` before running commands. For local retrieval without cloud
services, set

```env
LANGSMITH_TRACING=false
RAG_EMBED_MODEL=nomic-embed-text
RAG_EMBED_DIMENSIONS=768
RAG_SEARCH_MODE=hybrid
RAG_QUERY_EXPANSION=rules
RAG_RERANK_ENABLED=true
```

For answers with Claude, set `RAG_CHAT_PROVIDER=anthropic`,
`RAG_CHAT_MODEL` to a model available to your account, and
`ANTHROPIC_API_KEY` to your key. Alternatively, set
`RAG_CHAT_PROVIDER=ollama`, set `RAG_CHAT_MODEL` to a local model and pull
that model with Ollama. Querying chunks does not require a chat model.

For LangSmith, set `LANGSMITH_TRACING=true`,
`LANGSMITH_API_KEY` and `LANGSMITH_PROJECT`. Traces can contain document
text and answers. Use only data approved for the configured providers.
Keep `.env` out of version control.

## Index and query

Put your own files in `documents/` or choose another directory. Supported
formats are TXT, Markdown, DOCX, PDF, JPG, JPEG and PNG. Docling handles
PDFs and images, including OCR. Model artifacts may download on first use.
The cross-encoder also downloads its public weights on first query.

```sh
uv run --extra local local-rag --no-trace ingest ./documents
uv run --extra local local-rag --no-trace query "What is the loan amount?"
uv run --extra local local-rag --no-trace ask "What is the loan amount?"
```

Omit `--no-trace` to use your LangSmith configuration. The local index
lives under `.local-rag/` by default. Only one process may open it at a time.
Use a fresh `RAG_LOCAL_INDEX` path for a separate index. Changing embedding
models requires the matching dimension and a new index.

## Inspect and evaluate

```sh
uv run --extra local python inspect_retrieval.py --examples /path/to/retrieval_examples.jsonl -k 5
uv run --extra local python compare_reranker.py -k 5 --examples /path/to/examples.jsonl
uv run --extra local python evaluate_langsmith.py --examples /path/to/examples.jsonl
```

For inspection, create a JSONL file with `question` and `expected_source`
on each line. The inspection example file is local and may not be shared.

For comparison and evaluation, supply a JSONL file with `question`, `answer` and `sources` fields on
each line. Sources must match filenames in the indexed documents. Evaluation
defaults to a sibling Doyle file, so provide your own path when it is absent.
The LangSmith evaluator requires a LangSmith key and a configured chat model.
Quality judging uses `RAG_JUDGE_PROVIDER` and `RAG_JUDGE_MODEL`; set
`--no-judge` to skip judging. Claude calls can incur charges. Even
`--limit` uploads the full reference dataset to LangSmith.

## Troubleshooting

- If embeddings fail, check that Ollama is running and the embedding model
  has been pulled.
- If tracing fails, check the LangSmith settings or use `--no-trace` for
  local CLI commands.
- If an index is already locked, close the other process using it.
- To refresh metadata for an older index, back up its Qdrant and manifests
  directories, then run `uv run --extra local local-rag --no-trace enrich`.

Run tests with `uv run --extra local python -m unittest discover -s tests -v`.

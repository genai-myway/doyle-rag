# Standalone RAG service

A separate S3-to-Qdrant RAG pipeline. It does not import Doyle or require Telegram.
Start locally before deploying to AWS.

## Components

- S3 stores original files, HTML/JSON conversions and per-document manifests.
- Docling converts PDF, DOCX and images with OCR and table recognition. UTF-8
  TXT and Markdown bypass Docling for faster ingestion.
- LangChain splits text and uses Amazon Titan Text Embeddings v2 through Bedrock.
- Qdrant stores and searches vectors. Local disk mode is for development.
  For Lambda, use a shared Qdrant server and set `QDRANT_URL`.
- Optional Bedrock chat generation answers using retrieved excerpts and citations.

## Local setup

Install uv and Python 3.12, then run from this folder.

```sh
uv sync --locked --extra ingestion
export RAG_BUCKET=rahul-shekhawat-docs
export AWS_DEFAULT_REGION=us-east-1
uv run rag-service status personal-docs/example.pdf
uv run --extra ingestion rag-service sync
uv run rag-service query "What is the loan amount?"
```

Use your existing AWS credential environment. The bucket is not modified until
ingestion runs. `sync` reads supported objects under `personal-docs/` and skips
unchanged revisions. For one file use
`uv run --extra ingestion rag-service ingest personal-docs/example.pdf`.
The first PDF/image conversion may download Docling model artifacts.
Image OCR explicitly uses ONNX Runtime and full-page recognition. Allow
sufficient disk space and time. The ingestion extra is large.

Query only needs the base dependencies. To generate an answer, set a compatible
Bedrock chat model ID and run

```sh
export RAG_CHAT_MODEL=your-bedrock-chat-model-id
uv run rag-service ask "What is the loan amount?"
```

The default local Qdrant database lives in `.qdrant/`. Local Qdrant permits
one process to open that directory at a time. Run CLI commands sequentially.

## Outputs and status

S3 writes go under `rag-derived/converted/<source-hash>/<revision>/` and
`rag-derived/manifests/<namespace>/<source-hash>.json`. The manifest names the exports
and expected vector count. Qdrant payloads retain the original S3 key, filename,
page where available, revision and chunk number.

```sh
uv run rag-service status personal-docs/example.pdf
```

Compare `vector_count` with `chunks`. A manifest is written after indexing
and stale-revision cleanup. Concurrent ingestion of the same key can race,
so avoid running sync and event processing on the same key simultaneously.
Deleting a source does not automatically remove its vectors.

## Configuration

| Variable | Default |
| --- | --- |
| `RAG_BUCKET` | required |
| `RAG_RAW_PREFIX` | `personal-docs/` |
| `RAG_DERIVED_PREFIX` | `rag-derived/` |
| `RAG_COLLECTION` | `documents` |
| `RAG_EMBEDDING_MODEL` | `amazon.titan-embed-text-v2:0` |
| `RAG_DIMENSIONS` | `1024` |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `1200` / `180` |
| `RAG_MAX_BYTES` | `20971520` |
| `QDRANT_PATH` | `.qdrant` |
| `QDRANT_URL` | unset, uses local disk |
| `QDRANT_API_KEY` | optional for hosted Qdrant |

Use a new collection and re-ingest when changing the embedding model or
dimensions. Prefixes must be separate and end in a slash.

## Optional Lambda

The Dockerfile builds one image with the handler
`rag_service.lambda_handler.handler`. The same function accepts S3
ObjectCreated notifications and direct requests such as
`{"question":"What is the loan amount?","k":5}`. Configure notifications
for the raw prefix only. Set `RAG_BUCKET` and `QDRANT_URL` in the function
along with any non-default settings. Local Qdrant storage cannot serve as a
shared persistent Lambda index.

```sh
docker buildx build --platform linux/arm64 --provenance=false --sbom=false --load -t standalone-rag:local .
```

Use `linux/amd64` for an x86_64 function. The image includes Docling and CPU
PyTorch. Verify image size, available memory, timeout and temporary storage
before deployment. First-use model downloads can be slow. For long or large
documents, run `sync` on a longer-running worker. The image build and live
AWS deployment require verification in your environment.

## Deep Agents

`examples/deep_agent_tool.py` exposes a LangChain tool that returns source
excerpts. Add `search_documents` to your agent's tools and point its process
at the same bucket and Qdrant collection. A running agent should use a Qdrant
server if another process is writing to the index.

## Tests

```sh
uv run --locked python -m unittest discover -s tests -v
```

Tests use a real local Qdrant database with fake embeddings and S3. They do not
contact AWS. See the [LangChain AWS integration](https://docs.langchain.com/oss/python/integrations/providers/aws),
[Qdrant integration](https://docs.langchain.com/oss/python/integrations/vectorstores/qdrant)
and [Docling documentation](https://docling-project.github.io/docling/).

To run the optional real Docling conversion checks after installing the
ingestion extra, use

```sh
RAG_TEST_DOCLING=1 uv run --extra ingestion python -m unittest discover -s tests -v
```

# Local RAG with LangChain, Docling and LangSmith

Index files from a local directory, search them, and generate cited answers
using Ollama or Anthropic for answer generation. LangSmith tracing is optional and sends run data
to LangSmith when enabled. No AWS or S3 setup is needed for this workflow.

See [setup.md](setup.md) for a fresh installation and configuration guide.

## Retrieval and quality strategies

| Strategy | Implementation |
| --- | --- |
| Structured extraction | Docling converts PDFs and images with OCR and table structure enabled. |
| Section-aware chunking | Markdown headings guide splitting, followed by overlapping character chunks. |
| Document context | Filename-derived titles, broad document types and headings enrich embeddings, BM25 and reranking. Original chunk text is preserved. |
| Hybrid retrieval | Nomic dense vectors in Qdrant and BM25 keyword rankings are combined with reciprocal rank fusion. |
| Query expansion | Local synonyms produce variants; optional LLM expansion preserves identifiers. Original wording receives 70% of fusion weight. |
| Cross-encoder reranking | A local MiniLM cross-encoder scores candidates. Weighted rank fusion retains the original retrieval ranking as a signal. |
| Evaluation and tracing | Source hit rate, recall, precision, MRR and latency track retrieval. Optional Claude judging measures answer quality; LangSmith records experiments and traces. |

These methods are configurable. Source metrics alone do not establish that
a chunk contains the answer. See the sections below for commands and settings.

## 1. Install

```sh
cd /Users/rsshekhawat/Projects/doyle-rag
uv sync --locked --extra local
```

The local extra includes Docling and PyTorch. The first PDF/image conversion
may download Docling model artifacts. Allow time and disk space.

Install or start Ollama, then make the models available

```sh
ollama pull nomic-embed-text
ollama pull gemma4:12b
```

You can choose another chat model by changing `RAG_CHAT_MODEL`. If changing
the embedding model, also set its actual `RAG_EMBED_DIMENSIONS`. A new
collection is selected for each model and dimension pair. Re-ingest after
changing embeddings.

## 2. Enable LangSmith tracing

```sh
test -e .env || cp .env.example .env
```

Edit `.env` and set `LANGSMITH_API_KEY` to your LangSmith key. The example
enables tracing with `LANGSMITH_TRACING=true` and
`LANGSMITH_PROJECT=doyle-local-rag`. Existing shell environment variables
take precedence over `.env`. The file is ignored by Git.

**Privacy:** traces can include document text, questions, retrieved chunks and
answers. Use synthetic or approved documents when tracing is enabled. Set
`LANGSMITH_TRACING=false` or pass `--no-trace` to keep the workflow from
sending traces. Model downloads may still require network access.

## 3. Add local documents and run

Place files in `documents/` or select another local directory. A fictional
sample loan document is included. Supported formats are TXT, Markdown, DOCX,
PDF, JPG, JPEG and PNG.

```sh
uv run --extra local local-rag ingest ./documents
uv run --extra local local-rag query "What is the loan amount?"
uv run --extra local local-rag ask "What is the loan amount?"
```

`query` returns ranked excerpts and their source filenames. `ask` uses a
LangChain Deep Agent to decide when to search, reformulate queries, request
more chunks, and assess the evidence before answering with numbered citations.
Each search uses the existing local retrieval pipeline, including its configured
hybrid search, expansion and reranking. Citation numbers refer to positions in
the returned `sources` list. The agent can still misjudge evidence sufficiency.

The chat model must support tool calling. Configure `RAG_CHAT_PROVIDER` and
`RAG_CHAT_MODEL` for Ollama or Anthropic as usual. The agent defaults to four
searches and a LangGraph recursion limit of 30. Set `RAG_AGENT_MAX_SEARCHES`
and `RAG_AGENT_RECURSION_LIMIT` to adjust these limits. If the graph reaches
its limit, the response reports that it could not verify an answer.

To run the original one-search flow

```sh
uv run --extra local local-rag ask --single-pass "What is the loan amount?"
```

The local Qdrant index is stored under `.local-rag/`. Changed files are
re-indexed, and unchanged files are skipped. Use `ingest ./documents --force`
to rebuild those files. Removing a file from the directory does not remove
its existing vectors. Use a fresh `RAG_LOCAL_INDEX` directory for a clean
rebuild. Only one process can open a local Qdrant index at a time.

To run without LangSmith

```sh
uv run --extra local local-rag --no-trace ingest ./documents
uv run --extra local local-rag --no-trace ask "What is the loan amount?"
```

## 4. View traces

Open [LangSmith](https://smith.langchain.com/) and select the
`doyle-local-rag` project under Tracing Projects. Ingestion traces include
load, split and index spans. Question traces include retrieval and, for
`ask`, agent execution and retrieval steps. Single-pass mode also traces
generation and the LangChain prompt/model steps. The CLI flushes
queued traces before exiting. Verify your API key and project name if traces
do not appear.

## Tests

```sh
uv run --extra local python -m unittest discover -s tests -v
RAG_TEST_DOCLING=1 uv run --extra local python -m unittest discover -s tests -v
```

The first command uses fake embeddings for local index tests. The opt-in
Docling test runs real JPEG OCR and may download models.

## Other workflows

The existing S3/Bedrock workflow remains available via `rag-service` and the
optional Lambda image. The local commands above do not use it. See
[the S3 workflow](docs/S3_WORKFLOW.md).

## References

- [LangChain Docling loader](https://github.com/docling-project/docling-langchain)
- [LangSmith tracing](https://docs.langchain.com/langsmith/conditional-tracing)
- [LangChain chat integrations](https://docs.langchain.com/oss/python/integrations/chat)
## Evaluate the local RAG with LangSmith and Anthropic

The evaluator reads the 50 examples from
`../doyle/rag_eval.local.jsonl` and searches this project's existing local
Qdrant index. Ensure the corresponding files have been indexed with
`local-rag ingest ./documents`.

Set `ANTHROPIC_API_KEY` and `LANGSMITH_API_KEY` in `.env`. The example
configuration uses Claude for answer generation and judging, with Ollama
Nomic for embeddings. LangSmith needs its own API key.

```sh
uv sync --locked --extra local
# Quick experiment
uv run --extra local python evaluate_langsmith.py --limit 2 --no-judge
# Full experiment with Claude quality judging
uv run --extra local python evaluate_langsmith.py
```

The first live run creates a LangSmith dataset from the JSONL file. Later
runs reuse it when the contents match. Even with `--limit`, the full reference
dataset is uploaded. Experiments include source hit rate, recall, precision,
MRR, latency and, with judging enabled, answer correctness, groundedness,
answer relevance and context relevance. Open **Datasets & Experiments** in
LangSmith to inspect runs and traces.

Use `--offline --no-judge` for local-only reporting without LangSmith
publishing. If the configured chat provider is Anthropic, answer generation
still sends the question and retrieved excerpts to Anthropic. Live evaluation
sends reference answers and trace content to LangSmith. Review the documents
and examples before running. Full judging uses additional paid model calls.

Override the input with `--examples /path/to/examples.jsonl`, the number of
questions with `--limit N`, or the number of retrieved chunks with `-k N`.

## Hybrid search

Local retrieval defaults to dense Nomic/Qdrant similarity plus BM25 keyword
ranking. LangChain's EnsembleRetriever combines the two rankings with equal
weights using reciprocal rank fusion. Results include component scores and
ranks in `metadata.search_scores`. The existing vector index is reused.

Set `RAG_SEARCH_MODE=dense` to use the original dense-only search.
`RAG_HYBRID_CANDIDATES` controls the number of candidates per search (default
24). Hybrid search builds an in-memory BM25 index from the local Qdrant chunks.

Compare retrieval on the existing Doyle examples without Claude or LangSmith

```sh
uv run --extra local python compare_search.py -k 5
```

The report is saved under `.local-rag/hybrid_comparison.json`.

## Query expansion

Hybrid retrieval now includes up to two additional query variants. The
original question always has 70% of the query-fusion weight. The default
`RAG_QUERY_EXPANSION=rules` uses local domain synonyms and makes no LLM calls.
Queries without matching terms use the original wording alone.

Set `RAG_QUERY_EXPANSION=off` to disable expansion. Set
`RAG_QUERY_EXPANSION=llm` to generate variants with the configured chat
provider. This may incur API costs and sends the question to that provider.
Override the provider and model with `RAG_EXPANSION_PROVIDER` and
`RAG_EXPANSION_MODEL`. Failed LLM expansion falls back to rules.
`RAG_EXPANSION_COUNT` accepts 1–4 variants.

Expanded results include `metadata.query_expansion` with variants, ranks and
the query-fusion score. No document re-ingestion is required.

```sh
uv run --extra local python compare_expansion.py
```

The comparison defaults to rules and writes
`.local-rag/expansion_comparison.json`. Use `--expansion llm --limit 2` to
test model-generated variants with a small sample first.

## Local cross-encoder reranking

Retrieval first runs dense/BM25 hybrid search and query expansion as configured.
A local Sentence Transformers cross-encoder then scores the original question
with each candidate chunk. Weighted reciprocal rank fusion combines the
cross-encoder ranking with the original retrieval ranking and returns the
best `k` chunks. The default model
is `cross-encoder/ms-marco-MiniLM-L-6-v2`. This stage does not require an
Anthropic key or re-ingestion. Model weights download from Hugging Face on first
use and are cached locally. Subsequent runs can use the cache offline.

```sh
uv sync --locked --extra local
uv run --extra local python inspect_retrieval.py -k 5
uv run --extra local python compare_reranker.py -k 5 --limit 2
uv run --extra local python compare_reranker.py -k 5
```

The comparison uses the same hybrid candidates for both rankings and writes
`.local-rag/reranker_comparison.json`. It reports source hit rate at k and
at rank 1, reciprocal rank of the first chunk from an expected source, and
retrieval and reranking latency. These source-based metrics do not verify
whether an individual chunk contains the answer. Rules-based expansion is the
default for this comparison. `--expansion llm` may incur API charges.

Each returned chunk has `metadata.reranking` with the model, raw cross-encoder
score and rank, previous score and rank, and fusion score. The returned
`score` is the fused rank score. The default model returns logits, which
are not probabilities. Existing search and expansion metadata are retained.

Settings can be placed in `.env`

```sh
RAG_RERANK_ENABLED=true
RAG_RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
RAG_RERANK_DEVICE=cpu
RAG_RERANK_CANDIDATES=24
RAG_RERANK_BATCH_SIZE=8
RAG_RERANK_WEIGHT=0.6
```

Set `RAG_RERANK_ENABLED=false` to bypass the stage, or pass
`--no-rerank` to `inspect_retrieval.py` for a single inspection. At least
`k` candidates are requested when k exceeds the configured candidate count.
The weight controls the cross-encoder contribution from 0 to 1, with the
remaining weight assigned to the original retrieval ranking. More candidates
and larger batches may increase memory use and latency.
Long passages may be truncated to the model's token limit. LangSmith tracing
includes the reranking stage when tracing is enabled.

See the [Sentence Transformers cross-encoder documentation](https://www.sbert.net/docs/cross_encoder/usage/usage.html).

## Document-aware retrieval metadata

Each chunk retains its original text and source filename. Indexing also
derives a readable title from the filename, a broad document type when the
filename indicates one, and the available Markdown section headings. These
fields are included in the embedding input, BM25 text and cross-encoder
input. The filename-derived type is a heuristic and can be `document` when
no category is recognized. Metadata is visible in `metadata.document_context`,
`document_title`, and `document_type`.

For an index created before this change, refresh its vectors and metadata
without converting the original files again:

```sh
# Back up .local-rag/qdrant and .local-rag/manifests first.
uv run --extra local local-rag --no-trace enrich
```

This re-embeds existing chunks through the configured Ollama embedding model.
It is safe to rerun after an interruption. New ingestions use the same
context automatically. Inspect results with `python inspect_retrieval.py -k 5`
or compare rankings with `python compare_reranker.py -k 5` through `uv run`.

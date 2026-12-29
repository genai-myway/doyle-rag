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

## Compare the four RAG configurations in LangSmith

Run these commands from the project root. Each evaluates two examples from the
same reference dataset. Remove `--limit 2` to run the full dataset.

### 1. Local RAG without an agent

```sh
uv run --extra local python evaluate_langsmith.py --single-pass --limit 2
```

### 2. Local RAG with an agent

```sh
uv run --extra local python evaluate_langsmith.py --limit 2
```

### 3. Bedrock RAG without an agent

```sh
uv run --extra local python bedrock_langsmith.py --single-pass --limit 2
```

### 4. Bedrock RAG with an agent

```sh
uv run --extra local python bedrock_langsmith.py --limit 2
```

The local runs require the local index. The Bedrock runs require
`BEDROCK_KNOWLEDGE_BASE_ID`, `BEDROCK_REGION` and AWS access to the knowledge
base. Set `LANGSMITH_API_KEY` for all four runs. Chat and judge settings come
from `RAG_CHAT_PROVIDER`, `RAG_CHAT_MODEL`, `RAG_JUDGE_PROVIDER` and
`RAG_JUDGE_MODEL` in `.env`.

In LangSmith, open **Datasets & Experiments** and compare experiments with the
prefixes `doyle-local-single`, `doyle-local-agentic`, `doyle-bedrock-single`
and `doyle-bedrock-agentic`.

## Other workflows

### Compare answer generation with Amazon Bedrock

`test.py` uses the Bedrock Converse API with your AWS SDK credentials. Configure
an AWS profile with Bedrock model access and select a region where the model is
available. The default model ID is `openai.gpt-oss-120b-1:0`; use `--model-id`
to select another model or inference profile.

```sh
uv sync --locked
uv run python test.py --profile my-profile --region us-east-1
uv run python test.py "What is the loan amount?" --profile my-profile --region us-east-1
```

For a comparison using the same retrieved excerpts, save the local query output
as JSON and format it into the numbered context used by local single-pass RAG:

```sh
uv run --extra local local-rag --no-trace query "What is the loan amount?" > hits.json
python -c 'import json; h=json.load(open("hits.json")); print("\n\n".join("[{}] {}\n{}".format(i, x["metadata"]["filename"], x["text"]) for i,x in enumerate(h,1)))' > context.txt
uv run python test.py "What is the loan amount?" --context-file context.txt --profile my-profile --region us-east-1
```

This sends the supplied excerpts to Bedrock. Without `--context-file`, the
model answers without retrieval. The script reports token usage and request
latency; local end-to-end latency also includes retrieval and any agent steps.

For batch runs, pass `--examples questions.jsonl` and redirect stdout to a
results file. Each row needs a `question` string and may include a `context`
string. Reference answers and source fields in existing evaluation JSONL files
are ignored. Each output line contains the question, answer, usage, latency
and stop reason. Requests run sequentially and incur Bedrock charges.

```sh
uv run python test.py --examples questions.jsonl --profile my-profile --region us-east-1 > bedrock-results.jsonl
```

### S3 and Lambda

The existing S3/Bedrock workflow remains available via `rag-service` and the
optional Lambda image. The local commands above do not use it. See
[the S3 workflow](docs/S3_WORKFLOW.md).

### Run Bedrock on a LangSmith dataset

`bedrock_langsmith.py` uses the same reference file and LangSmith dataset naming
logic as the local evaluator. It reuses the matching dataset or creates it from
the reference file if needed. For optional correctness judging, the reference
answer is stored in `outputs.answer`. The script can also read a string in
`inputs.context` when local retrieval is disabled.

Set `LANGSMITH_API_KEY` in `.env` or your shell. Configure AWS credentials with
your usual AWS profile and choose a region that supports the model.

The runner reads `BEDROCK_MODEL_ID` and `BEDROCK_REGION` from `.env`. Command
line values override them. AWS credentials can use the standard SDK credential
chain, including `AWS_PROFILE`. Use `--dataset` only if the local evaluator
was run with a custom dataset name. Use `--examples` to override the default
reference file for both runners.

```sh
uv sync --locked --extra local
uv run --extra local python bedrock_langsmith.py --profile my-profile --limit 2
```

To compare answer generation using the local index, add `--local-retrieval`.
This uses the same retrieval function as `local-rag query`. The index must
already contain the relevant documents.

```sh
uv run --extra local python bedrock_langsmith.py --profile my-profile --local-retrieval -k 5 --limit 2
```

Remove `--limit 2` for the full dataset. Set `--model-id` to change the Bedrock
model when using `--answer-provider bedrock`. Quality judging is enabled by
default and uses `RAG_JUDGE_PROVIDER` and `RAG_JUDGE_MODEL` when configured.
Use `--judge-provider` and `--judge-model` to override them, or `--no-judge`
to skip judging. The judge scores answer correctness, answer relevance,
context relevance and groundedness. Correctness requires a reference answer.
Judging makes an extra model call per example. Experiments record latency,
token usage and answers. With local retrieval, latency includes retrieval and
the model call. Without it, latency covers the model call and prompt handling.

Open **Datasets & Experiments** in LangSmith, select the dataset and compare
the `doyle-bedrock` experiment with your local experiment. Use the same dataset
and examples for both. Both runners use a Deep Agent for retrieval by default.
Use `--single-pass` to run the Bedrock evaluator with one retrieval and one
generation. Both evaluators report source metrics when reference
sources are available. Quality scores are comparable only when the same judge
and rubric are used. Calls to Bedrock
incur AWS charges and send any supplied excerpts to AWS. Results are sent to
LangSmith.

### Evaluate a Bedrock Knowledge Base with Anthropic

The runner can retrieve text from a Bedrock Knowledge Base and generate answers
through the direct Anthropic API using your own key. Set these values in `.env`.

```dotenv
BEDROCK_KNOWLEDGE_BASE_ID=YOUR_KB_ID
BEDROCK_REGION=us-east-1
RAG_CHAT_PROVIDER=anthropic
RAG_CHAT_MODEL=claude-sonnet-4-6
```

Set `ANTHROPIC_API_KEY` and `LANGSMITH_API_KEY` as well. AWS credentials are
still needed to query the knowledge base. The ID is shown in the Bedrock console
under Knowledge Bases. The knowledge base must contain ingested documents.

```sh
uv sync --locked --extra local
uv run --extra local python bedrock_langsmith.py --limit 2
```

The runner uses the same reference file and dataset as the local evaluator.
Remove `--limit 2` for the full experiment. Quality judging uses the configured
judge provider and model. The runner also records
source metrics when reference sources are available. To compare local retrieval
using the same answer provider, run with `--local-retrieval`.

The runner uses `RAG_CHAT_PROVIDER` and `RAG_CHAT_MODEL` for Anthropic or Ollama,
matching the local pipeline. Use `--answer-provider bedrock` to generate with
Bedrock and `BEDROCK_MODEL_ID` instead. `--chat-model` overrides the chat model
for one run.

This path uses the Knowledge Bases `Retrieve` API for text excerpts. It sends
those excerpts to Anthropic for generation and records results in LangSmith.
Retrieval and generation incur charges with their respective providers. The
runner does not use Bedrock's `RetrieveAndGenerate` operation.

The agent can search the knowledge base repeatedly, refine its queries and
assess the returned excerpts before answering with citations. It shares the
local agent's `RAG_AGENT_MAX_SEARCHES` and `RAG_AGENT_RECURSION_LIMIT` settings.
The default search budget is four calls per question. Use `--single-pass` for
the baseline. Agent models must support tool calling. Agent traces and quality
feedback are recorded in LangSmith.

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

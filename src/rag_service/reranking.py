"""Local cross-encoder reranking for retrieved chunks."""
from functools import lru_cache
import os

from langsmith import traceable

from .document_metadata import contextual_text

DEFAULT_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def enabled() -> bool:
    value = os.getenv("RAG_RERANK_ENABLED", "true").strip().lower()
    if value in {"true", "1", "yes", "on"}:
        return True
    if value in {"false", "0", "no", "off"}:
        return False
    raise ValueError("RAG_RERANK_ENABLED must be true or false")


def candidate_count() -> int:
    value = int(os.getenv("RAG_RERANK_CANDIDATES", "24"))
    if value < 1:
        raise ValueError("RAG_RERANK_CANDIDATES must be positive")
    return value


@lru_cache(maxsize=2)
def get_reranker(model_name: str, device: str):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(model_name, device=device)


@traceable(name="local_rag.rerank", run_type="chain")
def rerank_chunks(question: str, hits: list, k: int):
    if not hits:
        return []
    model_name = os.getenv("RAG_RERANK_MODEL", DEFAULT_MODEL)
    device = os.getenv("RAG_RERANK_DEVICE", "cpu")
    batch_size = int(os.getenv("RAG_RERANK_BATCH_SIZE", "8"))
    if batch_size < 1 or k < 1:
        raise ValueError("Reranking batch size and k must be positive")
    model = get_reranker(model_name, device)
    scores = model.predict([(question, contextual_text(doc.page_content, doc.metadata)) for doc, _ in hits],
                           batch_size=batch_size, show_progress_bar=False)
    if len(scores) != len(hits):
        raise RuntimeError("Reranker returned an unexpected number of scores")
    weight = float(os.getenv("RAG_RERANK_WEIGHT", "0.6"))
    if not 0 <= weight <= 1:
        raise ValueError("RAG_RERANK_WEIGHT must be between 0 and 1")
    # Combine ranks because cross-encoder logits and retrieval scores use different scales.
    cross_order = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)
    cross_ranks = {index: rank for rank, index in enumerate(cross_order, 1)}
    ranked = []
    for index, ((doc, previous_score), raw_score) in enumerate(zip(hits, scores)):
        previous_rank = index + 1
        cross_rank = cross_ranks[index]
        fused_score = weight / (10 + cross_rank) + (1 - weight) / (10 + previous_rank)
        metadata = {**doc.metadata, "reranking": {
            "model": model_name, "score": float(raw_score), "rank": cross_rank,
            "previous_score": float(previous_score), "previous_rank": previous_rank,
            "fusion_score": fused_score, "weight": weight,
        }}
        ranked.append((doc.model_copy(update={"metadata": metadata}), fused_score))
    return sorted(ranked, key=lambda hit: hit[1], reverse=True)[:k]

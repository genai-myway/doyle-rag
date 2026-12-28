"""Query variants and reciprocal rank fusion for local retrieval."""
import logging
import os
import re

from langsmith import traceable

log = logging.getLogger(__name__)

# Domain terms used in the local document collection.
SYNONYMS = {
    "loan amount": "loan principal borrowed amount",
    "borrowed": "loan principal",
    "emi": "monthly installment repayment",
    "interest rate": "annual interest percentage",
    "sum assured": "insurance coverage death benefit",
    "coverage": "sum assured insured amount",
    "premium": "insurance premium payment",
    "invoice": "bill receipt",
    "bill": "invoice receipt",
    "total": "total amount payable",
    "issued": "issue date",
    "purchase": "purchase transaction",
    "policy": "insurance policy contract",
    "experience": "work employment experience",
    "education": "academic qualifications education",
}
_PATTERN = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(SYNONYMS, key=len, reverse=True)) + r")\b", re.I)


def identifiers(text: str) -> set[str]:
    return {word.casefold() for word in re.findall(r"[\w]+(?:[-./][\w]+)*", text)
            if any(char.isdigit() for char in word)}


def rule_variants(question: str, count: int) -> list[str]:
    variants = []
    for match in _PATTERN.finditer(question):
        replacement = SYNONYMS[match.group().lower()]
        variant = question[:match.start()] + replacement + question[match.end():]
        if variant.casefold() != question.casefold() and variant.casefold() not in {v.casefold() for v in variants}:
            variants.append(variant)
        if len(variants) >= count:
            break
    return variants


def llm_variants(question: str, count: int) -> list[str]:
    from pydantic import BaseModel, Field
    from .local_rag import chat_model

    class Variants(BaseModel):
        queries: list[str] = Field(description="Alternative search queries")

    provider = os.getenv("RAG_EXPANSION_PROVIDER") or os.getenv("RAG_CHAT_PROVIDER", "ollama")
    model = os.getenv("RAG_EXPANSION_MODEL") or os.getenv("RAG_CHAT_MODEL")
    chain = chat_model(provider, model).with_structured_output(Variants)
    response = chain.invoke([
        ("system", f"Produce up to {count} alternative search queries for document retrieval. "
         "Preserve all names, identifiers, dates and amounts. Do not answer the question or invent facts."),
        ("human", question),
    ])
    return response.queries


@traceable(name="local_rag.expand_query", run_type="chain")
def expand_query(question: str, mode: str | None = None, count: int | None = None) -> dict:
    mode = (mode or os.getenv("RAG_QUERY_EXPANSION", "rules")).lower()
    count = count if count is not None else int(os.getenv("RAG_EXPANSION_COUNT", "2"))
    if mode not in {"off", "rules", "llm"} or not 1 <= count <= 4:
        raise ValueError("Use expansion off, rules or llm and a count between 1 and 4")
    if mode == "off":
        return {"mode": mode, "status": "disabled", "queries": [question]}

    status = "expanded"
    if mode == "llm":
        try:
            variants = llm_variants(question, count)
        except Exception as exc:
            log.warning("LLM query expansion failed (%s); using rules", type(exc).__name__)
            variants, status = rule_variants(question, count), "fallback_rules"
    else:
        variants = rule_variants(question, count)

    queries = [question]
    required = identifiers(question)
    seen = {question.strip().casefold()}
    for variant in variants:
        variant = variant.strip()
        key = variant.casefold()
        if not variant or len(variant) > 1000 or key in seen or identifiers(variant) != required:
            continue
        queries.append(variant)
        seen.add(key)
        if len(queries) == count + 1:
            break
    if len(queries) == 1 and status == "expanded":
        status = "no_variants"
    return {"mode": mode, "status": status, "queries": queries}


def fuse_query_results(expansion: dict, results: list, k: int):
    from langchain_classic.retrievers import EnsembleRetriever
    from langchain_core.documents import Document
    from langchain_core.runnables import RunnableLambda

    if len(results) == 1:
        return results[0][:k]
    # Give the user's original wording the majority of the weight.
    weights = [0.7] + [0.3 / (len(results) - 1)] * (len(results) - 1)
    lists = [[doc for doc, _ in hits] for hits in results]
    ensemble = EnsembleRetriever(retrievers=[RunnableLambda(lambda _: []) for _ in lists],
                                 weights=weights, c=60, id_key="_id")
    ranked = ensemble.weighted_reciprocal_rank(lists)[:k]
    scores = {}
    for query_index, hits in enumerate(results):
        for rank, (doc, _) in enumerate(hits, 1):
            key = str(doc.metadata["_id"])
            entry = scores.setdefault(key, {"rrf": 0.0, "ranks": {}})
            entry["rrf"] += weights[query_index] / (60 + rank)
            entry["ranks"][str(query_index)] = rank
    output = []
    for doc in ranked:
        detail = scores[str(doc.metadata["_id"])]
        result = Document(page_content=doc.page_content, metadata={
            **doc.metadata,
            "query_expansion": {"mode": expansion["mode"], "status": expansion["status"],
                                "queries": expansion["queries"], "rrf": detail["rrf"], "ranks": detail["ranks"]},
        })
        output.append((result, detail["rrf"]))
    return output

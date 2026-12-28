"""BM25 and dense retrieval combined with LangChain reciprocal rank fusion."""
import re

from .document_metadata import contextual_text

_STOPWORDS = frozenset("a an the is are was were of to in on for and or what which who how when where my me does do did it this that with from".split())


def tokenize(text: str) -> list[str]:
    # Keep identifiers intact while also matching their separated components.
    result = []
    for token in re.findall(r"[^\W_]+(?:[-./_][^\W_]+)*", text.lower(), flags=re.UNICODE):
        if token not in _STOPWORDS:
            result.append(token)
        parts = re.split(r"[-./_]", token)
        if len(parts) > 1:
            result.extend(part for part in parts if part not in _STOPWORDS)
    return result


class HybridSearch:
    def __init__(self, client, collection):
        from langchain_core.documents import Document
        from rank_bm25 import BM25Okapi

        self.docs, self.tokens = [], []
        offset = None
        while True:
            points, offset = client.scroll(collection, limit=256, offset=offset,
                                           with_payload=True, with_vectors=False)
            for point in points:
                payload = point.payload or {}
                text = payload.get("page_content", "")
                metadata = {**(payload.get("metadata") or {}), "_id": point.id,
                            "_collection_name": collection}
                if not text.strip():
                    continue
                self.docs.append(Document(page_content=text, metadata=metadata))
                self.tokens.append(tokenize(contextual_text(text, metadata)) or ["_empty_"])
            if offset is None:
                break
        self.bm25 = BM25Okapi(self.tokens) if self.tokens else None

    def fuse(self, question, dense, k, candidates):
        from langchain_classic.retrievers import EnsembleRetriever
        from langchain_core.documents import Document
        from langchain_core.runnables import RunnableLambda

        query_tokens = tokenize(question)
        lexical = []
        if self.bm25 is not None and query_tokens:
            raw_scores = self.bm25.get_scores(query_tokens)
            terms = set(query_tokens)
            matches = [i for i, tokens in enumerate(self.tokens) if terms.intersection(tokens)]
            matches.sort(key=lambda i: (-float(raw_scores[i]), str(self.docs[i].metadata["_id"])))
            lexical = [(self.docs[i], float(raw_scores[i])) for i in matches[:candidates]]

        dense_docs = [doc for doc, _ in dense]
        lexical_docs = [doc for doc, _ in lexical]
        ensemble = EnsembleRetriever(
            retrievers=[RunnableLambda(lambda _: dense_docs), RunnableLambda(lambda _: lexical_docs)],
            weights=[0.5, 0.5], c=60, id_key="_id")
        ranked = ensemble.weighted_reciprocal_rank([dense_docs, lexical_docs])[:k]
        details = {}
        for label, results in (("dense", dense), ("bm25", lexical)):
            for rank, (doc, score) in enumerate(results, 1):
                item = details.setdefault(str(doc.metadata["_id"]), {"rrf": 0.0})
                item[label] = float(score)
                item[label + "_rank"] = rank
                item["rrf"] += 0.5 / (60 + rank)
        output = []
        for doc in ranked:
            scores = details[str(doc.metadata["_id"])]
            result = Document(page_content=doc.page_content,
                              metadata={**doc.metadata, "search_scores": scores})
            output.append((result, scores["rrf"]))
        return output

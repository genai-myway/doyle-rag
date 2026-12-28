import tempfile
import unittest
from pathlib import Path

from langchain_core.embeddings import Embeddings

from rag_service.hybrid import tokenize
from rag_service.local_rag import LocalStore
from langchain_core.documents import Document


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text):
        return [1.0, 0.0] if "invoice" in text.lower() else [0.0, 1.0]


class HybridTests(unittest.TestCase):
    def test_identifier_tokens(self):
        self.assertIn("ab-123", tokenize("Policy AB-123"))
        self.assertIn("123", tokenize("Policy AB-123"))

    def test_fusion_and_cache_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = LocalStore(str(Path(tmp) / "index" / "qdrant"), FakeEmbeddings(), "fake", 2, 120, 20)
            try:
                docs = [Document(page_content="Invoice total", metadata={"source": "a", "filename": "a", "chunk": 0, "revision": "v1"}),
                        Document(page_content="Policy AB-123", metadata={"source": "b", "filename": "b", "chunk": 0, "revision": "v1"})]
                store.index("a", "v1", docs[:1])
                store.index("b", "v1", docs[1:])
                results = store.search("AB-123", 2, mode="hybrid", rerank=False)
                self.assertEqual({d.metadata["source"] for d, _ in results}, {"a", "b"})
                self.assertIn("rrf", results[0][0].metadata["search_scores"])
                self.assertIsNotNone(store._lexical)
                store.index("b", "v2", [Document(page_content="Policy ZX-456",
                                                metadata={"source": "b", "filename": "b", "chunk": 0, "revision": "v2"})])
                self.assertIsNone(store._lexical)
                results = store.search("ZX-456", 2, mode="hybrid", rerank=False)
                self.assertTrue(any("ZX-456" in doc.page_content for doc, _ in results))
                self.assertEqual(len(store.search("invoice", 1, mode="dense", rerank=False)), 1)
            finally:
                store.close()

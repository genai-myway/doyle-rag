import os
import unittest
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from rag_service.document_metadata import contextual_text
from rag_service.local_rag import LocalStore
from rag_service.reranking import candidate_count, enabled, rerank_chunks


class RerankingTests(unittest.TestCase):
    def setUp(self):
        self.hits = [(Document(page_content="first", metadata={"source": "a"}), 0.8),
                     (Document(page_content="second", metadata={"source": "b"}), 0.7)]

    @patch("rag_service.reranking.get_reranker")
    def test_scores_reorder_without_mutating_original(self, get_model):
        get_model.return_value.predict.return_value = [-2.0, 4.0]
        with patch.dict(os.environ, {"RAG_RERANK_WEIGHT": "1", "RAG_RERANK_BATCH_SIZE": "8"}):
            result = rerank_chunks("original question", self.hits, 1)
        self.assertEqual(result[0][0].metadata["source"], "b")
        self.assertEqual(result[0][0].metadata["reranking"]["score"], 4.0)
        self.assertEqual(result[0][0].metadata["reranking"]["previous_rank"], 2)
        self.assertNotIn("reranking", self.hits[1][0].metadata)
        get_model.return_value.predict.assert_called_once_with(
            [("original question", contextual_text(d.page_content, d.metadata)) for d, _ in self.hits],
            batch_size=8, show_progress_bar=False)

    @patch("rag_service.reranking.get_reranker")
    def test_empty_does_not_load(self, get_model):
        self.assertEqual(rerank_chunks("q", [], 5), [])
        get_model.assert_not_called()

    @patch("rag_service.reranking.rerank_chunks")
    def test_search_reranks_candidates_using_original_query(self, rerank):
        store = LocalStore.__new__(LocalStore)
        store.search_once = Mock(return_value=self.hits)
        rerank.return_value = self.hits[:1]
        with patch.dict(os.environ, {"RAG_RERANK_CANDIDATES": "24"}):
            result = store.search("question", 1, expansion="off", rerank=True)
        store.search_once.assert_called_once_with("question", 24, "hybrid")
        rerank.assert_called_once_with("question", self.hits, 1)
        self.assertEqual(result, self.hits[:1])

    @patch("rag_service.reranking.rerank_chunks")
    def test_disabled_keeps_baseline(self, rerank):
        store = LocalStore.__new__(LocalStore)
        store.search_once = Mock(return_value=self.hits)
        self.assertEqual(store.search("q", 1, expansion="off", rerank=False), self.hits[:1])
        rerank.assert_not_called()

    def test_invalid_settings(self):
        with patch.dict(os.environ, {"RAG_RERANK_ENABLED": "maybe", "RAG_RERANK_CANDIDATES": "0"}):
            with self.assertRaises(ValueError):
                enabled()
            with self.assertRaises(ValueError):
                candidate_count()

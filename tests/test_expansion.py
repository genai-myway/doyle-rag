import unittest
from unittest.mock import patch

from langchain_core.documents import Document
from rag_service.query_expansion import expand_query, fuse_query_results, rule_variants


class ExpansionTests(unittest.TestCase):
    def test_rules_preserve_original_and_identifier(self):
        query = "What is the policy coverage for AB-123?"
        result = expand_query(query, mode="rules", count=2)
        self.assertEqual(result["queries"][0], query)
        self.assertGreater(len(result["queries"]), 1)
        self.assertTrue(all("AB-123" in q for q in result["queries"]))

    def test_llm_rejects_invented_ids_and_falls_back(self):
        with patch("rag_service.query_expansion.llm_variants", return_value=["policy AB-999"]):
            self.assertEqual(len(expand_query("policy AB-123", "llm", 2)["queries"]), 1)
        with patch("rag_service.query_expansion.llm_variants", side_effect=RuntimeError("failed")):
            self.assertEqual(expand_query("policy AB-123", "llm", 2)["status"], "fallback_rules")

    def test_fusion_prefers_original_and_deduplicates(self):
        a = Document(page_content="A", metadata={"_id": "a"})
        b = Document(page_content="B", metadata={"_id": "b"})
        expansion = {"mode": "rules", "status": "expanded", "queries": ["q", "q2"]}
        hits = fuse_query_results(expansion, [[(a, 0.9), (b, 0.8)], [(b, 0.9), (a, 0.8)]], 2)
        self.assertEqual([doc.metadata["_id"] for doc, _ in hits], ["a", "b"])
        self.assertIn("query_expansion", hits[0][0].metadata)

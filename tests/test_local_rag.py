import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from langchain_core.embeddings import Embeddings
from rag_service.local_rag import LocalStore, ingest, retrieve


class FakeEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        return [1.0, 0.1] if "loan" in text.lower() else [0.1, 1.0]


class LocalRagTests(unittest.TestCase):
    def test_local_ingestion_search_and_replacement(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "docs"
            root.mkdir()
            file = root / "loan.md"
            file.write_text("# Loan\n\nLoan amount is 850000.", encoding="utf-8")
            store = LocalStore(str(Path(tmp) / "index" / "qdrant"), FakeEmbeddings(), "fake", 2, 120, 20)
            try:
                with patch("rag_service.local_rag.get_store", return_value=store), \
                     patch.dict(os.environ, {"RAG_RERANK_ENABLED": "false"}):
                    self.assertEqual(ingest(str(root))[0]["status"], "indexed")
                    self.assertEqual(ingest(str(root))[0]["status"], "unchanged")
                    hits = retrieve("loan amount")
                    self.assertIn("850000", hits[0]["text"])
                    self.assertEqual(hits[0]["metadata"]["filename"], "loan.md")
                    file.write_text("# Loan\n\nLoan amount is 900000.", encoding="utf-8")
                    self.assertEqual(ingest(str(root))[0]["status"], "indexed")
                    hits = retrieve("loan amount")
                    self.assertEqual(len(hits), 1)
                    self.assertIn("900000", hits[0]["text"])
            finally:
                store.close()

    def test_invalid_question(self):
        with self.assertRaises(ValueError):
            retrieve(" ")

    @unittest.skipUnless(os.getenv("RAG_TEST_DOCLING") == "1", "Docling smoke test is opt-in")
    def test_docling_loader_jpeg(self):
        from PIL import Image, ImageDraw, ImageFont
        from rag_service.local_rag import load_document

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "invoice.jpeg"
            image = Image.new("RGB", (1200, 400), "white")
            ImageDraw.Draw(image).text((60, 100), "Invoice total 50",
                                       font=ImageFont.load_default(size=72), fill="black")
            image.save(path, "JPEG")
            self.assertIn("Invoice", load_document(str(path))[0].page_content)


if __name__ == "__main__":
    unittest.main()

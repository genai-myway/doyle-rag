import json
from pathlib import Path
import tempfile
import unittest

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from rag_service.document_metadata import contextual_text, enrich_metadata, readable_title
from rag_service.local_rag import LocalStore, split_documents


class RecordingEmbeddings(Embeddings):
    def __init__(self):
        self.inputs = []

    def embed_documents(self, texts):
        self.inputs.extend(texts)
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text):
        return [1.0, 0.0] if "invoice" in text.lower() else [0.0, 1.0]


class MetadataTests(unittest.TestCase):
    def test_title_type_and_headings(self):
        m = enrich_metadata({"source": "/private/SAMSUNG_REFRIGERATOR_BILL.pdf",
                             "heading_1": "Tax details"})
        self.assertEqual(m["document_type"], "invoice")
        self.assertIn("REFRIGERATOR", m["document_title"])
        self.assertIn("Tax details", contextual_text("REF", m))
        self.assertNotIn("/private/", m["document_context"])
        self.assertEqual(readable_title("FronxCarLoanDocument.pdf"), "Fronx Car Loan Document")
        self.assertEqual(enrich_metadata({"filename": "unknown.pdf"})["document_type"], "document")

    def test_split_keeps_original_text(self):
        docs = [Document(page_content="# Invoice\n\nTotal 100", metadata={})]
        chunks = split_documents(docs, "/docs/Bill.pdf", "v1", 200, 20)
        self.assertIn("Total 100", chunks[0].page_content)
        self.assertEqual(chunks[0].metadata["document_type"], "invoice")
        self.assertIn("Invoice", chunks[0].metadata["document_context"])

    def test_index_and_enrich_existing(self):
        with tempfile.TemporaryDirectory() as tmp:
            embeddings = RecordingEmbeddings()
            store = LocalStore(str(Path(tmp) / "qdrant"), embeddings, "fake", 2, 120, 20)
            try:
                doc = Document(page_content="Total 100", metadata={
                    "source": "/docs/Bill.pdf", "filename": "Bill.pdf", "revision": "v1", "chunk": 0})
                store.index("/docs/Bill.pdf", "v1", [doc])
                self.assertIn("Document: Bill", embeddings.inputs[-1])
                points, _ = store.client.scroll(store.collection, with_payload=True, with_vectors=True)
                point = points[0]
                self.assertEqual(point.payload["page_content"], "Total 100")
                metadata = point.payload["metadata"]
                for key in ["document_metadata_version", "document_context", "document_type", "document_title"]:
                    metadata.pop(key)
                store.client.upsert(store.collection, points=[store.models.PointStruct(
                    id=point.id, vector=point.vector, payload=point.payload)], wait=True)
                store.manifest("/docs/Bill.pdf").write_text(json.dumps({"revision": "v1", "chunks": 1}))
                self.assertFalse(store.current("/docs/Bill.pdf", "v1"))
                self.assertEqual(store.enrich_existing()["updated_chunks"], 1)
                self.assertTrue(store.current("/docs/Bill.pdf", "v1"))
                self.assertEqual(store.enrich_existing()["updated_chunks"], 0)
            finally:
                store.close()

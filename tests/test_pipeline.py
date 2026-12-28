import io
import json
import tempfile
import unittest
from unittest.mock import patch

from botocore.exceptions import ClientError
from langchain_core.embeddings import Embeddings

from rag_service.config import Settings
from rag_service.pipeline import Pipeline, manifest_key, point_id
from rag_service.adapters import VectorIndex


class TestEmbeddings(Embeddings):
    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text):
        return [1.0, 0.1] if "invoice" in text.lower() else [0.1, 1.0]


class FakeS3:
    def __init__(self):
        self.data = {}

    def get_object(self, *, Bucket, Key):
        if Key not in self.data:
            raise ClientError({"Error": {"Code": "NoSuchKey"}}, "GetObject")
        return {"Body": io.BytesIO(self.data[Key])}

    def put_object(self, *, Bucket, Key, Body, **kwargs):
        self.data[Key] = Body


class Splitter:
    def split_text(self, text):
        return [text]


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.settings = Settings(bucket="test", dimensions=2, qdrant_path=self.temp.name)
        self.patch = patch("langchain_aws.BedrockEmbeddings", return_value=TestEmbeddings())
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.vectors = VectorIndex(self.settings)
        self.addCleanup(self.vectors.client.close)
        self.s3 = FakeS3()
        self.pipeline = Pipeline(self.settings, self.s3, self.vectors, Splitter())

    def test_ingest_query_replace_and_skip(self):
        key = "personal-docs/invoice.txt"
        self.s3.data[key] = b"Invoice total 50"
        first = self.pipeline.ingest(key)
        self.assertEqual(first["status"], "indexed")
        self.assertEqual(self.pipeline.ingest(key)["status"], "unchanged")
        self.assertEqual(self.pipeline.search("invoice")[0]["metadata"]["source"], key)
        self.s3.data[key] = b"Travel booking"
        second = self.pipeline.ingest(key)
        self.assertNotEqual(first["revision"], second["revision"])
        self.assertEqual(self.vectors.count(key, first["revision"]), 0)
        self.assertEqual(self.vectors.count(key, second["revision"]), 1)
        manifest = json.loads(self.s3.data[manifest_key(self.settings, key)])
        self.assertIn(manifest["html"], self.s3.data)
        self.assertIn(manifest["json"], self.s3.data)

    def test_event_filters_and_decodes(self):
        key = "personal-docs/a b.txt"
        self.s3.data[key] = b"Invoice"
        event = {"Records": [
            {"eventSource": "aws:s3", "eventName": "ObjectCreated:Put",
             "s3": {"bucket": {"name": "test"}, "object": {"key": "personal-docs%2Fa+b.txt"}}},
            {"eventSource": "aws:s3", "eventName": "ObjectCreated:Put",
             "s3": {"bucket": {"name": "test"}, "object": {"key": "rag-derived%2Ffile.json"}}},
        ]}
        self.assertEqual(len(self.pipeline.handle_s3(event)), 1)

    def test_invalid_source_and_size(self):
        with self.assertRaises(ValueError):
            self.pipeline.ingest("elsewhere/a.pdf")
        self.s3.data["personal-docs/large.txt"] = b"x" * (self.settings.max_bytes + 1)
        with self.assertRaisesRegex(ValueError, "RAG_MAX_BYTES"):
            self.pipeline.ingest("personal-docs/large.txt")

    def test_ids_are_stable_and_scoped(self):
        self.assertEqual(point_id("a", "b", "c", 0), point_id("a", "b", "c", 0))
        self.assertNotEqual(point_id("a", "b", "c", 0), point_id("other", "b", "c", 0))


if __name__ == "__main__":
    unittest.main()

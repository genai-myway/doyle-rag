import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from rag_service.evaluation import ensure_dataset, load_examples, source_metrics
from pathlib import Path
import tempfile


class EvaluationTests(unittest.TestCase):
    def test_source_matching_and_ranking(self):
        outputs = {"sources": [{"metadata": {"source": "/local/other.pdf"}},
                               {"metadata": {"source": "/local/Bill.pdf"}},
                               {"metadata": {"source": "/local/Bill.pdf"}}], "latency_seconds": 2}
        metrics = source_metrics(outputs, {"sources": ["personal-docs/bill.pdf"]})
        self.assertEqual(metrics["source_hit_rate"], 1)
        self.assertEqual(metrics["source_recall"], 1)
        self.assertEqual(metrics["source_precision"], 0.5)
        self.assertEqual(metrics["source_mrr"], 0.5)

    def test_reject_incomplete_examples(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "examples.jsonl"
            path.write_text('{"question":"q","sources":["a"]}', encoding="utf-8")
            with self.assertRaises(ValueError):
                load_examples(path)

    def test_existing_dataset_is_not_overwritten(self):
        client = Mock()
        client.has_dataset.return_value = True
        client.list_examples.return_value = [SimpleNamespace(inputs={"question": "other"}, outputs={})]
        with self.assertRaises(ValueError):
            ensure_dataset(client, [{"question": "q", "answer": "a", "sources": ["x"]}], "existing")
        client.create_dataset.assert_not_called()

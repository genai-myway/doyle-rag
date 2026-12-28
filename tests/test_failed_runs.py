import unittest
from unittest.mock import patch

from rag_service.evaluation import retrieval_feedback, quality_feedback


class FailedRunTests(unittest.TestCase):
    def test_failed_outputs_skip_scoring(self):
        for outputs in (None, {}, {"error": "failed"}):
            self.assertEqual(retrieval_feedback(outputs, {"sources": ["file.pdf"]}), {"results": []})
            with patch("rag_service.evaluation.judge_scores") as judge:
                self.assertEqual(quality_feedback({"question": "q"}, outputs, {}, "test"), {"results": []})
                judge.assert_not_called()

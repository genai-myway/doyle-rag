import os
import unittest
from unittest.mock import patch

from rag_service.local_rag import chat_model
from rag_service.evaluation import judge_model


class ProviderTests(unittest.TestCase):
    def test_anthropic_model_and_judge_construct_without_network(self):
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-only",
                                     "RAG_CHAT_PROVIDER": "anthropic",
                                     "RAG_CHAT_MODEL": "claude-sonnet-4-6",
                                     "RAG_JUDGE_PROVIDER": "anthropic"}):
            self.assertEqual(chat_model().model, "claude-sonnet-4-6")
            self.assertIsNotNone(judge_model("claude-sonnet-4-6"))
        judge_model.cache_clear()

    def test_anthropic_request_omits_temperature(self):
        from langchain_core.messages import HumanMessage
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "test-only", "RAG_CHAT_PROVIDER": "anthropic"}):
            payload = chat_model(model="claude-sonnet-4-6")._get_request_payload([HumanMessage(content="test")])
        self.assertNotIn("temperature", payload)

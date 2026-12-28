import json
import unittest
from unittest.mock import patch

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from rag_service.agentic_rag import agentic_ask, build_search_tool


HIT = {"text": "Loan amount is 850000.", "metadata": {"source": "loan.md", "chunk": 0},
       "score": 0.9}


class ToolCallingModel(BaseChatModel):
    @property
    def _llm_type(self):
        return "test-tool-model"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if not any(message.type == "tool" for message in messages):
            reply = AIMessage(content="", tool_calls=[{
                "name": "search_documents", "args": {"query": "loan amount"},
                "id": "call-1", "type": "tool_call"}])
        else:
            reply = AIMessage(content="The loan amount is 850000 [1].")
        return ChatResult(generations=[ChatGeneration(message=reply)])


class RefiningModel(ToolCallingModel):
    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        results = [message for message in messages if message.type == "tool"]
        if len(results) < 2:
            query = "loan" if not results else "loan amount"
            reply = AIMessage(content="", tool_calls=[{
                "name": "search_documents", "args": {"query": query, "count": 10},
                "id": f"call-{len(results)}", "type": "tool_call"}])
        else:
            reply = AIMessage(content="The loan amount is 850000 [1].")
        return ChatResult(generations=[ChatGeneration(message=reply)])


class AgenticRagTests(unittest.TestCase):
    def test_search_deduplicates_and_limits_calls(self):
        with patch("rag_service.local_rag.retrieve", return_value=[HIT]) as retrieve:
            search, sources = build_search_tool(5, 2)
            first = json.loads(search.invoke({"query": "loan"}))
            second = json.loads(search.invoke({"query": "loan amount", "count": 10}))
            self.assertEqual(first["excerpts"][0]["id"], 1)
            self.assertEqual(second["excerpts"][0]["id"], 1)
            self.assertEqual(len(sources), 1)
            self.assertIn("exhausted", search.invoke({"query": "again"}))
            self.assertEqual(retrieve.call_count, 2)

    def test_invalid_search_does_not_consume_budget(self):
        with patch("rag_service.local_rag.retrieve", return_value=[]):
            search, _ = build_search_tool(5, 1)
            self.assertIn("nonempty", search.invoke({"query": " "}))
            self.assertEqual(json.loads(search.invoke({"query": "loan"}))["searches_remaining"], 0)

    def test_real_deep_agent_uses_retriever(self):
        with patch("rag_service.local_rag.chat_model", return_value=ToolCallingModel()), \
             patch("rag_service.local_rag.retrieve", return_value=[HIT]) as retrieve:
            result = agentic_ask("What is the loan amount?")
        self.assertIn("[1]", result["answer"])
        self.assertEqual(result["sources"], [HIT])
        retrieve.assert_called_once_with("loan amount", 5)

    def test_no_evidence_cannot_produce_factual_answer(self):
        with patch("rag_service.local_rag.chat_model", return_value=ToolCallingModel()), \
             patch("rag_service.local_rag.retrieve", return_value=[]):
            result = agentic_ask("What is the loan amount?")
        self.assertIn("could not find sufficient", result["answer"])

    def test_agent_can_refine_search(self):
        with patch("rag_service.local_rag.chat_model", return_value=RefiningModel()), \
             patch("rag_service.local_rag.retrieve", return_value=[HIT]) as retrieve:
            result = agentic_ask("What is the loan amount?")
        self.assertEqual([call.args for call in retrieve.call_args_list],
                         [("loan", 10), ("loan amount", 10)])
        self.assertEqual(result["sources"], [HIT])

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            agentic_ask(" ")
        with self.assertRaises(ValueError):
            agentic_ask("loan", 51)

import unittest
from unittest.mock import Mock, patch

from langsmith import Client, tracing_context

from rag_service.local_rag import ask


class TracingTests(unittest.TestCase):
    def test_ask_creates_nested_traces(self):
        client = Client(api_key="test", api_url="http://localhost:1", auto_batch_tracing=False)
        with patch.object(Client, "create_run") as create, patch.object(Client, "update_run"):
            with tracing_context(enabled=True, client=client, project_name="test"):
                with patch("rag_service.local_rag.get_store", return_value=Mock(search=Mock(return_value=[]))):
                    result = ask("Synthetic question")
        self.assertEqual(result["sources"], [])
        names = [call.kwargs.get("name") for call in create.call_args_list]
        self.assertEqual(names, ["local_rag.ask", "local_rag.retrieve", "local_rag.generate"])


if __name__ == "__main__":
    unittest.main()

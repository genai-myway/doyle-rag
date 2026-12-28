"""Optional tool for a Deep Agents application with access to the same vector store."""
from functools import lru_cache

from langchain_core.tools import tool

from rag_service.adapters import create_pipeline


@lru_cache(maxsize=1)
def _pipeline():
    return create_pipeline()


@tool
def search_documents(question: str) -> list[dict]:
    """Find relevant document excerpts with source filenames and page metadata."""
    return _pipeline().search(question)

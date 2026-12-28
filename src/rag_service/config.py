"""Environment-based configuration. No cloud clients are created at import time."""
from dataclasses import dataclass
import os


@dataclass(frozen=True)
class Settings:
    bucket: str
    raw_prefix: str = "personal-docs/"
    derived_prefix: str = "rag-derived/"
    collection: str = "documents"
    model: str = "amazon.titan-embed-text-v2:0"
    dimensions: int = 1024
    chunk_size: int = 1200
    overlap: int = 300
    max_bytes: int = 20 * 1024 * 1024
    qdrant_url: str = ""
    qdrant_path: str = ".qdrant"

    def __post_init__(self):
        if not self.bucket:
            raise ValueError("Set RAG_BUCKET")
        a, b = self.raw_prefix, self.derived_prefix
        if not a or not b or not a.endswith("/") or not b.endswith("/") or a.startswith(b) or b.startswith(a):
            raise ValueError("Use distinct slash-terminated raw and derived prefixes")
        if self.dimensions < 1 or self.max_bytes < 1 or not 0 <= self.overlap < self.chunk_size:
            raise ValueError("Invalid dimensions, size limit or chunk settings")

    @classmethod
    def from_env(cls):
        return cls(
            bucket=os.getenv("RAG_BUCKET", ""),
            raw_prefix=os.getenv("RAG_RAW_PREFIX", "personal-docs/"),
            derived_prefix=os.getenv("RAG_DERIVED_PREFIX", "rag-derived/"),
            collection=os.getenv("RAG_COLLECTION", "documents"),
            model=os.getenv("RAG_EMBEDDING_MODEL", "amazon.titan-embed-text-v2:0"),
            dimensions=int(os.getenv("RAG_DIMENSIONS", "1024")),
            chunk_size=int(os.getenv("RAG_CHUNK_SIZE", "1200")),
            overlap=int(os.getenv("RAG_CHUNK_OVERLAP", "180")),
            max_bytes=int(os.getenv("RAG_MAX_BYTES", str(20 * 1024 * 1024))),
            qdrant_url=os.getenv("QDRANT_URL", ""),
            qdrant_path=os.getenv("QDRANT_PATH", ".qdrant"),
        )

"""S3 source ingestion and vector retrieval."""
from dataclasses import dataclass
from hashlib import sha256
from html import escape
import json
import logging
from pathlib import PurePosixPath
from time import monotonic
from urllib.parse import unquote_plus
from uuid import NAMESPACE_URL, uuid5

from .config import Settings
from .conversion import SUPPORTED, convert

log = logging.getLogger(__name__)
log.setLevel(logging.INFO)


def digest(value: bytes) -> str:
    return sha256(value).hexdigest()


def manifest_key(settings: Settings, source: str) -> str:
    namespace = digest(json.dumps([settings.collection, settings.model, settings.dimensions]).encode())[:16]
    return f"{settings.derived_prefix}manifests/{namespace}/{digest(source.encode())}.json"


def revision(settings: Settings, data: bytes) -> str:
    config = json.dumps({"version": 1, "model": settings.model, "dimensions": settings.dimensions,
                         "size": settings.chunk_size, "overlap": settings.overlap}, sort_keys=True)
    return digest(config.encode() + b"\0" + data)


def point_id(bucket: str, source: str, rev: str, index: int) -> str:
    return str(uuid5(NAMESPACE_URL, json.dumps([bucket, source, rev, index])))


@dataclass
class Pipeline:
    settings: Settings
    s3: object
    vectors: object
    splitter: object
    converter: object = convert

    def validate_source(self, source: str):
        if not source.startswith(self.settings.raw_prefix) or source.endswith("/"):
            raise ValueError("Source must be an object under the raw prefix")
        if PurePosixPath(source).suffix.lower() not in SUPPORTED:
            raise ValueError("Unsupported source extension")

    def read(self, key: str) -> bytes:
        obj = self.s3.get_object(Bucket=self.settings.bucket, Key=key)
        with obj["Body"] as body:
            data = body.read(self.settings.max_bytes + 1)
        if len(data) > self.settings.max_bytes:
            raise ValueError("Object exceeds RAG_MAX_BYTES")
        return data

    def get_manifest(self, source: str):
        from botocore.exceptions import ClientError
        try:
            return json.loads(self.read(manifest_key(self.settings, source)))
        except ClientError as exc:
            if exc.response["Error"]["Code"] in {"NoSuchKey", "404", "NotFound"}:
                return None
            raise

    def put(self, key: str, data: bytes, content_type: str):
        self.s3.put_object(Bucket=self.settings.bucket, Key=key, Body=data, ContentType=content_type)

    def ingest(self, source: str, force: bool = False) -> dict:
        self.validate_source(source)
        doc_id = digest(source.encode())
        started = monotonic()
        log.info("ingest start document=%s", doc_id[:12])
        data = self.read(source)
        rev = revision(self.settings, data)
        previous = self.get_manifest(source)
        if not force and previous and previous["revision"] == rev:
            if self.vectors.count(source, rev) == previous["chunks"]:
                return {"source": source, "status": "unchanged", "chunks": previous["chunks"]}

        stage = monotonic()
        log.info("convert start document=%s", doc_id[:12])
        converted = self.converter(source, data)
        log.info("convert complete document=%s seconds=%.2f", doc_id[:12], monotonic() - stage)
        from langchain_core.documents import Document

        docs = []
        for text, page_meta in converted.sections:
            for chunk in self.splitter.split_text(text):
                if chunk.strip():
                    docs.append(Document(page_content=chunk, metadata={
                        **page_meta, "source": source, "filename": PurePosixPath(source).name,
                        "bucket": self.settings.bucket, "revision": rev, "embedding_model": self.settings.model,
                        "chunk": len(docs),
                    }))
        if not docs:
            raise ValueError("No extractable text found")
        base = f"{self.settings.derived_prefix}converted/{doc_id}/{rev}/"
        html = converted.html if converted.html is not None else (
            '<!doctype html><meta charset="utf-8"><pre>' + escape("\n".join(t for t, _ in converted.sections)) + "</pre>")
        structure = converted.structure if converted.structure is not None else {
            "sections": [{"text": text, "metadata": meta} for text, meta in converted.sections]}
        self.put(base + "document.html", html.encode(), "text/html; charset=utf-8")
        self.put(base + "document.json", json.dumps(structure, ensure_ascii=False).encode(), "application/json")
        stage = monotonic()
        log.info("index start document=%s chunks=%d", doc_id[:12], len(docs))
        ids = [point_id(self.settings.bucket, source, rev, i) for i in range(len(docs))]
        self.vectors.add(docs, ids)
        if self.vectors.count(source, rev) != len(docs):
            raise RuntimeError("Vector count does not match the new revision")
        self.vectors.delete_other_revisions(source, rev)
        manifest = {"source": source, "revision": rev, "chunks": len(docs),
                    "html": base + "document.html", "json": base + "document.json",
                    "model": self.settings.model}
        self.put(manifest_key(self.settings, source), json.dumps(manifest).encode(), "application/json")
        log.info("ingest complete document=%s index_seconds=%.2f total_seconds=%.2f",
                 doc_id[:12], monotonic() - stage, monotonic() - started)
        return {**manifest, "status": "indexed"}

    def sync(self, force: bool = False):
        pages = self.s3.get_paginator("list_objects_v2").paginate(
            Bucket=self.settings.bucket, Prefix=self.settings.raw_prefix)
        for page in pages:
            for item in page.get("Contents", []):
                source = item["Key"]
                if not source.endswith("/") and PurePosixPath(source).suffix.lower() in SUPPORTED:
                    yield self.ingest(source, force=force)

    def search(self, question: str, k: int = 5) -> list[dict]:
        if not question.strip() or not 1 <= k <= 50:
            raise ValueError("Provide a question and k between 1 and 50")
        return self.vectors.search(question, k)

    def handle_s3(self, event: dict) -> list[dict]:
        results = []
        for record in event.get("Records", []):
            if record.get("eventSource") != "aws:s3" or not record.get("eventName", "").startswith("ObjectCreated:"):
                continue
            bucket = record["s3"]["bucket"]["name"]
            source = unquote_plus(record["s3"]["object"]["key"])
            if (bucket == self.settings.bucket and source.startswith(self.settings.raw_prefix)
                    and PurePosixPath(source).suffix.lower() in SUPPORTED):
                results.append(self.ingest(source))
        return results

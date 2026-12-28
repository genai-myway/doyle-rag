"""Optional single Lambda entry point for S3 notifications and direct retrieval."""
from functools import lru_cache
import logging

from .adapters import create_pipeline
from .config import Settings

log = logging.getLogger(__name__)
log.setLevel(logging.INFO)


@lru_cache(maxsize=1)
def pipeline():
    settings = Settings.from_env()
    if not settings.qdrant_url:
        raise ValueError("Lambda requires QDRANT_URL for persistent shared vectors")
    return create_pipeline(settings)


def handler(event, context):
    if event.get("Event") == "s3:TestEvent":
        return {"status": "ok"}
    if event.get("Records"):
        return {"results": pipeline().handle_s3(event)}
    if "question" in event:
        return {"hits": pipeline().search(event["question"], int(event.get("k", 5)))}
    raise ValueError("Expected an S3 notification or a question")

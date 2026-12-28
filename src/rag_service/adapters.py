"""Production adapters. Imports and clients are created only when requested."""
import os

from .config import Settings
from .pipeline import Pipeline


class VectorIndex:
    def __init__(self, settings: Settings):
        from langchain_aws import BedrockEmbeddings
        from langchain_qdrant import QdrantVectorStore
        from qdrant_client import QdrantClient, models

        self.settings = settings
        self.models = models
        self.client = (QdrantClient(url=settings.qdrant_url, api_key=os.getenv("QDRANT_API_KEY"))
                       if settings.qdrant_url else QdrantClient(path=settings.qdrant_path))
        if not self.client.collection_exists(settings.collection):
            self.client.create_collection(
                collection_name=settings.collection,
                vectors_config=models.VectorParams(size=settings.dimensions, distance=models.Distance.COSINE))
        config = self.client.get_collection(settings.collection).config.params.vectors
        if not isinstance(config, models.VectorParams) or config.size != settings.dimensions:
            raise ValueError("Qdrant collection dimensions do not match RAG_DIMENSIONS")
        embeddings = BedrockEmbeddings(model_id=settings.model)
        self.store = QdrantVectorStore(client=self.client, collection_name=settings.collection,
                                       embedding=embeddings, validate_collection_config=False)

    def filter(self, source=None, revision=None, exclude_revision=None):
        m = self.models
        fields = {"bucket": self.settings.bucket, "embedding_model": self.settings.model}
        if source is not None:
            fields["source"] = source
        if revision is not None:
            fields["revision"] = revision
        must = [m.FieldCondition(key=f"metadata.{key}", match=m.MatchValue(value=value))
                for key, value in fields.items()]
        must_not = ([m.FieldCondition(key="metadata.revision", match=m.MatchValue(value=exclude_revision))]
                    if exclude_revision is not None else None)
        return m.Filter(must=must, must_not=must_not)

    def add(self, docs, ids):
        self.store.add_documents(docs, ids=ids)

    def count(self, source, revision):
        return self.client.count(self.settings.collection, count_filter=self.filter(source, revision),
                                 exact=True).count

    def delete_other_revisions(self, source, revision):
        self.client.delete(self.settings.collection,
                           points_selector=self.models.FilterSelector(
                               filter=self.filter(source, exclude_revision=revision)), wait=True)

    def search(self, question, k):
        results = self.store.similarity_search_with_score(question, k=k, filter=self.filter())
        return [{"text": doc.page_content, "metadata": doc.metadata, "score": float(score)}
                for doc, score in results]


def create_pipeline(settings=None):
    import boto3
    from langchain_text_splitters import RecursiveCharacterTextSplitter

    settings = settings or Settings.from_env()
    splitter = RecursiveCharacterTextSplitter(chunk_size=settings.chunk_size, chunk_overlap=settings.overlap,
                                               separators=["\n\n", "\n", ". ", " ", ""])
    return Pipeline(settings, boto3.client("s3"), VectorIndex(settings), splitter)

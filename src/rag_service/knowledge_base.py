"""Retrieve text excerpts from an Amazon Bedrock Knowledge Base."""
from urllib.parse import urlparse


def retrieve_knowledge_base(client, knowledge_base_id, question, k):
    response = client.retrieve(
        knowledgeBaseId=knowledge_base_id,
        retrievalQuery={"text": question},
        retrievalConfiguration={"managedSearchConfiguration": {"numberOfResults": k}},
    )
    hits = []
    for result in response.get("retrievalResults", []):
        text = result.get("content", {}).get("text", "")
        if not text:
            continue
        location = result.get("location", {})
        source = next((value for details in location.values() if isinstance(details, dict)
                       for key, value in details.items() if key in {"uri", "url"} and isinstance(value, str)), "")
        metadata = result.get("metadata", {})
        source = source or str(metadata.get("x-amz-bedrock-kb-source-uri", ""))
        filename = urlparse(source).path.rsplit("/", 1)[-1] if source else "Unknown source"
        hits.append({"text": text, "metadata": {"source": source or filename, "filename": filename},
                     "score": result.get("score")})
    return hits

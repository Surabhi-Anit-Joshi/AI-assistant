from typing import List
import os
from utils import process_file, init_pinecone, embed_texts, upsert_to_pinecone


def ingest_documents(file_paths: List[str], index_name: str = "personal-assistant") -> None:
    """Process and ingest documents into the Pinecone vector store.

    Initializes Pinecone, processes documents, and upserts their embeddings.
    """
    texts = []
    for file_path in file_paths:
        if os.path.exists(file_path):
            text = process_file(file_path)
            if text:
                texts.append(text)

    if texts:
        # Initialize Pinecone and upsert texts
        init_pinecone(index_name)
        upsert_to_pinecone(texts, index_name)
        return True
    return False

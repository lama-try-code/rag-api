"""Optional bootstrap script: load example.txt into the same collection the API uses.

Run from the project root while Ollama is running:  python knowledge_base.py
"""
import hashlib
import os

import chromadb
from chromadb.utils.embedding_functions.ollama_embedding_function import OllamaEmbeddingFunction

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chromadb")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "example_collection")
SOURCE = "example.txt"

with open(SOURCE, "r", encoding="utf-8") as f:
    text = f.read()

# Split by blank lines and drop empty chunks
chunks = [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]
print(f"Loaded {len(chunks)} chunks from {SOURCE}")

client = chromadb.PersistentClient(path=CHROMA_PATH)
ef = OllamaEmbeddingFunction(model_name=EMBEDDING_MODEL, url=OLLAMA_URL)
collection = client.get_or_create_collection(COLLECTION_NAME, embedding_function=ef)

# Content-hash ids + upsert: running this script twice does not duplicate chunks
collection.upsert(
    documents=chunks,
    metadatas=[{"source": SOURCE}] * len(chunks),
    ids=[f"{SOURCE}_{hashlib.sha256(c.encode('utf-8')).hexdigest()[:16]}" for c in chunks],
)
print(f"Upserted {len(chunks)} chunks into collection '{COLLECTION_NAME}'")

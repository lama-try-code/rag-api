import hashlib
import os
from typing import Optional

import chromadb
import ollama
from chromadb.utils.embedding_functions.ollama_embedding_function import OllamaEmbeddingFunction
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Configuration (override with environment variables; defaults suit a local run)
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
GENERATION_MODEL = os.getenv("GENERATION_MODEL", "qwen2.5:0.5b")
CHROMA_PATH = os.getenv("CHROMA_PATH", "./chromadb")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "example_collection")
TOP_K = int(os.getenv("TOP_K", "3"))

app = FastAPI(title="RAG API", description="Local RAG service: FastAPI + ChromaDB + Ollama")

client = chromadb.PersistentClient(path=CHROMA_PATH)
ef = OllamaEmbeddingFunction(model_name=EMBEDDING_MODEL, url=OLLAMA_URL)
collection = client.get_or_create_collection(COLLECTION_NAME, embedding_function=ef)
llm = ollama.Client(host=OLLAMA_URL)


class DocumentSubmission(BaseModel):
    user_name: str
    content: str


def chunk_id(user_name: str, chunk: str) -> str:
    """Deterministic id from user + chunk text, so re-submitting the same content
    never collides with other chunks and never duplicates (upsert is idempotent)."""
    digest = hashlib.sha256(f"{user_name}\n{chunk}".encode("utf-8")).hexdigest()
    return f"{user_name}_{digest[:16]}"


@app.get("/health")
def health():
    return {"status": "ok", "collection": COLLECTION_NAME, "chunks": collection.count()}


@app.post("/documents")
def add_document(submission: DocumentSubmission):
    # Split the content into chunks by blank lines and drop empty chunks
    chunks = [chunk.strip() for chunk in submission.content.split("\n\n") if chunk.strip()]
    if not chunks:
        raise HTTPException(status_code=400, detail="content has no non-empty text")

    # De-duplicate within the request, keeping order, so one id appears once
    ids = [chunk_id(submission.user_name, c) for c in chunks]
    unique = dict(zip(ids, chunks))

    collection.upsert(
        ids=list(unique.keys()),
        documents=list(unique.values()),
        metadatas=[{"source": submission.user_name} for _ in unique],
    )
    return {
        "message": f"Stored {len(unique)} chunks from {submission.user_name} in '{COLLECTION_NAME}'",
        "user_name": submission.user_name,
        "num_chunks": len(unique),
    }


# /ask follows the RAG flow: Retrieve -> Augment -> Generate
@app.get("/ask")
def ask_question(question: str, user: Optional[str] = None):
    # Step 1: retrieve the most relevant chunks (optionally only this user's chunks)
    query_params = {"query_texts": [question], "n_results": TOP_K}
    if user:
        # ChromaDB metadata filter: https://docs.trychroma.com/usage/metadata-filtering
        query_params["where"] = {"source": user}
    results = collection.query(**query_params)
    context = "\n\n".join(results["documents"][0])

    # Step 2: augment the question with the retrieved context
    augmented_prompt = (
        "Use the following context to answer the question. "
        'If the context does not contain enough information, say "I don\'t know".\n\n'
        f"Context: {context}\n"
        f"Question: {question}"
    )

    # Step 3: generate the answer with the local model
    response = llm.chat(model=GENERATION_MODEL, messages=[{"role": "user", "content": augmented_prompt}])

    return {"question": question, "context": context, "answer": response["message"]["content"]}

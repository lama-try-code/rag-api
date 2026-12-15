# RAG API

A small, fully local Retrieval-Augmented Generation (RAG) service. No external API calls and no API keys:

- **FastAPI** serves the HTTP API
- **ChromaDB** (persistent, on disk) stores chunks and their embeddings
- **Ollama** runs the models locally: `nomic-embed-text` for embeddings and `qwen2.5:0.5b` for answers

Input is plain text. Chunks are tagged with the submitting user's name, so questions can be scoped to one user's documents.

## How it works

1. `POST /documents` splits the text on blank lines, drops empty chunks, embeds each chunk and stores it with `source = user_name`.
2. `GET /ask` retrieves the top-k most similar chunks (optionally filtered to one user), builds a prompt with that context, and asks the local model. If the context is not enough, the prompt tells the model to answer "I don't know".

Chunk ids are a hash of the user name and the chunk text and are written with `upsert`, so sending the same text again does not create duplicates and different chunks never collide.

## Endpoints

| Method | Path | Description |
|---|---|---|
| `POST` | `/documents` | Body: `{"user_name": "...", "content": "..."}`. Stores the chunks. Returns 400 if the content has no text. |
| `GET` | `/ask?question=...&user=...` | Answers from the stored chunks. `user` is optional and limits retrieval to that user's chunks. |
| `GET` | `/health` | Service status and number of stored chunks. |

Interactive docs are at `http://localhost:8000/docs` while the API is running.

## Run with Docker (Ollama + API)

```bash
docker compose up --build
```

The first start pulls both models into a volume, which can take a few minutes. The API is then on `http://localhost:8000`.

## Run locally

Requires Python 3.10+ and [Ollama](https://ollama.com) running on `localhost:11434`.

```bash
ollama pull nomic-embed-text
ollama pull qwen2.5:0.5b

pip install -r requirements.txt
uvicorn main:app --reload
```

## Try it

```bash
curl -X POST http://localhost:8000/documents \
  -H "Content-Type: application/json" \
  -d '{"user_name": "lama", "content": "I work with Python and AWS.\n\nI play volleyball."}'

curl "http://localhost:8000/ask?question=What%20does%20Lama%20work%20with%3F&user=lama"
```

Optional: `python knowledge_base.py` loads `example.txt` into the same collection (safe to run more than once).

## Configuration

Environment variables, all optional:

| Variable | Default |
|---|---|
| `OLLAMA_URL` | `http://localhost:11434` |
| `EMBEDDING_MODEL` | `nomic-embed-text` |
| `GENERATION_MODEL` | `qwen2.5:0.5b` |
| `CHROMA_PATH` | `./chromadb` |
| `COLLECTION_NAME` | `example_collection` |
| `TOP_K` | `3` |

## Limitations

- Chunking is by blank lines only, so a very long paragraph becomes one large chunk.
- `qwen2.5:0.5b` is small and fast but can answer poorly; set `GENERATION_MODEL` to a larger Ollama model for better quality.
- There is no authentication: `user_name` scopes retrieval but is not a security boundary.

# RAG API

Simple Retrieval-Augmented Generation (RAG) API project for local learning and experimentation.

## Overview

This repository provides a backend API structure for:

- Ingesting documents
- Building/querying a vector index
- Returning context-aware answers from an LLM

## Project Scope

This README focuses only on running and working with the project code.

- Includes: source code workflow, installation, run, and development usage
- Excludes: Git setup instructions and virtual environment-only guides

## Requirements

- Python 3.10+
- pip
- API key(s) for your selected model/provider (if required by your implementation)

## Install Dependencies

```bash
pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file in the project root and define values used by the app. Typical fields:

```env
OPENAI_API_KEY=your_key_here
MODEL_NAME=your_model
EMBEDDING_MODEL=your_embedding_model
```

Use only variables that exist in your codebase.

## Run the API

If the project uses FastAPI/uvicorn:

```bash
uvicorn app.main:app --reload
```

Adjust module path (`app.main:app`) to match your actual entrypoint.

## Typical RAG Flow

1. Load documents into the system
2. Split/chunk text
3. Generate embeddings
4. Store embeddings in vector database
5. Query API with a question
6. Retrieve relevant chunks + generate final answer

## Suggested Endpoints (example)

- `POST /ingest` – add new documents
- `POST /query` – ask questions using retrieved context
- `GET /health` – service status

Update endpoint list to match implemented routes.

## Development Notes

- Keep large raw data files outside versioned source folders when possible
- Validate chunk size and top-k retrieval for better answer quality
- Log retrieval context during debugging

## Troubleshooting

- **Import errors**: ensure all dependencies are installed from `requirements.txt`
- **Model/auth errors**: verify API keys and model names in `.env`
- **No relevant answers**: review chunking strategy, embedding model, and retrieval parameters

## License

Add your preferred license information here.

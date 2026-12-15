FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py knowledge_base.py example.txt ./

ENV OLLAMA_URL=http://ollama:11434 \
    CHROMA_PATH=/data/chromadb

EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]

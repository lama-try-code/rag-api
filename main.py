from fastapi import FastAPI
import ollama 
import chromadb
from chromadb.utils.embedding_functions.ollama_embedding_function import OllamaEmbeddingFunction
from pydantic import BaseModel

app = FastAPI()

client = chromadb.PersistentClient(path="./chromadb")

ef = OllamaEmbeddingFunction(model_name="nomic-embed-text", url="http://localhost:11434")

collection = client.get_or_create_collection("example_collection", embedding_function=ef)


class DocumentSubmission(BaseModel):
    user_name: str
    content: str


@app.post("/documents")
def add_document(submission: DocumentSubmission):
    #split the content into chunks by double newlines and remove empty chunks
    chunks = [chunk.strip() for chunk in submission.content.split("\n\n") if chunk.strip()]
    #add the chunks to the collection
    collection.add(
        ids=[f"{submission.user_name}_{i}" for i in range(len(chunks))],
        documents=chunks,
        metadatas=[
            {"source": f"{submission.user_name}"} for _ in range(len(chunks))
        ]
    )
    return {
        "message": f"Added {len(chunks)} chunks from {submission.user_name} to the collection 'example_collection'",
        "user_name": submission.user_name,
        "num_chunks": len(chunks)
    }    

#ask endpoint follow the RAG definition: Retrived - Augmented - Generate
@app.get("/ask")
async def ask_question(question: str, user: str = None):
   #3 Step for RAG: Retrieve, Augment, Generate
   #Step 1.1: check if the user parameter is provided, if so, filter the collection by the user metadata
    query_params = {
      "query_texts": [question],
      "n_results": 3
    }

   #if user name provided => search only in the chunks added by that user
    if user:
        query_params["where"] = {"source": user} #ChromaDB metadata filter syntax: https://docs.trychroma.com/usage/metadata-filtering

   #Step 1: retrive relevant chunks from the collection based on the question (search ChromaDB)
    results = collection.query(**query_params)

    #combine the retrieved chunks into a single context string
    context = "\n\n".join([doc for doc in results["documents"][0]])

    #Step 2: augment the question with the retrieved context and send it to Ollama for generating an answer
    augmented_prompt = f"""Use the following context to answer the question. If the context does not contain enough information, say "I don't know".
    
    Context: {context}
    Question: {question}"""

    #Step 3: generate an answer using Ollama
    response = ollama.chat(model="qwen2.5:0.5b", messages=[{"role": "user", "content": augmented_prompt}])

    #return answer
    return {
        "question": question,
        "context": context,
        "answer": response["message"]["content"]
    }
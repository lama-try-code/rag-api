import chromadb
from chromadb.utils.embedding_functions.ollama_embedding_function import OllamaEmbeddingFunction

# load text from example.txt and split into chunks
with open("example.txt", "r") as f:
    text = f.read()

# split text into chunks by double newlines and remove empty chunks
# strip() remove extra whitespace from each chunk => some chunks may be empty after stripping, so we filter them out with if chunk.strip()
# alternative for each framework: trip, etc.
chunks = [chunk.strip() for chunk in text.split("\n\n") if chunk.strip()]

print(f"Loaded {len(chunks)} chunks from example.txt")

# initalize a persistent client to store the collection on disk
client = chromadb.PersistentClient(path="./chromadb")

# connect to the Ollama embedding model running on localhost:11434
ef = OllamaEmbeddingFunction(model_name="nomic-embed-text", url="http://localhost:11434")

# create a collection to store the chunks and their embeddings
# later for reuse
collection = client.get_or_create_collection("example_collection", embedding_function=ef)

# add the chunks to the collection
collection.add(
    documents=chunks,
    metadatas=[{"source": "example.txt"}] * len(chunks),
    ids=[str(i) for i in range(len(chunks))],
)

print(f"Added {len(chunks)} chunks to the collection 'example_collection'")
print("You can now query the collection using the 'query' method.")
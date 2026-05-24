import os
from anthropic import Anthropic
from sentence_transformers import SentenceTransformer
import chromadb
from dotenv import load_dotenv

# ── 1. Load environment variables ────────────────────────────
load_dotenv()
api_key = os.getenv("ANTHROPIC_API_KEY")

# ── 2. Set up clients ─────────────────────────────────────────
client = Anthropic(api_key=api_key)
model = SentenceTransformer("all-MiniLM-L6-v2")

# ── 3. Connect to ChromaDB ────────────────────────────────────
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="documents")

# ── 4. Retrieve relevant chunks ───────────────────────────────


def retrieve(query, n_results=3):
    query_embedding = model.encode([query]).tolist()
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=n_results
    )
    return results["documents"][0]

# ── 5. Ask Claude using retrieved chunks ──────────────────────


def ask(question):
    chunks = retrieve(question)
    context = "\n\n".join(chunks)

    response = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=1024,
        system="""You are a helpful assistant that answers questions 
        based on the provided document context. If the answer is not 
        in the context, say so honestly.""",
        messages=[
            {
                "role": "user",
                "content": f"""Context from documents:
{context}

Question: {question}"""
            }
        ]
    )
    return response.content[0].text


# ── 6. Chat loop ──────────────────────────────────────────────
print("RAG Chatbot ready! Type 'quit' to exit.\n")
while True:
    question = input("You: ")
    if question.lower() == "quit":
        print("Goodbye!")
        break
    answer = ask(question)
    print(f"\nClaude: {answer}\n")

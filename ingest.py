import os
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings

# ── 1. Load the embedding model ──────────────────────────────
print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# ── 2. Set up ChromaDB ───────────────────────────────────────
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="documents")

# ── 3. Load and chunk the PDF ────────────────────────────────


def load_pdf(filepath):
    reader = PdfReader(filepath)
    text = ""
    for page in reader.pages:
        text += page.extract_text() + "\n"
    return text


def chunk_text(text, chunk_size=500, overlap=50):
    words = text.split()
    chunks = []
    i = 0
    while i < len(words):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)
        i += chunk_size - overlap
    return chunks


# ── 4. Ingest all PDFs in the docs/ folder ───────────────────
docs_folder = "./docs"
for filename in os.listdir(docs_folder):
    if filename.endswith(".pdf"):
        print(f"Processing {filename}...")
        filepath = os.path.join(docs_folder, filename)
        text = load_pdf(filepath)
        chunks = chunk_text(text)

        print(f"  → {len(chunks)} chunks created")

        embeddings = model.encode(chunks).tolist()

        for i, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            collection.add(
                documents=[chunk],
                embeddings=[embedding],
                ids=[f"{filename}_chunk_{i}"]
            )

        print(f"  → Stored in ChromaDB ✅")

print("\nIngestion complete! Your docs are ready to query.")

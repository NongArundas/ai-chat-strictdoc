import os
import chromadb
import ollama
from pypdf import PdfReader
import config

def extract_text(filepath: str) -> str:
    ext = os.path.splitext(filepath)[1].lower()
    if ext in (".txt", ".md"):
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()
    elif ext == ".pdf":
        reader = PdfReader(filepath)
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return ""

def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    text = " ".join(text.split())  # normalize extra whitespace
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

def run_ingestion():
    client = chromadb.PersistentClient(path=config.CHROMA_DIR)
    
    # Reset collection on re-ingest so deleted/edited docs stay in sync
    try:
        client.delete_collection(config.COLLECTION_NAME)
    except Exception:
        pass

    collection = client.create_collection(
        name=config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    files = [
        f for f in os.listdir(config.DOCS_DIR)
        if f.lower().endswith((".txt", ".md", ".pdf"))
    ]

    if not files:
        print(f"No supported documents found in {config.DOCS_DIR}")
        return

    total_chunks = 0
    for filename in files:
        filepath = os.path.join(config.DOCS_DIR, filename)
        raw_text = extract_text(filepath)
        chunks = chunk_text(raw_text, config.CHUNK_SIZE, config.CHUNK_OVERLAP)

        for idx, chunk in enumerate(chunks):
            embed_resp = ollama.embed(model=config.EMBED_MODEL, input=chunk)
            vector = embed_resp["embeddings"][0]

            collection.add(
                ids=[f"{filename}_chunk_{idx}"],
                embeddings=[vector],
                documents=[chunk],
                metadatas=[{"source": filename, "chunk_index": idx}]
            )
            total_chunks += 1

        print(f"Indexed '{filename}' -> {len(chunks)} chunks")

    print(f"\nDone! Stored {total_chunks} total chunks in ChromaDB.")

if __name__ == "__main__":
    run_ingestion()


import os

# Directories & Storage
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DOCS_DIR = os.path.join(BASE_DIR, "docs")
CHROMA_DIR = os.path.join(BASE_DIR, "chroma_db")
COLLECTION_NAME = "strict_docs"

# Local Ollama Models
EMBED_MODEL = "nomic-embed-text"
CHAT_MODEL = "llama3.2"

# Chunking Hyperparameters (Sliding Window)
CHUNK_SIZE = 400       # characters per chunk
CHUNK_OVERLAP = 80     # overlapping characters between adjacent chunks

# Retrieval & Guardrail Thresholds
TOP_K = 3
DISTANCE_THRESHOLD = 0.55  # Cosine distance: 0.0 (identical) -> 1.0 (unrelated)
REFUSAL_MESSAGE = "That is not part of my task. I can only answer questions related to the provided documents."


import chromadb
import ollama
import config

client = chromadb.PersistentClient(path=config.CHROMA_DIR)
collection = client.get_collection(name=config.COLLECTION_NAME)

def retrieve_relevant_chunks(query: str) -> tuple[bool, list[dict], float]:
    """
    Embeds the query, searches ChromaDB, and applies Gate 1 (distance threshold).
    Returns: (is_relevant, matched_chunks, best_distance)
    """
    query_vector = ollama.embed(model=config.EMBED_MODEL, input=query)["embeddings"][0]

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=config.TOP_K,
        include=["documents", "metadatas", "distances"]
    )

    docs = results["documents"][0]
    metas = results["metadatas"][0]
    distances = results["distances"][0]

    best_distance = distances[0]

    # GATE 1: Hard mathematical cutoff before calling the LLM
    if best_distance > config.DISTANCE_THRESHOLD:
        return False, [], best_distance

    # Keep only chunks that pass the threshold
    matched = []
    for doc, meta, dist in zip(docs, metas, distances):
        if dist <= config.DISTANCE_THRESHOLD:
            matched.append({
                "text": doc,
                "source": meta["source"],
                "chunk_index": meta["chunk_index"],
                "distance": dist
            })

    return True, matched, best_distance


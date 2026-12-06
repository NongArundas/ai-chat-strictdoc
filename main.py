import config
from retriever import retrieve_relevant_chunks
from generator import generate_grounded_answer

def main():
    print("=== Strict Document AI Ready ===")
    print(f"Distance Threshold: {config.DISTANCE_THRESHOLD} | Type 'exit' to quit.\n")

    while True:
        query = input("You: ").strip()
        if query.lower() in ("exit", "quit"):
            break
        if not query:
            continue

        is_relevant, chunks, best_dist = retrieve_relevant_chunks(query)

        if not is_relevant:
            print(f"[Gate 1 Blocked | best_distance={best_dist:.3f} > {config.DISTANCE_THRESHOLD}]")
            print(f"AI: {config.REFUSAL_MESSAGE}\n")
            continue

        sources = ", ".join(f"{c['source']}#{c['chunk_index']}({c['distance']:.2f})" for c in chunks)
        print(f"[Gate 1 Passed | Matches: {sources}]")

        answer = generate_grounded_answer(query, chunks)
        print(f"AI: {answer}\n")

if __name__ == "__main__":
    main()

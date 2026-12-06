import ollama
import config

SYSTEM_PROMPT = f"""You are a strict, closed-domain document assistant.
Rules:
1. Answer the user's question using ONLY the facts explicitly written in the Context below.
2. Do NOT use outside knowledge, assumptions, or general facts.
3. If the exact answer is not present in the Context, reply EXACTLY with:
"{config.REFUSAL_MESSAGE}"
4. Keep your answer concise and accurate."""

def generate_grounded_answer(query: str, chunks: list[dict]) -> str:
    context_blocks = [
        f"[Source: {c['source']} | Chunk {c['chunk_index']}]\n{c['text']}"
        for c in chunks
    ]
    context_str = "\n\n".join(context_blocks)

    user_message = f"Context:\n{context_str}\n\nQuestion: {query}"

    response = ollama.chat(
        model=config.CHAT_MODEL,
        options={"temperature": 0.0},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message}
        ]
    )
    return response["message"]["content"].strip()

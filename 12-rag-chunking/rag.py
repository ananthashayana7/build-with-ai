"""RAG From Scratch, lesson 3: smarter chunking.

Lesson 2 cut the text every 500 characters. Here the chunks follow the document:
split on its sections, keep whole sentences, and put the section's title on every chunk.

ollama pull qwen3:4b-instruct
ollama pull embeddinggemma
pip install -r requirements.txt
python rag.py shop_handbook.md
"""
import re
import sys

import numpy as np
import ollama

CHAT_MODEL = "qwen3:4b-instruct"
EMBED_MODEL = "embeddinggemma"
MAX_CHARS = 600    # the most text in one chunk (new)
TOP_K = 3          # chunks sent to the model per question


# Lesson 2's chunking, kept so you can compare: a cut every 500 characters
def fixed_chunks(text, size=500, overlap=100):
    return [{"section": "", "text": text[i:i + size].strip()} for i in range(0, len(text), size - overlap)]


# New, rule 1: follow the document. Split on its headings, then its paragraphs
def sections(text):
    title, out = "", []
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if block.startswith("#"):
            title = block.lstrip("#").strip()
        elif block:
            out.append((title, block))
    return out


# New, rule 2: never cut a sentence. Pack whole sentences, up to MAX_CHARS
def sentences(paragraph):
    return re.split(r"(?<=[.!?])\s+", paragraph)


def make_chunks(text):
    chunks = []
    for title, paragraph in sections(text):
        current = ""
        for sentence in sentences(paragraph):
            if current and len(current) + len(sentence) > MAX_CHARS:
                chunks.append({"section": title, "text": current})
                current = ""
            current = (current + " " + sentence).strip()
        if current:
            chunks.append({"section": title, "text": current})
    return chunks


# New, rule 3: put the section title on every chunk, so it keeps its context
def chunk_for_search(chunk):
    return f"{chunk['section']}: {chunk['text']}" if chunk["section"] else chunk["text"]


# Same as lesson 2: embed, search, answer
def embed(texts):
    vectors = np.array(ollama.embed(model=EMBED_MODEL, input=texts).embeddings)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def build_index(chunks):
    return embed([f"title: none | text: {chunk_for_search(c)}" for c in chunks])


def retrieve(question, index, chunks):
    query = embed([f"task: search result | query: {question}"])[0]
    scores = index @ query
    best = scores.argsort()[::-1][:TOP_K]
    return [{**chunks[i], "score": float(scores[i])} for i in best]


SYSTEM = (
    "Answer the customer's question using only the context from the shop's handbook. "
    "Keep it to one or two sentences and name the section you used, like (Returns). "
    "If the context does not contain the answer, reply only: I don't know, it isn't in the handbook."
)


def answer(question, hits):
    context = "\n\n".join(f"[{h['section'] or 'no section'}]\n{h['text']}" for h in hits)
    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}],
        options={"temperature": 0},
    )
    return response.message.content.strip()


def main(path):
    chunks = make_chunks(open(path, encoding="utf-8").read())
    index = build_index(chunks)
    print(f"Loaded {len(chunks)} chunks. Ask a question, or type quit.")
    while (question := input("\nYou: ").strip()).lower() != "quit":
        if question:
            hits = retrieve(question, index, chunks)
            print("Found in:", ", ".join(f"{h['section']} ({h['score']:.2f})" for h in hits))
            print("Bot:", answer(question, hits))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python rag.py shop_handbook.md")
    main(sys.argv[1])

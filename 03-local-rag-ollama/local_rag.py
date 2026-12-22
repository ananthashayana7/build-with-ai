"""Chat with your PDF on your own computer: local RAG with Ollama.

ollama pull qwen3:4b-instruct
ollama pull embeddinggemma
pip install -r requirements.txt
python local_rag.py lumen_leaf_handbook.pdf
"""
import sys

import numpy as np
import ollama
from pypdf import PdfReader

CHAT_MODEL = "qwen3:4b-instruct"
EMBED_MODEL = "embeddinggemma"
CHUNK_SIZE = 500   # characters per chunk
OVERLAP = 100      # characters shared with the previous chunk
TOP_K = 3          # chunks sent to the model per question


# Step 1: read the PDF, keeping the page numbers (same as lesson 1)
def load_pdf(path):
    return [(i + 1, page.extract_text() or "") for i, page in enumerate(PdfReader(path).pages)]


# Step 2: cut each page into overlapping chunks (same as lesson 1)
def make_chunks(pages):
    chunks = []
    for page_no, text in pages:
        for start in range(0, len(text), CHUNK_SIZE - OVERLAP):
            piece = text[start:start + CHUNK_SIZE].strip()
            if piece:
                chunks.append({"page": page_no, "text": piece})
    return chunks


# Step 3 (new): turn text into numbers that capture its meaning
def embed(texts):
    vectors = np.array(ollama.embed(model=EMBED_MODEL, input=texts).embeddings)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def build_index(chunks):
    return embed([f"title: none | text: {c['text']}" for c in chunks])


# Step 4 (new): find the chunks whose meaning is closest to the question
def retrieve(question, index, chunks):
    query = embed([f"task: search result | query: {question}"])[0]
    scores = index @ query
    best = scores.argsort()[::-1][:TOP_K]
    return [{**chunks[i], "score": float(scores[i])} for i in best]


# Step 5: ask the local model to answer only from those chunks
SYSTEM = (
    "Answer the question using only the context from the user's PDF. "
    "Keep it to one or two sentences and end with the page you used, like (page 3). "
    "If the context does not contain the answer, reply only: I don't know, it isn't in the PDF."
)


def answer(question, hits):
    context = "\n\n".join(f"[page {h['page']}]\n{h['text']}" for h in hits)
    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}],
        options={"temperature": 0},
    )
    return response.message.content.strip()


def main(path):
    chunks = make_chunks(load_pdf(path))
    if not chunks:
        sys.exit("No text found. Is this a scanned PDF? Run OCR first.")
    index = build_index(chunks)
    print(f"Loaded {len(chunks)} chunks. Ask a question, or type quit.")
    while (question := input("\nYou: ").strip()).lower() != "quit":
        if question:
            hits = retrieve(question, index, chunks)
            print("Found on pages:", ", ".join(f"{h['page']} ({h['score']:.2f})" for h in hits))
            print("Bot:", answer(question, hits))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python local_rag.py your-file.pdf")
    main(sys.argv[1])

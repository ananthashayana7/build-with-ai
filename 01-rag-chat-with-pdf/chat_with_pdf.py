"""Chat with your own PDF: a tiny RAG chatbot.

Usage:
    pip install pypdf scikit-learn anthropic
    export ANTHROPIC_API_KEY=...        # never paste the key into code
    python chat_with_pdf.py handbook.pdf
"""
import sys

import anthropic
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CHUNK_SIZE = 800   # characters per chunk
OVERLAP = 150      # characters shared with the previous chunk
TOP_K = 4          # chunks sent to the model per question


# Step 1: read the PDF, keeping the page number with each page's text
def load_pdf(path):
    reader = PdfReader(path)
    return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]


# Step 2: cut each page into overlapping chunks
def make_chunks(pages):
    chunks = []
    for page_no, text in pages:
        start = 0
        while start < len(text):
            piece = text[start:start + CHUNK_SIZE].strip()
            if piece:
                chunks.append({"page": page_no, "text": piece})
            start += CHUNK_SIZE - OVERLAP
    return chunks


# Step 3: find the chunks that best match the question
def build_index(chunks):
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(c["text"] for c in chunks)
    return vectorizer, matrix


def retrieve(question, vectorizer, matrix, chunks):
    scores = cosine_similarity(vectorizer.transform([question]), matrix)[0]
    best = scores.argsort()[::-1][:TOP_K]
    return [chunks[i] for i in best if scores[i] > 0]


# Step 4: ask Claude to answer only from those chunks
SYSTEM = (
    "Answer the question using only the context from the user's PDF. "
    "After the answer, list the page numbers you used, like (pages 3, 5). "
    "If the context does not contain the answer, say you don't know."
)


def answer(client, question, hits):
    context = "\n\n".join(f"[page {h['page']}]\n{h['text']}" for h in hits)
    response = client.messages.create(
        model="claude-sonnet-5-5",
        max_tokens=1024,
        system=SYSTEM,
        messages=[{"role": "user",
                   "content": f"Context:\n{context}\n\nQuestion: {question}"}],
    )
    if response.stop_reason == "refusal":
        return "The model declined to answer this one."
    return "".join(b.text for b in response.content if b.type == "text")


def main(path):
    chunks = make_chunks(load_pdf(path))
    if not chunks:
        sys.exit("No text found. Is this a scanned PDF? Run OCR first.")
    vectorizer, matrix = build_index(chunks)
    client = anthropic.Anthropic()   # reads ANTHROPIC_API_KEY
    print(f"Loaded {len(chunks)} chunks. Ask a question, or type quit.")
    while (question := input("\nYou: ").strip()).lower() != "quit":
        hits = retrieve(question, vectorizer, matrix, chunks)
        if not hits:
            print("Bot: I couldn't find anything about that in the PDF.")
            continue
        print("Bot:", answer(client, question, hits))


if __name__ == "__main__":
    main(sys.argv[1])

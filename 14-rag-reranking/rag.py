"""RAG From Scratch, lesson 5: reranking.

Search is fast but rough: the right chunk can land at number eight. So search wide (20 chunks),
then let a model read the question and each chunk together, score them, and keep the best 3.

ollama pull qwen3:4b-instruct
ollama pull embeddinggemma
pip install -r requirements.txt
python rag.py shop_handbook.md
"""
import math
import re
import sys
from collections import Counter

import numpy as np
import ollama

CHAT_MODEL = "qwen3:4b-instruct"
EMBED_MODEL = "embeddinggemma"
MAX_CHARS = 600    # the most text in one chunk
TOP_K = 3          # chunks sent to the model per question
RRF_K = 60         # how gently ranks are merged (60 is the usual choice)
CANDIDATES = 20    # chunks the search hands to the reranker (new)


# Lesson 3: chunks that follow the document's sections and sentences
def sections(text):
    title, out = "", []
    for block in re.split(r"\n\s*\n", text):
        block = block.strip()
        if block.startswith("#"):
            title = block.lstrip("#").strip()
        elif block:
            out.append((title, block))
    return out


def make_chunks(text):
    chunks = []
    for title, paragraph in sections(text):
        current = ""
        for sentence in re.split(r"(?<=[.!?])\s+", paragraph):
            if current and len(current) + len(sentence) > MAX_CHARS:
                chunks.append({"section": title, "text": current})
                current = ""
            current = (current + " " + sentence).strip()
        if current:
            chunks.append({"section": title, "text": current})
    return chunks


def chunk_for_search(chunk):
    return f"{chunk['section']}: {chunk['text']}" if chunk["section"] else chunk["text"]


# Lesson 2: embedding search, which compares meaning
def embed(texts):
    vectors = np.array(ollama.embed(model=EMBED_MODEL, input=texts).embeddings)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def embedding_search(question, index, chunks):
    query = embed([f"task: search result | query: {question}"])[0]
    return list((index @ query).argsort()[::-1])


# New: keyword search with BM25. Codes like rx-250 stay one exact word
def tokens(text):
    return re.findall(r"[a-z]+-\d+|[a-z0-9]+", text.lower())


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        self.docs = [Counter(tokens(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lengths) / len(self.docs)
        n = len(self.docs)
        df = Counter(word for d in self.docs for word in d)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.k1, self.b = k1, b

    def scores(self, question):
        out = []
        for doc, length in zip(self.docs, self.lengths):
            score = 0.0
            for w in tokens(question):
                tf = doc.get(w, 0)                     # how often the word is in this chunk
                norm = tf + self.k1 * (1 - self.b + self.b * length / self.avg)
                score += self.idf.get(w, 0) * tf * (self.k1 + 1) / norm
            out.append(score)
        return out


def keyword_search(question, bm25):
    scores = bm25.scores(question)
    return sorted(range(len(scores)), key=lambda i: -scores[i])


# New: merge both rankings with reciprocal rank fusion
def hybrid_search(question, index, bm25, chunks, n=TOP_K):
    fused = Counter()
    for ranking in (embedding_search(question, index, chunks), keyword_search(question, bm25)):
        for rank, i in enumerate(ranking):
            fused[i] += 1 / (RRF_K + rank + 1)
    return [i for i, _ in fused.most_common(n)]


# New: the reranker. A model reads the question and one chunk together, and scores the fit
JUDGE = (
    "You rate how well a passage from a shop's handbook answers a customer's question. "
    "Reply with only a whole number from 0 (no help) to 10 (answers it fully)."
)


def judge(question, passage):
    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "system", "content": JUDGE},
                  {"role": "user", "content": f"Question: {question}\n\nPassage: {passage}"}],
        options={"temperature": 0},
    )
    digits = re.findall(r"\d+", response.message.content)
    return min(10, int(digits[0])) if digits else 0


def rerank(question, candidates, chunks, score=judge):
    scored = [(score(question, chunk_for_search(chunks[i])), -pos, i) for pos, i in enumerate(candidates)]
    scored.sort(reverse=True)                  # best score first; ties keep the search's order
    return [i for _, _, i in scored[:TOP_K]]


def search(question, index, bm25, chunks):
    wide = hybrid_search(question, index, bm25, chunks, n=CANDIDATES)   # fast and rough: 20
    return rerank(question, wide, chunks)                              # slow and careful: best 3


def build(text):
    chunks = make_chunks(text)
    texts = [chunk_for_search(c) for c in chunks]
    return chunks, embed([f"title: none | text: {t}" for t in texts]), BM25(texts)


SYSTEM = (
    "Answer the customer's question using only the context from the shop's handbook. "
    "Keep it to one or two sentences and name the section you used, like (Returns). "
    "If the context does not contain the answer, reply only: I don't know, it isn't in the handbook."
)


def answer(question, hits):
    context = "\n\n".join(f"[{h['section']}]\n{h['text']}" for h in hits)
    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}],
        options={"temperature": 0},
    )
    return response.message.content.strip()


def main(path):
    chunks, index, bm25 = build(open(path, encoding="utf-8").read())
    print(f"Loaded {len(chunks)} chunks. Ask a question, or type quit.")
    while (question := input("\nYou: ").strip()).lower() != "quit":
        if question:
            hits = [chunks[i] for i in search(question, index, bm25, chunks)]
            print("Found in:", ", ".join(h["section"] for h in hits))
            print("Bot:", answer(question, hits))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python rag.py shop_handbook.md")
    main(sys.argv[1])

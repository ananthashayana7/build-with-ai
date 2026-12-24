"""RAG From Scratch, lesson 7: keep the index fresh.

Embedding every document each time the bot starts is slow, so we save the index to disk.
But a saved index goes stale the moment someone edits a document. The fix: store a
fingerprint (a SHA-256 hash) of every file, and on each start re-embed only the files
whose fingerprint changed. New files get added, deleted files get dropped.

ollama pull qwen3:4b-instruct
ollama pull embeddinggemma
pip install -r requirements.txt
python rag.py docs
"""
import hashlib
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import ollama

CHAT_MODEL = "qwen3:4b-instruct"
EMBED_MODEL = "embeddinggemma"
MAX_CHARS = 600    # the most text in one chunk
TOP_K = 3          # chunks sent to the model per question
RRF_K = 60         # how gently ranks are merged (60 is the usual choice)
CANDIDATES = 20    # chunks the search hands to the reranker
MIN_SCORE = 5      # the best chunk must score at least this, or we don't answer (new)
HANDOFF = "I'm not sure, and I don't want to guess. I've passed your question to our support team."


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
    return [(i, s) for s, _, i in scored[:TOP_K]]


def search(question, index, bm25, chunks, score=judge):
    wide = hybrid_search(question, index, bm25, chunks, n=CANDIDATES)   # fast and rough: 20
    return rerank(question, wide, chunks, score)                       # slow and careful: best 3


# New: a saved index that knows which version of each file it was built from
STORE = "index.json"


def fingerprint(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def refresh(folder, store_path=STORE):
    store_path = Path(store_path)
    old = json.loads(store_path.read_text()) if store_path.exists() else {}
    if old.get("model") != EMBED_MODEL:      # a new embedding model means every vector is out of date
        old = {}
    files, report = {}, {"kept": [], "embedded": [], "removed": []}
    for path in sorted(Path(folder).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        saved = old.get("files", {}).get(path.name)
        if saved and saved["hash"] == fingerprint(text):
            files[path.name] = saved                         # unchanged: reuse its vectors
            report["kept"].append(path.name)
            continue
        chunks = [dict(c, file=path.name) for c in make_chunks(text)]
        vectors = embed([f"title: none | text: {chunk_for_search(c)}" for c in chunks])
        files[path.name] = {"hash": fingerprint(text), "chunks": chunks, "vectors": vectors.tolist()}
        report["embedded"].append(path.name)
    report["removed"] = sorted(set(old.get("files", {})) - set(files))   # deleted files drop out
    store_path.write_text(json.dumps({"model": EMBED_MODEL, "files": files}))
    chunks = [c for f in files.values() for c in f["chunks"]]
    index = np.array([v for f in files.values() for v in f["vectors"]])
    return chunks, index, BM25([chunk_for_search(c) for c in chunks]), report


# New: the model must answer with a quote from the handbook, or say it doesn't know
SYSTEM = (
    "You answer customers using only the handbook context. Reply in JSON with two keys: "
    '"answer" (one or two friendly sentences) and "quote" (one sentence copied word for word '
    'from the context that supports the answer). If the context does not answer the question, '
    'reply {"answer": "I don\'t know", "quote": ""}.'
)


def ollama_answer(question, context):
    response = ollama.chat(
        model=CHAT_MODEL,
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}],
        options={"temperature": 0}, format="json",
    )
    return json.loads(response.message.content)


def squash(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def grounded_answer(question, hits, chunks, write=ollama_answer):
    # Guard 1: nothing relevant found? Don't even ask the model.
    if not hits or hits[0][1] < MIN_SCORE:
        return HANDOFF, "no relevant chunk"
    found = [chunks[i] for i, _ in hits]
    context = "\n\n".join(f"[{c['section']}]\n{c['text']}" for c in found)
    reply = write(question, context)
    answer, quote = reply.get("answer", "").strip(), reply.get("quote", "").strip()
    # Guard 2: the model said it doesn't know, or gave no quote
    if not quote or answer.lower().startswith("i don't know"):
        return HANDOFF, "model didn't know"
    # Guard 3: the quote must really be in the chunks we gave it
    if not any(squash(quote) in squash(c["text"]) for c in found):
        return HANDOFF, "quote not in the handbook"
    section = next(c["section"] for c in found if squash(quote) in squash(c["text"]))
    return f'{answer} ("{quote}", {section})', "grounded"


def main(folder):
    chunks, index, bm25, report = refresh(folder)
    print(f"Index: {len(report['kept'])} files unchanged, {len(report['embedded'])} re-embedded, "
          f"{len(report['removed'])} removed. {len(chunks)} chunks. Ask a question, or type quit.")
    while (question := input("\nYou: ").strip()).lower() != "quit":
        if question:
            hits = search(question, index, bm25, chunks)
            text, why = grounded_answer(question, hits, chunks)
            print(f"Bot ({why}):", text)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python rag.py docs")
    main(sys.argv[1])

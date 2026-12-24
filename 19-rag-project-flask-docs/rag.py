"""Chat with the Flask docs: a local RAG app in Python that stays fresh and doesn't make things up.

Everything from the RAG From Scratch course in one file:
  1. chunk real docs by section and paragraph       4. a relevance gate: no good chunk, no answer
  2. embeddings (WordLlama, on CPU) + BM25 keywords  5. answers must quote the docs, checked in code
  3. merge both rankings (reciprocal rank fusion)    6. a saved index that re-embeds only changed pages

pip install -r requirements.txt
ollama pull qwen3:4b-instruct
python get_docs.py 3.1.0 docs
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

CHAT_MODEL = "qwen3:4b-instruct"
EMBED_MODEL = "wordllama-l2-supercat-256"
MAX_CHARS = 800    # the most text in one chunk
TOP_K = 4          # chunks sent to the model
RRF_K = 60         # how gently the two rankings are merged
MIN_SIM = 0.40     # the best chunk must be this similar to the question, or no answer (python demo.py tune)
STORE = "index.json"
HANDOFF = "I couldn't find that in the Flask docs, so I won't guess."


# 1. Chunking: follow the docs' own sections, then paragraphs
def clean(text):
    text = re.sub(r":\w+:`([^`<]*?)\s*<[^>]*>`", r"\1", text)      # :ref:`Text <target>` -> Text
    text = re.sub(r":\w+:`~?([^`]*)`", r"\1", text)                  # :func:`url_for` -> url_for
    text = re.sub(r"``([^`]*)``", r"\1", text)                       # ``code`` -> code
    text = re.sub(r"^\.\. _[^:]+:\s*$", "", text, flags=re.M)        # .. _anchor:
    return text


def is_rule(line):                      # a line of ===== or ----- under a heading
    return re.fullmatch(r"([=\-~^*#\"])\1{2,}", line.strip()) is not None


def sections(text):
    lines, title, body, out = clean(text).splitlines(), "", [], []
    for i, line in enumerate(lines):
        under = lines[i + 1] if i + 1 < len(lines) else ""
        if line.strip() and is_rule(under) and len(under.strip()) >= len(line.strip()):
            if body:                                 # a new heading: close the last section
                out.append((title, "\n".join(body).strip()))
            title, body = line.strip(), []
        elif not is_rule(line):
            body.append(line)
    if body:
        out.append((title, "\n".join(body).strip()))
    return [(t, b) for t, b in out if b]


def make_chunks(text, page):
    chunks = []
    for title, body in sections(text):
        current = ""
        for para in re.split(r"\n\s*\n", body):
            para = para.rstrip()
            if current and len(current) + len(para) > MAX_CHARS:
                chunks.append({"page": page, "section": title, "text": current})
                current = ""
            current = (current + "\n\n" + para).strip("\n")
        if current.strip():
            chunks.append({"page": page, "section": title, "text": current})
    return chunks


def chunk_for_search(c):
    return f"{c['section']}: {c['text']}"


# 2. Embeddings: WordLlama is a 16 MB model that runs on any CPU
_model = None


def embed(texts):
    global _model
    if _model is None:
        from wordllama import WordLlama
        _model = WordLlama.load()
    return _model.embed(texts, norm=True)


def tokens(text):
    return re.findall(r"[a-z_][a-z0-9_]*(?:\.[a-z_][a-z0-9_]*)*|\d+", text.lower())


class BM25:
    def __init__(self, texts, k1=1.5, b=0.75):
        self.docs = [Counter(tokens(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.avg = sum(self.lengths) / len(self.docs)
        n, df = len(self.docs), Counter(w for d in self.docs for w in d)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}
        self.k1, self.b = k1, b

    def scores(self, question):
        out = []
        for doc, length in zip(self.docs, self.lengths):
            norm = self.k1 * (1 - self.b + self.b * length / self.avg)
            out.append(sum(self.idf.get(w, 0) * doc[w] * (self.k1 + 1) / (doc[w] + norm)
                           for w in tokens(question) if w in doc))
        return out


# 3. Hybrid search: merge the meaning ranking and the keyword ranking
def search(question, index, bm25, n=TOP_K):
    sims = index @ embed([question])[0]
    keyword = bm25.scores(question)
    fused = Counter()
    for ranking in (np.argsort(-sims), sorted(range(len(keyword)), key=lambda i: -keyword[i])):
        for rank, i in enumerate(ranking[:50]):
            fused[int(i)] += 1 / (RRF_K + rank + 1)
    return [(i, float(sims[i])) for i, _ in fused.most_common(n)]


# 4 and 5. Grounded answers: a relevance gate, a quote, and a quote check
SYSTEM = (
    "You answer questions about Flask using only the documentation context. Reply in JSON with two keys: "
    '"answer" (one to three sentences) and "quote" (one sentence copied word for word from the context '
    'that supports the answer). If the context does not answer the question, reply '
    '{"answer": "I don\'t know", "quote": ""}.'
)


def ollama_answer(question, context):
    import ollama
    reply = ollama.chat(model=CHAT_MODEL, format="json", options={"temperature": 0},
                        messages=[{"role": "system", "content": SYSTEM},
                                  {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"}])
    return json.loads(reply.message.content)


def squash(text):
    return " ".join(re.findall(r"[a-z0-9_]+", text.lower()))


def grounded_answer(question, hits, chunks, write=ollama_answer):
    if not hits or max(sim for _, sim in hits) < MIN_SIM:            # guard 1: nothing relevant
        return HANDOFF, "no relevant chunk", None
    found = [chunks[i] for i, _ in hits]
    context = "\n\n".join(f"[{c['page']} / {c['section']}]\n{c['text']}" for c in found)
    reply = write(question, context)
    answer, quote = reply.get("answer", "").strip(), reply.get("quote", "").strip()
    if not quote or answer.lower().startswith("i don't know"):         # guard 2: no quote
        return HANDOFF, "model didn't know", None
    source = next((c for c in found if squash(quote) in squash(c["text"])), None)
    if source is None:                                                 # guard 3: quote not in the docs
        return HANDOFF, "quote not in the docs", None
    return answer, "grounded", source


# 6. A saved index that re-embeds only the pages that changed
def fingerprint(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def refresh(folder, store_path=STORE):
    store_path = Path(store_path)
    old = json.loads(store_path.read_text()) if store_path.exists() else {}
    if old.get("model") != EMBED_MODEL:
        old = {}
    pages, report = {}, {"kept": [], "embedded": [], "removed": []}
    for path in sorted(Path(folder).glob("*.rst")):
        text = path.read_text(encoding="utf-8")
        saved = old.get("pages", {}).get(path.name)
        if saved and saved["hash"] == fingerprint(text):
            pages[path.name] = saved
            report["kept"].append(path.name)
            continue
        chunks = make_chunks(text, path.name)
        vectors = embed([chunk_for_search(c) for c in chunks]) if chunks else np.zeros((0, 256))
        pages[path.name] = {"hash": fingerprint(text), "chunks": chunks, "vectors": vectors.tolist()}
        report["embedded"].append(path.name)
    report["removed"] = sorted(set(old.get("pages", {})) - set(pages))
    store_path.write_text(json.dumps({"model": EMBED_MODEL, "pages": pages}))
    chunks = [c for p in pages.values() for c in p["chunks"]]
    index = np.array([v for p in pages.values() for v in p["vectors"]])
    return chunks, index, BM25([chunk_for_search(c) for c in chunks]), report


def main(folder):
    chunks, index, bm25, report = refresh(folder)
    print(f"{len(chunks)} chunks from {len(report['kept']) + len(report['embedded'])} pages "
          f"({len(report['embedded'])} embedded, {len(report['kept'])} reused). Ask about Flask, or type quit.")
    while (question := input("\nYou: ").strip()).lower() != "quit":
        if question:
            answer, why, source = grounded_answer(question, search(question, index, bm25), chunks)
            print(f"Bot: {answer}")
            print(f"     ({why}" + (f": {source['page']} / {source['section']})" if source else ")"))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Usage: python rag.py docs")
    main(sys.argv[1])

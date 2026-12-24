"""The runs shown in the video, on the real Flask docs. No Ollama needed: stand_in_models.py
plays the chat model; search, embeddings, guards, index and evals are all real.

python demo.py chunks   # fixed-size chunks vs section chunks
python demo.py guards   # the three guards
python demo.py fresh    # Flask 3.1.0 docs, then update to 3.1.1
python demo.py search   # where the right chunk ranks: embeddings, keywords, hybrid
python demo.py tune     # the evals at five settings of MIN_SIM
python demo.py similar  # cosine similarity between a question and three sentences
python demo.py context  # what the model is handed for one question
"""
import re
import sys
from pathlib import Path

import numpy as np

import evals
import rag
from get_docs import get_docs
from stand_in_models import quoting_model, sloppy_model


def ask(question, index, bm25, chunks, model=quoting_model):
    hits = rag.search(question, index, bm25)
    answer, why, source = rag.grounded_answer(question, hits, chunks, write=model)
    print(f"\nYou: {question}")
    print(f"Bot: {answer}")
    print(f"     [{why}, best match {max(s for _, s in hits):.2f}" + (f", {source['page']} / {source['section']}]" if source else "]"))


def chunks_demo():
    page = Path("docs/deploying__gunicorn.rst").read_text(encoding="utf-8")
    fixed = [page[i:i + 500] for i in range(0, len(page), 500)]
    cut = next(k for k, c in enumerate(fixed) if c.rstrip().endswith("from hello impor"))
    print(f"Fixed 500-character chunks: {len(fixed)} for this page")
    print(f"  chunk {cut} ends:    ...{fixed[cut][-48:]!r}")
    print(f"  chunk {cut + 1} starts:  {fixed[cut + 1][:40]!r}...")
    section = next(c for c in rag.make_chunks(page, "deploying__gunicorn.rst") if "gunicorn -w 4 'hello:app'" in c["text"])
    print(f"Section chunks: {len(rag.make_chunks(page, 'x'))} for this page")
    print(f"  the '{section['section']}' chunk keeps the whole command: gunicorn -w 4 'hello:app'")


def guards_demo():
    chunks, index, bm25, _ = rag.refresh("docs")
    ask("How do I return JSON from a view?", index, bm25, chunks)
    ask("How do I add rate limiting?", index, bm25, chunks)
    ask("Does Flask have a built-in admin panel?", index, bm25, chunks, model=sloppy_model)


def what_it_reads(question, index, bm25, chunks):
    """The sentence about key order in the chunk that search hands the model."""
    hits = rag.search(question, index, bm25)
    chunk = next(chunks[i] for i, _ in hits if "SECRET_KEY_FALLBACKS" in chunks[i]["text"])
    text = " ".join(chunk["text"].split("SECRET_KEY_FALLBACKS", 1)[1].split())
    said = [s for s in re.split(r"(?<=[.!?])\s+", text) if "first" in s or "order" in s.lower()]
    print(f"\nYou: {question}")
    print(f"Search hands the model ({chunk['page']}, match {max(s for _, s in hits):.2f}):")
    for sentence in said[:2]:
        print(f'  "{sentence}"')


def fresh_demo():
    question = "In what order should I list SECRET_KEY_FALLBACKS?"
    Path(rag.STORE).unlink(missing_ok=True)              # start from an empty index
    get_docs("3.1.0", "docs")
    chunks, index, bm25, report = rag.refresh("docs")
    print(f"Index: {len(report['embedded'])} pages embedded, {len(report['kept'])} reused")
    what_it_reads(question, index, bm25, chunks)
    get_docs("3.1.1", "docs")
    chunks, index, bm25, report = rag.refresh("docs")
    print(f"Index: {len(report['embedded'])} pages re-embedded {report['embedded']}, {len(report['kept'])} reused")
    what_it_reads(question, index, bm25, chunks)


def search_demo():
    chunks, index, bm25, _ = rag.refresh("docs")
    print(f"{'question':<44} {'embeddings':>10} {'keywords':>9} {'hybrid':>7}")
    for question, must in [("How should I order SECRET_KEY_FALLBACKS?", "SECRET_KEY_FALLBACKS"),
                           ("What does send_from_directory do?", "send_from_directory"),
                           ("How do I run Flask with gunicorn?", "gunicorn -w")]:
        sims, words = index @ rag.embed([question])[0], bm25.scores(question)
        rankings = [list(np.argsort(-sims)), sorted(range(len(words)), key=lambda i: -words[i]),
                    [i for i, _ in rag.search(question, index, bm25, n=len(chunks))]]
        ranks = [min(r.index(i) for i, c in enumerate(chunks) if must in c["text"]) + 1 for r in rankings]
        print(f"{question:<44} {'#' + str(ranks[0]):>10} {'#' + str(ranks[1]):>9} {'#' + str(ranks[2]):>7}")


def similar_demo():
    """Two sentences from the Flask docs (shortened) and one from the config page."""
    question = "How do I return JSON from a view?"
    texts = ["If you want to return another JSON type, use the flask.json.jsonify function.",
             "To return a JSON object from your API view, you can directly return a dict from the view.",
             "SECRET_KEY: A secret key that will be used for securely signing the session cookie."]
    sims = rag.embed(texts) @ rag.embed([question])[0]
    print(f"Q: {question}")
    for sim, t in sorted(zip(sims, texts), reverse=True):
        print(f"  {sim:.2f}  {t}")


def context_demo():
    chunks, index, bm25, _ = rag.refresh("docs")
    question = "How do I return JSON from a view?"
    print(f"Q: {question}   (top {rag.TOP_K} chunks, first line of each)")
    for i, sim in rag.search(question, index, bm25):
        first = " ".join(chunks[i]["text"].split())[:64]
        print(f"  {sim:.2f}  [{chunks[i]['page']} / {chunks[i]['section']}]")
        print(f"        {first}...")


def tune_demo():
    chunks, index, bm25, _ = rag.refresh("docs")
    print("MIN_SIM   answers it should give   right hand-offs")
    for min_sim in (0.35, 0.40, 0.45, 0.50, 0.55):
        rag.MIN_SIM = min_sim
        s = evals.run_evals(chunks, index, bm25, show=False)
        print(f"  {min_sim:.2f}           {s['answered']:>2}/16                {s['handed_off']}/4")


if __name__ == "__main__":
    {"chunks": chunks_demo, "guards": guards_demo, "fresh": fresh_demo,
     "search": search_demo, "tune": tune_demo, "similar": similar_demo, "context": context_demo}[sys.argv[1]]()

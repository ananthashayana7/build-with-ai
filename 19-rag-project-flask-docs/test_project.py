"""Checks the whole project on the real Flask docs (needs internet once, for pip download).
No Ollama needed: stand_in_models.py plays the chat model.

python test_project.py
"""
from pathlib import Path

import evals
import rag
from get_docs import get_docs
from stand_in_models import quoting_model, sloppy_model

STORE = "test_index.json"
Path(STORE).unlink(missing_ok=True)
get_docs("3.1.0", "docs")
chunks, index, bm25, report = rag.refresh("docs", STORE)
assert len(report["embedded"]) == 72 and len(chunks) > 700

# Guards: a real answer, an off-topic question, and a made-up quote
answer, why, source = rag.grounded_answer("How do I return JSON from a view?",
                                          rag.search("How do I return JSON from a view?", index, bm25), chunks, quoting_model)
assert why == "grounded" and "jsonify" in answer
assert rag.grounded_answer("How do I add rate limiting?", rag.search("How do I add rate limiting?", index, bm25),
                           chunks, quoting_model)[1] == "no relevant chunk"
q = "Does Flask have a built-in admin panel?"
assert rag.grounded_answer(q, rag.search(q, index, bm25), chunks, sloppy_model)[1] == "quote not in the docs"

# Evals
scores = evals.run_evals(chunks, index, bm25, show=False)
print("evals:", scores)

# Fresh index: Flask 3.1.1 changed 5 pages
get_docs("3.1.1", "docs")
chunks, index, bm25, report = rag.refresh("docs", STORE)
assert "config.rst" in report["embedded"] and len(report["kept"]) > 60
text = " ".join(rag.squash(c["text"]) for c in chunks)
assert "order oldest to newest" in text and "unsigning most recent first" not in text
Path(STORE).unlink()
print(f"PASS: {len(report['embedded'])} of 72 pages re-embedded after the update; guards and evals ran on the real docs.")

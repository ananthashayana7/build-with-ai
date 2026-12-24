"""The saved index stays fresh: unchanged files are reused, edited files are re-embedded,
deleted files drop out. No Ollama needed: a stand-in embedder plays the embedding model,
and it counts how many chunks it had to embed.

python test_fresh.py
"""
import shutil
import tempfile
from pathlib import Path

import rag
import stand_in_embed

embedded = []


def counting_embed(texts):
    embedded.extend(t for t in texts if t.startswith("title:"))   # documents, not questions
    return stand_in_embed.embed(texts)


rag.embed = counting_embed
work = Path(tempfile.mkdtemp())
docs, store = work / "docs", work / "index.json"
shutil.copytree("docs", docs)
QUESTION = "How many days do I have to return a jacket?"


def start(label):
    embedded.clear()
    chunks, index, bm25, report = rag.refresh(docs, store)
    best = chunks[rag.hybrid_search(QUESTION, index, bm25, chunks, n=1)[0]]["text"]
    days = "30 days" if "30 days" in best else "14 days" if "14 days" in best else "?"
    what = [f"re-embedded {f}" for f in report["embedded"]] if len(report["embedded"]) == 1 else []
    what += [f"removed {f}" for f in report["removed"]]
    print(f"{label:<24} embedded {len(embedded):>2} chunks   bot: {days}   {', '.join(what)}".rstrip())
    return len(embedded), report, days


first, _, d1 = start("First start")
second, _, d2 = start("Second start, no edits")
returns = docs / "returns.md"
returns.write_text(returns.read_text().replace("within 30 days", "within 14 days"))
third, r3, d3 = start("After the returns edit")
(docs / "payments.md").unlink()
fourth, r4, _ = start("After deleting payments")

assert first > 10 and second == 0
assert r3["embedded"] == ["returns.md"] and third < first and (d1, d2, d3) == ("30 days", "30 days", "14 days")
assert r4["removed"] == ["payments.md"] and fourth == 0
shutil.rmtree(work)
print(f"\nPASS: the edit reached the bot after re-embedding {third} of {first} chunks.")

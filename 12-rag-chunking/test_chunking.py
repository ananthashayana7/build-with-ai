"""Lesson 2's chunks vs lesson 3's chunks, on one customer question. No Ollama needed:
the search is real, with a stand-in for the embedding model (see stand_in_embed.py).

python test_chunking.py
"""
import numpy as np

import rag
import stand_in_embed

rag.embed = stand_in_embed.embed
QUESTION = "Can I return my headphones 20 days after delivery?"
text = open("shop_handbook.md", encoding="utf-8").read()


def show(name, chunks):
    hits = rag.retrieve(QUESTION, rag.build_index(chunks), chunks)
    print(f"== {name}: {len(chunks)} chunks ==")
    for rank, h in enumerate(hits, 1):
        body = " ".join(h["text"].split())
        has = [k for k in ("headphones", "30 days", "7 days") if k in body]
        print(f"{rank}. {h['score']:.2f}  [{h['section'] or 'no section'}]  has: {', '.join(has) or '-'}")
    whole = any("headphones" in h["text"] and "within 7 days" in h["text"] for h in hits)
    print("One chunk has the whole headphones rule:", "YES" if whole else "NO")
    return whole


print("Q:", QUESTION, "\n")
before = show("lesson 2: a cut every 500 characters", rag.fixed_chunks(text))
print()
after = show("lesson 3: sections, whole sentences, titles", rag.make_chunks(text))
assert not before and after
print("\nPASS: the 7-day rule now stays in one chunk with the word headphones.")

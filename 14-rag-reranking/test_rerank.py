"""Search alone vs search + reranking, on one customer question. No Ollama needed: the search
is real (with a stand-in for the embedding model), and a pretend model plays the reranker.

python test_rerank.py
"""
import re

import rag
import stand_in_embed

rag.embed = stand_in_embed.embed
chunks, index, bm25 = rag.build(open("shop_handbook.md", encoding="utf-8").read())
QUESTION = "My headphones arrived broken, what now?"
RIGHT = "send a photo within 48 hours"

# The pretend reranker: like a real model, it knows that some different words mean the same thing.
SAME = {"broken": "damaged", "faulty": "damaged", "arrived": "arrive", "arrives": "arrive", "now": "do"}


def meaning(text):
    words = re.findall(r"[a-z]+", text.lower())
    return {SAME.get(w, w) for w in words if len(w) > 3 or w in ("do",)}


def pretend_judge(question, passage):
    q, p = meaning(question), meaning(passage)
    score = 2 * len(q & p)
    if "damaged" in q & p and "arrive" in q & p:
        score += 6                               # the passage is about exactly this situation
    return min(10, score)


def show(name, picked):
    print(f"== {name} ==")
    for rank, i in enumerate(picked, 1):
        text = " ".join(chunks[i]["text"].split())
        print(f"{rank}. [{chunks[i]['section']}] {text[:58]}")
    found = any(RIGHT in chunks[i]["text"] for i in picked)
    print("Right answer in the top 3:", "YES" if found else "NO", "\n")
    return found


print("Q:", QUESTION, "\n")
wide = rag.hybrid_search(QUESTION, index, bm25, chunks, n=rag.CANDIDATES)
where = next(r for r, i in enumerate(wide, 1) if RIGHT in chunks[i]["text"])
before = show("search only: top 3", wide[:rag.TOP_K])
print(f"(the right chunk is at #{where} of {len(wide)})\n")
after = show(f"search {len(wide)}, then rerank to 3", rag.rerank(QUESTION, wide, chunks, score=pretend_judge))
assert not before and after
print("PASS: reranking lifted the right chunk from #%d into the top 3." % where)

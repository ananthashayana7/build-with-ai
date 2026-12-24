"""Embedding search vs keyword search vs hybrid, on two customer questions. No Ollama needed:
the searches are real, with a stand-in for the embedding model (see stand_in_embed.py).

python test_hybrid.py
"""
import rag
import stand_in_embed

rag.embed = stand_in_embed.embed
chunks, index, bm25 = rag.build(open("shop_handbook.md", encoding="utf-8").read())


def first(ranking):
    return chunks[ranking[0]]["text"].split(":")[0][:28]


def check(question, must):
    print("Q:", question)
    results = {"embeddings": rag.embedding_search(question, index, chunks),
               "keywords": rag.keyword_search(question, bm25),
               "hybrid": rag.hybrid_search(question, index, bm25, chunks)}
    ok = {}
    for name, ranking in results.items():
        rank = next(r for r, i in enumerate(ranking, 1) if must in chunks[i]["text"])
        ok[name] = rank == 1
        print(f"  {name:<11} right chunk at #{rank:<3} top result: {first(ranking)}")
    print()
    return ok


code = check("How long is the warranty on my RX-250?", "RX-250")
plain = check("How long do refunds take after I send something back?", "5 to 7 business days")
assert not code["embeddings"] and code["keywords"] and code["hybrid"] and plain["hybrid"]
print("PASS: hybrid search puts the exact product first, and still answers plain questions.")

"""The three guards on two questions, with a careful model and a sloppy one. No Ollama needed:
search, guards and quote check are real; a stand-in embedder and pretend models do the AI parts.

python test_grounded.py
"""
import re

import rag
import stand_in_embed

rag.embed = stand_in_embed.embed
chunks, index, bm25 = rag.build(open("shop_handbook.md", encoding="utf-8").read())
STOP = {"what", "when", "where", "how", "long", "does", "do", "the", "and", "can", "you", "if", "it", "my", "for"}


def pretend_judge(question, passage):
    """Plays the reranker: 2 points for each meaningful question word the passage contains."""
    q = {w for w in re.findall(r"[a-z]+", question.lower()) if len(w) > 2 and w not in STOP}
    p = set(re.findall(r"[a-z]+", passage.lower()))
    return min(10, 2 * len(q & p))


def careful(question, context):
    """Plays a model that copies its quote from the context."""
    quote = next(s for s in re.split(r"(?<=[.!?])\s+", context) if "UPI refunds" in s)
    return {"answer": "UPI refunds take 5 to 7 business days after we check the item.", "quote": quote}


def sloppy(question, context):
    """Plays a model that sounds sure and makes things up."""
    return {"answer": "UPI refunds are instant, within 24 hours!", "quote": "UPI refunds are instant and arrive within 24 hours."}


def ask(question, writer):
    hits = rag.search(question, index, bm25, chunks, score=pretend_judge)
    text, why = rag.grounded_answer(question, hits, chunks, write=writer)
    print(f"  best score {hits[0][1]}/10, {writer.__name__} model -> {why}")
    print(f"  Bot: {text[:96]}")
    return why


print("Q: Do you price match if I find it cheaper somewhere else?")
a = ask("Do you price match if I find it cheaper somewhere else?", sloppy)
print("\nQ: How long do UPI refunds take?")
b = ask("How long do UPI refunds take?", sloppy)
c = ask("How long do UPI refunds take?", careful)
assert (a, b, c) == ("no relevant chunk", "quote not in the handbook", "grounded")
print("\nPASS: made-up answers never reach the customer; the real one comes with its quote.")

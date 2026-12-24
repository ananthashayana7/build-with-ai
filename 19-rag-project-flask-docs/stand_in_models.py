"""Two stand-ins for the chat model, so every step runs without Ollama.

quoting_model answers by copying the context sentence that is most similar to the question
(real WordLlama embeddings). It can't make anything up, so it shows the happy path.
sloppy_model plays a model that sounds sure and invents things, to show the guards working.
With Ollama installed, rag.ollama_answer (qwen3) writes the answers instead.
"""
import re

import numpy as np

import rag


CODE = re.compile(r"^\s*(\$|>>>|@|def |class |from |import |return |if |for |\.\. |[\w.]+\s*=|[\w.]+\()")


def sentences(context):
    out = []
    for block in re.split(r"\n\s*\n", context):
        if block.startswith("[") or CODE.match(block) or len(block) < 30:
            continue                                     # skip source labels and code
        out += [s.strip() for s in re.split(r"(?<=[.!?])\s+", " ".join(block.split())) if len(s) > 25]
    return out


def quoting_model(question, context):
    options = sentences(context)
    if not options:
        return {"answer": "I don't know", "quote": ""}
    best = options[int(np.argmax(rag.embed(options) @ rag.embed([question])[0]))]
    return {"answer": best, "quote": best}


def sloppy_model(question, context):
    return {"answer": "Yes! Flask has a built-in admin panel. Turn it on with app.config['ADMIN'] = True.",
            "quote": "Flask includes an admin panel that you enable with the ADMIN setting."}

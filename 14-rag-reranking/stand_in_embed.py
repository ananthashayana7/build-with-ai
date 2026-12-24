"""A stand-in for embeddinggemma, so the tests run on any computer without Ollama.

It matches words (with simple word endings removed), not meaning, so use it for tests only.
Like many embedding models, it barely tells product codes apart: RX-200 and RX-250 both
become "rx". The real lessons use embeddinggemma through Ollama.
"""
import re
import zlib

import numpy as np

STOP = set("a an the and or of to in on for is are be can it its you your we our my i with as at by this that they "
           "if after from how what when do does not no only all any so up".split())


def words(text):
    out = []
    for w in re.findall(r"[a-z]+-?\d+|[a-z0-9]+", text.lower()):
        code = re.match(r"([a-z]+)-?\d+$", w)
        if code:
            w = code.group(1)          # RX-250 -> rx: product codes blur together
        for end in ("ing", "ed", "es", "s"):
            if len(w) > 4 and w.endswith(end):
                w = w[: -len(end)]
                break
        if w not in STOP:
            out.append(w)
    return out


def embed(texts, dim=512):
    vectors = np.zeros((len(texts), dim))
    for row, text in enumerate(texts):
        text = text.split("|", 1)[-1]          # drop the "task: ..." prefix
        for w in words(text):
            vectors[row, zlib.crc32(w.encode()) % dim] += 1
    vectors = np.sqrt(vectors)
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)

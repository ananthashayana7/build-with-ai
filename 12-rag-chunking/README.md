# RAG lesson 3: Chunking done right

**[Watch the lessons on YouTube](https://www.youtube.com/channel/UCVtpwU5DHKvE2DaOlfm414Q)** · [All lessons and code](../README.md)

Part of the free course **RAG From Scratch in Python** on the Build With AI channel.

Ravi's help bot told a customer she could return headphones after 30 days. The handbook says 7 days for electronics, but lesson 2's chunking had cut that sentence in half. This lesson makes chunks follow the document.

| File | What it is |
|---|---|
| `rag.py` | Lesson 2's local RAG, with the new chunking (and lesson 2's `fixed_chunks` to compare) |
| `shop_handbook.md` | The shop's policy handbook that the bot answers from |
| `test_chunking.py` | Lesson 2's chunks vs the new ones on one question, no Ollama needed |
| `stand_in_embed.py` | A word-matching stand-in for the embedding model, for the test only |

## Run it

```bash
ollama pull qwen3:4b-instruct
ollama pull embeddinggemma
pip install -r requirements.txt
python test_chunking.py         # no Ollama needed
python rag.py shop_handbook.md  # ask the handbook questions
```

## The rules

1. Split on the document's sections and paragraphs, not every N characters.
2. Never cut a sentence: pack whole sentences, up to `MAX_CHARS`.
3. Put the section title on every chunk, so it keeps its context.

A PDF works too: get its text first (lesson 2 shows how), and keep the headings on their own lines.

# RAG lesson 4: Hybrid search

Part of the free course **RAG From Scratch in Python** on the Build With AI channel.

A customer asked Ravi's help bot about the warranty on her RX-250 earbuds. The bot said 2 years. The handbook says 1 year, but embedding search ranked the RX-250 fourth, behind the RX-100, RX-400 and RX-300: to an embedding, those codes look almost the same. This lesson adds keyword search (BM25) and merges both.

| File | What it is |
|---|---|
| `rag.py` | Lesson 3's RAG, plus BM25 keyword search and hybrid search (reciprocal rank fusion) |
| `shop_handbook.md` | The shop's policy handbook, now with a product warranty list |
| `test_hybrid.py` | Embeddings vs keywords vs hybrid on two questions, no Ollama needed |
| `stand_in_embed.py` | A word-matching stand-in for the embedding model, for the test only |

## Run it

```bash
ollama pull qwen3:4b-instruct
ollama pull embeddinggemma
pip install -r requirements.txt
python test_hybrid.py           # no Ollama needed
python rag.py shop_handbook.md  # ask the handbook questions
```

## The rules

1. Embeddings for meaning, keywords for exact words like codes, names and numbers.
2. Run both searches, and merge their rankings with reciprocal rank fusion.
3. Keep codes like `RX-250` as one word when you split text into keywords.

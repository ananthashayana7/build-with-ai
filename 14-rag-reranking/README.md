# RAG lesson 5: Reranking

Part of the free course **RAG From Scratch in Python** on the Build With AI channel.

A customer told Ravi's help bot that her headphones arrived broken. The handbook says to send a photo within 48 hours for a full refund, but search ranked that chunk eighth, so the bot sent her to the warranty page instead. This lesson searches wide, then lets a model rerank the results.

| File | What it is |
|---|---|
| `rag.py` | Lesson 4's hybrid search, plus a reranker: search 20 chunks, score each with the model, keep the best 3 |
| `shop_handbook.md` | The shop's policy handbook |
| `test_rerank.py` | Search alone vs search plus reranking on one question, no Ollama needed |
| `stand_in_embed.py` | A word-matching stand-in for the embedding model, for the test only |

## Run it

```bash
ollama pull qwen3:4b-instruct
ollama pull embeddinggemma
pip install -r requirements.txt
python test_rerank.py           # no Ollama needed (a pretend model plays the reranker)
python rag.py shop_handbook.md  # ask the handbook questions
```

## The rules

1. Search is fast but rough. Fetch more than you need, like 20 chunks.
2. Rerank with a model that reads the question and each chunk together.
3. Send only the best few to the answer. Reranking costs one model call per chunk, so keep the list short.

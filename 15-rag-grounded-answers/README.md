# RAG lesson 6: Grounded answers (stop your RAG bot making things up)

Part of the free course **RAG From Scratch in Python** on the Build With AI channel.

A customer asked Ravi's help bot about price matching. The handbook has no price-match policy, but the bot promised one anyway. This lesson adds three guards so a made-up answer never reaches a customer.

| File | What it is |
|---|---|
| `rag.py` | Lesson 5's search and reranker, plus grounded answers: a score gate, a quote from the source, and a check that the quote is real |
| `shop_handbook.md` | The shop's policy handbook |
| `test_grounded.py` | The three guards against a careful model and a sloppy one, no Ollama needed |
| `stand_in_embed.py` | A word-matching stand-in for the embedding model, for the test only |

## Run it

```bash
ollama pull qwen3:4b-instruct
ollama pull embeddinggemma
pip install -r requirements.txt
python test_grounded.py         # no Ollama needed (pretend models play the AI parts)
python rag.py shop_handbook.md  # ask the handbook questions
```

## The rules

1. If the best chunk scores low, don't ask the model at all. Hand the question to a person.
2. Make the model quote the sentence its answer comes from.
3. Check in code that the quote really is in your documents. If it isn't, don't send the answer.

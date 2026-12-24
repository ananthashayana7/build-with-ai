# RAG lesson 7: Keep the index fresh (re-embed only what changed)

Part of the free course **RAG From Scratch in Python** on the Build With AI channel.

The shop cut its return window from 30 days to 14, and the handbook page was updated the same morning. Ravi's help bot kept telling customers "30 days", because it was reading an index saved to disk the week before. This lesson keeps a saved index fresh without embedding everything again on every start.

| File | What it is |
|---|---|
| `rag.py` | Lesson 6's search, reranker and grounded answers, plus a saved index that re-embeds only the files that changed |
| `docs/` | The shop's handbook, one page per topic |
| `test_fresh.py` | Edits and deletes pages and checks what gets re-embedded, no Ollama needed |
| `stand_in_embed.py` | A word-matching stand-in for the embedding model, for the test only |

## Run it

```bash
ollama pull qwen3:4b-instruct
ollama pull embeddinggemma
pip install -r requirements.txt
python test_fresh.py   # no Ollama needed (a stand-in plays the embedding model)
python rag.py docs     # ask the handbook questions; edit a page and start it again
```

## The rules

1. Save each file's chunks and vectors together with a SHA-256 fingerprint of the file.
2. On every start, fingerprint each file again. Same fingerprint: reuse the saved vectors. New fingerprint: re-embed just that file.
3. Drop files that were deleted, and re-embed everything if you switch embedding models.

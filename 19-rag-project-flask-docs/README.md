# Full project: Chat With the Flask Docs (a local RAG app that stays fresh and doesn't lie)

**Video:** [Build a RAG App That Doesn't Lie: Chat With the Flask Docs in Python](https://youtu.be/S2CfmaxMtOU)

The full build from the Build With AI channel, joining the RAG From Scratch lessons into one app, on real documents: Flask's own documentation (BSD-3 licensed), downloaded from PyPI.

| File | What it is |
|---|---|
| `get_docs.py` | Downloads Flask's real docs for one version into `docs/` (72 pages) |
| `rag.py` | The app: section chunking, WordLlama embeddings + BM25 with rank fusion, a relevance gate, quoted answers checked in code, and a saved index that re-embeds only changed pages |
| `evals.py` | 20 real questions (16 the docs cover, 4 they don't): does search find the right chunk, and does the bot hand off when it should? |
| `demo.py` | The runs shown in the video: `chunks`, `similar`, `search`, `context`, `guards`, `fresh`, `tune` |
| `stand_in_models.py` | Two stand-ins for the chat model, so everything runs without Ollama |
| `test_project.py` | Checks the whole project on the real docs |

## Run it

```bash
pip install -r requirements.txt
ollama pull qwen3:4b-instruct      # the chat model, for rag.py
python get_docs.py 3.1.0 docs
python rag.py docs                 # ask about Flask

# no Ollama needed for these (CPU only):
python demo.py guards
python evals.py docs
python get_docs.py 3.1.1 docs && python demo.py fresh
```

## What the real runs showed

- Fixed 500-character chunks cut the Gunicorn command in half ("from hello impor" / "t app'"); section chunks keep it whole.
- For "How do I run Flask with gunicorn?", embeddings rank the right chunk #44, keywords #1, hybrid #2.
- Flask 3.1.1 changed 5 of 72 pages, including the advice on ordering `SECRET_KEY_FALLBACKS` (now oldest to newest). The saved index re-embeds just those 5.
- Evals: search finds the right chunk for 14 of 16 questions, and 3 of 4 hand-offs are right. `MIN_SIM` 0.40 scored best of five settings.

The chat model's answers in the demos come from `stand_in_models.py`; with Ollama, qwen3 writes them. Search, embeddings, guards, index and evals are real.

# Local RAG in Python with Ollama

**[Watch the lessons on YouTube](https://www.youtube.com/channel/UCVtpwU5DHKvE2DaOlfm414Q)** · [All lessons and code](../README.md)

Ask questions about a PDF on your own computer. No API key and no cost per question. After the downloads, it works offline.

Lesson 2 of the free course RAG From Scratch in Python.

## Run it
1. Install Ollama from ollama.com.
2. Then:

```bash
ollama pull qwen3:4b-instruct   # about 2.5 GB, writes the answers
ollama pull embeddinggemma      # about 0.6 GB, does the searching
pip install -r requirements.txt
python local_rag.py lumen_leaf_handbook.pdf
```

`python compare_search.py` puts lesson 1's keyword search next to this one.

## What changed from lesson 1
- **Search:** embeddings compare meaning, so "holidays" finds "annual leave".
- **Model:** a local model answers, not a cloud API.

## Limits
- A small model can still get things wrong. Check the page it names.
- Scanned PDFs need OCR first.
- There's no memory between questions.
- Slow? Try `qwen3:1.7b` as `CHAT_MODEL`. It's smaller and makes more mistakes.

# Chat with your PDFs: a RAG chatbot in about 90 lines of Python

**[Watch the video](https://youtu.be/JJf1y1jjTdw)** · [All lessons and code](../README.md)

A tiny retrieval augmented generation (RAG) chatbot. Give it a PDF, ask questions, and it answers only from that PDF and lists the pages it used. No LangChain and no vector database: just pypdf, scikit-learn (TF-IDF search) and the Claude API.

This is the code from the video "RAG Tutorial: Chat With Your PDFs in Python (From Scratch, No LangChain)", lesson 1 of the free course RAG From Scratch in Python.

## How it works

1. **Read** the PDF page by page and keep each page number.
2. **Chunk** each page into pieces of about 800 characters, with 150 characters of overlap.
3. **Search** with TF-IDF and cosine similarity to find the 4 chunks that best match your question.
4. **Ask Claude** to answer from those chunks only, list the pages it used, and say it doesn't know when the answer isn't there.

## Run it

You need Python 3.10 or newer and an API key from the Claude Console.

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY=your-key-here   # never put the key in the code
python chat_with_pdf.py lumen_leaf_handbook.pdf
```

Then type a question, for example "How many days of leave can I carry forward?". Type `quit` to leave.

`lumen_leaf_handbook.pdf` is a made-up company handbook for testing. To rebuild it, `pip install reportlab` and run `python make_sample_pdf.py lumen_leaf_handbook.pdf`.

## Things to try

- Print the pages it retrieved before each answer, to see whether a wrong answer came from the search or the model.
- Change `CHUNK_SIZE` (try 500 and 1200) and compare answers to the same questions.
- Raise `TOP_K` for long documents; each extra chunk makes a question cost a little more.

## Limits

- Keyword search misses synonyms ("holidays" vs "leave"); embeddings fix that.
- No memory between questions.
- Scanned PDFs need OCR first, and tables come out messy.

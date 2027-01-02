# RAG over my own docs

Ask questions about your own PDF, DOCX, MD and TXT files in English, Tamil or Hindi.

- Every answer cites the document and the page or heading it came from.
- When the answer is not in your files, the app says: `I couldn't find this in your documents.`

**How it works:** query rewrite → hybrid search (vector + BM25) → rerank → score gate → cited answer.
Embedding, search and reranking run on your computer. Answers come from GPT-OSS 120B on Groq,
with Gemini as backup.

**Status:** Phase 2 of 7 is done. The command `python -m rag.ingest` works.
The app and eval commands below arrive in later phases.

## Setup (Windows, Python 3.12)

```bash
python -m venv .venv
.venv\Scripts\activate             # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env             # macOS/Linux: cp .env.example .env
```

1. Put your free [Groq](https://console.groq.com/keys) and [Gemini](https://aistudio.google.com/apikey) keys in `.env`.
2. Install [Tesseract](https://github.com/UB-Mannheim/tesseract/wiki) for scanned pages. In its `tessdata`
   folder you need `eng.traineddata`, `tam.traineddata` and `hin.traineddata`
   ([download](https://github.com/tesseract-ocr/tessdata_best)).
3. If Tesseract is neither on PATH nor in `C:\Program Files\Tesseract-OCR`, set the environment variable
   `TESSERACT_CMD` to the full path of `tesseract.exe`.
4. Put your documents in `docs/`.

## Commands

```bash
python -m rag.ingest               # build / update the index from docs/
streamlit run app.py               # run the app
python -m evaluation.run_eval      # print the pass rate
pytest                             # run the tests (offline, free)
```

The first `python -m rag.ingest` can take hours when your documents have many scanned pages.
You can stop it safely with Ctrl+C. Run the same command again to continue.

## Privacy

`docs/`, `data/` and `.env` are never committed. To write an answer, the app sends your question, the chat
history and the retrieved passages to Groq, or to Gemini when Groq is unavailable. Google uses content sent
through the Gemini free tier to improve its products, so do not index documents you cannot share.

## Sample documents

The files in `sample_docs/` contain invented content for testing.

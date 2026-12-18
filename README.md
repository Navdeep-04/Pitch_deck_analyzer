# Startup Pitch Deck Analyzer

A beginner-friendly FastAPI project that takes a startup pitch deck PDF, extracts **revenue**, **users**, and **funding ask** using an LLM, flags **inconsistencies** across slides, and indexes the deck with **embeddings + FAISS** for semantic search.

## Project Structure

- `main.py` - FastAPI app with `/analyze` and `/search` endpoints
- `static/index.html` - Simple web UI for uploading a PDF and searching slides
- `pdf_utils.py` - PDF text extraction (`pypdf`) and text chunking
- `llm_utils.py` - Groq LLM extraction & inconsistency detection
- `vector_store.py` - Sentence-Transformers embeddings + FAISS vector search

## Setup

1. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # Mac/Linux:
   source venv/bin/activate
   ```

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Add your Groq API key:
   - Copy `.env.example` to `.env`
   - Set `GROQ_API_KEY=gsk_...`

## Run the API

```bash
uvicorn main:app --reload
```

Open your browser at `http://127.0.0.1:8000/` to upload a pitch deck PDF and search slides (or use `http://127.0.0.1:8000/docs` for the Swagger API).

## Sample Output

![Startup Pitch Deck Analyzer Output](assets/output.jpg)

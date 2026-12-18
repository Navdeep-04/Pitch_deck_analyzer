import os
import shutil
import tempfile
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse

from llm_utils import analyze_pitch_deck
from pdf_utils import chunk_text, extract_text_from_pdf
from vector_store import PitchDeckVectorStore

app = FastAPI(
    title="Startup Pitch Deck Analyzer",
    description="Extract revenue, users, funding ask, and flag inconsistencies from a pitch deck PDF.",
    version="1.0.0",
)

# Simple in-memory FAISS store for the most recently uploaded pitch deck
vector_store = PitchDeckVectorStore()


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.post("/analyze")
async def analyze_deck(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Please upload a PDF file.")

    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        # 1. Extract text from PDF
        deck_text = extract_text_from_pdf(tmp_path)
        if not deck_text.strip():
            raise HTTPException(status_code=400, detail="Could not extract text from the PDF.")

        # 2. Extract metrics & flag inconsistencies using LLM
        try:
            analysis = analyze_pitch_deck(deck_text)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))

        # 3. Bonus: Create embeddings and store in FAISS
        chunks = chunk_text(deck_text)
        num_chunks = vector_store.build_index(chunks)

        return {
            "filename": file.filename,
            "chunks_indexed": num_chunks,
            "analysis": analysis,
        }
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.get("/search")
def search_deck(query: str = Query(..., description="Question or keyword to search in the pitch deck")):
    results = vector_store.search(query, top_k=3)
    if not results:
        raise HTTPException(
            status_code=400,
            detail="No pitch deck indexed yet. Upload a PDF to /analyze first.",
        )
    return {"query": query, "results": results}

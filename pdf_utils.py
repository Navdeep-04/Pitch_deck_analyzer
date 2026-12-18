from pypdf import PdfReader

def extract_text_from_pdf(file_path: str) -> str:
    """Read all pages from a PDF file and return the combined text."""
    reader = PdfReader(file_path)
    pages_text = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        pages_text.append(f"--- Slide {i + 1} ---\n{text.strip()}")

    return "\n\n".join(pages_text)


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Split text into smaller overlapping chunks for embeddings."""
    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap

    return chunks

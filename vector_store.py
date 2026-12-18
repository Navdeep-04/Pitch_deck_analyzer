import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


class PitchDeckVectorStore:
    """Simple FAISS vector store for searching pitch deck chunks."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.chunks: list[str] = []

    def build_index(self, chunks: list[str]) -> int:
        """Create embeddings for text chunks and store them in FAISS."""
        self.chunks = chunks
        embeddings = self.model.encode(chunks, convert_to_numpy=True)
        embeddings = np.array(embeddings, dtype="float32")

        dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(dimension)
        self.index.add(embeddings)
        return len(chunks)

    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """Search the FAISS index for the most relevant chunks."""
        if self.index is None or not self.chunks:
            return []

        query_embedding = self.model.encode([query], convert_to_numpy=True)
        query_embedding = np.array(query_embedding, dtype="float32")

        distances, indices = self.index.search(query_embedding, top_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx < len(self.chunks):
                results.append({
                    "chunk": self.chunks[idx],
                    "distance": float(dist),
                })
        return results

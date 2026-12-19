from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List
import numpy as np
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover
    SentenceTransformer = None


@dataclass
class RetrievedChunk:
    source: str
    chunk_id: int
    text: str
    score: float
    method: str


class KnowledgeBaseRAG:
    def __init__(
        self,
        data_dir: str | Path = "data",
        embedding_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        chunk_size: int = 450,
        overlap: int = 80,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.chunks: List[dict] = []
        self.embedding_model_name = embedding_model_name
        self._embedder = None
        self._doc_embeddings = None
        self._tfidf = None
        self._tfidf_matrix = None
        self._build_index()

    def _read_file(self, path: Path) -> str:
        if path.suffix.lower() == ".pdf":
            reader = PdfReader(str(path))
            return "\n".join((page.extract_text() or "") for page in reader.pages)
        return path.read_text(encoding="utf-8", errors="ignore")

    def _chunk_text(self, text: str) -> List[str]:
        words = text.split()
        if not words:
            return []

        # Approximate word window & overlap from character settings (~6 chars/word)
        word_window = max(1, self.chunk_size // 6)
        word_overlap = max(0, min(self.overlap // 6, word_window - 1))

        chunks: List[str] = []
        start = 0
        while start < len(words):
            end = min(start + word_window, len(words))
            piece = " ".join(words[start:end]).strip()
            if piece:
                chunks.append(piece)
            if end >= len(words):
                break
            start = max(start + 1, end - word_overlap)
        return chunks

    def _build_index(self) -> None:
        files = sorted(
            [p for p in self.data_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".txt", ".md", ".pdf"}]
        )
        for path in files:
            raw = self._read_file(path)
            for idx, piece in enumerate(self._chunk_text(raw)):
                self.chunks.append(
                    {
                        "source": str(path).replace("\\", "/"),
                        "chunk_id": idx,
                        "text": piece,
                    }
                )

        if not self.chunks:
            return

        texts = [c["text"] for c in self.chunks]

        # Lexical / TF-IDF fallback index (always available & fast)
        self._tfidf = TfidfVectorizer(stop_words="english")
        self._tfidf_matrix = self._tfidf.fit_transform(texts)

        # Dense semantic embedding index
        if SentenceTransformer is not None:
            try:
                self._embedder = SentenceTransformer(self.embedding_model_name)
                emb = self._embedder.encode(texts, normalize_embeddings=True)
                self._doc_embeddings = np.asarray(emb, dtype=np.float32)
            except Exception:
                self._embedder = None
                self._doc_embeddings = None

    def retrieve(self, query: str, expanded_terms: List[str] | None = None, top_k: int = 3) -> List[RetrievedChunk]:
        if not self.chunks:
            return []

        expanded_query = query if not expanded_terms else f"{query} {' '.join(expanded_terms)}"

        if self._embedder is not None and self._doc_embeddings is not None:
            q_emb = np.asarray(self._embedder.encode([expanded_query], normalize_embeddings=True), dtype=np.float32)
            scores = (self._doc_embeddings @ q_emb.T).reshape(-1)
            method = "dense_embedding"
        else:
            q_vec = self._tfidf.transform([expanded_query])
            scores = cosine_similarity(q_vec, self._tfidf_matrix).reshape(-1)
            method = "tfidf_cosine"

        top_indices = np.argsort(scores)[::-1][:top_k]
        results: List[RetrievedChunk] = []
        for idx in top_indices:
            item = self.chunks[int(idx)]
            results.append(
                RetrievedChunk(
                    source=item["source"],
                    chunk_id=item["chunk_id"],
                    text=item["text"],
                    score=float(scores[int(idx)]),
                    method=method,
                )
            )
        return results
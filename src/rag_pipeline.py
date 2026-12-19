from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List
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
        self._index_mode = "empty"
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
        self.chunks = []
        self._embedder = None
        self._doc_embeddings = None
        self._tfidf = None
        self._tfidf_matrix = None
        self._index_mode = "empty"

        if not self.data_dir.exists():
            return

        files = sorted(
            [
                p
                for p in self.data_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in {".txt", ".md", ".pdf"}
            ]
        )
        for path in files:
            raw = self._read_file(path)
            for idx, piece in enumerate(self._chunk_text(raw)):
                self.chunks.append(
                    {
                        "source": path.relative_to(self.data_dir).as_posix()
                        if self.data_dir.name == "data"
                        else str(path).replace("\\", "/"),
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
        self._index_mode = "tfidf_cosine"

        # Dense semantic embedding index (normalized float32 matrix for cosine/dot-product)
        if SentenceTransformer is not None:
            try:
                self._embedder = SentenceTransformer(self.embedding_model_name)
                emb = self._embedder.encode(texts, normalize_embeddings=True)
                self._doc_embeddings = np.asarray(emb, dtype=np.float32)
                self._index_mode = "dense_embedding"
            except Exception:
                self._embedder = None
                self._doc_embeddings = None

    @staticmethod
    def _build_query(query: str, expanded_terms: List[str] | None = None) -> str:
        base = query.strip()
        if not expanded_terms:
            return base
        extras = [t.strip() for t in expanded_terms if t and t.strip()]
        return f"{base} {' '.join(extras)}".strip()

    def retrieve(
        self,
        query: str,
        expanded_terms: List[str] | None = None,
        top_k: int = 3,
    ) -> List[RetrievedChunk]:
        if not self.chunks or not query.strip() or top_k <= 0:
            return []

        expanded_query = self._build_query(query, expanded_terms)

        if self._embedder is not None and self._doc_embeddings is not None:
            q_emb = np.asarray(
                self._embedder.encode([expanded_query], normalize_embeddings=True),
                dtype=np.float32,
            )
            scores = (self._doc_embeddings @ q_emb.T).reshape(-1)
            method = "dense_embedding"
        else:
            q_vec = self._tfidf.transform([expanded_query])
            scores = cosine_similarity(q_vec, self._tfidf_matrix).reshape(-1)
            method = "tfidf_cosine"

        k = min(top_k, len(self.chunks))
        top_indices = np.argsort(scores)[::-1][:k]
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

    def get_stats(self) -> Dict[str, Any]:
        sources = sorted({c["source"] for c in self.chunks})
        return {
            "data_dir": str(self.data_dir),
            "total_chunks": len(self.chunks),
            "indexed_sources": sources,
            "retrieval_mode": self._index_mode,
            "embedding_model": self.embedding_model_name if self._embedder is not None else None,
        }
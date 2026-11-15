"""Vector retrieval with two interchangeable backends.

sbert  - sentence-transformers embeddings + cosine similarity (semantic search)
tfidf  - scikit-learn TF-IDF (no model download; used as automatic fallback)

The index is a plain numpy matrix, so there is no vector database to install or run.
For a corpus of a few hundred chunks this is faster and simpler than a hosted DB.
"""
from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config


@dataclass
class Hit:
    score: float
    text: str
    source: str
    heading: str


class Retriever:
    def __init__(self, backend: str | None = None):
        self.backend = backend or config.EMBEDDING_BACKEND
        self.chunks: list[dict] = []
        self.matrix = None
        self._model = None
        self._tfidf = None

    # ---------- building ----------
    def build(self, chunks: list[dict]) -> None:
        self.chunks = chunks
        texts = [c["text"] for c in chunks]
        if self.backend == "sbert":
            try:
                self._load_sbert()
                self.matrix = self._model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
                return
            except Exception as exc:  # model missing / offline
                print(f"[retriever] sbert unavailable ({exc}); falling back to tfidf")
                self.backend = "tfidf"
        from sklearn.feature_extraction.text import TfidfVectorizer

        self._tfidf = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self.matrix = self._tfidf.fit_transform(texts)

    def _load_sbert(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(config.EMBEDDING_MODEL)

    # ---------- persistence ----------
    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "chunks.json").write_text(json.dumps(self.chunks, ensure_ascii=False, indent=1), encoding="utf-8")
        (folder / "meta.json").write_text(json.dumps({"backend": self.backend}), encoding="utf-8")
        if self.backend == "sbert":
            np.save(folder / "matrix.npy", self.matrix)
        else:
            with open(folder / "tfidf.pkl", "wb") as f:
                pickle.dump((self._tfidf, self.matrix), f)

    @classmethod
    def load(cls, folder: Path) -> "Retriever":
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        r = cls(meta["backend"])
        r.chunks = json.loads((folder / "chunks.json").read_text(encoding="utf-8"))
        if r.backend == "sbert":
            r.matrix = np.load(folder / "matrix.npy")
            r._load_sbert()
        else:
            with open(folder / "tfidf.pkl", "rb") as f:
                r._tfidf, r.matrix = pickle.load(f)
        return r

    # ---------- querying ----------
    def search(self, query: str, k: int | None = None) -> list[Hit]:
        k = k or config.TOP_K
        if self.backend == "sbert":
            q = self._model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
            scores = self.matrix @ q
        else:
            q = self._tfidf.transform([query])
            scores = (self.matrix @ q.T).toarray().ravel()  # tf-idf rows are L2-normalised
        order = np.argsort(-scores)[:k]
        return [
            Hit(float(scores[i]), self.chunks[i]["text"], self.chunks[i]["source"], self.chunks[i]["heading"])
            for i in order
        ]

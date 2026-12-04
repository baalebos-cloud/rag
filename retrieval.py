"""Retrieval for the RAG app: TF-IDF (keyword), dense embeddings (semantic) and a hybrid of both.

Dense embeddings use fastembed (ONNX, no torch), so the app stays light enough
for Streamlit Cloud. The default model is BAAI/bge-small-en-v1.5 (384 dimensions).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
METHODS = ("tfidf", "dense", "hybrid")

# An embedder turns a list of texts into an (n, dim) array.
Embedder = Callable[[Sequence[str]], np.ndarray]


def fastembed_embedder(model_name: str = DEFAULT_MODEL) -> Embedder:
    """Return an embedder backed by fastembed. The model downloads once and is cached."""
    from fastembed import TextEmbedding

    model = TextEmbedding(model_name)

    def embed(texts: Sequence[str]) -> np.ndarray:
        return np.array(list(model.embed(list(texts))), dtype=np.float32)

    return embed


def _normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms


def _rank(scores: np.ndarray) -> list[int]:
    return [int(i) for i in np.argsort(scores)[::-1]]


@dataclass
class HybridIndex:
    """Holds a TF-IDF index and a dense embedding index over the same chunks."""

    texts: list[str]
    embedder: Embedder | None = None
    rrf_k: int = 60  # standard Reciprocal Rank Fusion constant
    _vectorizer: TfidfVectorizer = field(init=False, repr=False)
    _tfidf: object = field(init=False, repr=False)
    _dense: np.ndarray | None = field(init=False, default=None, repr=False)

    def __post_init__(self) -> None:
        if not self.texts:
            raise ValueError("Cannot build an index with no text chunks.")
        self._vectorizer = TfidfVectorizer(stop_words="english")
        self._tfidf = self._vectorizer.fit_transform(self.texts)
        if self.embedder is not None:
            self._dense = _normalize(self.embedder(self.texts))

    @property
    def has_dense(self) -> bool:
        return self._dense is not None

    def tfidf_scores(self, query: str) -> np.ndarray:
        q = self._vectorizer.transform([query])
        # TF-IDF rows are already L2-normalised, so the dot product is cosine similarity.
        return (self._tfidf @ q.T).toarray().ravel()

    def dense_scores(self, query: str) -> np.ndarray:
        if self._dense is None:
            raise RuntimeError("Dense search needs an embedder.")
        q = _normalize(self.embedder([query]))[0]
        return self._dense @ q

    def search(self, query: str, k: int = 4, method: str = "hybrid") -> list[tuple[int, float]]:
        """Return the top-k (chunk_index, score) pairs for the query."""
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        if method != "tfidf" and not self.has_dense:
            method = "tfidf"  # fall back gracefully if embeddings are unavailable

        if method == "tfidf":
            scores = self.tfidf_scores(query)
            return [(i, float(scores[i])) for i in _rank(scores)[:k]]
        if method == "dense":
            scores = self.dense_scores(query)
            return [(i, float(scores[i])) for i in _rank(scores)[:k]]

        # Hybrid: Reciprocal Rank Fusion of the keyword and semantic rankings.
        fused = np.zeros(len(self.texts))
        for ranking in (_rank(self.tfidf_scores(query)), _rank(self.dense_scores(query))):
            for position, idx in enumerate(ranking):
                fused[idx] += 1.0 / (self.rrf_k + position + 1)
        return [(i, float(fused[i])) for i in _rank(fused)[:k]]

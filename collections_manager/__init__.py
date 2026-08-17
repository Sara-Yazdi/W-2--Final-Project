import os
import threading
from typing import List, Dict, Any, Tuple
import numpy as np


class CollectionsManager:
    """Lightweight collections manager with in-memory store and pluggable embedder.

    This is a minimal replacement for week-02/collections-manager. It stores
    embeddings, documents and metadata in memory and exposes a simple query API.
    The embedder should be a callable that accepts List[str] and returns List[List[float]].
    """

    def __init__(self, embedder=None):
        self._collections = {}
        self._lock = threading.Lock()
        self.embedder = embedder

    def create_collection(self, name: str):
        with self._lock:
            if name not in self._collections:
                self._collections[name] = {
                    "ids": [],
                    "embeddings": None,  # numpy array
                    "documents": [],
                    "metadatas": [],
                }

    def add_documents(self, collection: str, ids: List[str], documents: List[str], metadatas: List[Dict[str, Any]], embeddings: List[List[float]] = None):
        self.create_collection(collection)
        col = self._collections[collection]
        with self._lock:
            col["ids"].extend(ids)
            col["documents"].extend(documents)
            col["metadatas"].extend(metadatas)
            if embeddings is not None:
                emb = np.array(embeddings, dtype=float)
                if col["embeddings"] is None:
                    col["embeddings"] = emb
                else:
                    col["embeddings"] = np.vstack([col["embeddings"], emb])

    def _cosine_sim(self, vecs: np.ndarray, q: np.ndarray) -> np.ndarray:
        # vecs: (n, d), q: (d,)
        if vecs is None:
            return np.array([])
        vecs_norm = vecs / (np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-10)
        q_norm = q / (np.linalg.norm(q) + 1e-10)
        return (vecs_norm @ q_norm).astype(float)

    def query(self, collection: str, query_embedding: List[float], top_k: int = 5) -> List[Dict[str, Any]]:
        col = self._collections.get(collection)
        if not col or col["embeddings"] is None:
            return []
        q = np.array(query_embedding, dtype=float)
        sims = self._cosine_sim(col["embeddings"], q)
        idx = np.argsort(-sims)[:top_k]
        results = []
        for i in idx:
            results.append({
                "id": col["ids"][int(i)],
                "score": float(sims[int(i)]),
                "document": col["documents"][int(i)],
                "metadata": col["metadatas"][int(i)],
            })
        return results

    def embed(self, texts: List[str]) -> List[List[float]]:
        if self.embedder is None:
            raise RuntimeError("No embedder configured for CollectionsManager")
        return self.embedder(texts)


__all__ = ["CollectionsManager"]

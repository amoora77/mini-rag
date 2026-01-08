from typing import List

import numpy as np

from .utils import Chunk, RetrievedChunk
from .store import VectorStore
from .embed import EmbeddingProvider


class VectorRetriever:
    def __init__(self, store: VectorStore, embedding_provider: EmbeddingProvider):
        self.store = store
        self.embedding_provider = embedding_provider

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievedChunk]:
        query_vector = self.embedding_provider.embed_text(query)
        chunk_vectors = self.store.get_vectors()
        similarities = cosine_similarity_batch(query_vector, chunk_vectors)

        top_k = min(top_k, len(similarities))
        top_indices = top_k_indices(similarities, top_k)

        results = []
        for idx in top_indices:
            chunk = self.store.get_chunk_by_index(idx)
            score = float(similarities[idx])
            results.append(RetrievedChunk(chunk=chunk, score=score))

        results.sort(key=lambda x: x.score, reverse=True)
        return results


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(dot_product / (norm1 * norm2))


def cosine_similarity_batch(query_vec: np.ndarray, vectors: np.ndarray) -> np.ndarray:
    query_norm = np.linalg.norm(query_vec)
    if query_norm == 0:
        return np.zeros(len(vectors))
    query_vec_normalized = query_vec / query_norm

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1
    vectors_normalized = vectors / norms

    similarities = np.dot(vectors_normalized, query_vec_normalized)
    return similarities


def top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    if k >= len(scores):
        return np.argsort(scores)[::-1]

    partition_idx = np.argpartition(scores, -k)[-k:]
    top_k_scores = scores[partition_idx]
    sorted_idx = np.argsort(top_k_scores)[::-1]
    return partition_idx[sorted_idx]

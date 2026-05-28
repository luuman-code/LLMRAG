# retrieval/coarse_ranker.py
from typing import List, Tuple
from models.reranker import RerankerModel
from storage.vector_store import VectorStore


class CoarseRanker:
    """Coarse ranking using reranker model."""

    def __init__(self, vector_store: VectorStore = None):
        self.reranker = RerankerModel()
        self.vector_store = vector_store

    def rank(self, query: str, candidates: List[dict], top_k: int = None) -> List[Tuple[dict, float]]:
        """Rank candidate documents using reranker.

        Args:
            query: Query string.
            candidates: List of candidate documents (each with 'content' key).
            top_k: Number of top results to return.

        Returns:
            List of (document, score) tuples sorted by relevance.
        """
        if not candidates:
            return []

        if top_k is None:
            top_k = len(candidates)

        documents = [c['content'] for c in candidates]
        reranked = self.reranker.rerank(query, documents, top_k=top_k)

        results = []
        for idx, score in reranked:
            doc = candidates[idx].copy()
            doc['coarse_score'] = score
            results.append((doc, score))

        return results

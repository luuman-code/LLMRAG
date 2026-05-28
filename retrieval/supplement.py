# retrieval/supplement.py
from typing import List, Dict
from models.llm import LLMClient
from config import model_config, rag_config


class SupplementRetriever:
    """Determine whether additional retrieval is needed."""

    def __init__(self):
        self.llm = LLMClient()
        self.min_relevance = rag_config.MIN_RELEVANCE_SCORE

    def should_retrieve(self, results: List[Dict]) -> bool:
        """Determine if supplement retrieval is needed.

        Args:
            results: List of ranked results with 'relevance_score' and 'has_answer'.

        Returns:
            True if additional retrieval should be performed.
        """
        if not results:
            return True

        relevant_count = sum(1 for r in results if r.get('relevance_score', 0) >= self.min_relevance)
        has_answer = any(r.get('has_answer', 'N') == 'Y' for r in results)

        if has_answer and relevant_count >= 2:
            return False

        if relevant_count < 2:
            return True

        return False

    def expand_query(self, query: str, results: List[Dict] = None) -> str:
        """Expand query based on previous results.

        Args:
            query: Original query.
            results: Previous retrieval results.

        Returns:
            Expanded query string.
        """
        if not results:
            return query

        low_relevance = [r['content'] for r in results if r.get('relevance_score', 0) < self.min_relevance]

        if not low_relevance:
            return query

        context = "\n".join(low_relevance[:2])
        prompt = f"""Based on the original query and partial retrieval results, generate a refined query
that might help find information not captured in the current results.

Original Query: {query}

Partial Results (insufficient):
{context}

Refined Query:"""

        try:
            expanded = self.llm.generate(prompt, model=model_config.SMALL_MODEL)
            return expanded.strip() if expanded else query
        except Exception:
            return query

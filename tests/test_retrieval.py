# tests/test_retrieval.py
import pytest
from retrieval.query_rewrite import QueryRewrite
from retrieval.supplement import SupplementRetriever


class TestQueryRewrite:
    """Tests for QueryRewrite."""

    def setup_method(self):
        self.rewriter = QueryRewrite()

    def test_rewrite_returns_list(self):
        """Test that rewrite returns a list."""
        result = self.rewriter.rewrite("test query")
        assert isinstance(result, list)
        assert len(result) >= 1


class TestSupplementRetriever:
    """Tests for SupplementRetriever."""

    def setup_method(self):
        self.supplement = SupplementRetriever()

    def test_should_retrieve_empty(self):
        """Test should_retrieve with empty results."""
        assert self.supplement.should_retrieve([]) is True

    def test_should_retrieve_high_relevance(self):
        """Test should_retrieve with high relevance results."""
        results = [
            {"relevance_score": 3, "has_answer": "Y"},
            {"relevance_score": 3, "has_answer": "Y"}
        ]
        assert self.supplement.should_retrieve(results) is False

    def test_should_retrieve_low_relevance(self):
        """Test should_retrieve with low relevance results."""
        results = [
            {"relevance_score": 1, "has_answer": "N"}
        ]
        assert self.supplement.should_retrieve(results) is True

    def test_expand_query(self):
        """Test query expansion."""
        expanded = self.supplement.expand_query("original query")
        assert isinstance(expanded, str)
        assert len(expanded) > 0

# retrieval/routed_retrieval.py
"""
Routed Retrieval Strategy - Combines QueryRouter with MultiVectorStore and MultiBM25Indexer.

This module provides the RoutedRetrievalStrategy class that intelligently routes queries
to appropriate document type collections and fuses dense + sparse retrieval results
using Reciprocal Rank Fusion (RRF).

Author: LLM RAG Team
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple, Union

from config.multi_index_config import (
    MultiIndexConfig,
    RetrievalConfig,
    DocumentType,
)
from config import rag_config
from retrieval.query_router import QueryRouter, RouteDecision, ConfidenceLevel
from storage.multi_vector_store import MultiVectorStore
from storage.multi_bm25_index import MultiBM25Indexer

# Import dynamic threshold manager
try:
    from retrieval.dynamic_threshold import DynamicThresholdManager, get_threshold_manager
    DYNAMIC_THRESHOLD_AVAILABLE = True
except ImportError:
    DYNAMIC_THRESHOLD_AVAILABLE = False


# =============================================================================
# Data Structures
# =============================================================================

@dataclass
class RoutedRetrievalResult:
    """
    Result container for routed retrieval operations.

    Attributes:
        results: Fused retrieval results sorted by combined score
        route_decision: Routing decision made by the QueryRouter
        dense_results: Raw dense retrieval results from vector search
        sparse_results: Raw sparse retrieval results from BM25 search
        fusion_used: Fusion parameters and weights used for RRF fusion
        collections_searched: List of document type collections that were searched
        fallback_triggered: Whether fallback to cross-collection search was triggered
        filter_level: The filter level that matched (0 = no filter, 1-3 = graded filter level)
        filter_variation_type: The variation type that matched ('exact', 'number_converted', 'partial', 'relaxed', 'none')
        graded_filter_fallback_triggered: Whether graded filter fallback was triggered
    """
    results: List[Dict]
    route_decision: RouteDecision
    dense_results: List[Dict] = field(default_factory=list)
    sparse_results: List[Dict] = field(default_factory=list)
    fusion_used: Dict[str, Any] = field(default_factory=dict)
    collections_searched: List[str] = field(default_factory=list)
    fallback_triggered: bool = False
    filter_level: int = 0  # 0 = no filter, 1-3 = graded filter level
    filter_variation_type: str = 'none'  # 'exact', 'number_converted', 'partial', 'relaxed', 'basic_fallback', 'single_filter', 'no_filter', 'none'
    graded_filter_fallback_triggered: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "results": self.results,
            "route_decision": self.route_decision.to_dict(),
            "dense_results": self.dense_results,
            "sparse_results": self.sparse_results,
            "fusion_used": self.fusion_used,
            "collections_searched": self.collections_searched,
            "fallback_triggered": self.fallback_triggered,
            "filter_level": self.filter_level,
            "filter_variation_type": self.filter_variation_type,
            "graded_filter_fallback_triggered": self.graded_filter_fallback_triggered,
        }


@dataclass
class RetrievalTrace:
    """
    Detailed trace of the retrieval process for debugging and analysis.

    Attributes:
        query: The original query
        route_decision: Initial routing decision
        dense_searches: List of dense search operations performed
        sparse_searches: List of sparse search operations performed
        fusion_steps: Detailed steps of the RRF fusion process
        fallback_triggered: Whether fallback search was triggered
        fallback_collections: Collections searched during fallback
        final_result: The final fused result
    """
    query: str
    route_decision: RouteDecision
    dense_searches: List[Dict[str, Any]] = field(default_factory=list)
    sparse_searches: List[Dict[str, Any]] = field(default_factory=list)
    fusion_steps: List[Dict[str, Any]] = field(default_factory=list)
    fallback_triggered: bool = False
    fallback_collections: List[str] = field(default_factory=list)
    final_result: Optional[RoutedRetrievalResult] = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "query": self.query,
            "route_decision": self.route_decision.to_dict(),
            "dense_searches": self.dense_searches,
            "sparse_searches": self.sparse_searches,
            "fusion_steps": self.fusion_steps,
            "fallback_triggered": self.fallback_triggered,
            "fallback_collections": self.fallback_collections,
            "final_result": self.final_result.to_dict() if self.final_result else None,
        }


# =============================================================================
# Main Class
# =============================================================================

class RoutedRetrievalStrategy:
    """
    Routed retrieval strategy combining QueryRouter with MultiVectorStore and MultiBM25Indexer.

    This class provides intelligent retrieval by:
    1. Routing queries to appropriate document type collections using QueryRouter
    2. Performing dense retrieval (vector similarity) in the target collection
    3. Performing sparse retrieval (BM25) in the target collection
    4. Fusing results using Reciprocal Rank Fusion (RRF)
    5. Supporting fallback to multiple collections when confidence is low

    The class is designed as a drop-in replacement for MultiRetriever while providing
    enhanced routing capabilities and detailed retrieval traces.

    Attributes:
        vector_store: MultiVectorStore instance for dense retrieval
        bm25_indexer: MultiBM25Indexer instance for sparse retrieval
        query_router: QueryRouter instance for routing decisions
        config: MultiIndexConfig instance for per-type retrieval configs
        fallback_enabled: Whether to search multiple collections on low confidence
        cross_collection_search: Whether to enable cross-collection fallback search

    Example:
        >>> strategy = RoutedRetrievalStrategy(
        ...     vector_store=vector_store,
        ...     bm25_indexer=bm25_indexer,
        ...     query_router=router,
        ...     config=config
        ... )
        >>> result = strategy.retrieve("如何办理社保？", top_k=5)
        >>> print(f"Route: {result.route_decision.doc_type}, Results: {len(result.results)}")
    """

    def __init__(
        self,
        vector_store: MultiVectorStore,
        bm25_indexer: MultiBM25Indexer,
        query_router: Optional[QueryRouter] = None,
        config: Optional[MultiIndexConfig] = None,
        fallback_enabled: bool = True,
        cross_collection_search: bool = True,
    ):
        """
        Initialize the RoutedRetrievalStrategy.

        Args:
            vector_store: MultiVectorStore instance for dense retrieval
            bm25_indexer: MultiBM25Indexer instance for sparse retrieval
            query_router: Optional QueryRouter instance. If None, creates default.
            config: Optional MultiIndexConfig instance. If None, uses default.
            fallback_enabled: Whether to search multiple collections when confidence is low
            cross_collection_search: Whether to enable cross-collection fallback search
        """
        self.vector_store = vector_store
        self.bm25_indexer = bm25_indexer
        self.query_router = query_router or QueryRouter()
        self.config = config or MultiIndexConfig.get_default_config()
        self.fallback_enabled = fallback_enabled
        self.cross_collection_search = cross_collection_search

        # Initialize logger
        self.logger = logging.getLogger(self.__class__.__name__)

        # Default RRF k parameter (can be overridden by per-type config)
        self._default_rrf_k = getattr(rag_config, 'RRF_K', 60)

        # Default fusion weights
        self._default_dense_weight = 0.5
        self._default_sparse_weight = 0.5

        # All document types for fallback search
        self._all_doc_types = list(DocumentType.values())

        # Retrieval quality check configuration
        self.quality_check_enabled = getattr(rag_config, 'RETRIEVAL_QUALITY_CHECK_ENABLED', True)
        self.quality_threshold = getattr(rag_config, 'RETRIEVAL_QUALITY_THRESHOLD', 0.15)
        self.dense_score_weight = getattr(rag_config, 'DENSE_SCORE_WEIGHT', 0.5)
        self.sparse_score_weight = getattr(rag_config, 'SPARSE_SCORE_WEIGHT', 0.5)

        # Dynamic threshold configuration
        self.dynamic_threshold_enabled = getattr(rag_config, 'DYNAMIC_THRESHOLD_ENABLED', True) and DYNAMIC_THRESHOLD_AVAILABLE
        self.threshold_manager = get_threshold_manager() if self.dynamic_threshold_enabled else None

    def _get_retrieval_config(self, doc_type: str) -> Tuple[int, float, float]:
        """
        Get retrieval configuration for a document type.

        Args:
            doc_type: The document type identifier

        Returns:
            Tuple of (rrf_k, dense_weight, sparse_weight)
        """
        retrieval_config = self.config.get_retrieval_config(doc_type)
        if retrieval_config:
            return (
                retrieval_config.rrf_k,
                retrieval_config.dense_weight,
                retrieval_config.sparse_weight
            )
        # Return defaults if no config found
        return self._default_rrf_k, self._default_dense_weight, self._default_sparse_weight

    def _get_format_config(self, file_format: str) -> Dict[str, float]:
        """
        Get retrieval configuration for a file format.

        Args:
            file_format: The file format (e.g., '.pdf', '.docx', '.md', '.txt')

        Returns:
            Dictionary with rrf_k, dense_weight, sparse_weight for the format
        """
        format_config = getattr(rag_config, 'FILE_FORMAT_RETRIEVAL_CONFIG', {})
        default_config = {
            "rrf_k": self._default_rrf_k,
            "dense_weight": self._default_dense_weight,
            "sparse_weight": self._default_sparse_weight
        }
        return format_config.get(file_format, default_config)

    def _check_retrieval_quality(
        self,
        dense_results: List[Dict[str, Any]],
        sparse_results: List[Dict[str, Any]],
        route_decision: RouteDecision,
    ) -> Tuple[bool, str, Dict[str, Any]]:
        """
        Check retrieval quality before fusion to determine if fallback is needed.

        This method evaluates whether the retrieved results are likely to be relevant
        based on the retrieval scores. If scores are too low, it suggests triggering
        a fallback search across multiple collections.

        Supports dynamic thresholds when DYNAMIC_THRESHOLD_ENABLED is True.

        Args:
            dense_results: Dense retrieval results
            sparse_results: Sparse retrieval results
            route_decision: The routing decision containing target doc_type

        Returns:
            Tuple of (is_quality_ok, reason, quality_info)
            - is_quality_ok: True if quality is acceptable, False otherwise
            - reason: Description of why quality check passed/failed
            - quality_info: Dict containing detailed quality metrics
        """
        if not self.quality_check_enabled:
            return True, "quality_check_disabled", {}

        # Get effective threshold (dynamic or static)
        effective_threshold = self._get_effective_threshold(route_decision.doc_type)

        quality_info = {
            "dense_top_score": 0.0,
            "sparse_top_score": 0.0,
            "combined_score": 0.0,
            "total_results": 0,
            "threshold": effective_threshold,
            "threshold_source": "dynamic" if self.dynamic_threshold_enabled and self.threshold_manager else "static",
            "doc_type": route_decision.doc_type,
        }

        # Count total results
        total_results = len(dense_results) + len(sparse_results)
        quality_info["total_results"] = total_results

        # If no results at all, immediately trigger fallback
        if total_results == 0:
            return False, "no_results", quality_info

        # Get top scores
        # Dense results use 'distance' (lower is better), sparse uses 'score' (higher is better)
        dense_top_score = dense_results[0].get('distance', 0.0) if dense_results else 0.0
        sparse_top_score = sparse_results[0].get('score', 0.0) if sparse_results else 0.0

        quality_info["dense_top_score"] = dense_top_score
        quality_info["sparse_top_score"] = sparse_top_score

        # Calculate weighted combined score
        combined_score = (
            dense_top_score * self.dense_score_weight +
            sparse_top_score * self.sparse_score_weight
        )
        quality_info["combined_score"] = combined_score

        # Check if combined score meets threshold (use effective_threshold, not static)
        if combined_score < effective_threshold:
            reason = (
                f"low_quality_score:{combined_score:.3f}<{effective_threshold:.3f} "
                f"(dense={dense_top_score:.3f}, sparse={sparse_top_score:.3f})"
            )
            return False, reason, quality_info

        # Additional check: if dense results are very few but sparse is good
        # This might indicate the vector search had issues
        if len(dense_results) < 3 and sparse_top_score > dense_top_score * 2:
            reason = (
                f"imbalanced_results:dense_count={len(dense_results)}, "
                f"sparse_top={sparse_top_score:.3f}>dense_top={dense_top_score:.3f}*2"
            )
            return False, reason, quality_info

        return True, "quality_ok", quality_info

    def _get_effective_threshold(self, doc_type: str) -> float:
        """
        Get the effective threshold for a document type.

        If dynamic threshold is enabled and we have enough samples, use the
        dynamic threshold. Otherwise, use the static threshold.

        Args:
            doc_type: The document type

        Returns:
            The effective threshold value
        """
        if not self.dynamic_threshold_enabled or not self.threshold_manager:
            return self.quality_threshold

        return self.threshold_manager.get_threshold(doc_type)

    def _should_fallback_by_quality(
        self,
        dense_results: List[Dict[str, Any]],
        sparse_results: List[Dict[str, Any]],
        route_decision: RouteDecision,
    ) -> bool:
        """
        Determine if quality-based fallback should be triggered.

        This is called before fusion to enable early fallback when retrieval
        quality is poor, avoiding wasted fusion computation.

        Args:
            dense_results: Dense retrieval results
            sparse_results: Sparse retrieval results
            route_decision: The routing decision

        Returns:
            True if fallback should be triggered due to quality issues
        """
        is_ok, reason, quality_info = self._check_retrieval_quality(
            dense_results, sparse_results, route_decision
        )
        return not is_ok

    def _calculate_rrf_score(self, rank: int, rrf_k: int) -> float:
        """
        Calculate RRF score for a given rank.

        RRF formula: 1 / (k + rank)

        Args:
            rank: The rank of the result (1-indexed)
            rrf_k: The k parameter for RRF

        Returns:
            The RRF score
        """
        return 1.0 / (rrf_k + rank)

    def _dense_search(
        self,
        query: str,
        doc_type: str,
        top_k: int
    ) -> List[Dict[str, Any]]:
        """
        Perform dense (vector) retrieval for a document type.

        Args:
            query: The query string
            doc_type: The document type to search in
            top_k: Number of results to retrieve

        Returns:
            List of dense retrieval results with ranking info
        """
        results = self.vector_store.search(
            query=query,
            top_k=top_k,
            doc_type=doc_type
        )

        # Add retrieval type and rank info
        for rank, result in enumerate(results, 1):
            result['retrieval_type'] = 'dense'
            result['rank'] = rank
            result['collection'] = doc_type

        return results

    def _dense_search_with_filter(
        self,
        query: str,
        doc_type: str,
        where_filter: dict,
        top_k: int
    ) -> List[Dict[str, Any]]:
        """
        Perform dense (vector) retrieval with metadata filtering for a document type.

        Args:
            query: The query string
            doc_type: The document type to search in
            where_filter: ChromaDB where filter dictionary
            top_k: Number of results to retrieve

        Returns:
            List of dense retrieval results with ranking info
        """
        results = self.vector_store.search_with_filter(
            query=query,
            where=where_filter,
            top_k=top_k,
            doc_type=doc_type
        )

        # Add retrieval type and rank info
        for rank, result in enumerate(results, 1):
            result['retrieval_type'] = 'dense'
            result['rank'] = rank
            result['collection'] = doc_type
            result['filter_used'] = where_filter

        return results

    def _dense_search_with_graded_filter(
        self,
        query: str,
        doc_type: str,
        graded_filters: List[Tuple[int, dict]],
        top_k: int
    ) -> Tuple[List[Dict[str, Any]], int]:
        """
        Perform dense retrieval with graded filter fallback.

        Tries filters from strictest to loosest, returning results from the first
        level that produces any matches.

        Args:
            query: The query string
            doc_type: The document type to search in
            graded_filters: List of (level, where_filter) tuples, ordered from strictest to loosest
            top_k: Number of results to retrieve

        Returns:
            Tuple of (results, matched_level) where matched_level is 0 if no filter matched
        """
        if not graded_filters:
            # No filters available, fall back to unfiltered search
            results = self._dense_search(query, doc_type, top_k)
            return results, 0

        # Try filters from strictest (highest level) to loosest (lowest level)
        for level, where_filter in reversed(graded_filters):
            results = self.vector_store.search_with_filter(
                query=query,
                where=where_filter,
                top_k=top_k,
                doc_type=doc_type
            )

            if results and len(results) > 0:
                # Add retrieval type and rank info
                for rank, result in enumerate(results, 1):
                    result['retrieval_type'] = 'dense'
                    result['rank'] = rank
                    result['collection'] = doc_type
                    result['filter_used'] = where_filter
                    result['filter_level'] = level
                return results, level

        # All filters failed, fall back to unfiltered search
        results = self._dense_search(query, doc_type, top_k)
        return results, 0

    def _dense_search_with_enhanced_filter(
        self,
        query: str,
        doc_type: str,
        enhanced_filters: List[Tuple[int, Tuple[int, str, dict]]],
        top_k: int
    ) -> Tuple[List[Dict[str, Any]], int, str]:
        """
        Perform dense retrieval with enhanced graded filter fallback.

        Tries filters with multiple variation strategies (exact, number_converted, partial, relaxed),
        returning results from the first strategy that produces any matches.

        Args:
            query: The query string
            doc_type: The document type to search in
            enhanced_filters: List of (priority, (level, variation_type, where_filter)) tuples,
                            ordered by priority (lower = try first)
            top_k: Number of results to retrieve

        Returns:
            Tuple of (results, matched_level, matched_variation_type)
            where matched_level is 0 if no filter matched
        """
        if not enhanced_filters:
            # No filters available, fall back to unfiltered search
            results = self._dense_search(query, doc_type, top_k)
            return results, 0, 'none'

        # Try filters by priority order (exact first, then progressively more relaxed)
        tried_strategies = set()
        for priority, (level, var_type, where_filter) in enhanced_filters:
            if var_type in tried_strategies:
                continue  # Skip if we already tried this variation type

            tried_strategies.add(var_type)

            results = self.vector_store.search_with_filter(
                query=query,
                where=where_filter,
                top_k=top_k,
                doc_type=doc_type
            )

            if results and len(results) > 0:
                # Add retrieval type and rank info
                for rank, result in enumerate(results, 1):
                    result['retrieval_type'] = 'dense'
                    result['rank'] = rank
                    result['collection'] = doc_type
                    result['filter_used'] = where_filter
                    result['filter_level'] = level
                    result['filter_variation_type'] = var_type
                return results, level, var_type

        # All filters failed, fall back to unfiltered search
        results = self._dense_search(query, doc_type, top_k)
        return results, 0, 'none'

    def _sparse_search(
        self,
        query: str,
        doc_type: str,
        top_k: int
    ) -> List[Dict[str, Any]]:
        """
        Perform sparse (BM25) retrieval for a document type.

        Args:
            query: The query string
            doc_type: The document type to search in
            top_k: Number of results to retrieve

        Returns:
            List of sparse retrieval results with ranking info
        """
        results = self.bm25_indexer.search(
            query=query,
            top_k=top_k,
            doc_type=doc_type
        )

        # Add retrieval type and rank info
        for rank, result in enumerate(results, 1):
            result['retrieval_type'] = 'sparse'
            result['rank'] = rank
            result['collection'] = doc_type

        return results

    def _fuse_results_rrf(
        self,
        dense_results: List[Dict[str, Any]],
        sparse_results: List[Dict[str, Any]],
        rrf_k: int,
        dense_weight: float,
        sparse_weight: float,
    ) -> List[Dict[str, Any]]:
        """
        Fuse dense and sparse results using weighted RRF.

        Args:
            dense_results: Results from dense retrieval
            sparse_results: Results from sparse retrieval
            rrf_k: RRF k parameter (used as fallback when format-specific config not available)
            dense_weight: Default weight for dense results (used as fallback)
            sparse_weight: Default weight for sparse results (used as fallback)

        Returns:
            Fused and sorted results
        """
        # Create result map keyed by content
        result_map: Dict[str, Dict[str, Any]] = {}

        # Process dense results
        for rank, result in enumerate(dense_results, 1):
            content = result['content']
            metadata = result.get('metadata', {})
            file_format = metadata.get('format', '.txt')
            fmt_cfg = self._get_format_config(file_format)

            rrf_score = self._calculate_rrf_score(rank, fmt_cfg['rrf_k'])
            weighted_score = rrf_score * fmt_cfg['dense_weight']

            result_map[content] = {
                'content': content,
                'metadata': metadata,
                'dense_rank': rank,
                'sparse_rank': None,
                'dense_score': rrf_score,
                'sparse_score': 0.0,
                'combined_score': weighted_score,
                'retrieval_types': ['dense'],
                'collections': [result.get('collection', 'unknown')],
            }

        # Process sparse results
        for rank, result in enumerate(sparse_results, 1):
            content = result['content']
            metadata = result.get('metadata', {})
            file_format = metadata.get('format', '.txt')
            fmt_cfg = self._get_format_config(file_format)

            rrf_score = self._calculate_rrf_score(rank, fmt_cfg['rrf_k'])
            weighted_score = rrf_score * fmt_cfg['sparse_weight']

            if content in result_map:
                # Document already exists, recalculate combined score with format-specific weights
                # First, get the original dense result's format config to subtract its contribution
                existing_metadata = result_map[content]['metadata']
                existing_format = existing_metadata.get('format', '.txt')
                existing_fmt_cfg = self._get_format_config(existing_format)

                # Subtract old dense contribution and add new sparse contribution
                # with both results using their own format-specific weights
                result_map[content]['combined_score'] = (
                    result_map[content]['dense_score'] * fmt_cfg['dense_weight'] +
                    rrf_score * fmt_cfg['sparse_weight']
                )
                result_map[content]['sparse_rank'] = rank
                result_map[content]['sparse_score'] = rrf_score
                result_map[content]['retrieval_types'].append('sparse')
                if result.get('collection') not in result_map[content]['collections']:
                    result_map[content]['collections'].append(result.get('collection', 'unknown'))
            else:
                # New document from sparse results
                result_map[content] = {
                    'content': content,
                    'metadata': metadata,
                    'dense_rank': None,
                    'sparse_rank': rank,
                    'dense_score': 0.0,
                    'sparse_score': rrf_score,
                    'combined_score': weighted_score,
                    'retrieval_types': ['sparse'],
                    'collections': [result.get('collection', 'unknown')],
                }

        # Convert to list and sort by combined score
        fused_results = list(result_map.values())
        fused_results.sort(key=lambda x: x['combined_score'], reverse=True)

        # Format for output
        formatted_results = []
        for result in fused_results:
            formatted_results.append({
                'content': result['content'],
                'metadata': result['metadata'],
                'score': result['combined_score'],
                'dense_rank': result['dense_rank'],
                'sparse_rank': result['sparse_rank'],
                'retrieval_types': result['retrieval_types'],
                'collections': result['collections'],
            })

        return formatted_results

    def _should_fallback(self, route_decision: RouteDecision) -> bool:
        """
        Determine if fallback search should be triggered.

        Args:
            route_decision: The routing decision to evaluate

        Returns:
            True if fallback should be triggered
        """
        if not self.fallback_enabled:
            return False

        # Fallback on low confidence or unknown
        low_confidence = route_decision.confidence in [
            ConfidenceLevel.LOW.value,
            ConfidenceLevel.UNKNOWN.value,
        ]

        # Also fallback if doc_type is unknown
        unknown_type = route_decision.doc_type == "unknown" or route_decision.is_unknown

        return low_confidence or unknown_type

    def _get_collections_to_search(
        self,
        route_decision: RouteDecision,
        include_all: bool = False
    ) -> List[str]:
        """
        Get list of collections to search based on routing decision.

        Args:
            route_decision: The routing decision
            include_all: If True, include all collections regardless of routing

        Returns:
            List of document type collections to search
        """
        if include_all or self._should_fallback(route_decision):
            if self.cross_collection_search:
                return self._all_doc_types
            else:
                # Return primary collection plus a few alternatives
                primary = route_decision.doc_type if route_decision.doc_type != "unknown" else "faq"
                alternatives = [dt for dt in self._all_doc_types if dt != primary][:2]
                return [primary] + alternatives

        return [route_decision.doc_type]

    def retrieve(
        self,
        query: str,
        top_k: int = None,
        route_decision: Optional[RouteDecision] = None,
    ) -> RoutedRetrievalResult:
        """
        Retrieve documents using routed retrieval.

        This method:
        1. Gets route decision from QueryRouter (if not provided)
        2. Performs dense search in appropriate collection(s)
        3. Performs sparse search (BM25) in appropriate collection(s)
        4. Fuses results using RRF with per-type weights
        5. Returns fused results with routing info

        Args:
            query: The query string
            top_k: Number of results to return (defaults to config TOP_K_RETRIEVAL)
            route_decision: Optional pre-computed route decision

        Returns:
            RoutedRetrievalResult containing fused results and metadata
        """
        if top_k is None:
            top_k = getattr(rag_config, 'TOP_K_RETRIEVAL', 8)

        # Get route decision if not provided
        if route_decision is None:
            route_decision = self.query_router.route(query)

        # Get retrieval config for the target doc type
        rrf_k, dense_weight, sparse_weight = self._get_retrieval_config(route_decision.doc_type)

        # Determine which collections to search
        collections_to_search = self._get_collections_to_search(route_decision)

        # Collect all dense and sparse results
        all_dense_results: List[Dict[str, Any]] = []
        all_sparse_results: List[Dict[str, Any]] = []

        # Check if route_decision supports filtering (has where_filter attribute from LLMRouter)
        where_filter = getattr(route_decision, 'where_filter', None)
        graded_filters = getattr(route_decision, 'graded_filters', None)
        enhanced_graded_filters = getattr(route_decision, 'enhanced_graded_filters', None)
        use_filter = where_filter is not None and route_decision.confidence in ['high', 'medium']

        # Track filter level and variation type for enhanced fallback
        filter_level = 0
        filter_variation_type = 'none'
        graded_filter_fallback_triggered = False

        # Search each collection
        for doc_type in collections_to_search:
            # Dense search (with or without filter based on route decision)
            if use_filter and doc_type == route_decision.doc_type and enhanced_graded_filters:
                # Use enhanced graded filter fallback - try multiple variation strategies
                dense_results, matched_level, var_type = self._dense_search_with_enhanced_filter(
                    query, doc_type, enhanced_graded_filters, top_k * 2
                )
                if var_type not in ['exact', 'none']:
                    # A fallback variation was used
                    graded_filter_fallback_triggered = True
                filter_level = matched_level if matched_level > filter_level else filter_level
                filter_variation_type = var_type if var_type != 'none' else filter_variation_type
            elif use_filter and doc_type == route_decision.doc_type and graded_filters:
                # Use basic graded filter fallback - try strictest first, fall back to looser
                dense_results, matched_level = self._dense_search_with_graded_filter(
                    query, doc_type, graded_filters, top_k * 2
                )
                if matched_level < len(graded_filters):
                    # Not the strictest level matched, filter fallback was triggered
                    graded_filter_fallback_triggered = True
                filter_level = matched_level if matched_level > filter_level else filter_level
                filter_variation_type = 'basic_fallback'
            elif use_filter and doc_type == route_decision.doc_type:
                # Fall back to original single filter method
                dense_results = self._dense_search_with_filter(
                    query, doc_type, where_filter, top_k * 2
                )
                filter_level = len(graded_filters) if graded_filters else 1
                filter_variation_type = 'single_filter'
            else:
                dense_results = self._dense_search(query, doc_type, top_k * 2)
                filter_variation_type = 'no_filter'
            all_dense_results.extend(dense_results)

            # Sparse search
            sparse_results = self._sparse_search(query, doc_type, top_k * 2)
            all_sparse_results.extend(sparse_results)

        # Deduplicate results by content within each result set
        seen_dense = set()
        unique_dense = []
        for result in all_dense_results:
            if result['content'] not in seen_dense:
                seen_dense.add(result['content'])
                unique_dense.append(result)

        seen_sparse = set()
        unique_sparse = []
        for result in all_sparse_results:
            if result['content'] not in seen_sparse:
                seen_sparse.add(result['content'])
                unique_sparse.append(result)

        # ===== Early fallback trigger based on retrieval quality =====
        # Check quality BEFORE fusion to avoid wasted computation
        quality_ok, quality_reason, quality_info = self._check_retrieval_quality(
            unique_dense, unique_sparse, route_decision
        )

        early_fallback_triggered = False
        if not quality_ok and self.cross_collection_search and len(collections_to_search) < len(self._all_doc_types):
            # Quality is poor before fusion - trigger early fallback
            early_fallback_triggered = True
            self.logger.warning(
                f"Early fallback triggered: {quality_reason} "
                f"(dense={quality_info.get('dense_top_score', 0):.3f}, "
                f"sparse={quality_info.get('sparse_top_score', 0):.3f}, "
                f"combined={quality_info.get('combined_score', 0):.3f})"
            )

            all_dense_full: List[Dict[str, Any]] = []
            all_sparse_full: List[Dict[str, Any]] = []

            # 【改进】优先使用引用过滤进行后备搜索，而不是无过滤的全索引搜索
            # 只有当过滤器也没有结果时，才进行无过滤的全索引搜索
            filter_used_in_fallback = False

            # 尝试使用增强分级过滤器搜索所有文档类型
            if enhanced_graded_filters:
                filter_used_in_fallback = True
                self.logger.info(f"Early fallback: using enhanced graded filters for cross-collection search")
                for dt in self._all_doc_types:
                    # 使用增强分级过滤器搜索（会在过滤器级别之间自动回退）
                    dense_res, matched_level, var_type = self._dense_search_with_enhanced_filter(
                        query, dt, enhanced_graded_filters, top_k * 2
                    )
                    sparse_res = self._sparse_search(query, dt, top_k * 2)
                    all_dense_full.extend(dense_res)
                    all_sparse_full.extend(sparse_res)
            elif graded_filters:
                filter_used_in_fallback = True
                self.logger.info(f"Early fallback: using graded filters for cross-collection search")
                for dt in self._all_doc_types:
                    # 使用分级过滤器搜索（会在过滤器级别之间自动回退）
                    dense_res, matched_level = self._dense_search_with_graded_filter(
                        query, dt, graded_filters, top_k * 2
                    )
                    sparse_res = self._sparse_search(query, dt, top_k * 2)
                    all_dense_full.extend(dense_res)
                    all_sparse_full.extend(sparse_res)
            elif where_filter:
                filter_used_in_fallback = True
                self.logger.info(f"Early fallback: using where_filter for cross-collection search")
                for dt in self._all_doc_types:
                    # 使用单一过滤器搜索
                    dense_res = self._dense_search_with_filter(
                        query, dt, where_filter, top_k * 2
                    )
                    sparse_res = self._sparse_search(query, dt, top_k * 2)
                    all_dense_full.extend(dense_res)
                    all_sparse_full.extend(sparse_res)

            # 如果没有使用过滤器，或者过滤器没有返回足够结果，才进行无过滤的全索引搜索
            if not filter_used_in_fallback or len(all_dense_full) < top_k:
                if filter_used_in_fallback:
                    self.logger.info(f"Early fallback: filters returned {len(all_dense_full)} results, supplementing with unfiltered search")
                    # 保存过滤器结果用于后续合并
                    filtered_dense = list(all_dense_full)
                    filtered_sparse = list(all_sparse_full)
                else:
                    self.logger.info(f"Early fallback: no filters available, using unfiltered cross-collection search")
                    filtered_dense = []
                    filtered_sparse = []

                all_dense_full = []
                all_sparse_full = []

                for dt in self._all_doc_types:
                    dense_res = self._dense_search(query, dt, top_k * 2)
                    sparse_res = self._sparse_search(query, dt, top_k * 2)
                    all_dense_full.extend(dense_res)
                    all_sparse_full.extend(sparse_res)

                # 如果之前有过滤器结果，将其合并（去重）
                if filtered_dense:
                    seen_d = set(r['content'] for r in all_dense_full)
                    for r in filtered_dense:
                        if r['content'] not in seen_d:
                            all_dense_full.append(r)
                            seen_d.add(r['content'])

                    seen_s = set(r['content'] for r in all_sparse_full)
                    for r in filtered_sparse:
                        if r['content'] not in seen_s:
                            all_sparse_full.append(r)
                            seen_s.add(r['content'])

            # Deduplicate full results
            seen_d = set()
            unique_dense = []
            for r in all_dense_full:
                if r['content'] not in seen_d:
                    seen_d.add(r['content'])
                    unique_dense.append(r)

            seen_s = set()
            unique_sparse = []
            for r in all_sparse_full:
                if r['content'] not in seen_s:
                    seen_s.add(r['content'])
                    unique_sparse.append(r)

            collections_to_search = self._all_doc_types

        # Fuse results using RRF
        fused_results = self._fuse_results_rrf(
            dense_results=unique_dense,
            sparse_results=unique_sparse,
            rrf_k=rrf_k,
            dense_weight=dense_weight,
            sparse_weight=sparse_weight,
        )

        # Truncate to top_k
        fused_results = fused_results[:top_k]

        # Fallback to cross-collection search if results are empty or scores are very low
        # Note: early_fallback_triggered may have already done cross-collection search
        fallback_triggered = early_fallback_triggered
        min_score_threshold = 0.01  # Minimum score threshold for fallback
        if not early_fallback_triggered and (not fused_results or (fused_results and fused_results[0]['score'] < min_score_threshold)):
            if self.cross_collection_search and len(collections_to_search) < len(self._all_doc_types):
                # Re-search with all collections
                fallback_triggered = True
                all_dense: List[Dict[str, Any]] = []
                all_sparse: List[Dict[str, Any]] = []

                # 【改进】优先使用引用过滤进行后备搜索，而不是无过滤的全索引搜索
                # 只有当过滤器也没有结果时，才进行无过滤的全索引搜索
                filter_used_in_fallback = False

                # 尝试使用增强分级过滤器搜索所有文档类型
                if enhanced_graded_filters:
                    filter_used_in_fallback = True
                    self.logger.info(f"Late fallback: using enhanced graded filters for cross-collection search")
                    for dt in self._all_doc_types:
                        # 使用增强分级过滤器搜索
                        dense_res, matched_level, var_type = self._dense_search_with_enhanced_filter(
                            query, dt, enhanced_graded_filters, top_k * 2
                        )
                        sparse_res = self._sparse_search(query, dt, top_k * 2)
                        all_dense.extend(dense_res)
                        all_sparse.extend(sparse_res)
                elif graded_filters:
                    filter_used_in_fallback = True
                    self.logger.info(f"Late fallback: using graded filters for cross-collection search")
                    for dt in self._all_doc_types:
                        # 使用分级过滤器搜索
                        dense_res, matched_level = self._dense_search_with_graded_filter(
                            query, dt, graded_filters, top_k * 2
                        )
                        sparse_res = self._sparse_search(query, dt, top_k * 2)
                        all_dense.extend(dense_res)
                        all_sparse.extend(sparse_res)
                elif where_filter:
                    filter_used_in_fallback = True
                    self.logger.info(f"Late fallback: using where_filter for cross-collection search")
                    for dt in self._all_doc_types:
                        # 使用单一过滤器搜索
                        dense_res = self._dense_search_with_filter(
                            query, dt, where_filter, top_k * 2
                        )
                        sparse_res = self._sparse_search(query, dt, top_k * 2)
                        all_dense.extend(dense_res)
                        all_sparse.extend(sparse_res)

                # 如果没有使用过滤器，或者过滤器没有返回足够结果，才进行无过滤的全索引搜索
                if not filter_used_in_fallback or len(all_dense) < top_k:
                    if filter_used_in_fallback:
                        self.logger.info(f"Late fallback: filters returned {len(all_dense)} results, supplementing with unfiltered search")
                        # 保存过滤器结果用于后续合并
                        filtered_dense = list(all_dense)
                        filtered_sparse = list(all_sparse)
                    else:
                        self.logger.info(f"Late fallback: no filters available, using unfiltered cross-collection search")
                        filtered_dense = []
                        filtered_sparse = []

                    all_dense = []
                    all_sparse = []

                    for dt in self._all_doc_types:
                        dense_res = self._dense_search(query, dt, top_k * 2)
                        sparse_res = self._sparse_search(query, dt, top_k * 2)
                        all_dense.extend(dense_res)
                        all_sparse.extend(sparse_res)

                    # 如果之前有过滤器结果，将其合并（去重）
                    if filtered_dense:
                        seen_d = set(r['content'] for r in all_dense)
                        for r in filtered_dense:
                            if r['content'] not in seen_d:
                                all_dense.append(r)
                                seen_d.add(r['content'])

                        seen_s = set(r['content'] for r in all_sparse)
                        for r in filtered_sparse:
                            if r['content'] not in seen_s:
                                all_sparse.append(r)
                                seen_s.add(r['content'])

                # Deduplicate
                seen_d = set()
                unique_d = []
                for r in all_dense:
                    if r['content'] not in seen_d:
                        seen_d.add(r['content'])
                        unique_d.append(r)

                seen_s = set()
                unique_s = []
                for r in all_sparse:
                    if r['content'] not in seen_s:
                        seen_s.add(r['content'])
                        unique_s.append(r)

                # Re-fuse
                fused_results = self._fuse_results_rrf(
                    dense_results=unique_d,
                    sparse_results=unique_s,
                    rrf_k=rrf_k,
                    dense_weight=dense_weight,
                    sparse_weight=sparse_weight,
                )
                fused_results = fused_results[:top_k]
                collections_to_search = self._all_doc_types

                # Update result tracking variables for fusion info
                unique_dense = unique_d
                unique_sparse = unique_s

        # Build fusion info
        fusion_used = {
            'rrf_k': rrf_k,
            'dense_weight': dense_weight,
            'sparse_weight': sparse_weight,
            'dense_count': len(unique_dense),
            'sparse_count': len(unique_sparse),
            'fused_count': len(fused_results),
            'filter_used': use_filter,
            'where_filter': where_filter if use_filter else None,
            'filter_level': filter_level,
            'filter_variation_type': filter_variation_type,
            'graded_filter_fallback_triggered': graded_filter_fallback_triggered,
            'fallback_triggered': fallback_triggered,
            'early_fallback_triggered': early_fallback_triggered,
            'quality_reason': quality_reason if early_fallback_triggered else None,
            'quality_info': quality_info if early_fallback_triggered else {},
        }

        return RoutedRetrievalResult(
            results=fused_results,
            route_decision=route_decision,
            dense_results=unique_dense,
            sparse_results=unique_sparse,
            fusion_used=fusion_used,
            collections_searched=collections_to_search,
            fallback_triggered=fallback_triggered,
            filter_level=filter_level,
            filter_variation_type=filter_variation_type,
            graded_filter_fallback_triggered=graded_filter_fallback_triggered,
        )

    def retrieve_with_trace(
        self,
        query: str,
        top_k: int = None,
    ) -> RetrievalTrace:
        """
        Retrieve documents with detailed trace of the retrieval process.

        This method performs the same retrieval as retrieve() but also captures
        detailed trace information including:
        - Routing decision reasoning
        - Each search operation performed
        - Detailed fusion steps
        - Whether fallback was triggered

        Args:
            query: The query string
            top_k: Number of results to return

        Returns:
            RetrievalTrace containing detailed process information
        """
        if top_k is None:
            top_k = getattr(rag_config, 'TOP_K_RETRIEVAL', 8)

        # Initialize trace
        trace = RetrievalTrace(query=query, route_decision=self.query_router.route(query))

        # Get retrieval config
        doc_type = trace.route_decision.doc_type
        rrf_k, dense_weight, sparse_weight = self._get_retrieval_config(doc_type)

        # Check if fallback should be triggered
        fallback_triggered = self._should_fallback(trace.route_decision)
        trace.fallback_triggered = fallback_triggered

        # Get collections to search
        collections_to_search = self._get_collections_to_search(trace.route_decision)

        # Track fusion steps
        fusion_steps = []

        # Search each collection
        for search_doc_type in collections_to_search:
            # Dense search
            dense_results = self._dense_search(query, search_doc_type, top_k * 2)

            trace.dense_searches.append({
                'doc_type': search_doc_type,
                'query': query,
                'top_k': top_k * 2,
                'result_count': len(dense_results),
                'results': dense_results[:3],  # First 3 for trace
            })

            # Sparse search
            sparse_results = self._sparse_search(query, search_doc_type, top_k * 2)

            trace.sparse_searches.append({
                'doc_type': search_doc_type,
                'query': query,
                'top_k': top_k * 2,
                'result_count': len(sparse_results),
                'results': sparse_results[:3],  # First 3 for trace
            })

        # Log fusion start
        fusion_steps.append({
            'step': 'start_fusion',
            'rrf_k': rrf_k,
            'dense_weight': dense_weight,
            'sparse_weight': sparse_weight,
            'total_dense': len(trace.dense_searches),
            'total_sparse': len(trace.sparse_searches),
        })

        # Deduplicate
        seen_dense = set()
        unique_dense = []
        for result in trace.dense_searches:
            for r in result.get('results', []):
                if r['content'] not in seen_dense:
                    seen_dense.add(r['content'])
                    unique_dense.append(r)

        seen_sparse = set()
        unique_sparse = []
        for result in trace.sparse_searches:
            for r in result.get('results', []):
                if r['content'] not in seen_sparse:
                    seen_sparse.add(r['content'])
                    unique_sparse.append(r)

        fusion_steps.append({
            'step': 'deduplication',
            'unique_dense': len(unique_dense),
            'unique_sparse': len(unique_sparse),
        })

        # Fuse results
        fused_results = self._fuse_results_rrf(
            dense_results=unique_dense,
            sparse_results=unique_sparse,
            rrf_k=rrf_k,
            dense_weight=dense_weight,
            sparse_weight=sparse_weight,
        )

        fusion_steps.append({
            'step': 'fused_results',
            'total_fused': len(fused_results),
            'top_score': fused_results[0]['score'] if fused_results else None,
        })

        trace.fusion_steps = fusion_steps
        trace.fallback_collections = collections_to_search if fallback_triggered else []

        # Truncate to top_k
        fused_results = fused_results[:top_k]

        # Build final result
        fusion_used = {
            'rrf_k': rrf_k,
            'dense_weight': dense_weight,
            'sparse_weight': sparse_weight,
            'dense_count': len(unique_dense),
            'sparse_count': len(unique_sparse),
            'fused_count': len(fused_results),
        }

        trace.final_result = RoutedRetrievalResult(
            results=fused_results,
            route_decision=trace.route_decision,
            dense_results=unique_dense,
            sparse_results=unique_sparse,
            fusion_used=fusion_used,
            collections_searched=collections_to_search,
        )

        return trace

    def retrieve_multiple_queries(
        self,
        queries: List[str],
        top_k: int = None,
    ) -> List[RoutedRetrievalResult]:
        """
        Retrieve documents for multiple queries.

        Args:
            queries: List of query strings
            top_k: Number of results per query

        Returns:
            List of RoutedRetrievalResult for each query
        """
        return [self.retrieve(query, top_k) for query in queries]

    def get_retrieval_stats(self) -> Dict[str, Any]:
        """
        Get statistics about the retrieval system.

        Returns:
            Dictionary with retrieval system statistics
        """
        stats = {
            'available_collections': self._all_doc_types,
            'fallback_enabled': self.fallback_enabled,
            'cross_collection_search': self.cross_collection_search,
            'default_rrf_k': self._default_rrf_k,
            'default_dense_weight': self._default_dense_weight,
            'default_sparse_weight': self._default_sparse_weight,
            'retrieval_configs': {},
        }

        # Get config for each document type
        for doc_type in self._all_doc_types:
            rrf_k, dense_weight, sparse_weight = self._get_retrieval_config(doc_type)
            stats['retrieval_configs'][doc_type] = {
                'rrf_k': rrf_k,
                'dense_weight': dense_weight,
                'sparse_weight': sparse_weight,
            }

        return stats

    def __repr__(self) -> str:
        """String representation of RoutedRetrievalStrategy."""
        return (
            f"RoutedRetrievalStrategy("
            f"collections={self._all_doc_types}, "
            f"fallback={self.fallback_enabled}, "
            f"cross_collection={self.cross_collection_search})"
        )


# =============================================================================
# Backward Compatibility Wrapper
# =============================================================================

class RoutedRetrievalStrategyCompatible(RoutedRetrievalStrategy):
    """
    Backward-compatible wrapper for RoutedRetrievalStrategy.

    This class provides the same interface as MultiRetriever for drop-in
    replacement. It wraps the routed retrieval to match the MultiRetriever
    interface where queries is a list of strings and results include RRF scores.
    """

    def retrieve(
        self,
        queries: Union[str, List[str]],
        top_k: int = None,
    ) -> List[dict]:
        """
        Retrieve documents for query/queries with backward compatible interface.

        Args:
            queries: A single query string or list of query strings
            top_k: Number of results to return

        Returns:
            List of result dicts with 'content', 'metadata', 'rrf_score', etc.
            Matching the MultiRetriever interface.
        """
        if isinstance(queries, str):
            queries = [queries]

        if top_k is None:
            top_k = getattr(rag_config, 'TOP_K_RETRIEVAL', 8)

        all_results = []

        for query in queries:
            # Get routed retrieval result
            routed_result = super().retrieve(query, top_k * 2)

            # Convert to backward-compatible format
            for result in routed_result.results:
                all_results.append({
                    'content': result['content'],
                    'metadata': result['metadata'],
                    'rrf_score': result['score'],
                    'query': query,
                    'retrieval_types': result['retrieval_types'],
                    'route_decision': routed_result.route_decision.to_dict(),
                })

        return all_results


# =============================================================================
# Module Exports
# =============================================================================

__all__ = [
    "RoutedRetrievalStrategy",
    "RoutedRetrievalStrategyCompatible",
    "RoutedRetrievalResult",
    "RetrievalTrace",
]

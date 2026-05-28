"""
Dynamic Threshold Manager for Retrieval Quality Control

This module provides a dynamic threshold management system that:
- Records historical retrieval outcomes
- Calculates adaptive thresholds based on document type
- Provides thresholds for the quality check mechanism

Author: LLM RAG Team
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import threading

from config import rag_config


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class RetrievalRecord:
    """A single retrieval record for history tracking."""
    query: str
    predicted_doc_type: str
    actual_doc_type: Optional[str]  # None if unknown
    dense_top_score: float
    sparse_top_score: float
    combined_score: float
    was_useful: bool  # User feedback
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class ThresholdResult:
    """Result of threshold calculation."""
    doc_type: str
    threshold: float
    sample_count: int
    percentile_25: Optional[float]
    percentile_10: Optional[float]
    fallback_rate: float


# =============================================================================
# Dynamic Threshold Manager
# =============================================================================

class DynamicThresholdManager:
    """
    Manages dynamic thresholds for retrieval quality checking.

    This class:
    1. Records retrieval outcomes (query, predicted type, scores, usefulness)
    2. Calculates adaptive thresholds per document type
    3. Provides fallback rate statistics per document type

    The threshold is calculated as the 25th percentile of "useful" retrieval
    scores for each document type, ensuring that:
    - High-quality retrievals are not penalized
    - Low-quality retrievals trigger appropriate fallback

    Example:
        >>> manager = DynamicThresholdManager()
        >>> manager.record(
        ...     query="如何办理社保？",
        ...     predicted_doc_type="faq",
        ...     dense_top_score=0.75,
        ...     sparse_top_score=0.65,
        ...     combined_score=0.70,
        ...     was_useful=True
        ... )
        >>> threshold = manager.get_threshold("faq")
        >>> print(f"FAQ threshold: {threshold}")
    """

    LOCK_FILE = "data/dynamic_threshold_lock.json"
    HISTORY_FILE = "data/threshold_history.json"

    def __init__(
        self,
        history_file: Optional[str] = None,
        min_samples_for_adaptive: int = 10,
        default_threshold: float = 0.15,
        percentile_for_threshold: float = 25.0,
    ):
        """
        Initialize the DynamicThresholdManager.

        Args:
            history_file: Path to the history file. Defaults to data/threshold_history.json
            min_samples_for_adaptive: Minimum samples needed before using adaptive threshold
            default_threshold: Default threshold when not enough samples
            percentile_for_threshold: Percentile to use for threshold calculation
        """
        self.history_file = Path(history_file or self.HISTORY_FILE)
        self.min_samples_for_adaptive = min_samples_for_adaptive
        self.default_threshold = default_threshold
        self.percentile_for_threshold = percentile_for_threshold

        # In-memory storage
        self._records: List[RetrievalRecord] = []
        self._lock = threading.Lock()

        # Load existing history
        self._load_history()

    def _load_history(self) -> None:
        """Load history from file."""
        if not self.history_file.exists():
            return

        try:
            with open(self.history_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
                records_data = data.get('records', [])
                for r in records_data:
                    self._records.append(RetrievalRecord(
                        query=r['query'],
                        predicted_doc_type=r['predicted_doc_type'],
                        actual_doc_type=r.get('actual_doc_type'),
                        dense_top_score=r['dense_top_score'],
                        sparse_top_score=r['sparse_top_score'],
                        combined_score=r['combined_score'],
                        was_useful=r['was_useful'],
                        timestamp=r.get('timestamp', datetime.now().isoformat())
                    ))
        except (json.JSONDecodeError, KeyError) as e:
            # If file is corrupted, start fresh
            pass

    def _save_history(self) -> None:
        """Save history to file."""
        self.history_file.parent.mkdir(parents=True, exist_ok=True)

        data = {
            'records': [
                {
                    'query': r.query,
                    'predicted_doc_type': r.predicted_doc_type,
                    'actual_doc_type': r.actual_doc_type,
                    'dense_top_score': r.dense_top_score,
                    'sparse_top_score': r.sparse_top_score,
                    'combined_score': r.combined_score,
                    'was_useful': r.was_useful,
                    'timestamp': r.timestamp
                }
                for r in self._records[-1000:]  # Keep last 1000 records
            ]
        }

        with open(self.history_file, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def record(
        self,
        query: str,
        predicted_doc_type: str,
        actual_doc_type: Optional[str] = None,
        dense_top_score: float = 0.0,
        sparse_top_score: float = 0.0,
        combined_score: float = 0.0,
        was_useful: bool = False,
    ) -> None:
        """
        Record a retrieval outcome for threshold learning.

        Args:
            query: The original query
            predicted_doc_type: The doc type that was routed to
            actual_doc_type: The actual doc type of retrieved content (if known)
            dense_top_score: Top dense retrieval score
            sparse_top_score: Top sparse retrieval score
            combined_score: Combined quality score
            was_useful: Whether this retrieval was useful (user feedback)
        """
        record = RetrievalRecord(
            query=query,
            predicted_doc_type=predicted_doc_type,
            actual_doc_type=actual_doc_type,
            dense_top_score=dense_top_score,
            sparse_top_score=sparse_top_score,
            combined_score=combined_score,
            was_useful=was_useful,
        )

        with self._lock:
            self._records.append(record)
            # Save periodically (every 10 records)
            if len(self._records) % 10 == 0:
                self._save_history()

    def record_from_retrieval_result(
        self,
        query: str,
        predicted_doc_type: str,
        retrieval_result: Any,  # RoutedRetrievalResult
        was_useful: bool = False,
    ) -> None:
        """
        Record a retrieval outcome from a RoutedRetrievalResult.

        Args:
            query: The original query
            predicted_doc_type: The doc type that was routed to
            retrieval_result: RoutedRetrievalResult from retrieve()
            was_useful: Whether this retrieval was useful (user feedback)
        """
        fusion_info = retrieval_result.fusion_used or {}
        quality_info = fusion_info.get('quality_info', {})

        self.record(
            query=query,
            predicted_doc_type=predicted_doc_type,
            actual_doc_type=None,  # Not easily determinable
            dense_top_score=quality_info.get('dense_top_score', 0.0),
            sparse_top_score=quality_info.get('sparse_top_score', 0.0),
            combined_score=quality_info.get('combined_score', 0.0),
            was_useful=was_useful,
        )

    def get_threshold(self, doc_type: str) -> float:
        """
        Get the adaptive threshold for a document type.

        Args:
            doc_type: The document type

        Returns:
            The adaptive threshold (or default if not enough samples)
        """
        scores = self._get_useful_scores(doc_type)

        if len(scores) < self.min_samples_for_adaptive:
            return self.default_threshold

        # Calculate percentile
        threshold = self._percentile(scores, self.percentile_for_threshold)

        # Ensure threshold is within reasonable bounds
        return max(0.05, min(threshold, 0.30))

    def get_all_thresholds(self) -> Dict[str, float]:
        """
        Get adaptive thresholds for all document types.

        Returns:
            Dict mapping doc_type to threshold
        """
        doc_types = set(r.predicted_doc_type for r in self._records)
        return {dt: self.get_threshold(dt) for dt in doc_types}

    def get_threshold_result(self, doc_type: str) -> ThresholdResult:
        """
        Get detailed threshold information for a document type.

        Args:
            doc_type: The document type

        Returns:
            ThresholdResult with detailed statistics
        """
        scores = self._get_useful_scores(doc_type)
        all_scores = [r.combined_score for r in self._records
                      if r.predicted_doc_type == doc_type]

        fallback_count = sum(
            1 for r in self._records
            if r.predicted_doc_type == doc_type and not r.was_useful
        )

        return ThresholdResult(
            doc_type=doc_type,
            threshold=self.get_threshold(doc_type),
            sample_count=len(scores),
            percentile_25=self._percentile(scores, 25) if scores else None,
            percentile_10=self._percentile(scores, 10) if scores else None,
            fallback_rate=fallback_count / len(all_scores) if all_scores else 0.0,
        )

    def get_stats(self) -> Dict[str, Any]:
        """
        Get overall statistics.

        Returns:
            Dict with overall statistics
        """
        total_records = len(self._records)
        if total_records == 0:
            return {
                'total_records': 0,
                'doc_types': [],
                'total_useful': 0,
                'total_not_useful': 0,
            }

        doc_types = set(r.predicted_doc_type for r in self._records)
        total_useful = sum(1 for r in self._records if r.was_useful)

        return {
            'total_records': total_records,
            'doc_types': list(doc_types),
            'total_useful': total_useful,
            'total_not_useful': total_records - total_useful,
            'overall_fallback_rate': (total_records - total_useful) / total_records,
        }

    def _get_useful_scores(self, doc_type: str) -> List[float]:
        """Get combined scores for useful retrievals of a doc type."""
        return [
            r.combined_score
            for r in self._records
            if r.predicted_doc_type == doc_type and r.was_useful
        ]

    @staticmethod
    def _percentile(data: List[float], percentile: float) -> float:
        """Calculate percentile of data."""
        if not data:
            return 0.0
        sorted_data = sorted(data)
        index = (len(sorted_data) - 1) * percentile / 100
        floor_index = int(index)
        ceil_index = min(floor_index + 1, len(sorted_data) - 1)
        weight = index - floor_index
        return sorted_data[floor_index] * (1 - weight) + sorted_data[ceil_index] * weight

    def clear_history(self) -> None:
        """Clear all history (for testing purposes)."""
        with self._lock:
            self._records.clear()
            if self.history_file.exists():
                self.history_file.unlink()


# =============================================================================
# Module-level Singleton
# =============================================================================

_manager_instance: Optional[DynamicThresholdManager] = None
_manager_lock = threading.Lock()


def get_threshold_manager() -> DynamicThresholdManager:
    """
    Get the global DynamicThresholdManager singleton instance.

    Returns:
        The global DynamicThresholdManager instance
    """
    global _manager_instance
    if _manager_instance is None:
        with _manager_lock:
            if _manager_instance is None:
                _manager_instance = DynamicThresholdManager()
    return _manager_instance


def reset_threshold_manager() -> None:
    """Reset the global instance (for testing)."""
    global _manager_instance
    with _manager_lock:
        if _manager_instance is not None:
            _manager_instance.clear_history()
        _manager_instance = None


# =============================================================================
# Module Exports
# =============================================================================

__all__ = [
    "DynamicThresholdManager",
    "RetrievalRecord",
    "ThresholdResult",
    "get_threshold_manager",
    "reset_threshold_manager",
]

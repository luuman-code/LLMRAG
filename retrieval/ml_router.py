"""
ML-Enhanced Query Router

This module provides an ML-enhanced routing system that:
- Uses real ML model for document type classification
- Validates and corrects LLM router decisions using ML predictions
- Supports dynamic threshold prediction based on query difficulty
- Provides alternative doc type suggestions

Author: LLM RAG Team
"""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from config import model_config, rag_config
from models.llm import LLMClient


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class MLRouteDecision:
    """
    Enhanced routing decision with ML features.

    Attributes:
        doc_type: Predicted document type
        confidence: Confidence level (high/medium/low)
        reason: Reasoning for the decision
        threshold_override: Dynamic threshold for this query (optional)
        alternatives: Alternative doc types with scores
        ml_validated: Whether this was validated by ML logic
        ml_model_used: Whether real ML model was used
        generation_time_ms: Time taken for decision
        error: Error message if any
        ml_probs: Type probabilities from ML classifier (type -> probability)
    """
    doc_type: str
    confidence: str
    reason: str
    threshold_override: Optional[float] = None
    alternatives: List[Tuple[str, float]] = field(default_factory=list)
    ml_validated: bool = False
    ml_model_used: bool = False
    generation_time_ms: float = 0.0
    error: Optional[str] = None
    ml_probs: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "doc_type": self.doc_type,
            "confidence": self.confidence,
            "reason": self.reason,
            "threshold_override": self.threshold_override,
            "alternatives": self.alternatives,
            "ml_validated": self.ml_validated,
            "ml_model_used": self.ml_model_used,
            "generation_time_ms": self.generation_time_ms,
            "error": self.error,
            "ml_probs": self.ml_probs,
        }


# =============================================================================
# ML Router Class
# =============================================================================

class MLRouter:
    """
    ML-Enhanced Query Router.

    This class provides:
    1. Real ML model for document type classification
    2. Validation of LLM routing decisions with ML predictions
    3. Dynamic threshold prediction based on query difficulty
    4. Alternative doc type suggestions

    The ML classifier uses sentence-transformers embeddings + Logistic Regression.

    Example:
        >>> router = MLRouter()
        >>> decision = router.route("如何办理社保？")
        >>> print(f"Type: {decision.doc_type}, Threshold: {decision.threshold_override}")
    """

    def __init__(
        self,
        llm_client: Optional[LLMClient] = None,
        enable_validation: bool = True,
        enable_dynamic_threshold: bool = True,
    ):
        """
        Initialize the ML Router.

        Args:
            llm_client: Optional LLM client for advanced features
            enable_validation: Whether to validate LLM decisions with ML predictions
            enable_dynamic_threshold: Whether to use dynamic thresholds
        """
        self.llm = llm_client
        self.enable_validation = enable_validation
        self.enable_dynamic_threshold = enable_dynamic_threshold
        self.ml_classifier = None  # Lazy loaded
        self._ml_available = True

    def _get_ml_classifier(self):
        """Lazy load the ML classifier."""
        if self.ml_classifier is None:
            try:
                from retrieval.ml_classifier import get_ml_classifier
                self.ml_classifier = get_ml_classifier()
            except Exception as e:
                self._ml_available = False
                self.ml_classifier = None
        return self.ml_classifier

    def route(
        self,
        query: str,
        llm_decision: Optional[Any] = None,
    ) -> MLRouteDecision:
        """
        Route a query to appropriate document type with ML enhancement.

        If llm_decision is provided, validates and potentially corrects it using ML.
        Otherwise, uses ML model directly for routing.

        Args:
            query: The query string
            llm_decision: Optional LLM routing decision to validate

        Returns:
            MLRouteDecision with routing decision and metadata
        """
        start_time = time.perf_counter()

        # Try to use ML classifier
        classifier = self._get_ml_classifier()
        ml_available = classifier is not None and classifier.is_trained

        if ml_available and self.enable_validation and llm_decision is not None:
            # Validate LLM decision with ML
            return self._route_with_validation(query, llm_decision, classifier, start_time)
        elif ml_available:
            # Use ML directly
            return self._route_ml_only(query, classifier, start_time)
        else:
            # Fallback to LLM or keyword-based
            return self._route_fallback(query, llm_decision, start_time)

    def _route_with_validation(
        self,
        query: str,
        llm_decision: Any,
        classifier: Any,
        start_time: float,
    ) -> MLRouteDecision:
        """Validate and potentially correct LLM decision with ML."""
        llm_doc_type = getattr(llm_decision, 'doc_type', 'unknown')
        llm_confidence = getattr(llm_decision, 'confidence', 'medium')
        llm_reason = getattr(llm_decision, 'reason', '')

        # Get ML prediction
        try:
            ml_type, ml_scores, ml_threshold = classifier.predict(query)
        except Exception as e:
            # ML prediction failed, fall back to LLM
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            return MLRouteDecision(
                doc_type=llm_doc_type,
                confidence=llm_confidence,
                reason=f"[LLM] {llm_reason}",
                threshold_override=self.enable_dynamic_threshold and ml_threshold,
                ml_validated=False,
                ml_model_used=False,
                generation_time_ms=elapsed_ms,
            )

        # Compare LLM and ML predictions
        ml_score = ml_scores.get(ml_type, 0.0)
        llm_score = ml_scores.get(llm_doc_type, 0.0)
        score_diff = ml_score - llm_score

        # Decision logic
        if llm_confidence == 'high' and score_diff < 0.2:
            # LLM is confident and ML agrees -> trust LLM
            final_type = llm_doc_type
            final_confidence = llm_confidence
            reason = f"[LLM-HIGH] {llm_reason}, ML agrees ({ml_type}:{ml_score:.2f})"
            ml_validated = False
        elif score_diff > 0.3 and llm_confidence in ['low', 'medium']:
            # ML strongly disagrees with LLM -> override
            final_type = ml_type
            final_confidence = 'medium' if ml_score > 0.5 else 'low'
            reason = f"[ML-OVERRIDE] LLM={llm_doc_type}({llm_score:.2f}) -> ML={ml_type}({ml_score:.2f})"
            ml_validated = True
        elif llm_confidence == 'low' and ml_score > 0.4:
            # LLM uncertain but ML has good confidence -> use ML
            final_type = ml_type
            final_confidence = 'medium'
            reason = f"[ML-CONFIRM] {llm_reason}, ML={ml_type}({ml_score:.2f})"
            ml_validated = True
        else:
            # Use LLM but note the disagreement
            final_type = llm_doc_type
            final_confidence = llm_confidence
            reason = f"[LLM] {llm_reason}, ML={ml_type}({ml_score:.2f}) diff={score_diff:.2f}"
            ml_validated = False

        # Get alternatives (top 2 besides predicted)
        alternatives = sorted(
            [(t, s) for t, s in ml_scores.items() if t != final_type],
            key=lambda x: x[1],
            reverse=True
        )[:2]

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        return MLRouteDecision(
            doc_type=final_type,
            confidence=final_confidence,
            reason=reason,
            threshold_override=ml_threshold if self.enable_dynamic_threshold else None,
            alternatives=alternatives,
            ml_validated=ml_validated,
            ml_model_used=True,
            generation_time_ms=elapsed_ms,
            ml_probs=ml_scores,
        )

    def _route_ml_only(
        self,
        query: str,
        classifier: Any,
        start_time: float,
    ) -> MLRouteDecision:
        """Use ML model directly for routing."""
        try:
            ml_type, ml_scores, ml_threshold = classifier.predict(query)
        except Exception as e:
            elapsed_ms = (time.perf_counter() - start_time) * 1000
            return MLRouteDecision(
                doc_type="unknown",
                confidence="low",
                reason=f"ML prediction failed: {str(e)}",
                threshold_override=0.15,
                ml_validated=False,
                ml_model_used=False,
                generation_time_ms=elapsed_ms,
            )

        # Calculate confidence from ML scores
        if ml_scores.get(ml_type, 0) > 0.7:
            confidence = "high"
        elif ml_scores.get(ml_type, 0) > 0.4:
            confidence = "medium"
        else:
            confidence = "low"

        # Get alternatives
        alternatives = sorted(
            [(t, s) for t, s in ml_scores.items() if t != ml_type],
            key=lambda x: x[1],
            reverse=True
        )[:2]

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        return MLRouteDecision(
            doc_type=ml_type,
            confidence=confidence,
            reason=f"[ML] Direct prediction",
            threshold_override=ml_threshold if self.enable_dynamic_threshold else None,
            alternatives=alternatives,
            ml_validated=False,
            ml_model_used=True,
            generation_time_ms=elapsed_ms,
            ml_probs=ml_scores,
        )

    def _route_fallback(
        self,
        query: str,
        llm_decision: Optional[Any],
        start_time: float,
    ) -> MLRouteDecision:
        """Fallback when ML is not available."""
        if llm_decision is not None:
            doc_type = getattr(llm_decision, 'doc_type', 'unknown')
            confidence = getattr(llm_decision, 'confidence', 'medium')
            reason = f"[LLM-FALLBACK] {getattr(llm_decision, 'reason', '')}"
        else:
            doc_type = "unknown"
            confidence = "low"
            reason = "No routing decision available"

        elapsed_ms = (time.perf_counter() - start_time) * 1000

        return MLRouteDecision(
            doc_type=doc_type,
            confidence=confidence,
            reason=reason,
            threshold_override=0.15,
            ml_validated=False,
            ml_model_used=False,
            generation_time_ms=elapsed_ms,
        )

    def batch_route(
        self,
        queries: List[str],
        llm_decisions: Optional[List[Any]] = None,
    ) -> List[MLRouteDecision]:
        """
        Route multiple queries.

        Args:
            queries: List of query strings
            llm_decisions: Optional list of LLM decisions to validate

        Returns:
            List of MLRouteDecision
        """
        if llm_decisions is None:
            llm_decisions = [None] * len(queries)

        return [
            self.route(query, llm_decision)
            for query, llm_decision in zip(queries, llm_decisions)
        ]

    def get_routing_stats(self, queries: List[str]) -> Dict[str, Any]:
        """
        Get routing statistics for a list of queries.

        Args:
            queries: List of queries to analyze

        Returns:
            Dictionary with routing statistics
        """
        decisions = self.batch_route(queries)

        stats = {
            "total_queries": len(queries),
            "by_doc_type": defaultdict(int),
            "by_confidence": defaultdict(int),
            "ml_validated_count": 0,
            "ml_model_used_count": 0,
        }

        for decision in decisions:
            stats["by_doc_type"][decision.doc_type] += 1
            stats["by_confidence"][decision.confidence] += 1
            if decision.ml_validated:
                stats["ml_validated_count"] += 1
            if decision.ml_model_used:
                stats["ml_model_used_count"] += 1

        return dict(stats)

    def get_classifier_info(self) -> Dict[str, Any]:
        """Get information about the ML classifier."""
        classifier = self._get_ml_classifier()
        if classifier:
            return classifier.get_model_info()
        return {"is_trained": False, "error": "Classifier not available"}


# =============================================================================
# Module Exports
# =============================================================================

__all__ = [
    "MLRouter",
    "MLRouteDecision",
]

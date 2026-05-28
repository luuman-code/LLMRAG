"""
ML Router Optimizer - Continuous Learning and Improvement

This module provides tools for continuous ML model optimization:
1. Feedback collection and analysis
2. Online learning from user feedback
3. Periodic model retraining
4. A/B testing between LLM and ML routing
5. Performance monitoring and alerting

Author: LLM RAG Team
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import threading

from config import rag_config


# =============================================================================
# Data Classes
# =============================================================================

@dataclass
class FeedbackEntry:
    """
    User feedback entry for routing with complete retrieval information.

    This class stores all information needed for:
    1. Analyzing routing accuracy
    2. Building training samples for ML model
    3. Contrastive learning on query-type relationships
    """
    query: str
    llm_predicted: str
    ml_predicted: str
    final_decision: str  # Which was used
    retrieval_quality: float  # User rating 0-1 (explicit) or inferred 0-1 (implicit)
    was_ml_override: bool
    timestamp: str = field(default_factory=lambda: time.strftime("%Y-%m-%d %H:%M:%S"))

    # Extended fields for ML optimization
    ml_probs: Dict[str, float] = field(default_factory=dict)  # Type -> probability
    top_score: float = 0.0  # Top retrieval candidate score
    fallback_triggered: bool = False  # Whether fallback was triggered
    coarse_score: float = 0.0  # Top coarse rank score
    fine_score: float = 0.0  # Top fine rank score
    has_answer: bool = False  # Whether answer was found
    num_candidates: int = 0  # Number of candidates returned
    routing_confidence: str = "unknown"  # LLM confidence level


@dataclass
class OptimizationReport:
    """Report of ML optimization status."""
    total_feedback: int
    recent_accuracy: float
    llm_vs_ml_accuracy: Dict[str, float]
    problematic_queries: List[Dict[str, Any]]
    recommended_training_samples: List[Tuple[str, str]]  # (query, doc_type)
    model_version: str


# =============================================================================
# Feedback Collector
# =============================================================================

class FeedbackCollector:
    """
    Collects and stores user feedback on routing decisions.

    This allows for:
    1. Tracking which routing decision was correct
    2. Identifying problematic query patterns
    3. Generating training data for model improvement
    """

    FEEDBACK_DIR = Path("data/routing_feedback")
    FEEDBACK_FILE = FEEDBACK_DIR / "feedback.json"
    MODEL_VERSION_FILE = FEEDBACK_DIR / "model_version.txt"

    def __init__(self):
        self._lock = threading.Lock()
        self._feedback: List[FeedbackEntry] = []
        self.FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
        self._load_feedback()

    def _load_feedback(self) -> None:
        """Load feedback from disk."""
        if not self.FEEDBACK_FILE.exists():
            return

        try:
            with open(self.FEEDBACK_FILE, 'r', encoding='utf-8') as f:
                data = json.load(f)
                for entry in data:
                    self._feedback.append(FeedbackEntry(
                        query=entry['query'],
                        llm_predicted=entry['llm_predicted'],
                        ml_predicted=entry['ml_predicted'],
                        final_decision=entry['final_decision'],
                        retrieval_quality=entry.get('retrieval_quality', 0.5),
                        was_ml_override=entry.get('was_ml_override', False),
                        timestamp=entry.get('timestamp', time.strftime("%Y-%m-%d %H:%M:%S")),
                        # Extended fields
                        ml_probs=entry.get('ml_probs', {}),
                        top_score=entry.get('top_score', 0.0),
                        fallback_triggered=entry.get('fallback_triggered', False),
                        coarse_score=entry.get('coarse_score', 0.0),
                        fine_score=entry.get('fine_score', 0.0),
                        has_answer=entry.get('has_answer', False),
                        num_candidates=entry.get('num_candidates', 0),
                        routing_confidence=entry.get('routing_confidence', 'unknown'),
                    ))
        except (json.JSONDecodeError, KeyError):
            pass

    def _save_feedback(self) -> None:
        """Save feedback to disk."""
        with open(self.FEEDBACK_FILE, 'w', encoding='utf-8') as f:
            data = [
                {
                    'query': e.query,
                    'llm_predicted': e.llm_predicted,
                    'ml_predicted': e.ml_predicted,
                    'final_decision': e.final_decision,
                    'retrieval_quality': e.retrieval_quality,
                    'was_ml_override': e.was_ml_override,
                    'timestamp': e.timestamp,
                    # Extended fields
                    'ml_probs': e.ml_probs,
                    'top_score': e.top_score,
                    'fallback_triggered': e.fallback_triggered,
                    'coarse_score': e.coarse_score,
                    'fine_score': e.fine_score,
                    'has_answer': e.has_answer,
                    'num_candidates': e.num_candidates,
                    'routing_confidence': e.routing_confidence,
                }
                for e in self._feedback[-1000:]  # Keep last 1000
            ]
            json.dump(data, f, ensure_ascii=False, indent=2)

    def record(
        self,
        query: str,
        llm_predicted: str,
        ml_predicted: str,
        final_decision: str,
        retrieval_quality: float = 0.5,
        was_ml_override: bool = False,
        ml_probs: Optional[Dict[str, float]] = None,
        top_score: float = 0.0,
        fallback_triggered: bool = False,
        coarse_score: float = 0.0,
        fine_score: float = 0.0,
        has_answer: bool = False,
        num_candidates: int = 0,
        routing_confidence: str = "unknown",
    ) -> None:
        """
        Record user feedback on routing decision with complete retrieval info.

        Args:
            query: The user query
            llm_predicted: LLM's predicted doc type
            ml_predicted: ML's predicted doc type
            final_decision: The final routing decision used
            retrieval_quality: User rating of retrieval quality (0-1)
            was_ml_override: Whether ML overrode LLM's decision
            ml_probs: Dict of type -> probability from ML classifier
            top_score: Top retrieval candidate RRF score
            fallback_triggered: Whether cross-collection fallback was triggered
            coarse_score: Top coarse rank score
            fine_score: Top fine rank score
            has_answer: Whether answer was found in retrieval
            num_candidates: Number of candidates returned
            routing_confidence: LLM confidence level (high/medium/low)
        """
        entry = FeedbackEntry(
            query=query,
            llm_predicted=llm_predicted,
            ml_predicted=ml_predicted,
            final_decision=final_decision,
            retrieval_quality=retrieval_quality,
            was_ml_override=was_ml_override,
            ml_probs=ml_probs or {},
            top_score=top_score,
            fallback_triggered=fallback_triggered,
            coarse_score=coarse_score,
            fine_score=fine_score,
            has_answer=has_answer,
            num_candidates=num_candidates,
            routing_confidence=routing_confidence,
        )

        with self._lock:
            self._feedback.append(entry)
            if len(self._feedback) % 10 == 0:
                self._save_feedback()

    def get_recent_feedback(self, n: int = 100) -> List[FeedbackEntry]:
        """Get n most recent feedback entries."""
        return self._feedback[-n:]

    def get_problematic_queries(self, threshold: float = 0.3) -> List[Dict[str, Any]]:
        """Get queries where routing was likely wrong (low quality score)."""
        problematic = []
        for entry in self._feedback:
            if entry.retrieval_quality < threshold:
                # Determine which routing was likely wrong
                if entry.was_ml_override:
                    likely_wrong = entry.ml_predicted
                else:
                    likely_wrong = entry.llm_predicted

                problematic.append({
                    'query': entry.query,
                    'likely_wrong_type': likely_wrong,
                    'quality_score': entry.retrieval_quality,
                    'final_decision': entry.final_decision,
                })
        return problematic

    def generate_training_data(self) -> List[Tuple[str, str]]:
        """
        Generate new training samples from confirmed feedback.

        This method automatically identifies high-quality training data by:
        1. Checking retrieval quality indicators (RRF score, has_answer, no fallback)
        2. Only generating training data when ML prediction differs from final type

        This ensures ML learns from cases where it made mistakes, improving its
        ability to predict the correct document type for queries.

        Returns:
            List of (query, doc_type) tuples for training
        """
        new_samples = []
        confirmed_queries = set()

        for entry in self._feedback:
            query = entry.query
            if query in confirmed_queries:
                continue

            # ===== Condition 1: High retrieval quality (automated check) =====
            # Retrieval is considered high quality when:
            # - RRF top score is high (> 0.5 indicates good retrieval)
            # - has_answer = True means we found an answer
            # - fallback_triggered = False means no cross-collection search was needed
            quality_indicators = (
                entry.top_score > 0.5 and
                entry.has_answer and
                not entry.fallback_triggered
            )

            if not quality_indicators:
                continue

            # ===== Condition 2: ML prediction differs from final type =====
            # When they differ, ML either:
            # - Correctly overrode LLM (ML was right)
            # - Incorrectly overrode LLM (ML was wrong)
            # - Should have overridden LLM but didn't (ML was wrong)
            # In all cases, ML needs to learn from the final (correct) type
            if entry.ml_predicted != entry.final_decision:
                # Use the final type (where answer was found) as training label
                new_samples.append((query, entry.final_decision))
                confirmed_queries.add(query)

        return new_samples

    def get_stats(self) -> Dict[str, Any]:
        """Get feedback statistics including training data availability."""
        if not self._feedback:
            return {
                'total': 0,
                'avg_quality': 0,
                'ml_override_rate': 0,
                'by_type': {},
                'training_candidates': 0,
            }

        recent = self._feedback[-100:]
        avg_quality = sum(e.retrieval_quality for e in recent) / len(recent)
        ml_override_count = sum(1 for e in recent if e.was_ml_override)

        # Count training candidates based on new criteria
        training_candidates = len(self.generate_training_data())

        by_type = defaultdict(lambda: {'total': 0, 'avg_quality': 0})
        for entry in recent:
            by_type[entry.final_decision]['total'] += 1
            by_type[entry.final_decision]['avg_quality'] += entry.retrieval_quality

        for doc_type in by_type:
            if by_type[doc_type]['total'] > 0:
                by_type[doc_type]['avg_quality'] /= by_type[doc_type]['total']

        return {
            'total': len(self._feedback),
            'recent_count': len(recent),
            'avg_quality': avg_quality,
            'ml_override_rate': ml_override_count / len(recent) if recent else 0,
            'by_type': dict(by_type),
            'training_candidates': training_candidates,
        }


# =============================================================================
# ML Model Trainer
# =============================================================================

class MLModelTrainer:
    """
    Handles periodic retraining of the ML model.

    This class:
    1. Collects new training data from feedback
    2. Retrains the classifier with expanded data
    3. Validates the new model before deployment
    4. Tracks model versions
    """

    def __init__(self, ml_classifier):
        self.classifier = ml_classifier
        self.feedback_collector = FeedbackCollector()
        self._model_version = self._load_version()

    def _load_version(self) -> str:
        """Load current model version."""
        version_file = FeedbackCollector.FEEDBACK_DIR / "model_version.txt"
        if version_file.exists():
            return version_file.read_text().strip()
        return "v1.0"

    def _save_version(self, version: str) -> None:
        """Save model version."""
        FeedbackCollector.FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
        (FeedbackCollector.FEEDBACK_DIR / "model_version.txt").write_text(version)

    def should_retrain(self) -> bool:
        """
        Determine if model should be retrained.

        Returns:
            True if retraining is recommended
        """
        stats = self.feedback_collector.get_stats()
        new_samples = self.feedback_collector.generate_training_data()

        # Retrain if:
        # 1. We have 20+ new training samples
        # 2. Or 100+ total feedback entries
        # 3. Or average quality dropped below 0.6
        return (
            len(new_samples) >= 20 or
            stats['total'] >= 100 or
            stats['avg_quality'] < 0.6
        )

    def retrain(self) -> Tuple[bool, str]:
        """
        Retrain the ML model with new data.

        Returns:
            Tuple of (success, message)
        """
        from retrieval.ml_classifier import TRAINING_DATA, get_ml_classifier

        new_samples = self.feedback_collector.generate_training_data()
        if len(new_samples) < 10:
            return False, f"Not enough new samples ({len(new_samples)}) for retraining"

        # Combine with existing training data
        combined_data = TRAINING_DATA + new_samples

        # Retrain
        try:
            # Reset classifier
            from retrieval.ml_classifier import reset_ml_classifier
            reset_ml_classifier()

            # Get fresh classifier and train
            classifier = get_ml_classifier()
            metrics = classifier.train(combined_data)

            # Update version
            old_version = self._model_version
            major, minor = old_version.lstrip('v').split('.')
            new_version = f"v{major}.{int(minor) + 1}"
            self._model_version = new_version
            self._save_version(new_version)

            return True, f"Retrained {old_version} -> {new_version}, Accuracy: {metrics.accuracy:.2%}"
        except Exception as e:
            return False, f"Retrain failed: {str(e)}"

    def incremental_train(self) -> Tuple[bool, str]:
        """
        Incrementally train the ML model using buffered feedback samples.

        This is more efficient than full retrain when only a small number
        of new samples are available. It adds feedback samples to the
        classifier's buffer and triggers incremental training when the
        buffer reaches a threshold.

        Returns:
            Tuple of (success, message)
        """
        new_samples = self.feedback_collector.generate_training_data()
        if not new_samples:
            return False, "No new training samples from feedback"

        # Add samples to classifier's buffer
        classifier = self.classifier
        if classifier is None:
            from retrieval.ml_classifier import get_ml_classifier
            classifier = get_ml_classifier()

        buffer_size_before = classifier.get_buffer_size()
        classifier.add_training_samples(new_samples)
        buffer_size_after = classifier.get_buffer_size()

        # Check if we should trigger incremental training
        if buffer_size_after >= classifier._incremental_buffer_size:
            # Buffer is full, trigger incremental training
            return classifier.incremental_train()
        else:
            return True, f"Added {len(new_samples)} samples to buffer ({buffer_size_before} -> {buffer_size_after}). Will train when buffer reaches {classifier._incremental_buffer_size} samples."

    def get_optimization_report(self) -> OptimizationReport:
        """Generate optimization report."""
        from retrieval.ml_classifier import TRAINING_DATA

        stats = self.feedback_collector.get_stats()
        problematic = self.feedback_collector.get_problematic_queries()
        new_samples = self.feedback_collector.generate_training_data()

        # Calculate per-type accuracy
        recent = self.feedback_collector.get_recent_feedback(100)
        llm_correct = defaultdict(int)
        ml_correct = defaultdict(int)
        type_total = defaultdict(int)

        for entry in recent:
            type_total[entry.final_decision] += 1
            if entry.llm_predicted == entry.final_decision:
                llm_correct[entry.final_decision] += 1
            if entry.ml_predicted == entry.final_decision:
                ml_correct[entry.final_decision] += 1

        llm_vs_ml = {}
        for doc_type in type_total:
            total = type_total[doc_type]
            llm_acc = llm_correct[doc_type] / total if total > 0 else 0
            ml_acc = ml_correct[doc_type] / total if total > 0 else 0
            llm_vs_ml[doc_type] = {'llm': llm_acc, 'ml': ml_acc, 'total': total}

        # Identify missing types
        existing_queries = set(q for q, _ in TRAINING_DATA)
        recommended = [
            (q, t) for q, t in new_samples
            if q not in existing_queries and len(recommended) < 50
        ]

        return OptimizationReport(
            total_feedback=stats['total'],
            recent_accuracy=stats['avg_quality'],
            llm_vs_ml_accuracy=llm_vs_ml,
            problematic_queries=problematic[:20],
            recommended_training_samples=recommended,
            model_version=self._model_version,
        )

    def generate_contrastive_samples(self, max_pairs: int = 100) -> List[Tuple[str, str, int]]:
        """
        Generate contrastive learning samples from feedback.

        Contrastive learning helps the model learn better representations by:
        1. Grouping similar queries of the same type (positive pairs)
        2. Separating different query types (negative pairs)

        Args:
            max_pairs: Maximum number of contrastive pairs to generate

        Returns:
            List of (query1, query2, same_type) tuples where:
            - query1: First query string
            - query2: Second query string
            - same_type: 1 if same type (positive), 0 if different type (negative)
        """
        from retrieval.ml_classifier import TRAINING_DATA

        # Combine training data and feedback samples
        all_samples = list(TRAINING_DATA)
        feedback_samples = self.feedback_collector.generate_training_data()
        for q, t in feedback_samples:
            if (q, t) not in all_samples:
                all_samples.append((q, t))

        # Group queries by type
        queries_by_type = defaultdict(list)
        for query, doc_type in all_samples:
            queries_by_type[doc_type].append(query)

        # Generate positive pairs (same type) and negative pairs (different type)
        positive_pairs = []
        negative_pairs = []

        doc_types = list(queries_by_type.keys())

        for doc_type in doc_types:
            queries = queries_by_type[doc_type]
            # Generate positive pairs within same type
            for i in range(len(queries)):
                for j in range(i + 1, len(queries)):
                    if len(positive_pairs) < max_pairs // 2:
                        positive_pairs.append((queries[i], queries[j], 1))

            # Generate negative pairs with different types
            for other_type in doc_types:
                if other_type != doc_type and len(negative_pairs) < max_pairs // 2:
                    for q1 in queries[:3]:  # Limit per type combination
                        for q2 in queries_by_type[other_type][:3]:
                            if len(negative_pairs) < max_pairs // 2:
                                negative_pairs.append((q1, q2, 0))

        # Combine and shuffle
        all_pairs = positive_pairs + negative_pairs
        import random
        random.shuffle(all_pairs)

        return all_pairs[:max_pairs]

    def get_contrastive_learning_stats(self) -> Dict[str, Any]:
        """
        Get statistics about contrastive learning samples.

        Returns:
            Dict with contrastive sample statistics
        """
        samples = self.generate_contrastive_samples(max_pairs=1000)

        same_type_count = sum(1 for _, _, label in samples if label == 1)
        diff_type_count = sum(1 for _, _, label in samples if label == 0)

        return {
            'total_pairs': len(samples),
            'same_type_pairs': same_type_count,
            'different_type_pairs': diff_type_count,
            'positive_ratio': same_type_count / len(samples) if samples else 0,
        }


# =============================================================================
# A/B Testing Manager
# =============================================================================

class ABTestManager:
    """
    Manages A/B testing between LLM and ML routing.

    This allows controlled comparison of routing approaches.
    """

    def __init__(self):
        self.experiments: Dict[str, Dict] = {}
        self._load_experiments()

    def _load_experiments(self) -> None:
        """Load experiments from disk."""
        exp_file = FeedbackCollector.FEEDBACK_DIR / "ab_experiments.json"
        if exp_file.exists():
            try:
                with open(exp_file, 'r', encoding='utf-8') as f:
                    self.experiments = json.load(f)
            except json.JSONDecodeError:
                pass

    def _save_experiments(self) -> None:
        """Save experiments to disk."""
        FeedbackCollector.FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
        with open(FeedbackCollector.FEEDBACK_DIR / "ab_experiments.json", 'w') as f:
            json.dump(self.experiments, f, ensure_ascii=False, indent=2)

    def record_outcome(
        self,
        experiment_id: str,
        approach: str,  # "llm" or "ml"
        query: str,
        quality_score: float,
    ) -> None:
        """Record the outcome of an A/B test."""
        if experiment_id not in self.experiments:
            self.experiments[experiment_id] = {
                'llm_scores': [],
                'ml_scores': [],
                'llm_count': 0,
                'ml_count': 0,
            }

        exp = self.experiments[experiment_id]
        if approach == "llm":
            exp['llm_scores'].append(quality_score)
            exp['llm_count'] += 1
        else:
            exp['ml_scores'].append(quality_score)
            exp['ml_count'] += 1

        self._save_experiments()

    def get_results(self, experiment_id: str) -> Optional[Dict]:
        """Get A/B test results."""
        if experiment_id not in self.experiments:
            return None

        exp = self.experiments[experiment_id]
        llm_avg = sum(exp['llm_scores']) / len(exp['llm_scores']) if exp['llm_scores'] else 0
        ml_avg = sum(exp['ml_scores']) / len(exp['ml_scores']) if exp['ml_scores'] else 0

        return {
            'experiment_id': experiment_id,
            'llm': {
                'count': exp['llm_count'],
                'avg_quality': llm_avg,
            },
            'ml': {
                'count': exp['ml_count'],
                'avg_quality': ml_avg,
            },
            'winner': 'ml' if ml_avg > llm_avg else 'llm' if llm_avg > ml_avg else 'tie',
            'improvement': abs(ml_avg - llm_avg) / max(llm_avg, 0.01) if llm_avg > 0 else 0,
        }


# =============================================================================
# Singleton Instances
# =============================================================================

_feedback_collector: Optional[FeedbackCollector] = None


def get_feedback_collector() -> FeedbackCollector:
    """Get global feedback collector instance."""
    global _feedback_collector
    if _feedback_collector is None:
        _feedback_collector = FeedbackCollector()
    return _feedback_collector


# =============================================================================
# Module Exports
# =============================================================================

__all__ = [
    "FeedbackCollector",
    "MLModelTrainer",
    "ABTestManager",
    "get_feedback_collector",
    "FeedbackEntry",
    "OptimizationReport",
]

"""
Multi-Type Test Manager
Manages test sets for multiple document types and generates cross-type comparison reports
"""

import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Callable
from collections import defaultdict

from tests.auto_test_engine import TestResult


# Type alias for test dataset dictionary
TestDataset = Dict[str, Any]


@dataclass
class TypeTestResults:
    """Test results for a specific document type"""
    doc_type: str
    test_results: List[TestResult]
    scores: List[Dict]
    summary: Dict
    metadata: Dict

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "doc_type": self.doc_type,
            "test_results": [r.to_dict() if hasattr(r, 'to_dict') else r for r in self.test_results],
            "scores": self.scores,
            "summary": self.summary,
            "metadata": self.metadata
        }


@dataclass
class ComparisonReport:
    """Cross-type comparison report"""
    avg_precision_by_type: Dict[str, float] = field(default_factory=dict)
    avg_recall_by_type: Dict[str, float] = field(default_factory=dict)
    avg_f1_by_type: Dict[str, float] = field(default_factory=dict)
    avg_score_by_type: Dict[str, float] = field(default_factory=dict)
    total_questions_by_type: Dict[str, int] = field(default_factory=dict)
    success_rate_by_type: Dict[str, float] = field(default_factory=dict)
    most_common_failures: Dict[str, List[str]] = field(default_factory=dict)
    best_type: str = ""
    worst_type: str = ""
    overall_avg_f1: float = 0.0
    overall_avg_precision: float = 0.0
    overall_avg_recall: float = 0.0

    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            "avg_precision_by_type": self.avg_precision_by_type,
            "avg_recall_by_type": self.avg_recall_by_type,
            "avg_f1_by_type": self.avg_f1_by_type,
            "avg_score_by_type": self.avg_score_by_type,
            "total_questions_by_type": self.total_questions_by_type,
            "success_rate_by_type": self.success_rate_by_type,
            "most_common_failures": self.most_common_failures,
            "best_type": self.best_type,
            "worst_type": self.worst_type,
            "overall_avg_f1": self.overall_avg_f1,
            "overall_avg_precision": self.overall_avg_precision,
            "overall_avg_recall": self.overall_avg_recall
        }

    def print_summary(self) -> str:
        """Generate a human-readable summary"""
        lines = [
            "=" * 60,
            "Cross-Type Comparison Report",
            "=" * 60,
            "",
            "Overall Metrics:",
            f"  Average Precision: {self.overall_avg_precision:.4f}",
            f"  Average Recall: {self.overall_avg_recall:.4f}",
            f"  Average F1: {self.overall_avg_f1:.4f}",
            "",
            "Metrics by Document Type:",
            "-" * 40
        ]

        for doc_type in sorted(self.avg_f1_by_type.keys()):
            lines.append(f"  {doc_type}:")
            lines.append(f"    Precision: {self.avg_precision_by_type.get(doc_type, 0):.4f}")
            lines.append(f"    Recall: {self.avg_recall_by_type.get(doc_type, 0):.4f}")
            lines.append(f"    F1: {self.avg_f1_by_type.get(doc_type, 0):.4f}")
            lines.append(f"    Questions: {self.total_questions_by_type.get(doc_type, 0)}")
            lines.append(f"    Success Rate: {self.success_rate_by_type.get(doc_type, 0):.2%}")
            lines.append("")

        lines.extend([
            "-" * 40,
            f"Best Performing Type: {self.best_type}",
            f"Worst Performing Type: {self.worst_type}",
            "=" * 60
        ])

        return "\n".join(lines)


class MultiTypeTestManager:
    """Manages test sets for multiple document types"""

    def __init__(self, test_dir: str = "data/tests"):
        """Initialize the multi-type test manager

        Args:
            test_dir: Base directory for test data
        """
        self.test_dir = test_dir
        self.test_sets: Dict[str, TestDataset] = {}  # doc_type -> test set
        self._type_test_results: Dict[str, TypeTestResults] = {}

    def register_test_set(self, doc_type: str, test_dataset: TestDataset):
        """Register a test set for a document type

        Args:
            doc_type: Document type identifier (e.g., "policy", "faq")
            test_dataset: Test dataset dictionary containing metadata and questions
        """
        if not doc_type:
            raise ValueError("doc_type cannot be empty")

        if "questions" not in test_dataset:
            raise ValueError("test_dataset must contain 'questions' field")

        self.test_sets[doc_type] = test_dataset

    def get_test_set(self, doc_type: str) -> Optional[TestDataset]:
        """Get test set for a document type

        Args:
            doc_type: Document type identifier

        Returns:
            Test dataset if found, None otherwise
        """
        return self.test_sets.get(doc_type)

    def load_test_set_from_file(self, doc_type: str, file_path: str) -> TestDataset:
        """Load a test set from a JSON file and register it

        Args:
            doc_type: Document type identifier
            file_path: Path to the test dataset JSON file

        Returns:
            Loaded test dataset

        Raises:
            FileNotFoundError: If file does not exist
            json.JSONDecodeError: If file is not valid JSON
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Test dataset file not found: {file_path}")

        with open(file_path, 'r', encoding='utf-8') as f:
            test_dataset = json.load(f)

        self.register_test_set(doc_type, test_dataset)
        return test_dataset

    def run_tests(
        self,
        doc_type: str,
        pipeline,
        test_documents: List[str] = None,
        progress_callback: Callable[[int, int, Dict], None] = None
    ) -> TypeTestResults:
        """Run tests for a specific document type

        Args:
            doc_type: Document type to run tests for
            pipeline: RAG pipeline instance
            test_documents: Optional list of test document paths
            progress_callback: Optional progress callback function

        Returns:
            TypeTestResults containing test results, scores, and summary

        Raises:
            ValueError: If doc_type is not registered
        """
        if doc_type not in self.test_sets:
            raise ValueError(f"Test set not registered for doc_type: {doc_type}")

        from tests.auto_test_engine import AutoTestEngine

        test_dataset = self.test_sets[doc_type]
        engine = AutoTestEngine(rag_system=pipeline)

        results = engine.run_full_test(
            test_dataset=test_dataset,
            test_documents=test_documents,
            progress_callback=progress_callback
        )

        # Convert to TypeTestResults
        test_results = [
            TestResult(**r) if isinstance(r, dict) else r
            for r in results.get("test_results", [])
        ]

        type_results = TypeTestResults(
            doc_type=doc_type,
            test_results=test_results,
            scores=results.get("scores", {}).get("scores", []),
            summary=results.get("summary", {}),
            metadata=results.get("metadata", {})
        )

        self._type_test_results[doc_type] = type_results
        return type_results

    def run_all_tests(
        self,
        pipeline,
        test_documents: Dict[str, List[str]] = None,
        progress_callback: Callable[[str, int, int, Dict], None] = None
    ) -> Dict[str, TypeTestResults]:
        """Run tests for all registered document types

        Args:
            pipeline: RAG pipeline instance
            test_documents: Optional dict mapping doc_type to list of document paths
            progress_callback: Optional progress callback with signature (doc_type, current, total, result)

        Returns:
            Dict mapping doc_type to TypeTestResults
        """
        results = {}
        doc_types = list(self.test_sets.keys())

        for i, doc_type in enumerate(doc_types):
            docs = test_documents.get(doc_type) if test_documents else None

            def callback(current, total, result, dt=doc_type):
                if progress_callback:
                    progress_callback(dt, current, total, result)

            try:
                type_results = self.run_tests(
                    doc_type=doc_type,
                    pipeline=pipeline,
                    test_documents=docs,
                    progress_callback=callback
                )
                results[doc_type] = type_results
            except Exception as e:
                print(f"Error running tests for {doc_type}: {e}")
                results[doc_type] = None

        return results

    def compare_results(
        self,
        results: Dict[str, TypeTestResults] = None
    ) -> ComparisonReport:
        """Generate cross-type comparison report

        Args:
            results: Optional dict of TypeTestResults. If None, uses stored results

        Returns:
            ComparisonReport with cross-type metrics
        """
        if results is None:
            results = self._type_test_results

        # Initialize metrics collectors
        precision_by_type: Dict[str, List[float]] = defaultdict(list)
        recall_by_type: Dict[str, List[float]] = defaultdict(list)
        f1_by_type: Dict[str, List[float]] = defaultdict(list)
        score_by_type: Dict[str, List[float]] = defaultdict(list)
        total_questions: Dict[str, int] = defaultdict(int)
        success_count: Dict[str, int] = defaultdict(int)
        failure_reasons: Dict[str, List[str]] = defaultdict(list)

        for doc_type, type_results in results.items():
            if type_results is None:
                continue

            # Process each test result
            for result in type_results.test_results:
                total_questions[doc_type] += 1

                # Check for errors
                if hasattr(result, 'error') and result.error:
                    failure_reasons[doc_type].append(result.error)
                    continue

                # Count successes
                success_count[doc_type] += 1

                # Extract metrics from scores
                if hasattr(result, 'score') and result.score:
                    score = result.score
                    precision = score.get('relevance', 0)
                    recall = score.get('recall', score.get('retrieval_quality', 0))
                    f1 = score.get('total_score', score.get('f1', 0))
                    avg_score = score.get('avg_score', precision)

                    precision_by_type[doc_type].append(precision)
                    recall_by_type[doc_type].append(recall)
                    f1_by_type[doc_type].append(f1)
                    score_by_type[doc_type].append(avg_score)

            # Also process from summary if available
            summary = type_results.summary
            if summary and not precision_by_type[doc_type]:
                # Fallback to summary metrics
                if 'avg_relevance' in summary:
                    precision_by_type[doc_type].append(summary['avg_relevance'])
                if 'avg_retrieval_quality' in summary:
                    recall_by_type[doc_type].append(summary['avg_retrieval_quality'])
                if 'avg_total_score' in summary:
                    f1_by_type[doc_type].append(summary['avg_total_score'])
                    score_by_type[doc_type].append(summary['avg_total_score'])

        # Compute averages
        avg_precision_by_type = {
            dt: sum(vals) / len(vals) if vals else 0.0
            for dt, vals in precision_by_type.items()
        }
        avg_recall_by_type = {
            dt: sum(vals) / len(vals) if vals else 0.0
            for dt, vals in recall_by_type.items()
        }
        avg_f1_by_type = {
            dt: sum(vals) / len(vals) if vals else 0.0
            for dt, vals in f1_by_type.items()
        }
        avg_score_by_type = {
            dt: sum(vals) / len(vals) if vals else 0.0
            for dt, vals in score_by_type.items()
        }

        # Compute success rates
        success_rate_by_type = {
            dt: success_count[dt] / total_questions[dt] if total_questions[dt] > 0 else 0.0
            for dt in total_questions.keys()
        }

        # Find most common failure types per document type
        most_common_failures: Dict[str, List[str]] = {}
        for dt, failures in failure_reasons.items():
            if failures:
                failure_counts = defaultdict(int)
                for f in failures:
                    failure_counts[f] += 1
                sorted_failures = sorted(
                    failure_counts.items(),
                    key=lambda x: x[1],
                    reverse=True
                )
                most_common_failures[dt] = [
                    f"{reason} ({count})" for reason, count in sorted_failures[:3]
                ]

        # Find best and worst performing types
        if avg_f1_by_type:
            best_type = max(avg_f1_by_type.items(), key=lambda x: x[1])[0]
            worst_type = min(avg_f1_by_type.items(), key=lambda x: x[1])[0]
        else:
            best_type = ""
            worst_type = ""

        # Compute overall averages
        all_precisions = [p for vals in precision_by_type.values() for p in vals]
        all_recalls = [r for vals in recall_by_type.values() for r in vals]
        all_f1s = [f for vals in f1_by_type.values() for f in vals]

        report = ComparisonReport(
            avg_precision_by_type=avg_precision_by_type,
            avg_recall_by_type=avg_recall_by_type,
            avg_f1_by_type=avg_f1_by_type,
            avg_score_by_type=avg_score_by_type,
            total_questions_by_type=dict(total_questions),
            success_rate_by_type=success_rate_by_type,
            most_common_failures=dict(most_common_failures),
            best_type=best_type,
            worst_type=worst_type,
            overall_avg_precision=sum(all_precisions) / len(all_precisions) if all_precisions else 0.0,
            overall_avg_recall=sum(all_recalls) / len(all_recalls) if all_recalls else 0.0,
            overall_avg_f1=sum(all_f1s) / len(all_f1s) if all_f1s else 0.0
        )

        return report

    def save_comparison_report(
        self,
        report: ComparisonReport,
        output_path: str
    ):
        """Save comparison report to a JSON file

        Args:
            report: ComparisonReport to save
            output_path: Path to output file
        """
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report.to_dict(), f, ensure_ascii=False, indent=2)

    def get_registered_types(self) -> List[str]:
        """Get list of registered document types

        Returns:
            List of registered doc_type strings
        """
        return list(self.test_sets.keys())

    def clear(self):
        """Clear all registered test sets and results"""
        self.test_sets.clear()
        self._type_test_results.clear()

"""
Router Accuracy Test Module

This module provides comprehensive testing for query routing accuracy,
including confusion matrix generation and per-type metrics calculation.

Author: LLM RAG Team
"""

from __future__ import annotations

import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

# Import QueryRouter from the retrieval module
sys.path.insert(0, r"C:\Users\LWB\Desktop\LLMRAG")
from retrieval.query_router import QueryRouter


# =============================================================================
# Default Test Cases
# =============================================================================

# Pre-defined test cases covering all document types
DEFAULT_TEST_CASES: List[Dict[str, str]] = [
    # Policy queries
    {"query": "如何申请签证？", "expected": "policy"},
    {"query": "根据什么规定？", "expected": "policy"},
    {"query": "申报流程是什么？", "expected": "policy"},
    {"query": "需要准备哪些材料？", "expected": "policy"},
    {"query": "办理时间有规定吗？", "expected": "policy"},
    {"query": "哪些情况不予批准？", "expected": "policy"},
    {"query": "审批标准是什么？", "expected": "policy"},
    {"query": "最新政策有哪些变化？", "expected": "policy"},
    {"query": "申报条件是什么？", "expected": "policy"},
    {"query": "办理须知有哪些？", "expected": "policy"},

    # FAQ queries
    {"query": "如何找回密码？", "expected": "faq"},
    {"query": "怎么联系客服？", "expected": "faq"},
    {"query": "为什么我的申请被拒绝？", "expected": "faq"},
    {"query": "是不是需要预约？", "expected": "faq"},
    {"query": "能不能加急办理？", "expected": "faq"},
    {"query": "有没有线上办理渠道？", "expected": "faq"},
    {"query": "好不好用？", "expected": "faq"},
    {"query": "在哪里可以查到？", "expected": "faq"},
    {"query": "什么时候开始可以申请？", "expected": "faq"},
    {"query": "多少天能办好？", "expected": "faq"},

    # Manual queries
    {"query": "请查阅用户手册", "expected": "manual"},
    {"query": "操作步骤是什么？", "expected": "manual"},
    {"query": "使用说明在哪里？", "expected": "manual"},
    {"query": "如何进行初始化配置？", "expected": "manual"},
    {"query": "常见问题处理方法", "expected": "manual"},
    {"query": "系统使用指南", "expected": "manual"},
    {"query": "功能介绍和使用技巧", "expected": "manual"},
    {"query": "操作流程说明", "expected": "manual"},
    {"query": "请告诉我具体步骤", "expected": "manual"},
    {"query": "如何使用这个功能？", "expected": "manual"},

    # Report queries
    {"query": "请提供年度工作报告", "expected": "report"},
    {"query": "季度数据分析", "expected": "report"},
    {"query": "月度统计报告", "expected": "report"},
    {"query": "业务发展趋势如何？", "expected": "report"},
    {"query": "数据汇总和分析", "expected": "report"},
    {"query": "请查阅分析报告", "expected": "report"},
    {"query": "业绩总结报告", "expected": "report"},
    {"query": "统计数据表明什么？", "expected": "report"},
    {"query": "年度财务概况", "expected": "report"},
    {"query": "运营情况总结", "expected": "report"},

    # Legal queries
    {"query": "相关法律条款是什么？", "expected": "legal"},
    {"query": "合同约定有哪些？", "expected": "legal"},
    {"query": "违约责任如何界定？", "expected": "legal"},
    {"query": "双方权利义务是什么？", "expected": "legal"},
    {"query": "需要签署什么协议？", "expected": "legal"},
    {"query": "法律依据是什么？", "expected": "legal"},
    {"query": "赔偿条款有哪些？", "expected": "legal"},
    {"query": "责任范围是什么？", "expected": "legal"},
    {"query": "法律规定需要遵守哪些？", "expected": "legal"},
    {"query": "协议内容说明", "expected": "legal"},
]


# =============================================================================
# Data Classes for Test Results
# =============================================================================

@dataclass
class ConfusionMatrixEntry:
    """Entry in the confusion matrix."""
    expected: str
    predicted: str
    count: int


@dataclass
class PerTypeMetrics:
    """Metrics for a single document type."""
    doc_type: str
    precision: float
    recall: float
    f1: float
    true_positives: int
    false_positives: int
    false_negatives: int
    support: int  # Total number of actual instances


@dataclass
class RoutingTestResults:
    """Complete routing test results."""
    total_cases: int
    correct_predictions: int
    overall_accuracy: float
    confusion_matrix: Dict[str, Dict[str, int]]
    per_type_metrics: Dict[str, PerTypeMetrics]
    misclassified_cases: List[Dict[str, str]]
    doc_types: List[str]


# =============================================================================
# Helper Functions
# =============================================================================

def calculate_per_type_metrics(
    doc_types: List[str],
    confusion_matrix: Dict[str, Dict[str, int]]
) -> Dict[str, PerTypeMetrics]:
    """
    Calculate precision, recall, and F1 for each document type.

    Args:
        doc_types: List of all document types
        confusion_matrix: Dict[expected][predicted] = count

    Returns:
        Dict mapping doc_type to PerTypeMetrics
    """
    metrics = {}

    for doc_type in doc_types:
        # True positives: correctly predicted as this type
        tp = confusion_matrix.get(doc_type, {}).get(doc_type, 0)

        # False positives: predicted as this type but actually wasn't
        fp = 0
        for predicted_type in doc_types:
            if predicted_type != doc_type:
                fp += confusion_matrix.get(predicted_type, {}).get(doc_type, 0)

        # False negatives: actually was this type but predicted as something else
        fn = 0
        for expected_type in doc_types:
            if expected_type != doc_type:
                fn += confusion_matrix.get(doc_type, {}).get(expected_type, 0)

        # Calculate precision, recall, F1
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        # Support: total actual instances of this type
        support = sum(confusion_matrix.get(doc_type, {}).values())

        metrics[doc_type] = PerTypeMetrics(
            doc_type=doc_type,
            precision=precision,
            recall=recall,
            f1=f1,
            true_positives=tp,
            false_positives=fp,
            false_negatives=fn,
            support=support
        )

    return metrics


def format_confusion_matrix(
    confusion_matrix: Dict[str, Dict[str, int]],
    doc_types: List[str]
) -> str:
    """
    Format confusion matrix as a readable string table.

    Args:
        confusion_matrix: Dict[expected][predicted] = count
        doc_types: List of all document types

    Returns:
        Formatted string representation of the confusion matrix
    """
    # Calculate column widths
    max_type_len = max(len(t) for t in doc_types) if doc_types else 10
    col_width = max(max_type_len, 8) + 2

    # Header
    header = " " * col_width + "".join(f"{t:>{col_width}}" for t in doc_types)
    separator = "-" * len(header)

    # Build matrix rows
    rows = [header, separator]

    for expected_type in doc_types:
        row_values = confusion_matrix.get(expected_type, {})
        row = f"{expected_type:>{col_width}}"
        for predicted_type in doc_types:
            count = row_values.get(predicted_type, 0)
            row += f"{count:>{col_width}}"
        rows.append(row)

    return "\n".join(rows)


def format_per_type_metrics(metrics: Dict[str, PerTypeMetrics]) -> str:
    """
    Format per-type metrics as a readable string.

    Args:
        metrics: Dict mapping doc_type to PerTypeMetrics

    Returns:
        Formatted string representation of metrics
    """
    lines = []
    for doc_type, m in sorted(metrics.items()):
        lines.append(
            f"  {doc_type:>10}: Precision={m.precision:.2f}, Recall={m.recall:.2f}, "
            f"F1={m.f1:.2f} (TP={m.true_positives}, FP={m.false_positives}, "
            f"FN={m.false_negatives}, Support={m.support})"
        )
    return "\n".join(lines)


# =============================================================================
# Main Test Function
# =============================================================================

def test_router_accuracy(
    router: QueryRouter,
    test_cases: Optional[List[Dict[str, str]]] = None
) -> RoutingTestResults:
    """
    Test router accuracy against a set of test cases.

    This function evaluates the router's performance by comparing predicted
    document types against expected types, calculating various metrics,
    and generating a confusion matrix.

    Args:
        router: QueryRouter instance to test
        test_cases: List of test cases, each containing:
            - "query": The query string
            - "expected": The expected document type

    Returns:
        RoutingTestResults containing:
            - total_cases: Total number of test cases
            - correct_predictions: Number of correct predictions
            - overall_accuracy: Overall accuracy percentage
            - confusion_matrix: Dict[expected][predicted] = count
            - per_type_metrics: Dict[doc_type] = PerTypeMetrics
            - misclassified_cases: List of misclassified query details
            - doc_types: List of all document types found

    Example:
        >>> from retrieval.query_router import QueryRouter
        >>> router = QueryRouter()
        >>> test_cases = [
        ...     {"query": "如何申请签证？", "expected": "policy"},
        ...     {"query": "请查阅用户手册", "expected": "manual"},
        ... ]
        >>> results = test_router_accuracy(router, test_cases)
        >>> print(f"Accuracy: {results.overall_accuracy:.1f}%")
    """
    if test_cases is None:
        test_cases = DEFAULT_TEST_CASES

    # Initialize confusion matrix
    all_doc_types: set = set()
    confusion_matrix: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    misclassified_cases: List[Dict[str, str]] = []
    correct_predictions = 0

    # Process each test case
    for case in test_cases:
        query = case["query"]
        expected = case["expected"]
        all_doc_types.add(expected)

        # Route the query
        decision = router.route(query)
        predicted = decision.doc_type
        all_doc_types.add(predicted)

        # Update confusion matrix
        confusion_matrix[expected][predicted] += 1

        # Track correctness
        if predicted == expected:
            correct_predictions += 1
        else:
            misclassified_cases.append({
                "query": query,
                "expected": expected,
                "predicted": predicted,
                "confidence": decision.confidence,
                "reason": decision.reason
            })

    # Convert sets to sorted lists for consistent ordering
    doc_types = sorted(all_doc_types)

    # Convert defaultdict to regular dict for confusion matrix
    confusion_matrix = {k: dict(v) for k, v in confusion_matrix.items()}

    # Calculate overall accuracy
    total_cases = len(test_cases)
    overall_accuracy = (correct_predictions / total_cases * 100) if total_cases > 0 else 0.0

    # Calculate per-type metrics
    per_type_metrics = calculate_per_type_metrics(doc_types, confusion_matrix)

    return RoutingTestResults(
        total_cases=total_cases,
        correct_predictions=correct_predictions,
        overall_accuracy=overall_accuracy,
        confusion_matrix=confusion_matrix,
        per_type_metrics=per_type_metrics,
        misclassified_cases=misclassified_cases,
        doc_types=doc_types
    )


def print_test_results(results: RoutingTestResults) -> None:
    """
    Print routing test results in a formatted manner.

    Args:
        results: RoutingTestResults to print
    """
    print("\n" + "=" * 60)
    print("Routing Accuracy Test Results")
    print("=" * 60)
    print(f"Total test cases: {results.total_cases}")
    print(f"Overall Accuracy: {results.overall_accuracy:.1f}%")
    print(f"Correct Predictions: {results.correct_predictions}/{results.total_cases}")

    print("\nConfusion Matrix:")
    print("(Rows = Expected, Columns = Predicted)")
    print("-" * 60)
    print(format_confusion_matrix(results.confusion_matrix, results.doc_types))

    print("\nPer-Type Metrics:")
    print("-" * 60)
    print(format_per_type_metrics(results.per_type_metrics))

    if results.misclassified_cases:
        print(f"\nMisclassified Cases ({len(results.misclassified_cases)}):")
        print("-" * 60)
        for i, case in enumerate(results.misclassified_cases, 1):
            print(f"\n{i}. Query: {case['query']}")
            print(f"   Expected: {case['expected']}, Predicted: {case['predicted']}")
            print(f"   Confidence: {case['confidence']}")
            print(f"   Reason: {case['reason']}")

    print("\n" + "=" * 60)


def generate_detailed_report(
    results: RoutingTestResults,
    include_misclassified: bool = True
) -> str:
    """
    Generate a detailed text report of the test results.

    Args:
        results: RoutingTestResults to generate report from
        include_misclassified: Whether to include misclassified cases

    Returns:
        Formatted report string
    """
    lines = [
        "=" * 60,
        "Routing Accuracy Test Results",
        "=" * 60,
        f"Total test cases: {results.total_cases}",
        f"Overall Accuracy: {results.overall_accuracy:.1f}%",
        f"Correct Predictions: {results.correct_predictions}/{results.total_cases}",
        "",
        "Confusion Matrix:",
        "(Rows = Expected, Columns = Predicted)",
        "-" * 60,
        format_confusion_matrix(results.confusion_matrix, results.doc_types),
        "",
        "Per-Type Metrics:",
        "-" * 60,
        format_per_type_metrics(results.per_type_metrics),
    ]

    if include_misclassified and results.misclassified_cases:
        lines.extend([
            "",
            f"Misclassified Cases ({len(results.misclassified_cases)}):",
            "-" * 60,
        ])
        for i, case in enumerate(results.misclassified_cases, 1):
            lines.extend([
                f"",
                f"{i}. Query: {case['query']}",
                f"   Expected: {case['expected']}, Predicted: {case['predicted']}",
                f"   Confidence: {case['confidence']}",
                f"   Reason: {case['reason']}",
            ])

    lines.append("\n" + "=" * 60)
    return "\n".join(lines)


# =============================================================================
# Module Exports
# =============================================================================

__all__ = [
    "test_router_accuracy",
    "print_test_results",
    "generate_detailed_report",
    "DEFAULT_TEST_CASES",
    "RoutingTestResults",
    "PerTypeMetrics",
    "ConfusionMatrixEntry",
]

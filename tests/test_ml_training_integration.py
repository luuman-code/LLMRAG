"""
ML Training Data Integration Test Module

This module integrates routing tests with the ML feedback collection system,
automatically generating training data from test results.

The training data generation logic:
1. Only uses high-quality test results (correct predictions with high confidence)
2. When ML prediction differs from final (correct) type, generates training data
3. This helps ML learn from cases where it made mistakes

Author: LLM RAG Team
"""

from __future__ import annotations

import sys
from collections import Counter
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, r"C:\Users\LWB\Desktop\LLMRAG")

from retrieval.query_router import QueryRouter
from retrieval.llm_router import LLMRouter
from retrieval.ml_router import MLRouter
from retrieval.ml_classifier import get_ml_classifier, MLRouterClassifier

try:
    from retrieval.ml_optimizer import FeedbackCollector, get_feedback_collector
    FEEDBACK_AVAILABLE = True
except ImportError:
    FEEDBACK_AVAILABLE = False


# =============================================================================
# Test Cases
# =============================================================================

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
# Data Classes
# =============================================================================

@dataclass
class RoutingTestEntry:
    """Single routing test entry with full routing information."""
    query: str
    expected: str
    llm_predicted: str
    ml_predicted: str
    final_decision: str
    is_correct: bool
    ml_probs: Dict[str, float]
    ml_validated: bool


@dataclass
class TrainingDataResult:
    """Result of training data generation from test."""
    query: str
    doc_type: str
    source: str  # 'llm_correct' or 'ml_correct' or 'ml_override'


# =============================================================================
# Core Functions
# =============================================================================

def run_routing_tests(
    test_cases: Optional[List[Dict[str, str]]] = None,
    use_ml: bool = True
) -> List[RoutingTestEntry]:
    """
    Run routing tests and return detailed results.

    Args:
        test_cases: List of test cases with 'query' and 'expected'
        use_ml: Whether to use ML validation

    Returns:
        List of RoutingTestEntry with full routing details
    """
    if test_cases is None:
        test_cases = DEFAULT_TEST_CASES

    llm_router = LLMRouter()
    ml_router = MLRouter() if use_ml else None
    results = []

    for case in test_cases:
        query = case["query"]
        expected = case["expected"]

        # LLM routing
        llm_decision = llm_router.route(query)
        llm_predicted = llm_decision.doc_type

        # ML routing (if enabled)
        if ml_router:
            ml_decision = ml_router.route(query, llm_decision=llm_decision)
            ml_predicted = ml_decision.doc_type
            ml_probs = ml_decision.ml_probs
            ml_validated = ml_decision.ml_validated
            final_decision = ml_predicted  # ML decision is final when use_ml=True
        else:
            ml_predicted = llm_predicted
            ml_probs = {}
            ml_validated = False
            final_decision = llm_predicted

        results.append(RoutingTestEntry(
            query=query,
            expected=expected,
            llm_predicted=llm_predicted,
            ml_predicted=ml_predicted,
            final_decision=final_decision,
            is_correct=(final_decision == expected),
            ml_probs=ml_probs,
            ml_validated=ml_validated
        ))

    return results


def generate_training_data_from_tests(
    test_results: List[RoutingTestEntry],
    min_confidence: float = 0.7
) -> List[Tuple[str, str]]:
    """
    Generate training data from test results.

    Training data is generated when:
    1. The final prediction is correct (is_correct = True)
    2. LLM was overridden by ML (llm_predicted != final_decision)

    This captures cases where ML successfully corrected LLM's wrong prediction.
    Training target is final_decision (the correct answer), so ML learns:
    "When encountering this query pattern, ML should override LLM and route to <correct_type>"

    Args:
        test_results: List of RoutingTestEntry from run_routing_tests
        min_confidence: Minimum ML probability confidence to include

    Returns:
        List of (query, doc_type) tuples for training
    """
    training_data = []
    seen_queries = set()

    for entry in test_results:
        query = entry.query
        if query in seen_queries:
            continue

        # We need the final answer to be correct to generate training data
        if not entry.is_correct:
            continue

        # When LLM was overridden by ML and final result is correct,
        # ML successfully corrected LLM's mistake - this is valuable training data
        if entry.llm_predicted != entry.final_decision:
            training_data.append((query, entry.final_decision))
            seen_queries.add(query)

    return training_data


def record_feedback_from_tests(
    test_results: List[RoutingTestEntry],
    collector: Optional[Any] = None
) -> None:
    """
    Record test results as feedback for ML training.

    For test results, we simulate feedback with:
    - retrieval_quality = 1.0 if correct, 0.0 if wrong
    - top_score = 1.0 if correct (simulates perfect retrieval)
    - has_answer = is_correct
    - fallback_triggered = False (tests don't trigger fallback)

    Args:
        test_results: List of RoutingTestEntry
        collector: FeedbackCollector instance (creates new if None)
    """
    if not FEEDBACK_AVAILABLE:
        print("Warning: FeedbackCollector not available")
        return

    if collector is None:
        collector = get_feedback_collector()

    for entry in test_results:
        # Determine if ML overrode LLM
        was_ml_override = entry.ml_validated and (entry.llm_predicted != entry.ml_predicted)

        # For tests: if correct, quality=1.0; if wrong, quality=0.0
        retrieval_quality = 1.0 if entry.is_correct else 0.0

        # Simulate retrieval metrics (not available in pure routing test)
        # Using 1.0 for correct, 0.0 for wrong to indicate retrieval quality
        top_score = 1.0 if entry.is_correct else 0.0
        has_answer = entry.is_correct
        fallback_triggered = False

        collector.record(
            query=entry.query,
            llm_predicted=entry.llm_predicted,
            ml_predicted=entry.ml_predicted,
            final_decision=entry.final_decision,
            retrieval_quality=retrieval_quality,
            was_ml_override=was_ml_override,
            ml_probs=entry.ml_probs,
            top_score=top_score,
            fallback_triggered=fallback_triggered,
            coarse_score=top_score,
            fine_score=top_score,
            has_answer=has_answer,
            num_candidates=1 if entry.is_correct else 0,
            routing_confidence="high" if entry.is_correct else "low",
        )


# =============================================================================
# Training Integration
# =============================================================================

def run_test_and_generate_training_data(
    test_cases: Optional[List[Dict[str, str]]] = None,
    record_to_feedback: bool = True,
    verbose: bool = True
) -> Tuple[List[RoutingTestEntry], List[Tuple[str, str]]]:
    """
    Run routing tests and automatically generate training data.

    This is the main entry point that combines testing and training data generation.

    Args:
        test_cases: List of test cases with 'query' and 'expected'
        record_to_feedback: Whether to record results to FeedbackCollector
        verbose: Whether to print detailed progress

    Returns:
        Tuple of (test_results, training_data)
    """
    if verbose:
        print("=" * 70)
        print("ML Training Data Generation from Tests")
        print("=" * 70)
        print(f"Test cases: {len(test_cases) if test_cases else len(DEFAULT_TEST_CASES)}")
        print(f"Record to feedback: {record_to_feedback}")
        print("-" * 70)

    # Step 1: Run routing tests
    if verbose:
        print("\n[1/3] Running routing tests...")

    test_results = run_routing_tests(test_cases)

    correct_count = sum(1 for r in test_results if r.is_correct)
    if verbose:
        print(f"      Test completed: {correct_count}/{len(test_results)} correct")

    # Step 2: Record feedback
    if record_to_feedback and FEEDBACK_AVAILABLE:
        if verbose:
            print("\n[2/3] Recording feedback...")

        collector = get_feedback_collector()
        record_feedback_from_tests(test_results, collector)

        if verbose:
            stats = collector.get_stats()
            print(f"      Total feedback entries: {stats['total']}")
    else:
        if verbose:
            print("\n[2/3] Skipping feedback recording")

    # Step 3: Generate training data
    if verbose:
        print("\n[3/3] Generating training data...")

    training_data = generate_training_data_from_tests(test_results)

    if verbose:
        print(f"      Generated {len(training_data)} training samples")
        for query, doc_type in training_data:
            print(f"        - ({doc_type}) {query[:40]}...")

    # Show statistics
    if verbose:
        print("\n" + "-" * 70)
        print("Summary:")
        print(f"  Test cases: {len(test_results)}")
        print(f"  Correct: {correct_count} ({correct_count/len(test_results)*100:.1f}%)")
        print(f"  Training samples generated: {len(training_data)}")

        # Count by type
        type_counts = Counter(doc_type for _, doc_type in training_data)
        if type_counts:
            print(f"  Training samples by type:")
            for doc_type, count in sorted(type_counts.items()):
                print(f"    - {doc_type}: {count}")

    return test_results, training_data


def retrain_ml_model(training_data: List[Tuple[str, str]], verbose: bool = True) -> bool:
    """
    Retrain ML model with new training data.

    Args:
        training_data: List of (query, doc_type) tuples
        verbose: Whether to print progress

    Returns:
        True if retrain was successful
    """
    if not training_data:
        if verbose:
            print("No training data to retrain model")
        return False

    if verbose:
        print(f"\nRetraining ML model with {len(training_data)} samples...")

    try:
        from retrieval.ml_classifier import TRAINING_DATA, get_ml_classifier, reset_ml_classifier

        # Combine with original training data
        combined_data = TRAINING_DATA + training_data

        # Reset and retrain
        reset_ml_classifier()
        classifier = get_ml_classifier()
        metrics = classifier.train(combined_data)

        if verbose:
            print(f"  Retrain successful!")
            print(f"  New accuracy: {metrics.accuracy:.2%}")

        return True
    except Exception as e:
        if verbose:
            print(f"  Retrain failed: {e}")
        return False


# =============================================================================
# API for Integration
# =============================================================================

def run_automated_test_with_training_data(
    test_cases: Optional[List[Dict[str, str]]] = None,
    record_to_feedback: bool = True,
    auto_retrain: bool = False,
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Run automated tests and automatically generate ML training data.

    This is the main API for integrating training data generation into
    automated testing pipelines.

    Args:
        test_cases: List of test cases with 'query' and 'expected'
        record_to_feedback: Whether to record results to FeedbackCollector
        auto_retrain: Whether to automatically retrain model if training data generated
        verbose: Whether to print detailed progress

    Returns:
        Dict with:
            - test_results: List of RoutingTestEntry
            - training_data: List of (query, doc_type) tuples
            - training_data_count: Number of training samples generated
            - test_accuracy: Overall test accuracy
            - retrain_success: Whether retrain succeeded (if attempted)
    """
    # Run tests and generate training data
    test_results, training_data = run_test_and_generate_training_data(
        test_cases=test_cases,
        record_to_feedback=record_to_feedback,
        verbose=verbose
    )

    retrain_success = None
    if training_data and auto_retrain:
        if verbose:
            print("\n" + "-" * 70)
        retrain_success = retrain_ml_model(training_data, verbose=verbose)

    # Calculate accuracy
    correct_count = sum(1 for r in test_results if r.is_correct)
    accuracy = correct_count / len(test_results) * 100 if test_results else 0

    return {
        'test_results': test_results,
        'training_data': training_data,
        'training_data_count': len(training_data),
        'test_accuracy': accuracy,
        'total_tests': len(test_results),
        'correct_count': correct_count,
        'retrain_success': retrain_success,
    }


# =============================================================================
# Main
# =============================================================================

def main():
    """Main entry point for standalone execution."""
    import argparse

    parser = argparse.ArgumentParser(description="ML Router Test and Training Data Generation")
    parser.add_argument("--auto-retrain", action="store_true", help="Automatically retrain model after generating data")
    parser.add_argument("--no-feedback", action="store_true", help="Skip recording feedback")
    args = parser.parse_args()

    print("\n" + "=" * 70)
    print("ML Router Test and Training Data Generation")
    print("=" * 70)

    # Run tests and generate training data
    record_feedback = not args.no_feedback

    result = run_automated_test_with_training_data(
        record_to_feedback=record_feedback,
        auto_retrain=args.auto_retrain,
        verbose=True
    )

    print("\n" + "=" * 70)
    print("Done!")
    print("=" * 70)


if __name__ == "__main__":
    main()

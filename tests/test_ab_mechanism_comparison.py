"""
A/B 测试对比验证：测试机制指标在 A/B 对比中的表现
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.auto_test_engine import AutoTestEngine, ABTestResult


def main():
    print("=" * 60)
    print("A/B 测试对比验证：机制指标")
    print("=" * 60)

    # 创建模拟的基线和优化版本结果
    # 模拟基线版本 (HyDE v1)
    baseline_scores = []
    for i in range(1, 6):
        baseline_scores.append({
            "question_id": f"HYDE_{i:03d}",
            "relevance": 0.7 + (i % 3) * 0.05,
            "efficiency": 0.8 + (i % 2) * 0.05,
            "answer_quality": 0.65 + (i % 4) * 0.05,
            "retrieval_quality": 0.6 + (i % 3) * 0.05,
            "total_score": 0.7 + (i % 3) * 0.03,
            "hyde_accuracy": 0.6,  # 基线版本 HyDE 准确率较低
            "has_answer_precision": 0.5,
            "has_answer_recall": 0.4,
            "has_answer_f1": 0.45,
            "retrieval_recall_at_3": 0.2,
            "retrieval_recall_at_5": 0.4,
            "retrieval_recall_at_8": 0.6
        })

    # 模拟优化版本 (HyDE v2)
    treatment_scores = []
    for i in range(1, 6):
        treatment_scores.append({
            "question_id": f"HYDE_{i:03d}",
            "relevance": 0.75 + (i % 3) * 0.05,
            "efficiency": 0.85 + (i % 2) * 0.05,
            "answer_quality": 0.70 + (i % 4) * 0.05,
            "retrieval_quality": 0.65 + (i % 3) * 0.05,
            "total_score": 0.75 + (i % 3) * 0.03,
            "hyde_accuracy": 0.9,  # 优化版本 HyDE 准确率提高
            "has_answer_precision": 0.7,
            "has_answer_recall": 0.6,
            "has_answer_f1": 0.65,
            "retrieval_recall_at_3": 0.4,
            "retrieval_recall_at_5": 0.6,
            "retrieval_recall_at_8": 0.8
        })

    baseline_results = {
        "scores": {"scores": baseline_scores}
    }

    treatment_results = {
        "scores": {"scores": treatment_scores}
    }

    # 创建 A/B 测试结果
    ab_result = ABTestResult(
        baseline_results=baseline_results,
        treatment_results=treatment_results,
        baseline_config={"HYDE_STRATEGY": "v1"},
        treatment_config={"HYDE_STRATEGY": "v2"},
        repetitions=1
    )

    comparison = ab_result.comparison

    print("\n端到端指标对比:")
    print("-" * 60)
    for metric in ["relevance", "efficiency", "answer_quality", "retrieval_quality", "total_score"]:
        if metric in comparison:
            c = comparison[metric]
            print(f"{metric:20s}: {c['baseline_mean']:.3f} -> {c['treatment_mean']:.3f} "
                  f"({c['absolute_change']:+.3f}, {c['relative_change_pct']:+.1f}%)")

    print("\n机制指标对比:")
    print("-" * 60)
    mechanism_metrics = [
        "hyde_accuracy",
        "has_answer_precision",
        "has_answer_recall",
        "has_answer_f1",
        "retrieval_recall_at_3",
        "retrieval_recall_at_5",
        "retrieval_recall_at_8"
    ]

    for metric in mechanism_metrics:
        if metric in comparison:
            c = comparison[metric]
            print(f"{metric:25s}: {c['baseline_mean']:.3f} -> {c['treatment_mean']:.3f} "
                  f"({c['absolute_change']:+.3f}, {c['relative_change_pct']:+.1f}%)")

    # 验证 A/B 测试对比正确性
    print("\n" + "=" * 60)
    print("验证结果:")
    print("=" * 60)

    # 验证机制指标对比存在
    assert "hyde_accuracy" in comparison, "缺少 hyde_accuracy 对比"
    assert "has_answer_f1" in comparison, "缺少 has_answer_f1 对比"
    assert "retrieval_recall_at_5" in comparison, "缺少 retrieval_recall_at_5 对比"
    print("✓ 所有机制指标对比项都存在")

    # 验证 HyDE 准确率提升
    hyde_c = comparison["hyde_accuracy"]
    assert hyde_c["treatment_mean"] > hyde_c["baseline_mean"], "HyDE 准确率应该提升"
    print(f"✓ HyDE 准确率: {hyde_c['baseline_mean']:.1f} -> {hyde_c['treatment_mean']:.1f} "
          f"(+{(hyde_c['treatment_mean'] - hyde_c['baseline_mean'])*100:.0f}%)")

    # 验证 has_answer_f1 提升
    f1_c = comparison["has_answer_f1"]
    assert f1_c["treatment_mean"] > f1_c["baseline_mean"], "has_answer_f1 应该提升"
    print(f"✓ has_answer_f1: {f1_c['baseline_mean']:.3f} -> {f1_c['treatment_mean']:.3f}")

    # 验证 retrieval_recall@5 提升
    recall_c = comparison["retrieval_recall_at_5"]
    assert recall_c["treatment_mean"] > recall_c["baseline_mean"], "recall@5 应该提升"
    print(f"✓ retrieval_recall@5: {recall_c['baseline_mean']:.3f} -> {recall_c['treatment_mean']:.3f}")

    print("\n" + "=" * 60)
    print("✓ A/B 测试机制指标对比验证成功！")
    print("=" * 60)

    # 导出对比结果为 JSON
    output_dir = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "testRAG", "reports"
    )
    os.makedirs(output_dir, exist_ok=True)

    output_path = os.path.join(output_dir, "mechanism_ab_comparison.json")
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump({
            "baseline_config": ab_result.baseline_config,
            "treatment_config": ab_result.treatment_config,
            "comparison": comparison
        }, f, indent=2, ensure_ascii=False)

    print(f"\n对比结果已保存到: {output_path}")

    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

"""
集成测试：运行实际的 RAG 测试并验证机制指标
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.auto_test_engine import AutoTestEngine


def main():
    print("=" * 60)
    print("集成测试：运行实际 RAG 测试验证机制指标")
    print("=" * 60)

    # 加载测试数据集
    dataset_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "testRAG", "datasets",
        "数据结构课程设计要求与选题_test_set.json"
    )

    if not os.path.exists(dataset_path):
        print(f"错误: 测试数据集不存在: {dataset_path}")
        return False

    with open(dataset_path, "r", encoding="utf-8") as f:
        test_dataset = json.load(f)

    # 只取前 3 个问题进行快速测试
    test_dataset["questions"] = test_dataset["questions"][:3]

    print(f"\n测试数据集: {len(test_dataset['questions'])} 个问题")

    # 创建测试引擎
    engine = AutoTestEngine()

    print("\n开始运行 RAG 测试...")

    # 运行完整测试
    try:
        results = engine.run_full_test(
            test_dataset=test_dataset,
            test_documents=None,  # 使用已索引的文档
            progress_callback=lambda i, total, r: print(f"  进度: {i}/{total}")
        )
    except Exception as e:
        print(f"测试执行出错: {e}")
        import traceback
        traceback.print_exc()
        return False

    print("\n" + "=" * 60)
    print("测试结果分析")
    print("=" * 60)

    # 1. 检查 scores 中是否包含机制指标
    scores = results.get("scores", {})
    scores_list = scores.get("scores", [])

    print(f"\n评分结果数量: {len(scores_list)}")

    if not scores_list:
        print("错误: 没有评分结果")
        return False

    # 检查第一个评分结果的字段
    first_score = scores_list[0]
    mechanism_fields = [
        "hyde_accuracy",
        "has_answer_precision",
        "has_answer_recall",
        "has_answer_f1",
        "retrieval_recall_at_3",
        "retrieval_recall_at_5",
        "retrieval_recall_at_8"
    ]

    print("\n机制指标字段检查:")
    for field in mechanism_fields:
        value = first_score.get(field)
        if value is not None:
            print(f"  ✓ {field}: {value}")
        else:
            print(f"  - {field}: None (未计算)")

    # 2. 检查 summary 中的机制指标汇总
    summary = results.get("summary", {})

    print("\nSummary 中的机制指标汇总:")
    summary_mechanism_fields = [
        "avg_hyde_accuracy",
        "avg_has_answer_precision",
        "avg_has_answer_recall",
        "avg_has_answer_f1",
        "avg_retrieval_recall_at_3",
        "avg_retrieval_recall_at_5",
        "avg_retrieval_recall_at_8"
    ]

    for field in summary_mechanism_fields:
        value = summary.get(field)
        if value is not None:
            print(f"  ✓ {field}: {value:.4f}")
        else:
            print(f"  - {field}: None (未计算)")

    # 3. 检查白盒验证结果
    white_box = results.get("white_box_validations", {})
    individual = white_box.get("individual", {})

    print("\n白盒验证结果样例 (问题 1):")
    if "HYDE_001" in individual:
        hyde_result = individual["HYDE_001"].get("hyde_classification", {})
        print(f"  HyDE 分类: expected={hyde_result.get('expected')}, actual={hyde_result.get('actual')}, passed={hyde_result.get('passed')}")

        has_answer_result = individual["HYDE_001"].get("fine_ranking_has_answer", {})
        if not has_answer_result.get("skipped"):
            print(f"  has_answer: precision={has_answer_result.get('precision')}, recall={has_answer_result.get('recall')}, f1={has_answer_result.get('f1')}")

    # 4. 打印完整的一个评分结果作为示例
    print("\n" + "=" * 60)
    print("示例：第一个问题的完整评分结果")
    print("=" * 60)
    print(json.dumps(first_score, indent=2, ensure_ascii=False))

    # 5. 验证机制指标已正确合并到 scores
    has_mechanism_metrics = any(
        first_score.get(field) is not None
        for field in mechanism_fields
    )

    if has_mechanism_metrics:
        print("\n" + "=" * 60)
        print("✓ 机制指标验证成功！")
        print("=" * 60)
        return True
    else:
        print("\n" + "=" * 60)
        print("✗ 机制指标未正确计算")
        print("=" * 60)
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

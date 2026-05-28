"""
A/B 测试框架验证脚本

测试内容：
1. 配置覆盖机制
2. run_ab_test 方法基本功能
3. A/B 报告生成

运行方式：
    python tests/test_ab_framework.py
"""

import sys
import os

# 添加项目根目录到 path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import rag_config


def test_config_override():
    """测试配置覆盖机制"""
    print("\n" + "="*60)
    print("测试 1: 配置覆盖机制")
    print("="*60)

    from tests.auto_test_engine import _apply_config_overrides, _restore_config

    # 保存原始配置
    original_hyde = rag_config.HYDE_STRATEGY
    original_answer = rag_config.HAS_ANSWER_MODE

    print(f"\n[原始配置]")
    print(f"  HYDE_STRATEGY = {rag_config.HYDE_STRATEGY}")
    print(f"  HAS_ANSWER_MODE = {rag_config.HAS_ANSWER_MODE}")

    # 应用覆盖配置
    overrides = {"HYDE_STRATEGY": "v2", "HAS_ANSWER_MODE": "semantic"}
    original_values = _apply_config_overrides(overrides)

    print(f"\n[应用覆盖后]")
    print(f"  HYDE_STRATEGY = {rag_config.HYDE_STRATEGY}")
    print(f"  HAS_ANSWER_MODE = {rag_config.HAS_ANSWER_MODE}")

    # 恢复原始配置
    _restore_config(original_values)

    print(f"\n[恢复后]")
    print(f"  HYDE_STRATEGY = {rag_config.HYDE_STRATEGY}")
    print(f"  HAS_ANSWER_MODE = {rag_config.HAS_ANSWER_MODE}")

    # 验证
    assert rag_config.HYDE_STRATEGY == original_hyde, "配置恢复失败"
    assert rag_config.HAS_ANSWER_MODE == original_answer, "配置恢复失败"

    print("\n✅ 配置覆盖机制测试通过")


def test_hyde_strategy_routing():
    """测试 HyDE 策略路由"""
    print("\n" + "="*60)
    print("测试 2: HyDE 策略路由")
    print("="*60)

    from retrieval.hyde import HyDE
    from tests.auto_test_engine import _apply_config_overrides, _restore_config

    hyde = HyDE()
    test_query = "为什么太阳会发光？"

    # 测试 v1
    _apply_config_overrides({"HYDE_STRATEGY": "v1"})
    print(f"\n[V1 策略] 查询类型: {hyde.classify_query_type(test_query)}")

    # 测试 v2
    _apply_config_overrides({"HYDE_STRATEGY": "v2"})
    print(f"[V2 策略] 查询类型: {hyde.classify_query_type(test_query)}")

    # 恢复
    _restore_config({"HYDE_STRATEGY": "v1"})

    print("\n✅ HyDE 策略路由测试通过")


def test_has_answer_mode_routing():
    """测试 has_answer 模式路由"""
    print("\n" + "="*60)
    print("测试 3: has_answer 模式路由")
    print("="*60)

    from retrieval.fine_ranker import FineRanker
    from tests.auto_test_engine import _apply_config_overrides, _restore_config

    ranker = FineRanker()

    test_docs = [
        {"content": "这是一个包含答案的文档，答案是什么？答案是42。", "index": 0},
        {"content": "这是另一个文档，不包含问题的答案。", "index": 1}
    ]

    # 测试 keyword 模式
    _apply_config_overrides({"HAS_ANSWER_MODE": "keyword"})
    result_keyword = ranker._analyze_answer_presence("答案是什么？", test_docs)
    print(f"\n[Keyword 模式] has_answer 结果: {result_keyword}")

    # 测试 semantic 模式
    _apply_config_overrides({"HAS_ANSWER_MODE": "semantic"})
    result_semantic = ranker._analyze_answer_presence("答案是什么？", test_docs)
    print(f"[Semantic 模式] has_answer 结果: {result_semantic}")

    # 恢复
    _restore_config({"HAS_ANSWER_MODE": "keyword"})

    print("\n✅ has_answer 模式路由测试通过")


def test_ab_result_comparison():
    """测试 ABTestResult 对比计算"""
    print("\n" + "="*60)
    print("测试 4: ABTestResult 对比计算")
    print("="*60)

    from tests.auto_test_engine import ABTestResult

    # 构造模拟数据
    baseline_results = {
        "summary": {"avg_total_score": 7.0},
        "scores": {
            "scores": [
                {"question_id": 1, "relevance": 7.0, "efficiency": 7.0, "answer_quality": 7.0, "retrieval_quality": 7.0, "total_score": 7.0},
                {"question_id": 2, "relevance": 6.0, "efficiency": 6.0, "answer_quality": 6.0, "retrieval_quality": 6.0, "total_score": 6.0},
                {"question_id": 3, "relevance": 8.0, "efficiency": 8.0, "answer_quality": 8.0, "retrieval_quality": 8.0, "total_score": 8.0},
            ]
        }
    }

    treatment_results = {
        "summary": {"avg_total_score": 8.0},
        "scores": {
            "scores": [
                {"question_id": 1, "relevance": 8.0, "efficiency": 8.0, "answer_quality": 8.0, "retrieval_quality": 8.0, "total_score": 8.0},
                {"question_id": 2, "relevance": 7.0, "efficiency": 7.0, "answer_quality": 7.0, "retrieval_quality": 7.0, "total_score": 7.0},
                {"question_id": 3, "relevance": 9.0, "efficiency": 9.0, "answer_quality": 9.0, "retrieval_quality": 9.0, "total_score": 9.0},
            ]
        }
    }

    baseline_config = {"HYDE_STRATEGY": "v1"}
    treatment_config = {"HYDE_STRATEGY": "v2"}

    ab_result = ABTestResult(
        baseline_results=baseline_results,
        treatment_results=treatment_results,
        baseline_config=baseline_config,
        treatment_config=treatment_config,
        repetitions=1
    )

    print("\n对比结果:")
    for metric, data in ab_result.comparison.items():
        print(f"  {metric}:")
        print(f"    基线均值: {data['baseline_mean']}")
        print(f"    优化均值: {data['treatment_mean']}")
        print(f"    绝对变化: {data['absolute_change']:+.3f}")
        print(f"    相对变化: {data['relative_change_pct']:+.2f}%")

    # 验证
    assert "total_score" in ab_result.comparison
    assert ab_result.comparison["total_score"]["baseline_mean"] == 7.0
    assert ab_result.comparison["total_score"]["treatment_mean"] == 8.0
    assert ab_result.comparison["total_score"]["absolute_change"] == 1.0

    print("\n✅ ABTestResult 对比计算测试通过")


def test_report_generator():
    """测试报告生成器"""
    print("\n" + "="*60)
    print("测试 5: 报告生成器")
    print("="*60)

    from tests.auto_report_generator import AutoReportGenerator
    from tests.auto_test_engine import ABTestResult

    # 构造模拟数据
    baseline_results = {
        "summary": {"avg_total_score": 7.0},
        "scores": {
            "scores": [
                {"question_id": 1, "relevance": 7.0, "efficiency": 7.0, "answer_quality": 7.0, "retrieval_quality": 7.0, "total_score": 7.0},
                {"question_id": 2, "relevance": 6.0, "efficiency": 6.0, "answer_quality": 6.0, "retrieval_quality": 6.0, "total_score": 6.0},
            ]
        }
    }

    treatment_results = {
        "summary": {"avg_total_score": 8.0},
        "scores": {
            "scores": [
                {"question_id": 1, "relevance": 8.0, "efficiency": 8.0, "answer_quality": 8.0, "retrieval_quality": 8.0, "total_score": 8.0},
                {"question_id": 2, "relevance": 7.0, "efficiency": 7.0, "answer_quality": 7.0, "retrieval_quality": 7.0, "total_score": 7.0},
            ]
        }
    }

    ab_result = ABTestResult(
        baseline_results=baseline_results,
        treatment_results=treatment_results,
        baseline_config={"HYDE_STRATEGY": "v1"},
        treatment_config={"HYDE_STRATEGY": "v2"},
        repetitions=3
    )

    generator = AutoReportGenerator()
    report = generator.generate_ab_report(ab_result)

    print("\n生成的报告预览 (前 50 行):")
    print("-"*60)
    lines = report.split("\n")
    for line in lines[:50]:
        print(line)

    # 保存报告
    output_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "testRAG",
        "reports"
    )
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "ab_framework_test_report.md")

    report = generator.generate_ab_report(ab_result, output_path)
    print(f"\n报告已保存到: {output_path}")

    print("\n✅ 报告生成器测试通过")


def main():
    print("\n" + "#"*60)
    print("#  A/B 测试框架验证")
    print("#"*60)

    try:
        # 测试配置覆盖机制
        test_config_override()

        # 测试 HyDE 策略路由
        test_hyde_strategy_routing()

        # 测试 has_answer 模式路由
        test_has_answer_mode_routing()

        # 测试 ABTestResult 对比计算
        test_ab_result_comparison()

        # 测试报告生成器
        test_report_generator()

        print("\n" + "="*60)
        print("所有测试通过！A/B 测试框架已成功实现。")
        print("="*60)

    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()

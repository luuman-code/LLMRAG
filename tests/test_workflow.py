"""
测试脚本：验证循环测试工作流和显著判断功能

运行方式:
    python tests/test_workflow.py

验证内容:
1. ABTestResult 显著判断功能
2. ConfigSuggester 配置建议生成
3. TraceAnalyzer trace日志分析
4. TestWorkflow 工作流（模拟）
"""

import json
import os
import sys
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Any, Optional

# 添加项目根目录到 path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.auto_test_engine import (
    ABTestResult, ConfigSuggester, TraceAnalyzer, TestWorkflow
)


class WorkflowTester:
    """工作流功能测试器"""

    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.errors = []

    def test_significance_evaluation(self):
        """测试显著判断功能"""
        print("\n" + "=" * 60)
        print("测试 1: 显著判断功能")
        print("=" * 60)

        try:
            # 模拟基线和优化结果
            baseline_results = {
                "summary": {
                    "supplement_triggered_count": 10,
                    "supplement_triggered_rate": 1.0,
                    "supplement_over_trigger_count": 4,
                    "supplement_over_trigger_rate": 0.4,
                    "total_tokens_estimated": 20000,
                    "avg_tokens_per_question": 2000.0,
                    "duplicate_doc_ratio": 0.30
                },
                "scores": {
                    "scores": [
                        {"question_id": 1, "total_score": 70, "relevance": 75, "answer_quality": 65},
                        {"question_id": 2, "total_score": 65, "relevance": 70, "answer_quality": 60},
                        {"question_id": 3, "total_score": 80, "relevance": 85, "answer_quality": 75},
                        {"question_id": 4, "total_score": 75, "relevance": 80, "answer_quality": 70},
                        {"question_id": 5, "total_score": 70, "relevance": 75, "answer_quality": 65},
                    ]
                }
            }

            treatment_results = {
                "summary": {
                    "supplement_triggered_count": 6,
                    "supplement_triggered_rate": 0.6,
                    "supplement_over_trigger_count": 2,
                    "supplement_over_trigger_rate": 0.2,
                    "total_tokens_estimated": 15000,
                    "avg_tokens_per_question": 1500.0,
                    "duplicate_doc_ratio": 0.20
                },
                "scores": {
                    "scores": [
                        {"question_id": 1, "total_score": 80, "relevance": 85, "answer_quality": 75},
                        {"question_id": 2, "total_score": 75, "relevance": 80, "answer_quality": 70},
                        {"question_id": 3, "total_score": 85, "relevance": 90, "answer_quality": 80},
                        {"question_id": 4, "total_score": 82, "relevance": 87, "answer_quality": 77},
                        {"question_id": 5, "total_score": 78, "relevance": 83, "answer_quality": 73},
                    ]
                }
            }

            ab_result = ABTestResult(
                baseline_results=baseline_results,
                treatment_results=treatment_results,
                baseline_config={"HYDE_STRATEGY": "v1"},
                treatment_config={"HYDE_STRATEGY": "v2"},
                repetitions=1
            )

            # 验证显著判断结果
            significance = ab_result.significance

            print(f"  结论: {ab_result.get_verdict()}")
            print(f"  评分改善: {significance.get('score_improved')}")
            print(f"  机制改善: {significance.get('mechanism_improved')}")
            print(f"  副作用可接受: {significance.get('side_effect_acceptable')}")

            if significance.get("recommendations"):
                print("\n  建议:")
                for rec in significance["recommendations"]:
                    print(f"    - {rec}")

            if significance.get("warnings"):
                print("\n  警告:")
                for warn in significance["warnings"]:
                    print(f"    - {warn}")

            # 检查 significance 包含必要字段
            required_fields = [
                "score_metrics_significant",
                "side_effect_metrics_acceptable",
                "mechanism_metrics_significant",
                "overall_passed",
                "recommendations",
                "warnings"
            ]

            all_fields_exist = True
            for field in required_fields:
                if field in significance:
                    print(f"  ✓ {field} 存在")
                else:
                    print(f"  ✗ {field} 缺失")
                    all_fields_exist = False

            if all_fields_exist and significance.get("score_improved"):
                print("\n  ✓ 显著判断功能测试通过")
                self.passed += 1
                return True
            else:
                print("\n  ✗ 显著判断功能测试失败")
                self.failed += 1
                return False

        except Exception as e:
            print(f"  ✗ 测试出错: {e}")
            import traceback
            traceback.print_exc()
            self.errors.append(f"significance test error: {e}")
            self.failed += 1
            return False

    def test_config_suggester(self):
        """测试配置建议生成器"""
        print("\n" + "=" * 60)
        print("测试 2: 配置建议生成器")
        print("=" * 60)

        try:
            suggester = ConfigSuggester()

            # 模拟一个显著的AB测试结果
            baseline_results = {
                "summary": {
                    "supplement_triggered_rate": 0.8,
                    "total_tokens_estimated": 30000,
                    "duplicate_doc_ratio": 0.40,
                    "anomaly_warnings": []
                }
            }

            treatment_results = {
                "summary": {
                    "supplement_triggered_rate": 1.0,  # 增加了 25%
                    "total_tokens_estimated": 40000,  # 增加了 33%
                    "duplicate_doc_ratio": 0.50,  # 增加了 25%
                    "anomaly_warnings": []
                }
            }

            # 构建带 comparison 的 ab_result
            @dataclass
            class MockABResult:
                significance: Dict
                comparison: Dict
                baseline_results: Dict
                treatment_results: Dict

            # 模拟显著性问题
            mock_significance = {
                "side_effect_metrics_acceptable": {
                    "supplement_triggered_rate": {
                        "is_acceptable": False,
                        "relative_change_pct": 25.0,
                        "threshold": -10.0
                    },
                    "total_tokens_estimated": {
                        "is_acceptable": False,
                        "relative_change_pct": 33.0,
                        "threshold": 10.0
                    }
                }
            }

            mock_comparison = {
                "total_score": {"relative_change_pct": 5.0},
                "retrieval_recall_at_5": {"relative_change_pct": -3.0}
            }

            ab_result = MockABResult(
                significance=mock_significance,
                comparison=mock_comparison,
                baseline_results=baseline_results,
                treatment_results=treatment_results
            )

            suggestions = suggester.suggest(ab_result)

            print(f"  生成了 {len(suggestions)} 条建议:")
            for i, sug in enumerate(suggestions, 1):
                print(f"    {i}. {sug}")

            if suggestions:
                print("\n  ✓ 配置建议生成器测试通过")
                self.passed += 1
                return True
            else:
                print("\n  ✗ 未生成建议")
                self.failed += 1
                return False

        except Exception as e:
            print(f"  ✗ 测试出错: {e}")
            import traceback
            traceback.print_exc()
            self.errors.append(f"config_suggester test error: {e}")
            self.failed += 1
            return False

    def test_trace_analyzer(self):
        """测试 trace 日志分析器"""
        print("\n" + "=" * 60)
        print("测试 3: Trace 日志分析器")
        print("=" * 60)

        try:
            from tests.auto_test_engine import TestResult

            analyzer = TraceAnalyzer()

            # 创建模拟的测试结果
            test_results = []
            for i in range(5):
                result = TestResult(
                    question_id=i,
                    question=f"测试问题 {i}",
                    answer=f"测试答案 {i}",
                    sources=[],
                    expected_answer=f"期望 {i}",
                    key_points=[],
                    metrics={
                        "pipeline_trace": {
                            "hyde_triggered": i % 2 == 0,
                            "hyde_query_type": "factual" if i % 2 == 0 else "reasoning",
                            "supplement_triggered": i < 2,
                            "pre_supplement_relevant_doc_ids": [f"doc_{i}_1"] if i < 2 else None,
                            "final_relevant_doc_ids": [f"doc_{i}_1"] if i < 2 else [],
                            "fine_ranking": [{"content_preview": f"content {i}"}]
                        }
                    },
                    category="reasoning" if i % 2 != 0 else "factual"
                )
                test_results.append(result)

            analysis = analyzer.analyze(test_results)

            print(f"  总问题数: {analysis['total_questions']}")
            print(f"  HyDE触发次数: {analysis['hyde_triggered_count']}")
            print(f"  补充检索触发次数: {analysis['supplement_triggered_count']}")

            if analysis.get("recommendations"):
                print("\n  建议:")
                for rec in analysis["recommendations"]:
                    print(f"    - {rec}")

            if len(analysis["problematic_questions"]) > 0:
                print(f"\n  问题案例数: {len(analysis['problematic_questions'])}")

            print("\n  ✓ Trace 日志分析器测试通过")
            self.passed += 1
            return True

        except Exception as e:
            print(f"  ✗ 测试出错: {e}")
            import traceback
            traceback.print_exc()
            self.errors.append(f"trace_analyzer test error: {e}")
            self.failed += 1
            return False

    def test_workflow_class_exists(self):
        """测试工作流类存在性"""
        print("\n" + "=" * 60)
        print("测试 4: 工作流类存在性")
        print("=" * 60)

        try:
            # 检查 TestWorkflow 类是否存在
            workflow = TestWorkflow()

            print(f"  ✓ TestWorkflow 实例化成功")
            print(f"    max_iterations: {workflow.max_iterations}")
            print(f"    current_iteration: {workflow.current_iteration}")
            print(f"    iteration_history 长度: {len(workflow.iteration_history)}")

            print("\n  ✓ 工作流类存在性测试通过")
            self.passed += 1
            return True

        except Exception as e:
            print(f"  ✗ 测试出错: {e}")
            import traceback
            traceback.print_exc()
            self.errors.append(f"workflow test error: {e}")
            self.failed += 1
            return False

    def run_all_tests(self):
        """运行所有测试"""
        print("=" * 70)
        print("循环测试工作流功能验证")
        print("=" * 70)

        self.test_significance_evaluation()
        self.test_config_suggester()
        self.test_trace_analyzer()
        self.test_workflow_class_exists()

        # 输出汇总
        print("\n" + "=" * 70)
        print("测试结果汇总")
        print("=" * 70)
        total = self.passed + self.failed
        print(f"  总计: {total} 个测试")
        print(f"  通过: {self.passed}")
        print(f"  失败: {self.failed}")

        if self.errors:
            print("\n  错误详情:")
            for err in self.errors:
                print(f"    - {err}")

        if self.failed == 0:
            print("\n  ✓ 所有测试通过！循环测试工作流功能验证成功。")
            return True
        else:
            print(f"\n  ✗ 有 {self.failed} 个测试失败，请检查上述错误。")
            return False


def main():
    tester = WorkflowTester()
    success = tester.run_all_tests()
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())

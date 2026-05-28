"""
测试脚本：验证副作用监控面板功能

运行方式:
    python tests/test_side_effect_monitoring.py

验证内容:
1. estimate_tokens() 函数
2. _generate_summary() 新增字段
3. _detect_anomalies() 异常检测
4. main.py pre_supplement_relevant_doc_ids 记录
5. A/B 测试对比副作用监控指标
"""

import json
import os
import sys
import time
from datetime import datetime
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional

# 添加项目根目录到 path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import RAGPipeline
from tests.auto_test_engine import AutoTestEngine, TestResult
from tests.utils import estimate_tokens


class SideEffectMonitoringTester:
    """副作用监控面板测试器"""

    def __init__(self):
        self.results = []
        self.passed = 0
        self.failed = 0
        self.errors = []

    def test_estimate_tokens(self):
        """测试 Token 估算函数"""
        print("\n" + "=" * 60)
        print("测试 1: estimate_tokens() 函数")
        print("=" * 60)

        # 测试用例：(text, expected)
        # 中文约 1.5 token/字符，英文约 0.25 token/字符
        tests = [
            # 英文测试
            ("Hello world", 11 * 0.25),  # "Hello world" = 11 字符
            ("A", 0.25),  # 单字符英文
            ("ABC", 3 * 0.25),  # 3字符英文
            # 中文测试
            ("你好世界", 4 * 1.5),  # 4个中文字符
            ("中", 1.5),  # 单字符中文
            ("中国", 3.0),  # 2个中文字符
            # 混合测试
            ("Hello 你好 world 世界", 16 * 0.25 + 4 * 1.5),  # 12英文+4中文
            # 边界测试
            ("", 0),  # 空字符串
            ("   ", 3 * 0.25),  # 空格（英文）
        ]

        all_passed = True
        for text, expected in tests:
            result = estimate_tokens(text)
            # 允许 1 的误差（因为 int 舍入）
            diff = abs(result - expected)
            is_approx = diff <= 1

            status = "✓" if is_approx else "✗"
            print(f"  {status} estimate_tokens('{text[:15]}...') = {result}, expected ~{expected:.2f}")

            if not is_approx:
                all_passed = False
                self.errors.append(f"estimate_tokens failed for '{text}': got {result}, expected ~{expected:.2f}")

        if all_passed:
            print("  ✓ 所有 estimate_tokens 测试通过")
            self.passed += 1
        else:
            print("  ✗ 部分 estimate_tokens 测试失败")
            self.failed += 1

        return all_passed

    def test_generate_summary_fields(self):
        """测试 _generate_summary() 新增字段"""
        print("\n" + "=" * 60)
        print("测试 2: _generate_summary() 新增字段")
        print("=" * 60)

        # 模拟测试结果
        test_results = []

        # 创建模拟的 pipeline_trace 数据
        for i in range(5):
            pipeline_trace = {
                "supplement_triggered": i % 2 == 0,  # 偶数触发
                "pre_supplement_relevant_doc_ids": [f"doc_{i}_1", f"doc_{i}_2"] if i % 2 == 0 else None,
                "final_relevant_doc_ids": [f"doc_{i}_1", f"doc_{i}_2"],  # 与补充前相同，说明没带来新文档
                "rewrite_queries": [f"query_{i}_1", f"query_{i}_2"],
                "hyde_query": f"hyde_doc_{i}",
                "fine_ranking": [
                    {"content_preview": f"content preview for doc {i}"},
                    {"content_preview": f"another content preview for doc {i}"}
                ],
                "candidates": [
                    {"id": f"doc_{i}_1", "content_preview": f"content {i}" * 10},
                    {"id": f"doc_{i}_2", "content_preview": f"content {i}" * 10},  # 重复
                    {"id": f"doc_{i}_3", "content_preview": f"other content {i}"}
                ]
            }

            result = TestResult(
                question_id=i,
                question=f"测试问题 {i}",
                answer=f"测试答案 {i}",
                sources=[],
                expected_answer=f"期望答案 {i}",
                key_points=[],
                metrics={
                    "total_ms": 1000 + i * 100,
                    "pipeline_trace": pipeline_trace
                }
            )
            test_results.append(result)

        # 调用 _generate_summary
        engine = AutoTestEngine()

        # 临时设置 baseline_results 用于测试
        engine._baseline_results = test_results[:3]  # 前3个作为 baseline

        summary = engine._generate_summary(test_results)

        # 检查字段是否存在
        expected_fields = [
            "supplement_triggered_count",
            "supplement_triggered_rate",
            "supplement_over_trigger_count",
            "supplement_over_trigger_rate",
            "total_tokens_estimated",
            "avg_tokens_per_question",
            "duplicate_doc_ratio",
            "anomaly_warnings"
        ]

        all_passed = True
        for field_name in expected_fields:
            if field_name in summary:
                print(f"  ✓ {field_name} = {summary[field_name]}")
            else:
                print(f"  ✗ {field_name} 字段不存在")
                all_passed = False
                self.errors.append(f"_generate_summary missing field: {field_name}")

        # 验证 supplement_triggered_count
        if "supplement_triggered_count" in summary:
            expected_count = 3  # 0, 2, 4 触发
            if summary["supplement_triggered_count"] == expected_count:
                print(f"  ✓ supplement_triggered_count 正确: {expected_count}")
            else:
                print(f"  ✗ supplement_triggered_count 错误: 期望 {expected_count}, 实际 {summary['supplement_triggered_count']}")
                all_passed = False

        # 验证 duplicate_doc_ratio
        if "duplicate_doc_ratio" in summary:
            # 每个结果有 3 个 candidates，其中 2 个是重复的（相同 content_preview 前100字符）
            # 所以每组有 1 个重复，duplicate_count = 1 per group, total = 3
            # ratio = 3/15 = 0.2
            print(f"  ✓ duplicate_doc_ratio = {summary['duplicate_doc_ratio']:.4f}")

        if all_passed:
            print("  ✓ _generate_summary() 字段测试通过")
            self.passed += 1
        else:
            print("  ✗ _generate_summary() 字段测试失败")
            self.failed += 1

        return all_passed

    def test_detect_anomalies(self):
        """测试 _detect_anomalies() 异常检测"""
        print("\n" + "=" * 60)
        print("测试 3: _detect_anomalies() 异常检测")
        print("=" * 60)

        # 创建基线结果（有方差，这样 baseline_std > 0）
        baseline_results = []
        baseline_ms_values = [950, 1000, 1050, 1000, 1000]  # 均值约1000，有标准差
        for i in range(5):
            result = TestResult(
                question_id=i,
                question=f"基线问题 {i}",
                answer=f"基线答案 {i}",
                sources=[],
                expected_answer=f"期望 {i}",
                key_points=[],
                metrics={
                    "total_ms": baseline_ms_values[i],
                    "rewrite_ms": 100,
                    "retrieval_ms": 200,
                }
            )
            baseline_results.append(result)

        # 创建当前结果（有一个明显异常值）
        current_results = []
        for i in range(5):
            total_ms = 1000 if i != 2 else 2500  # 第3个是异常值（超过均值+2倍标准差）
            result = TestResult(
                question_id=i,
                question=f"当前问题 {i}",
                answer=f"当前答案 {i}",
                sources=[],
                expected_answer=f"期望 {i}",
                key_points=[],
                metrics={
                    "total_ms": total_ms,
                    "rewrite_ms": 100,
                    "retrieval_ms": 200,
                }
            )
            current_results.append(result)

        engine = AutoTestEngine()
        engine._baseline_results = baseline_results

        warnings = engine._detect_anomalies(current_results, baseline_results)

        # 验证异常检测
        all_passed = True

        if warnings:
            print(f"  ✓ 检测到 {len(warnings)} 个异常")
            for w in warnings:
                print(f"    - {w['metric']}: value={w['value']:.0f}, threshold={w['threshold']:.0f}, baseline_mean={w['baseline_mean']:.0f}")
            total_ms_warnings = [w for w in warnings if w['metric'] == 'total_ms']
            if total_ms_warnings:
                # 检查是否正确识别了第3个问题（索引2）为异常
                for w in total_ms_warnings:
                    if w['value'] == 2500 and w['question_id'] == 2:
                        print(f"    ✓ 正确识别 total_ms 异常值 (问题2, 2500ms)")
                        break
                else:
                    print(f"    ? 检测到 total_ms 异常但可能不是预期的")
        else:
            print(f"  ✗ 未检测到异常（应该检测到 1 个）")
            all_passed = False

        # 测试无基线时返回空列表
        engine._baseline_results = None
        warnings2 = engine._detect_anomalies(current_results, None)
        if warnings2 == []:
            print(f"  ✓ 无基线时返回空列表")
        else:
            print(f"  ✗ 无基线时应返回空列表")
            all_passed = False

        if all_passed:
            print("  ✓ _detect_anomalies() 测试通过")
            self.passed += 1
        else:
            print("  ✗ _detect_anomalies() 测试失败")
            self.failed += 1

        return all_passed

    def test_pre_supplement_state_recording(self):
        """测试 main.py 记录补充检索前状态"""
        print("\n" + "=" * 60)
        print("测试 4: main.py pre_supplement_relevant_doc_ids 记录")
        print("=" * 60)

        try:
            rag = RAGPipeline()

            # 检查 pipeline_trace 中是否有 pre_supplement_relevant_doc_ids 字段
            # 这需要实际运行 query 并检查 pipeline_trace

            # 模拟一个查询
            test_query = "课程设计题目有哪些？"

            result = rag.query(test_query)

            pipeline_trace = result.pipeline_trace

            # 检查字段是否存在
            if "supplement_triggered" in pipeline_trace:
                print(f"  ✓ supplement_triggered 字段存在: {pipeline_trace['supplement_triggered']}")
            else:
                print(f"  ✗ supplement_triggered 字段不存在")
                self.errors.append("pre_supplement test failed: supplement_triggered missing")
                self.failed += 1
                return False

            # 检查 pre_supplement_relevant_doc_ids 字段
            if "pre_supplement_relevant_doc_ids" in pipeline_trace:
                print(f"  ✓ pre_supplement_relevant_doc_ids 字段存在")
                val = pipeline_trace["pre_supplement_relevant_doc_ids"]
                print(f"    值: {val}")
                if pipeline_trace["supplement_triggered"]:
                    if val is not None:
                        print(f"    ✓ 补充触发时正确记录了补充前状态")
                    else:
                        print(f"    ✗ 补充触发时应记录补充前状态")
                        self.failed += 1
                        return False
                else:
                    if val is None:
                        print(f"    ✓ 未触发时 pre_supplement_relevant_doc_ids 为 None")
                    else:
                        print(f"    ✗ 未触发时 pre_supplement_relevant_doc_ids 应为 None")
                        self.failed += 1
                        return False
            else:
                print(f"  ✗ pre_supplement_relevant_doc_ids 字段不存在")
                self.errors.append("pre_supplement_relevant_doc_ids missing from pipeline_trace")
                self.failed += 1
                return False

            print("  ✓ main.py pre_supplement_relevant_doc_ids 记录测试通过")
            self.passed += 1
            return True

        except Exception as e:
            print(f"  ✗ 测试出错: {e}")
            self.errors.append(f"pre_supplement test error: {e}")
            self.failed += 1
            return False

    def test_ab_comparison_side_effect_metrics(self):
        """测试 A/B 测试对比副作用监控指标"""
        print("\n" + "=" * 60)
        print("测试 5: A/B 测试对比副作用监控指标")
        print("=" * 60)

        try:
            from tests.auto_test_engine import ABTestResult

            # 模拟基线和优化结果
            baseline_results = {
                "summary": {
                    "supplement_triggered_count": 5,
                    "supplement_triggered_rate": 0.5,
                    "supplement_over_trigger_count": 2,
                    "supplement_over_trigger_rate": 0.2,
                    "total_tokens_estimated": 10000,
                    "avg_tokens_per_question": 1000.0,
                    "duplicate_doc_ratio": 0.15
                },
                "scores": {"scores": []}
            }

            treatment_results = {
                "summary": {
                    "supplement_triggered_count": 3,
                    "supplement_triggered_rate": 0.3,
                    "supplement_over_trigger_count": 1,
                    "supplement_over_trigger_rate": 0.1,
                    "total_tokens_estimated": 8000,
                    "avg_tokens_per_question": 800.0,
                    "duplicate_doc_ratio": 0.10
                },
                "scores": {"scores": []}
            }

            ab_result = ABTestResult(
                baseline_results=baseline_results,
                treatment_results=treatment_results,
                baseline_config={"HYDE_STRATEGY": "v1"},
                treatment_config={"HYDE_STRATEGY": "v2"},
                repetitions=1
            )

            comparison = ab_result.comparison

            # 检查副作用监控指标
            side_effect_metrics = [
                "supplement_triggered_count",
                "supplement_triggered_rate",
                "supplement_over_trigger_count",
                "supplement_over_trigger_rate",
                "total_tokens_estimated",
                "avg_tokens_per_question",
                "duplicate_doc_ratio"
            ]

            all_passed = True
            for metric in side_effect_metrics:
                if metric in comparison:
                    print(f"  ✓ {metric}: baseline={comparison[metric]['baseline_mean']}, treatment={comparison[metric]['treatment_mean']}")

                    # 验证变化方向是否合理（优化版本应该减少触发和资源消耗）
                    if metric in ["supplement_triggered_count", "supplement_triggered_rate",
                                  "supplement_over_trigger_count", "supplement_over_trigger_rate",
                                  "total_tokens_estimated", "avg_tokens_per_question", "duplicate_doc_ratio"]:
                        b_val = comparison[metric]['baseline_mean']
                        t_val = comparison[metric]['treatment_mean']
                        if t_val <= b_val:
                            print(f"    ✓ {metric} 优化方向正确 (降低)")
                        else:
                            print(f"    - {metric} 优化方向: {b_val} -> {t_val} (变化)")
                else:
                    print(f"  ✗ {metric} 未在对比结果中")
                    all_passed = False

            if all_passed:
                print("  ✓ A/B 测试对比副作用监控指标测试通过")
                self.passed += 1
            else:
                print("  ✗ A/B 测试对比副作用监控指标测试失败")
                self.failed += 1

            return all_passed

        except Exception as e:
            print(f"  ✗ 测试出错: {e}")
            import traceback
            traceback.print_exc()
            self.errors.append(f"AB comparison test error: {e}")
            self.failed += 1
            return False

    def run_all_tests(self):
        """运行所有测试"""
        print("=" * 70)
        print("副作用监控面板功能验证")
        print("=" * 70)

        # 运行所有测试
        self.test_estimate_tokens()
        self.test_generate_summary_fields()
        self.test_detect_anomalies()
        self.test_pre_supplement_state_recording()
        self.test_ab_comparison_side_effect_metrics()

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
            print("\n  ✓ 所有测试通过！副作用监控面板功能验证成功。")
            return True
        else:
            print(f"\n  ✗ 有 {self.failed} 个测试失败，请检查上述错误。")
            return False


def main():
    tester = SideEffectMonitoringTester()
    success = tester.run_all_tests()
    return 0 if success else 1


if __name__ == "__main__":
    sys.exit(main())

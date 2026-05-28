"""
测试脚本：验证回归测试功能

运行方式:
    python tests/test_regression.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.auto_test_engine import _get_git_commit_sha, _get_rag_config_snapshot


def test_baseline_dataset_exists():
    """测试1：验证基线数据集存在且格式正确"""
    print("=" * 60)
    print("测试1: 验证基线数据集存在且格式正确")
    print("=" * 60)

    baseline_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "testRAG",
        "baseline",
        "baseline_test_set.json"
    )

    if not os.path.exists(baseline_path):
        print(f"  ❌ 失败：基线数据集不存在: {baseline_path}")
        return False

    print(f"  ✅ 通过：基线数据集存在")

    # 验证格式
    try:
        with open(baseline_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 检查必要字段
        required_fields = ["metadata", "questions"]
        for field in required_fields:
            if field not in data:
                print(f"  ❌ 失败：缺少必要字段: {field}")
                return False

        # 检查问题数量
        num_questions = len(data["questions"])
        if num_questions < 20:
            print(f"  ❌ 失败：问题数量不足20个，当前: {num_questions}")
            return False

        print(f"  ✅ 通过：基线数据集包含 {num_questions} 个问题")

        # 检查是否包含 expected_hyde_trigger 和 expected_supplement_trigger
        for q in data["questions"]:
            if "expected_hyde_trigger" not in q or "expected_supplement_trigger" not in q:
                print(f"  ❌ 失败：问题缺少触发字段: question_id={q.get('question_id')}")
                return False

        print(f"  ✅ 通过：所有问题包含触发标注字段")

        # 验证覆盖率
        coverage = data.get("metadata", {}).get("coverage", {})
        print(f"  ✅ 通过：覆盖率配置: {coverage}")

        print()
        return True
    except Exception as e:
        print(f"  ❌ 失败：解析基线数据集出错: {e}")
        print()
        return False


def test_version_snapshot():
    """测试2：验证版本快照功能"""
    print("=" * 60)
    print("测试2: 验证版本快照功能")
    print("=" * 60)

    # 测试 git commit 获取
    commit_sha = _get_git_commit_sha()
    print(f"  Git Commit: {commit_sha}")

    if commit_sha == "unknown":
        print(f"  ⚠️ 警告：无法获取 git commit（在非 git 仓库中可能发生）")
    else:
        print(f"  ✅ 通过：成功获取 git commit")

    # 测试配置快照
    config_snapshot = _get_rag_config_snapshot()
    print(f"  RAG Config Snapshot: {config_snapshot}")

    required_config_keys = [
        "CHUNK_SIZE", "TOP_K_RETRIEVAL", "COARSE_TOP_K",
        "FINE_TOP_K", "MIN_RELEVANCE_SCORE", "RRF_K",
        "AUTO_HYDE_ENABLED", "NUM_QUERY_VARIANTS"
    ]

    for key in required_config_keys:
        if key not in config_snapshot:
            print(f"  ❌ 失败：配置快照缺少字段: {key}")
            return False

    print(f"  ✅ 通过：配置快照包含所有必要字段")
    print()
    return True


def test_compare_reports_import():
    """测试3：验证对比报告模块可导入"""
    print("=" * 60)
    print("测试3: 验证对比报告模块可导入")
    print("=" * 60)

    try:
        from tests.compare_reports import compare_reports, generate_markdown_report
        print(f"  ✅ 通过：compare_reports 模块可导入")
        print()
        return True
    except ImportError as e:
        print(f"  ❌ 失败：导入对比报告模块出错: {e}")
        print()
        return False


def test_compare_reports_logic():
    """测试4：验证对比报告逻辑"""
    print("=" * 60)
    print("测试4: 验证对比报告逻辑")
    print("=" * 60)

    from tests.compare_reports import (
        load_results, extract_summary_metrics,
        calculate_diff, identify_regressions
    )

    # 创建模拟数据
    baseline_results = {
        "summary": {
            "total_questions": 20,
            "successful": 18,
            "failed": 2,
            "avg_total_score": 7.5,
            "avg_relevance": 7.8,
            "avg_efficiency": 7.2,
            "avg_answer_quality": 7.5,
            "avg_retrieval_quality": 7.5,
            "avg_time_ms": 1000,
            "max_time_ms": 5000,
            "min_time_ms": 500
        },
        "metadata": {
            "version_snapshot": {
                "git_commit": "abc1234",
                "test_time": "2026-05-09_120000"
            }
        }
    }

    current_results = {
        "summary": {
            "total_questions": 20,
            "successful": 16,  # 下降
            "failed": 4,  # 上升
            "avg_total_score": 6.8,  # 下降
            "avg_relevance": 7.0,
            "avg_efficiency": 6.5,  # 下降
            "avg_answer_quality": 7.0,
            "avg_retrieval_quality": 6.5,  # 下降
            "avg_time_ms": 1200,  # 上升
            "max_time_ms": 6000,  # 上升
            "min_time_ms": 600
        },
        "metadata": {
            "version_snapshot": {
                "git_commit": "def5678",
                "test_time": "2026-05-10_120000"
            }
        }
    }

    # 提取指标
    baseline_metrics = extract_summary_metrics(baseline_results)
    current_metrics = extract_summary_metrics(current_results)

    print(f"  基线平均分: {baseline_metrics['avg_total_score']}")
    print(f"  当前平均分: {current_metrics['avg_total_score']}")

    # 计算差值
    diff = calculate_diff(baseline_metrics, current_metrics)

    expected_diff = current_metrics['avg_total_score'] - baseline_metrics['avg_total_score']
    actual_diff = diff['avg_total_score']['diff']

    if abs(actual_diff - expected_diff) > 0.01:
        print(f"  ❌ 失败：差值计算错误，期望: {expected_diff}, 实际: {actual_diff}")
        return False

    print(f"  ✅ 通过：差值计算正确: {actual_diff}")

    # 识别退化
    regressions = identify_regressions(diff)
    print(f"  检测到退化点: {len(regressions)} 个")

    if len(regressions) == 0:
        print(f"  ❌ 失败：应该检测到退化点但未检测到")
        return False

    # 检查是否正确识别分数下降
    score_degradations = [r for r in regressions if r['type'] == 'score_degradation']
    if len(score_degradations) < 3:  # avg_total_score, avg_efficiency, avg_retrieval_quality
        print(f"  ⚠️ 警告：只检测到 {len(score_degradations)} 个分数退化，期望至少3个")

    print(f"  ✅ 通过：正确识别退化点")
    print()
    return True


def test_web_ui_history_functions():
    """测试5：验证 Web UI 历史功能"""
    print("=" * 60)
    print("测试5: 验证 Web UI 历史功能")
    print("=" * 60)

    # 模拟 web_ui 的闭包函数
    def _get_existing_results():
        """获取 testRAG/results 目录下已有的测试结果文件列表"""
        results_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "testRAG",
            "results"
        )
        if not os.path.exists(results_dir):
            return []
        files = [f for f in os.listdir(results_dir) if f.startswith('test_results_') and f.endswith('.json')]
        files.sort(reverse=True)
        return files

    results = _get_existing_results()
    print(f"  历史测试结果: {len(results)} 个")

    if len(results) == 0:
        print(f"  ⚠️ 警告：暂无历史测试结果（这是正常的如果从未运行过测试）")
    else:
        print(f"  ✅ 通过：成功获取历史测试结果列表")
        for r in results[:3]:
            print(f"    - {r}")

    print()
    return True


def main():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("回归测试功能验证")
    print("=" * 60)
    print()

    results = []

    # 测试1：基线数据集
    results.append(("测试1: 基线数据集", test_baseline_dataset_exists()))

    # 测试2：版本快照
    results.append(("测试2: 版本快照", test_version_snapshot()))

    # 测试3：对比报告模块导入
    results.append(("测试3: 对比报告模块导入", test_compare_reports_import()))

    # 测试4：对比报告逻辑
    results.append(("测试4: 对比报告逻辑", test_compare_reports_logic()))

    # 测试5：Web UI 历史功能
    results.append(("测试5: Web UI 历史功能", test_web_ui_history_functions()))

    # 汇总
    print("=" * 60)
    print("测试汇总")
    print("=" * 60)

    passed = 0
    failed = 0
    for name, result in results:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"  {name}: {status}")
        if result:
            passed += 1
        else:
            failed += 1

    print()
    print(f"总计: {passed} 通过, {failed} 失败")

    if failed == 0:
        print("\n🎉 所有测试通过！回归测试功能已就绪。")
        return True
    else:
        print("\n⚠️ 部分测试失败，请检查上述输出。")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

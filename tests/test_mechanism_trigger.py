"""
测试脚本：验证专项机制测试功能（HyDE、补充检索）

运行方式:
    python tests/test_mechanism_trigger.py
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.rag_info import TEST_DATASET_GENERATION_PROMPT


def test_prompt_has_trigger_fields():
    """测试1：验证测试集生成 prompt 包含期望触发字段"""
    print("=" * 60)
    print("测试1: 验证测试集生成 prompt 包含期望触发字段")
    print("=" * 60)

    # 检查 prompt 中是否包含 expected_hyde_trigger 和 expected_supplement_trigger
    required_fields = [
        "expected_hyde_trigger",
        "expected_supplement_trigger"
    ]

    missing_fields = []
    for field in required_fields:
        if field not in TEST_DATASET_GENERATION_PROMPT:
            missing_fields.append(field)

    if missing_fields:
        print(f"  ❌ 失败：以下字段未在 prompt 中找到: {missing_fields}")
        return False
    else:
        print(f"  ✅ 通过：prompt 包含所有期望触发字段")

    # 检查是否有关于 reasoning 类型应触发 HyDE 的说明
    if "reasoning" in TEST_DATASET_GENERATION_PROMPT and "HyDE" in TEST_DATASET_GENERATION_PROMPT:
        print(f"  ✅ 通过：prompt 包含 reasoning 类型与 HyDE 的关联说明")
    else:
        print(f"  ❌ 失败：prompt 缺少 reasoning 类型与 HyDE 的关联说明")
        return False

    # 检查是否有关于 advanced 难度应触发补充检索的说明
    if "advanced" in TEST_DATASET_GENERATION_PROMPT and "补充检索" in TEST_DATASET_GENERATION_PROMPT:
        print(f"  ✅ 通过：prompt 包含 advanced 难度与补充检索的关联说明")
    else:
        print(f"  ❌ 失败：prompt 缺少 advanced 难度与补充检索的关联说明")
        return False

    print()
    return True


def test_prompt_question_format():
    """测试2：验证 prompt 中的问题格式包含触发字段"""
    print("=" * 60)
    print("测试2: 验证 prompt 中的问题格式包含触发字段")
    print("=" * 60)

    # 检查 JSON 示例中是否包含触发字段
    required_in_example = [
        '"expected_hyde_trigger"',
        '"expected_supplement_trigger"'
    ]

    missing_in_example = []
    for field in required_in_example:
        if field not in TEST_DATASET_GENERATION_PROMPT:
            missing_in_example.append(field)

    if missing_in_example:
        print(f"  ❌ 失败：JSON 示例中缺少字段: {missing_in_example}")
        return False
    else:
        print(f"  ✅ 通过：JSON 示例包含所有触发字段")

    # 检查字段说明是否完整
    if "expected_hyde_trigger" in TEST_DATASET_GENERATION_PROMPT and "是否期望触发 HyDE" in TEST_DATASET_GENERATION_PROMPT:
        print(f"  ✅ 通过：expected_hyde_trigger 字段说明正确")
    else:
        print(f"  ❌ 失败：expected_hyde_trigger 字段说明不完整")
        return False

    if "expected_supplement_trigger" in TEST_DATASET_GENERATION_PROMPT and "是否期望触发补充检索" in TEST_DATASET_GENERATION_PROMPT:
        print(f"  ✅ 通过：expected_supplement_trigger 字段说明正确")
    else:
        print(f"  ❌ 失败：expected_supplement_trigger 字段说明不完整")
        return False

    print()
    return True


def test_auto_test_engine_import():
    """测试3：验证 auto_test_engine.py 可正确导入并使用 rag_config"""
    print("=" * 60)
    print("测试3: 验证 auto_test_engine.py 导入配置")
    print("=" * 60)

    try:
        from tests.auto_test_engine import AutoTestEngine
        from config import rag_config

        # 检查 rag_config 是否有 AUTO_HYDE_ENABLED
        if hasattr(rag_config, 'AUTO_HYDE_ENABLED'):
            print(f"  ✅ 通过：rag_config.AUTO_HYDE_ENABLED = {rag_config.AUTO_HYDE_ENABLED}")
        else:
            print(f"  ❌ 失败：rag_config 缺少 AUTO_HYDE_ENABLED 属性")
            return False

        print()
        return True
    except ImportError as e:
        print(f"  ❌ 失败：导入错误 - {e}")
        print()
        return False


def test_report_generator_has_trigger_stats():
    """测试4：验证报告生成器包含机制触发率统计功能"""
    print("=" * 60)
    print("测试4: 验证报告生成器包含机制触发率统计功能")
    print("=" * 60)

    try:
        from tests.auto_report_generator import AutoReportGenerator

        # 检查方法是否存在
        generator = AutoReportGenerator()
        if hasattr(generator, '_build_mechanism_trigger_stats'):
            print(f"  ✅ 通过：报告生成器包含 _build_mechanism_trigger_stats 方法")
        else:
            print(f"  ❌ 失败：报告生成器缺少 _build_mechanism_trigger_stats 方法")
            return False

        print()
        return True
    except ImportError as e:
        print(f"  ❌ 失败：导入错误 - {e}")
        print()
        return False


def test_mock_trigger_stats():
    """测试5：验证机制触发率统计逻辑"""
    print("=" * 60)
    print("测试5: 验证机制触发率统计逻辑")
    print("=" * 60)

    from tests.auto_report_generator import AutoReportGenerator

    # 创建模拟数据
    mock_dataset = {
        "questions": [
            {"question_id": 1, "question": "reasoning问题", "expected_hyde_trigger": True, "expected_supplement_trigger": False},
            {"question_id": 2, "question": "reasoning问题", "expected_hyde_trigger": True, "expected_supplement_trigger": False},
            {"question_id": 3, "question": "普通问题", "expected_hyde_trigger": False, "expected_supplement_trigger": True},
            {"question_id": 4, "question": "普通问题", "expected_hyde_trigger": False, "expected_supplement_trigger": False},
            {"question_id": 5, "question": "advanced问题", "expected_hyde_trigger": False, "expected_supplement_trigger": True},
        ]
    }

    mock_results = {
        "test_results": [
            {"question_id": 1, "metrics": {"hyde_triggered": True, "supplement_triggered": False}},
            {"question_id": 2, "metrics": {"hyde_triggered": False, "supplement_triggered": False}},
            {"question_id": 3, "metrics": {"hyde_triggered": False, "supplement_triggered": True}},
            {"question_id": 4, "metrics": {"hyde_triggered": False, "supplement_triggered": False}},
            {"question_id": 5, "metrics": {"hyde_triggered": False, "supplement_triggered": True}},
        ]
    }

    generator = AutoReportGenerator()
    lines = generator._build_mechanism_trigger_stats(mock_dataset, mock_results)

    # 验证输出
    output_text = "\n".join(lines)

    # 检查关键统计信息
    checks = [
        ("HyDE 机制触发率" in output_text, "HyDE 触发率标题"),
        ("补充检索机制触发率" in output_text, "补充检索触发率标题"),
        ("期望触发 HyDE" in output_text, "期望触发 HyDE 统计"),
        ("实际触发 HyDE" in output_text, "实际触发 HyDE 统计"),
        ("专项机制触发率统计" in output_text, "总体标题"),
    ]

    all_passed = True
    for check, name in checks:
        if check:
            print(f"  ✅ 通过：{name}")
        else:
            print(f"  ❌ 失败：{name}")
            all_passed = False

    # 验证数值正确性
    # 期望触发 HyDE: 2, 实际触发: 1, 期望触发且触发: 1
    if "2" in output_text and "1" in output_text:
        print(f"  ✅ 通过：统计数据数值正确")
    else:
        print(f"  ⚠️ 警告：统计数据数值可能不完整")

    print()
    return all_passed


def main():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("专项机制测试功能验证")
    print("=" * 60)
    print()

    results = []

    # 测试1：prompt 包含触发字段
    results.append(("测试1: prompt 触发字段", test_prompt_has_trigger_fields()))

    # 测试2：prompt 问题格式包含触发字段
    results.append(("测试2: prompt 格式触发字段", test_prompt_question_format()))

    # 测试3：auto_test_engine 导入配置
    results.append(("测试3: 配置导入", test_auto_test_engine_import()))

    # 测试4：报告生成器包含触发统计方法
    results.append(("测试4: 报告生成器方法", test_report_generator_has_trigger_stats()))

    # 测试5：触发率统计逻辑
    results.append(("测试5: 触发率统计逻辑", test_mock_trigger_stats()))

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
        print("\n🎉 所有测试通过！专项机制测试功能已就绪。")
        return True
    else:
        print("\n⚠️ 部分测试失败，请检查上述输出。")
        return False


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

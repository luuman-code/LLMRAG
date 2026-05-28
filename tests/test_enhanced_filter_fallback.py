# tests/test_enhanced_filter_fallback.py
"""
增强型过滤器后备机制测试

验证多种匹配变体（精确匹配、数字转换、部分匹配、宽松匹配）是否正常工作。

用法:
    python -m tests.test_enhanced_filter_fallback
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_enhanced_filter_construction():
    """测试增强型过滤器构建"""
    print("\n" + "=" * 70)
    print("测试 1: 增强型过滤器构建")
    print("=" * 70)

    from retrieval.llm_router import LLMRouter

    router = LLMRouter()

    test_cases = [
        {
            "query": "XX政策文件第3章关于申请条件的规定",
            "desc": "完整引用：doc + chap + key"
        },
        {
            "query": "购房合同第8条违约责任",
            "desc": "完整引用：doc + chap + key"
        },
        {
            "query": "关于申请条件的规定",
            "desc": "只有关键词"
        },
    ]

    for tc in test_cases:
        query = tc["query"]
        decision = router.route(query)

        print(f"\nQuery: {query} ({tc['desc']})")
        print(f"  提取结果:")
        print(f"    - doc_ref: {decision.document_reference}")
        print(f"    - chap_ref: {decision.chapter_reference}")
        print(f"    - key_ref: {decision.keyword_reference}")

        if decision.enhanced_graded_filters:
            print(f"  增强过滤器变体数量: {len(decision.enhanced_graded_filters)}")

            # 按优先级排序显示
            for priority, (level, var_type, f) in decision.enhanced_graded_filters[:10]:  # 只显示前10个
                print(f"    [P{priority}] Level{level} ({var_type}): {str(f)[:60]}...")
        else:
            print("  无增强过滤器")

    print("\n✅ 增强型过滤器构建测试完成")


def test_number_conversion():
    """测试数字格式转换"""
    print("\n" + "=" * 70)
    print("测试 2: 数字格式转换")
    print("=" * 70)

    from retrieval.llm_router import LLMRouter

    router = LLMRouter()

    # 测试中文数字转换
    test_numbers = [
        "第3章",
        "第10条",
        "1.2.3节",
        "第1章",
    ]

    print("\n中文数字转换测试:")
    for num in test_numbers:
        variants = router._generate_chinese_numerals(num)
        print(f"  {num} -> {variants}")

    # 测试章节引用提取
    print("\n章节引用 + 数字转换:")
    queries_with_chinese = [
        "XX政策文件第三章关于申请条件的规定",
        "YY合同第八条违约责任",
    ]

    for query in queries_with_chinese:
        decision = router.route(query)
        print(f"\nQuery: {query}")
        print(f"  提取的章节: {decision.chapter_reference}")

        if decision.enhanced_graded_filters:
            # 查找数字转换相关的过滤器
            for priority, (level, var_type, f) in decision.enhanced_graded_filters:
                if 'number_converted' in var_type or 'converted' in str(f):
                    print(f"  数字转换过滤器: Level{level} ({var_type}): {f}")

    print("\n✅ 数字格式转换测试完成")


def test_partial_matching():
    """测试部分匹配"""
    print("\n" + "=" * 70)
    print("测试 3: 部分匹配")
    print("=" * 70)

    from retrieval.llm_router import LLMRouter

    router = LLMRouter()

    # 测试长关键词的部分匹配
    test_cases = [
        ("关于申请条件的规定", "申请条件"),  # 短关键词
        ("关于社会保险缴纳标准的规定", "缴纳标准"),  # 长关键词
        ("关于住房公积金贷款政策的规定", "贷款政策"),  # 长关键词
    ]

    print("\n部分匹配测试:")
    for query, expected_partial in test_cases:
        decision = router.route(query)
        print(f"\nQuery: {query}")
        print(f"  提取的关键词: {decision.keyword_reference}")
        print(f"  期望的部分匹配: {expected_partial}")

        if decision.enhanced_graded_filters:
            # 查找部分匹配相关的过滤器
            for priority, (level, var_type, f) in decision.enhanced_graded_filters:
                if var_type == 'partial':
                    print(f"  部分匹配过滤器: Level{level} ({var_type}): {f}")

    print("\n✅ 部分匹配测试完成")


def test_variation_priority():
    """测试变体优先级"""
    print("\n" + "=" * 70)
    print("测试 4: 变体优先级")
    print("=" * 70)

    from retrieval.llm_router import LLMRouter

    router = LLMRouter()

    query = "XX政策文件第3章关于申请条件的规定"
    decision = router.route(query)

    print(f"\nQuery: {query}")
    print(f"  增强过滤器变体按优先级排序:")

    if decision.enhanced_graded_filters:
        # 按优先级排序显示
        sorted_filters = sorted(decision.enhanced_graded_filters, key=lambda x: x[0])

        print(f"\n  {'优先级':<8} {'级别':<6} {'变体类型':<20} {'过滤器'}")
        print(f"  {'-'*70}")

        for priority, (level, var_type, f) in sorted_filters[:15]:  # 只显示前15个
            filter_str = str(f)[:40]
            print(f"  {priority:<8} {level:<6} {var_type:<20} {filter_str}...")

        print(f"\n  优先级说明:")
        print(f"    exact (0)         → 精确匹配，最优先")
        print(f"    number_converted  → 数字转换，次优先")
        print(f"    partial           → 部分匹配，再次")
        print(f"    relaxed (300+)     → 宽松匹配，最后")

    print("\n✅ 变体优先级测试完成")


def test_filter_variation_types():
    """测试所有过滤器变体类型"""
    print("\n" + "=" * 70)
    print("测试 5: 过滤器变体类型统计")
    print("=" * 70)

    from retrieval.llm_router import LLMRouter

    router = LLMRouter()

    test_queries = [
        "XX政策文件第3章关于申请条件的规定",
        "购房合同第8条违约责任",
        "关于社保缴纳标准的规定",
        "申报条件",
        "设备操作手册中关于维护保养的说明",
    ]

    # 统计各种变体类型的使用情况
    var_type_count = {}

    for query in test_queries:
        decision = router.route(query)
        if decision.enhanced_graded_filters:
            for priority, (level, var_type, f) in decision.enhanced_graded_filters:
                if var_type not in var_type_count:
                    var_type_count[var_type] = 0
                var_type_count[var_type] += 1

    print(f"\n变体类型使用统计:")
    for var_type, count in sorted(var_type_count.items(), key=lambda x: x[0]):
        print(f"  {var_type:<20}: {count} 次")

    print("\n✅ 过滤器变体类型统计测试完成")


def main():
    """运行所有测试"""
    print("""
    ╔══════════════════════════════════════════════════════════════════════╗
    ║         增强型过滤器后备机制测试                                   ║
    ╠══════════════════════════════════════════════════════════════════════╣
    ║ 功能验证:                                                         ║
    ║  1. 验证增强型过滤器构建                                          ║
    ║  2. 验证数字格式转换 (第3章 ↔ 第三章)                           ║
    ║  3. 验证部分匹配 (长关键词截取)                                  ║
    ║  4. 验证变体优先级 (exact → number_converted → partial → relaxed)║
    ║  5. 验证过滤器变体类型统计                                       ║
    ╚══════════════════════════════════════════════════════════════════════╝
    """)

    try:
        test_enhanced_filter_construction()
        test_number_conversion()
        test_partial_matching()
        test_variation_priority()
        test_filter_variation_types()

        print("\n" + "=" * 70)
        print("🎉 所有测试完成!")
        print("=" * 70)

    except Exception as e:
        print(f"\n\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

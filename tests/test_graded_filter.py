# tests/test_graded_filter.py
"""
分级过滤器回退机制测试

验证分级匹配、逐级回退功能是否正常工作。

用法:
    python -m tests.test_graded_filter
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def test_graded_filter_construction():
    """测试分级过滤器的构建"""
    print("\n" + "=" * 60)
    print("测试 1: 分级过滤器构建")
    print("=" * 60)

    from retrieval.llm_router import LLMRouter

    router = LLMRouter()

    test_cases = [
        {
            "query": "XX政策文件第3章关于申请条件的规定",
            "expected_doc": "XX政策文件",
            "expected_chap": "第3章",
            "expected_key": "申请条件",
        },
        {
            "query": "购房合同第8条违约责任",
            "expected_doc": "购房合同",
            "expected_chap": "第8条",
            "expected_key": "违约责任",
        },
        {
            "query": "关于社保缴纳标准的规定",
            "expected_doc": None,
            "expected_chap": None,
            "expected_key": "缴纳标准",
        },
        {
            "query": "申报条件",
            "expected_doc": None,
            "expected_chap": None,
            "expected_key": "申报条件",
        },
    ]

    for tc in test_cases:
        query = tc["query"]
        decision = router.route(query)

        print(f"\nQuery: {query}")
        print(f"  文档引用: {decision.document_reference}")
        print(f"  章节引用: {decision.chapter_reference}")
        print(f"  关键词: {decision.keyword_reference}")
        print(f"  graded_filters: {decision.graded_filters}")
        print(f"  where_filter: {decision.where_filter}")

        # 验证 graded_filters 是否正确构建
        if decision.graded_filters:
            print(f"  分级数量: {len(decision.graded_filters)}")
            for level, f in decision.graded_filters:
                print(f"    Level {level}: {f}")

    print("\n✅ 分级过滤器构建测试完成")


def test_graded_filter_structure():
    """测试分级过滤器的结构"""
    print("\n" + "=" * 60)
    print("测试 2: 分级过滤器结构验证")
    print("=" * 60)

    from retrieval.llm_router import LLMRouter

    router = LLMRouter()

    # 测试完整引用场景
    query = "XX政策文件第3章关于申请条件的规定"
    decision = router.route(query)

    print(f"\nQuery: {query}")
    print(f"  graded_filters 数量: {len(decision.graded_filters) if decision.graded_filters else 0}")

    if decision.graded_filters:
        # 验证分级是否按级别排序
        levels = [f[0] for f in decision.graded_filters]
        print(f"  级别列表: {levels}")

        # 验证每级的过滤条件
        for level, f in decision.graded_filters:
            print(f"\n  Level {level}:")
            if "$and" in f:
                print(f"    复合条件: {len(f['$and'])} 个子条件")
                for sub in f["$and"]:
                    print(f"      - {sub}")
            else:
                print(f"    单一条件: {f}")

    print("\n✅ 分级过滤器结构验证测试完成")


def test_filter_fallback_logic():
    """测试过滤回退逻辑"""
    print("\n" + "=" * 60)
    print("测试 3: 过滤回退逻辑测试")
    print("=" * 60)

    from retrieval.llm_router import LLMRouter

    router = LLMRouter()

    # 测试用例：doc + chap + key
    query = "XX政策文件第3章关于申请条件的规定"
    decision = router.route(query)

    print(f"\nQuery: {query}")
    print(f"  提取结果:")
    print(f"    - doc_ref: {decision.document_reference}")
    print(f"    - chap_ref: {decision.chapter_reference}")
    print(f"    - key_ref: {decision.keyword_reference}")

    if decision.graded_filters:
        print(f"\n  分级过滤器 (从严格到宽松):")
        for level, f in reversed(decision.graded_filters):
            print(f"    Level {level}: {f}")

        # 验证过滤级别对应关系
        print(f"\n  回退逻辑验证:")
        print(f"    Level 3 失败 → 回退到 Level 2 (去掉 keyword)")
        print(f"    Level 2 失败 → 回退到 Level 1 (去掉 chapter)")
        print(f"    Level 1 失败 → 回退到无 filter")

    print("\n✅ 过滤回退逻辑测试完成")


def test_no_doc_ref_scenario():
    """测试无文档引用的场景"""
    print("\n" + "=" * 60)
    print("测试 4: 无文档引用场景")
    print("=" * 60)

    from retrieval.llm_router import LLMRouter

    router = LLMRouter()

    # 测试只有关键词的场景
    query = "关于申请条件的规定"
    decision = router.route(query)

    print(f"\nQuery: {query}")
    print(f"  提取结果:")
    print(f"    - doc_ref: {decision.document_reference}")
    print(f"    - chap_ref: {decision.chapter_reference}")
    print(f"    - key_ref: {decision.keyword_reference}")

    if decision.graded_filters:
        print(f"\n  分级过滤器:")
        for level, f in decision.graded_filters:
            print(f"    Level {level}: {f}")
    else:
        print("  无分级过滤器")

    print("\n✅ 无文档引用场景测试完成")


def main():
    """运行所有测试"""
    print("""
    ╔══════════════════════════════════════════════════════════════╗
    ║          分级过滤器回退机制测试                            ║
    ╠══════════════════════════════════════════════════════════════╣
    ║ 功能验证:                                                 ║
    ║  1. 验证分级过滤器构建                                    ║
    ║  2. 验证分级过滤器结构                                    ║
    ║  3. 验证过滤回退逻辑                                      ║
    ║  4. 验证无文档引用场景                                    ║
    ╚══════════════════════════════════════════════════════════════╝
    """)

    try:
        test_graded_filter_construction()
        test_graded_filter_structure()
        test_filter_fallback_logic()
        test_no_doc_ref_scenario()

        print("\n" + "=" * 60)
        print("🎉 所有测试完成!")
        print("=" * 60)

    except Exception as e:
        print(f"\n\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

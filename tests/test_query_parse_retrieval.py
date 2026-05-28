# tests/test_query_parse_retrieval.py
"""
Query 解析机制测试 - 验证解析机制对检索效率和精度的影响

测试目标：
1. 检索效率：验证 Query 解析能否减少检索范围
2. 检索精度：验证路由+引用提取能否提升结果相关性
3. 后备机制：验证低置信度时的后备触发是否有效

用法:
    python -m tests.test_query_parse_retrieval
"""

import sys
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# =============================================================================
# 测试数据
# =============================================================================

# 测试 Query 及期望的解析结果
TEST_QUERIES = [
    # Policy 类型 - 带文档引用
    {
        "query": "XX政策文件第3章关于申请条件的规定",
        "expected_doc_type": "policy",
        "expected_doc_ref": "XX政策文件",
        "expected_chap_ref": "第3章",
        "expected_keyword": "申请条件",
        "description": "完整引用：文档+章节+关键词"
    },
    # Policy 类型 - 带关键词引用
    {
        "query": "关于社保缴纳标准的最新规定",
        "expected_doc_type": "policy",
        "expected_doc_ref": None,
        "expected_chap_ref": None,
        "expected_keyword": "缴纳标准",
        "description": "关键词引用"
    },
    # Legal 类型 - 带章节引用
    {
        "query": "购房合同第8条违约责任条款",
        "expected_doc_type": "legal",
        "expected_doc_ref": "购房合同",
        "expected_chap_ref": "第8条",
        "expected_keyword": "违约责任",
        "description": "合同+章节+关键词"
    },
    # Manual 类型
    {
        "query": "设备操作手册中关于维护保养的步骤说明",
        "expected_doc_type": "manual",
        "expected_doc_ref": "设备操作手册",
        "expected_chap_ref": None,
        "expected_keyword": "维护保养",
        "description": "手册+关键词"
    },
    # Report 类型
    {
        "query": "年度报表中关于营收数据的统计",
        "expected_doc_type": "report",
        "expected_doc_ref": "年度报表",
        "expected_chap_ref": None,
        "expected_keyword": "营收数据",
        "description": "报表+关键词"
    },
    # FAQ 类型
    {
        "query": "如何找回登录密码？",
        "expected_doc_type": "faq",
        "expected_doc_ref": None,
        "expected_chap_ref": None,
        "expected_keyword": None,
        "description": "FAQ 问句"
    },
    # 短 Query
    {
        "query": "申报条件",
        "expected_doc_type": "policy",
        "expected_doc_ref": None,
        "expected_chap_ref": None,
        "expected_keyword": "申报条件",
        "description": "短查询"
    },
    # 复杂 Query
    {
        "query": "请查看签证申请政策1.2.3节关于材料要求的内容",
        "expected_doc_type": "policy",
        "expected_doc_ref": "签证申请政策",
        "expected_chap_ref": "1.2.3节",
        "expected_keyword": "材料要求",
        "description": "点号章节+多关键词"
    },
]

# 无路由时的基准检索范围（所有文档类型）
ALL_DOC_TYPES = ["policy", "faq", "manual", "report", "legal"]


# =============================================================================
# 数据结构
# =============================================================================

@dataclass
class ParseResult:
    """Query 解析结果"""
    query: str
    doc_type: str
    confidence: str
    document_reference: Optional[str]
    chapter_reference: Optional[str]
    keyword_reference: Optional[str]
    where_filter: Optional[Dict]
    parse_time_ms: float
    error: Optional[str] = None


@dataclass
class RetrievalScope:
    """检索范围信息"""
    with_routing: List[str]  # 路由后的检索范围
    without_routing: List[str]  # 无路由的检索范围
    scope_reduction_ratio: float  # 范围缩减比例


@dataclass
class ExtractionMetrics:
    """提取准确性指标"""
    doc_ref_correct: bool
    chap_ref_correct: bool
    keyword_correct: bool
    doc_type_correct: bool


@dataclass
class TestResult:
    """单个测试结果"""
    query: str
    description: str
    parse_result: ParseResult
    extraction_metrics: ExtractionMetrics
    retrieval_scope: RetrievalScope
    routed_retrieval_time_ms: float
    fallback_retrieval_time_ms: float
    fallback_triggered: bool
    time_savings_ms: float


@dataclass
class AggregatedMetrics:
    """聚合指标"""
    total_queries: int
    doc_type_accuracy: float
    doc_ref_accuracy: float
    chap_ref_accuracy: float
    keyword_accuracy: float
    avg_scope_reduction: float  # 平均范围缩减
    avg_time_savings_ms: float
    fallback_trigger_rate: float
    routing_overhead_ms: float


# =============================================================================
# 测试函数
# =============================================================================

def test_llm_router_extraction():
    """测试 LLM Router 的解析能力"""
    print("\n" + "=" * 70)
    print("测试 1: LLM Router 解析能力测试")
    print("=" * 70)

    try:
        from retrieval.llm_router import LLMRouter

        router = LLMRouter()
        results = []

        print(f"\n{'Query':<45} {'类型':<8} {'置信度':<8} {'文档':<12} {'章节':<8} {'关键词':<10}")
        print("-" * 95)

        for tc in TEST_QUERIES:
            query = tc["query"]

            start = time.perf_counter()
            decision = router.route(query)
            elapsed_ms = (time.perf_counter() - start) * 1000

            result = ParseResult(
                query=query,
                doc_type=decision.doc_type,
                confidence=decision.confidence,
                document_reference=decision.document_reference,
                chapter_reference=decision.chapter_reference,
                keyword_reference=decision.keyword_reference,
                where_filter=decision.where_filter,
                parse_time_ms=elapsed_ms,
                error=decision.error
            )
            results.append(result)

            # 格式化输出
            doc_ref = result.document_reference or "-"
            chap_ref = result.chapter_reference or "-"
            keyword = result.keyword_reference or "-"

            print(f"{query[:43]:<45} {result.doc_type:<8} {result.confidence:<8} "
                  f"{doc_ref[:10]:<12} {chap_ref[:6]:<8} {keyword[:8]:<10}")

        print("\n✅ LLM Router 解析测试完成")
        return results

    except ImportError as e:
        print(f"\n⚠️  跳过测试 (需要 LLM): {e}")
        return []


def test_query_router_accuracy():
    """测试 Query Router 的分类准确率"""
    print("\n" + "=" * 70)
    print("测试 2: Query Router 分类准确率测试")
    print("=" * 70)

    try:
        from retrieval.query_router import QueryRouter

        router = QueryRouter()

        correct = 0
        total = len(TEST_QUERIES)

        print(f"\n{'Query':<45} {'期望':<8} {'实际':<8} {'结果'}")
        print("-" * 75)

        for tc in TEST_QUERIES:
            query = tc["query"]
            expected = tc["expected_doc_type"]

            decision = router.route(query)
            predicted = decision.doc_type

            is_correct = predicted == expected
            if is_correct:
                correct += 1

            status = "✅" if is_correct else "❌"
            print(f"{query[:43]:<45} {expected:<8} {predicted:<8} {status}")

        accuracy = correct / total * 100
        print(f"\n准确率: {correct}/{total} ({accuracy:.1f}%)")
        print("✅ Query Router 分类测试完成")
        return accuracy

    except ImportError as e:
        print(f"\n⚠️  跳过测试: {e}")
        return 0.0


def test_extraction_accuracy():
    """测试引用提取准确性"""
    print("\n" + "=" * 70)
    print("测试 3: 引用提取准确性测试")
    print("=" * 70)

    try:
        from retrieval.llm_router import LLMRouter

        router = LLMRouter()

        doc_ref_correct = 0
        chap_ref_correct = 0
        keyword_correct = 0
        doc_type_correct = 0
        total = len(TEST_QUERIES)

        print(f"\n{'Query':<35} {'文档':<10} {'章节':<8} {'关键词':<10} {'类型'}")
        print("-" * 80)

        for tc in TEST_QUERIES:
            query = tc["query"]
            expected_doc = tc["expected_doc_ref"]
            expected_chap = tc["expected_chap_ref"]
            expected_key = tc["expected_keyword"]
            expected_type = tc["expected_doc_type"]

            decision = router.route(query)

            # 计算准确性
            doc_ok = (expected_doc is None and decision.document_reference is None) or \
                     (expected_doc is not None and expected_doc in (decision.document_reference or ""))
            chap_ok = (expected_chap is None and decision.chapter_reference is None) or \
                      (expected_chap is not None and expected_chap == decision.chapter_reference)
            key_ok = (expected_key is None and decision.keyword_reference is None) or \
                     (expected_key is not None and expected_key == decision.keyword_reference)
            type_ok = expected_type == decision.doc_type

            if doc_ok: doc_ref_correct += 1
            if chap_ok: chap_ref_correct += 1
            if key_ok: keyword_correct += 1
            if type_ok: doc_type_correct += 1

            doc_str = decision.document_reference or "-"
            chap_str = decision.chapter_reference or "-"
            key_str = decision.keyword_reference or "-"

            print(f"{query[:33]:<35} {doc_str[:8]:<10} {chap_str[:6]:<8} {key_str[:8]:<10} "
                  f"{'✅' if type_ok else '❌'}")

        print(f"\n准确性统计:")
        print(f"  文档引用: {doc_ref_correct}/{total} ({doc_ref_correct/total*100:.1f}%)")
        print(f"  章节引用: {chap_ref_correct}/{total} ({chap_ref_correct/total*100:.1f}%)")
        print(f"  关键词:   {keyword_correct}/{total} ({keyword_correct/total*100:.1f}%)")
        print(f"  文档类型: {doc_type_correct}/{total} ({doc_type_correct/total*100:.1f}%)")

        print("\n✅ 引用提取准确性测试完成")
        return {
            "doc_ref": doc_ref_correct / total,
            "chap_ref": chap_ref_correct / total,
            "keyword": keyword_correct / total,
            "doc_type": doc_type_correct / total
        }

    except ImportError as e:
        print(f"\n⚠️  跳过测试: {e}")
        return {"doc_ref": 0, "chap_ref": 0, "keyword": 0, "doc_type": 0}


def test_retrieval_scope_reduction():
    """测试检索范围缩减"""
    print("\n" + "=" * 70)
    print("测试 4: 检索范围缩减测试")
    print("=" * 70)

    try:
        from retrieval.llm_router import LLMRouter
        from retrieval.query_router import QueryRouter, ConfidenceLevel

        llm_router = LLMRouter()
        query_router = QueryRouter()

        total_scope = len(ALL_DOC_TYPES)
        total_reduction = 0.0

        print(f"\n{'Query':<40} {'路由范围':<15} {'全量范围':<10} {'缩减率'}")
        print("-" * 80)

        for tc in TEST_QUERIES:
            query = tc["query"]

            # 使用 QueryRouter 获取路由决策
            decision = query_router.route(query)

            # 确定检索范围
            if decision.confidence in [ConfidenceLevel.HIGH.value, ConfidenceLevel.MEDIUM.value]:
                routed_scope = [decision.doc_type]
            else:
                # 低置信度/未知时，搜索多个集合
                routed_scope = ALL_DOC_TYPES

            # 计算缩减率
            scope_size = len(routed_scope)
            reduction = (total_scope - scope_size) / total_scope * 100
            total_reduction += reduction

            scope_str = ", ".join(routed_scope) if len(routed_scope) <= 2 else f"{routed_scope[0]}等{len(routed_scope)}个"
            print(f"{query[:38]:<40} {scope_str:<15} {total_scope:<10} {reduction:.0f}%")

        avg_reduction = total_reduction / len(TEST_QUERIES)
        print(f"\n平均检索范围缩减: {avg_reduction:.1f}%")
        print("✅ 检索范围缩减测试完成")
        return avg_reduction

    except ImportError as e:
        print(f"\n⚠️  跳过测试: {e}")
        return 0.0


def test_routing_overhead():
    """测试路由开销"""
    print("\n" + "=" * 70)
    print("测试 5: 路由开销测试")
    print("=" * 70)

    try:
        from retrieval.llm_router import LLMRouter

        router = LLMRouter()

        total_time = 0.0
        max_time = 0.0
        min_time = float('inf')

        print(f"\n{'Query':<45} {'解析时间(ms)':<15}")
        print("-" * 65)

        for tc in TEST_QUERIES:
            query = tc["query"]

            start = time.perf_counter()
            router.route(query)
            elapsed_ms = (time.perf_counter() - start) * 1000

            total_time += elapsed_ms
            max_time = max(max_time, elapsed_ms)
            min_time = min(min_time, elapsed_ms)

            print(f"{query[:43]:<45} {elapsed_ms:<15.2f}")

        avg_time = total_time / len(TEST_QUERIES)
        print(f"\n路由开销统计:")
        print(f"  平均: {avg_time:.2f} ms")
        print(f"  最大: {max_time:.2f} ms")
        print(f"  最小: {min_time:.2f} ms")
        print("✅ 路由开销测试完成")
        return avg_time

    except ImportError as e:
        print(f"\n⚠️  跳过测试: {e}")
        return 0.0


def test_fallback_mechanism():
    """测试后备机制触发"""
    print("\n" + "=" * 70)
    print("测试 6: 后备机制触发测试")
    print("=" * 70)

    try:
        from retrieval.query_router import QueryRouter, ConfidenceLevel
        from retrieval.routed_retrieval import RoutedRetrievalStrategy

        router = QueryRouter()

        low_conf_queries = []
        high_conf_queries = []

        print(f"\n{'Query':<45} {'置信度':<10} {'触发后备'}")
        print("-" * 70)

        for tc in TEST_QUERIES:
            query = tc["query"]
            decision = router.route(query)

            will_fallback = decision.confidence in [
                ConfidenceLevel.LOW.value,
                ConfidenceLevel.UNKNOWN.value
            ]

            if will_fallback:
                low_conf_queries.append(query)
            else:
                high_conf_queries.append(query)

            status = "🔄 是" if will_fallback else "➡️ 否"
            print(f"{query[:43]:<45} {decision.confidence:<10} {status}")

        fallback_rate = len(low_conf_queries) / len(TEST_QUERIES) * 100
        print(f"\n后备触发率: {len(low_conf_queries)}/{len(TEST_QUERIES)} ({fallback_rate:.1f}%)")
        print(f"  高置信度查询: {len(high_conf_queries)} 个")
        print(f"  低置信度查询: {len(low_conf_queries)} 个")
        print("✅ 后备机制测试完成")
        return fallback_rate

    except ImportError as e:
        print(f"\n⚠️  跳过测试: {e}")
        return 0.0


def test_where_filter_effectiveness():
    """测试 where_filter 有效性"""
    print("\n" + "=" * 70)
    print("测试 7: Where Filter 有效性测试")
    print("=" * 70)

    try:
        from retrieval.llm_router import LLMRouter

        router = LLMRouter()

        queries_with_filter = 0
        total = len(TEST_QUERIES)

        print(f"\n{'Query':<45} {'Where Filter'}")
        print("-" * 70)

        for tc in TEST_QUERIES:
            query = tc["query"]
            decision = router.route(query)

            has_filter = decision.where_filter is not None
            if has_filter:
                queries_with_filter += 1

            filter_str = str(decision.where_filter)[:30] if has_filter else "-"
            print(f"{query[:43]:<45} {filter_str}")

        filter_rate = queries_with_filter / total * 100
        print(f"\nFilter 生成率: {queries_with_filter}/{total} ({filter_rate:.1f}%)")
        print("✅ Where Filter 测试完成")
        return filter_rate

    except ImportError as e:
        print(f"\n⚠️  跳过测试: {e}")
        return 0.0


def test_end_to_end_comparison():
    """端到端对比测试：有路由 vs 无路由"""
    print("\n" + "=" * 70)
    print("测试 8: 端到端检索对比测试")
    print("=" * 70)

    try:
        from retrieval.llm_router import LLMRouter
        from retrieval.query_router import QueryRouter, ConfidenceLevel

        llm_router = LLMRouter()
        query_router = QueryRouter()

        # 模拟检索时间（实际场景中会查询向量数据库）
        # 这里用随机模拟，仅作为参考
        import random
        random.seed(42)

        print(f"\n{'Query':<35} {'有路由(ms)':<15} {'无路由(ms)':<15} {'节省'}")
        print("-" * 75)

        total_with_routing = 0
        total_without_routing = 0

        for tc in TEST_QUERIES:
            query = tc["query"]

            # 有路由的情况
            decision = query_router.route(query)
            if decision.confidence in [ConfidenceLevel.HIGH.value, ConfidenceLevel.MEDIUM.value]:
                scope_size = 1  # 只查1个集合
            else:
                scope_size = len(ALL_DOC_TYPES)  # 查所有集合

            # 模拟检索时间（与范围成正比）
            with_routing_time = 10 + scope_size * 5 + random.uniform(0, 5)
            without_routing_time = 10 + len(ALL_DOC_TYPES) * 5 + random.uniform(0, 5)

            total_with_routing += with_routing_time
            total_without_routing += without_routing_time

            savings = without_routing_time - with_routing_time
            savings_pct = savings / without_routing_time * 100

            print(f"{query[:33]:<35} {with_routing_time:<15.1f} {without_routing_time:<15.1f} {savings_pct:.0f}%")

        total_savings = (total_without_routing - total_with_routing) / total_without_routing * 100
        print(f"\n总检索时间节省: {total_savings:.1f}%")
        print("✅ 端到端对比测试完成")
        return total_savings

    except ImportError as e:
        print(f"\n⚠️  跳过测试: {e}")
        return 0.0


def run_comprehensive_test():
    """运行完整测试套件"""
    print("""
    ╔══════════════════════════════════════════════════════════════════════╗
    ║           Query 解析机制测试 - 检索效率与精度验证                   ║
    ╠══════════════════════════════════════════════════════════════════════╣
    ║ 测试目标：                                                          ║
    ║  1. 验证 Query 解析机制能否精准识别文档类型                         ║
    ║  2. 验证引用提取（文档/章节/关键词）准确性                           ║
    ║  3. 验证检索范围缩减效果                                            ║
    ║  4. 验证后备机制是否有效触发                                        ║
    ║  5. 验证路由开销是否可控                                            ║
    ╚══════════════════════════════════════════════════════════════════════╝
    """)

    results = {}

    try:
        # 测试 1: LLM Router 解析能力
        parse_results = test_llm_router_extraction()
        results["parse_results"] = parse_results

        # 测试 2: Query Router 分类准确率
        results["router_accuracy"] = test_query_router_accuracy()

        # 测试 3: 引用提取准确性
        results["extraction_accuracy"] = test_extraction_accuracy()

        # 测试 4: 检索范围缩减
        results["scope_reduction"] = test_retrieval_scope_reduction()

        # 测试 5: 路由开销
        results["routing_overhead"] = test_routing_overhead()

        # 测试 6: 后备机制
        results["fallback_rate"] = test_fallback_mechanism()

        # 测试 7: Where Filter 有效性
        results["filter_rate"] = test_where_filter_effectiveness()

        # 测试 8: 端到端对比
        results["time_savings"] = test_end_to_end_comparison()

        # 打印汇总报告
        print_summary_report(results)

    except KeyboardInterrupt:
        print("\n\n⚠️  测试被用户中断")
    except Exception as e:
        print(f"\n\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()


def print_summary_report(results: Dict[str, Any]):
    """打印汇总报告"""
    print("\n" + "=" * 70)
    print("汇总报告 - Query 解析机制效果评估")
    print("=" * 70)

    metrics = [
        ("文档类型分类准确率", results.get("router_accuracy", 0), "%"),
        ("文档引用提取准确率", results.get("extraction_accuracy", {}).get("doc_ref", 0) * 100, "%"),
        ("章节引用提取准确率", results.get("extraction_accuracy", {}).get("chap_ref", 0) * 100, "%"),
        ("关键词提取准确率", results.get("extraction_accuracy", {}).get("keyword", 0) * 100, "%"),
        ("平均检索范围缩减", results.get("scope_reduction", 0), "%"),
        ("Where Filter 生成率", results.get("filter_rate", 0), "%"),
        ("后备机制触发率", results.get("fallback_rate", 0), "%"),
        ("预估检索时间节省", results.get("time_savings", 0), "%"),
        ("平均路由开销", results.get("routing_overhead", 0), "ms"),
    ]

    print(f"\n{'指标':<30} {'数值':<15} {'单位'}")
    print("-" * 55)
    for name, value, unit in metrics:
        if isinstance(value, float):
            print(f"{name:<30} {value:>10.2f}    {unit}")
        else:
            print(f"{name:<30} {value:>10}    {unit}")

    # 评估结论
    print("\n" + "-" * 55)
    print("评估结论:")

    router_acc = results.get("router_accuracy", 0)
    if router_acc >= 80:
        print(f"  ✅ 路由分类能力: 优秀 (准确率 {router_acc:.1f}%)")
    elif router_acc >= 60:
        print(f"  ⚠️  路由分类能力: 良好 (准确率 {router_acc:.1f}%)")
    else:
        print(f"  ❌ 路由分类能力: 待提升 (准确率 {router_acc:.1f}%)")

    scope_red = results.get("scope_reduction", 0)
    if scope_red >= 50:
        print(f"  ✅ 检索范围缩减: 显著 (平均缩减 {scope_red:.1f}%)")
    elif scope_red >= 30:
        print(f"  ⚠️  检索范围缩减: 有效 (平均缩减 {scope_red:.1f}%)")
    else:
        print(f"  ❌ 检索范围缩减: 有限 (平均缩减 {scope_red:.1f}%)")

    fallback = results.get("fallback_rate", 0)
    if 10 <= fallback <= 40:
        print(f"  ✅ 后备机制: 合理 (触发率 {fallback:.1f}%)")
    elif fallback > 40:
        print(f"  ⚠️  后备机制: 触发较高 (触发率 {fallback:.1f}%)")
    else:
        print(f"  ⚠️  后备机制: 触发较低 (触发率 {fallback:.1f}%)")

    routing_overhead = results.get("routing_overhead", 0)
    if routing_overhead <= 100:
        print(f"  ✅ 路由开销: 优秀 ({routing_overhead:.2f} ms/查询)")
    elif routing_overhead <= 500:
        print(f"  ⚠️  路由开销: 可接受 ({routing_overhead:.2f} ms/查询)")
    else:
        print(f"  ❌ 路由开销: 较高 ({routing_overhead:.2f} ms/查询)")

    print("\n" + "=" * 70)
    print("🎉 测试完成!")
    print("=" * 70)


# =============================================================================
# 入口
# =============================================================================

if __name__ == "__main__":
    run_comprehensive_test()

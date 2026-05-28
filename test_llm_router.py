"""测试 LLM 路由功能"""
import sys
sys.path.insert(0, r"C:\Users\LWB\Desktop\LLMRAG")

from retrieval.llm_router import LLMRouter

def test_llm_router():
    router = LLMRouter()

    test_queries = [
        "如何申请签证？需要准备哪些材料？",
        "根据什么规定可以申报？",
        "请查阅用户手册的操作步骤",
        "季度数据分析报告显示什么趋势？",
        "合同约定的违约责任有哪些？",
        "为什么我的申请被拒绝？",
        "如何使用这个功能？",
        "年度工作报告在哪里查看？",
    ]

    print("=" * 70)
    print("LLM Router 测试")
    print("=" * 70)

    for query in test_queries:
        decision = router.route(query)
        print(f"\n查询: {query}")
        print(f"  路由类型: {decision.doc_type}")
        print(f"  置信度: {decision.confidence}")
        print(f"  原因: {decision.reason}")
        print(f"  耗时: {decision.generation_time_ms:.1f}ms")

    print("\n" + "=" * 70)
    print("路由统计:")
    stats = router.get_routing_stats(test_queries)
    print(f"  总查询数: {stats['total_queries']}")
    print(f"  按类型分布: {stats['by_doc_type']}")
    print(f"  按置信度分布: {stats['by_confidence']}")
    print(f"  平均耗时: {stats['avg_generation_time_ms']:.1f}ms")
    print(f"  错误数: {stats['errors']}")


if __name__ == "__main__":
    test_llm_router()

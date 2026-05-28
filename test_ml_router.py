"""测试 ML 路由功能"""
import sys
sys.path.insert(0, r"C:\Users\LWB\Desktop\LLMRAG")

from retrieval.ml_router import MLRouter
from retrieval.llm_router import LLMRouter

def test_ml_router():
    """测试 MLRouter 的 ML 验证功能"""
    ml_router = MLRouter()
    llm_router = LLMRouter()

    test_queries = [
        "如何申请签证？需要准备哪些材料？",
        "根据什么规定可以申报？",
        "请查阅用户手册的操作步骤",
        "季度数据分析报告显示什么趋势？",
        "合同约定的违约责任有哪些？",
        "为什么我的申请被拒绝？",
        "如何使用这个功能？",
        "年度工作报告在哪里查看？",
        "登录密码忘了怎么办？",
        "设备维护手册在哪里？",
    ]

    print("=" * 80)
    print("ML Router 测试 (ML验证 + 动态阈值)")
    print("=" * 80)

    for query in test_queries:
        # LLM 路由
        llm_decision = llm_router.route(query)

        # ML 验证
        ml_decision = ml_router.route(query, llm_decision=llm_decision)

        print(f"\n查询: {query}")
        print(f"  LLM决定: {llm_decision.doc_type} ({llm_decision.confidence})")
        print(f"  ML决定: {ml_decision.doc_type} ({ml_decision.confidence})")
        print(f"  动态阈值: {ml_decision.threshold_override:.3f}" if ml_decision.threshold_override else "  动态阈值: default")
        print(f"  ML验证: {ml_decision.ml_validated}, ML模型: {ml_decision.ml_model_used}")
        print(f"  原因: {ml_decision.reason[:60]}...")

        if ml_decision.alternatives:
            print(f"  备选类型: {ml_decision.alternatives}")

    print("\n" + "=" * 80)
    print("路由统计:")
    stats = ml_router.get_routing_stats(test_queries)
    print(f"  总查询数: {stats['total_queries']}")
    print(f"  按类型分布: {dict(stats['by_doc_type'])}")
    print(f"  按置信度分布: {dict(stats['by_confidence'])}")
    print(f"  ML验证次数: {stats['ml_validated_count']}")
    print(f"  ML模型使用: {stats['ml_model_used_count']}")


def test_ml_classifier():
    """测试 ML 分类器"""
    from retrieval.ml_classifier import get_ml_classifier

    print("\n" + "=" * 80)
    print("ML 分类器测试")
    print("=" * 80)

    classifier = get_ml_classifier()
    info = classifier.get_model_info()
    print(f"\n模型信息:")
    print(f"  已训练: {info['is_trained']}")
    print(f"  类别数: {info['num_classes']}")
    print(f"  类型阈值: {info['type_thresholds']}")

    # 测试预测
    print(f"\n预测测试:")
    test_cases = [
        "如何办理社保申报？",
        "登录密码忘记了怎么办？",
        "年度财务报告在哪里看？",
        "购房合同第8条违约责任",
        "设备维护手册",
    ]

    for query in test_cases:
        pred_type, scores, threshold = classifier.predict(query)
        print(f"\n  查询: {query}")
        print(f"  预测: {pred_type}, 阈值: {threshold:.3f}")
        top_scores = dict(sorted(scores.items(), key=lambda x: x[1], reverse=True)[:3])
        print(f"  分数: {top_scores}")


def test_router_accuracy():
    """测试路由准确率"""
    from retrieval.ml_router import MLRouter
    from retrieval.llm_router import LLMRouter

    print("\n" + "=" * 80)
    print("路由准确率测试")
    print("=" * 80)

    # 测试用例
    test_cases = [
        # Policy
        ("如何申请签证？", "policy"),
        ("根据什么规定？", "policy"),
        ("申报流程是什么？", "policy"),
        ("需要准备哪些材料？", "policy"),
        ("办理时间有规定吗？", "policy"),
        # FAQ
        ("如何找回密码？", "faq"),
        ("怎么联系客服？", "faq"),
        ("是不是需要预约？", "faq"),
        ("好不好用？", "faq"),
        ("在哪里可以查到？", "faq"),
        # Manual
        ("请查阅用户手册", "manual"),
        ("操作步骤是什么？", "manual"),
        ("使用说明在哪里？", "manual"),
        ("常见问题处理方法", "manual"),
        ("如何使用这个功能？", "manual"),
        # Report
        ("请提供年度工作报告", "report"),
        ("季度数据分析", "report"),
        ("月度统计报告", "report"),
        ("业绩总结报告", "report"),
        ("年度财务概况", "report"),
        # Legal
        ("相关法律条款是什么？", "legal"),
        ("合同约定有哪些？", "legal"),
        ("违约责任如何界定？", "legal"),
        ("赔偿条款有哪些？", "legal"),
        ("协议内容说明", "legal"),
    ]

    ml_router = MLRouter()
    llm_router = LLMRouter()

    results = {
        'llm': {'correct': 0, 'total': 0},
        'ml': {'correct': 0, 'total': 0},
        'llm_correct_types': {t: 0 for t in ['policy', 'faq', 'manual', 'report', 'legal']},
        'ml_correct_types': {t: 0 for t in ['policy', 'faq', 'manual', 'report', 'legal']},
    }

    for query, expected in test_cases:
        llm_decision = llm_router.route(query)
        ml_decision = ml_router.route(query, llm_decision=llm_decision)

        results['llm']['total'] += 1
        results['ml']['total'] += 1

        if llm_decision.doc_type == expected:
            results['llm']['correct'] += 1
            results['llm_correct_types'][expected] += 1

        if ml_decision.doc_type == expected:
            results['ml']['correct'] += 1
            results['ml_correct_types'][expected] += 1

    print(f"\n准确率对比:")
    print(f"  LLM路由: {results['llm']['correct']}/{results['llm']['total']} = {results['llm']['correct']/results['llm']['total']*100:.1f}%")
    print(f"  ML验证: {results['ml']['correct']}/{results['ml']['total']} = {results['ml']['correct']/results['ml']['total']*100:.1f}%")

    print(f"\n各类型准确率:")
    for doc_type in ['policy', 'faq', 'manual', 'report', 'legal']:
        llm_acc = results['llm_correct_types'][doc_type] / 5 * 100
        ml_acc = results['ml_correct_types'][doc_type] / 5 * 100
        print(f"  {doc_type}: LLM={llm_acc:.0f}% ML={ml_acc:.0f}%")


if __name__ == "__main__":
    test_ml_router()
    test_ml_classifier()
    test_router_accuracy()

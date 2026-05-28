# tests/test_fine_ranker_counterfactual.py
"""
反事实评估测试 - 最终优化版
策略：两阶段法
1. 第一阶段：识别无用文档（简单问题，1.5b能做好）
2. 第二阶段：对可用文档排序（当前方法）
"""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.llm import LLMClient
from config import model_config

llm = LLMClient()

# 模型选择：修改这里来测试不同模型
# SMALL_MODEL = qwen2.5:1.5b-instruct-q4_K_M
# LARGE_MODEL = qwen2.5:3b
TEST_MODEL = model_config.LARGE_MODEL  # 切换为 3b 模型测试

print(f"测试模型: {TEST_MODEL}")
print("=" * 70)

# ============ 测试文档 ============

test_documents = [
    {"content": "本项目采用微服务架构，主要原因包括：1) 系统复杂度高需要解耦；2) 团队规模大需要独立部署；3) 技术栈多样支持多语言开发。"},  # 1 - 相关
    {"content": "微服务架构虽然带来灵活性，但也增加了运维复杂度，需要考虑服务发现、熔断、限流等问题。"},  # 2 - 相关
    {"content": "项目使用Python开发Web应用，采用Django框架，数据库使用PostgreSQL，缓存用Redis。"},  # 3 - 噪声
    {"content": "单体架构适合小型项目，部署简单，但扩展性差。本项目也讨论过单体方案，但最终选择了微服务。"},  # 4 - 部分相关
    {"content": "微服务架构的主要风险包括：服务间通信延迟增加、分布式事务处理复杂、运维成本上升。"},  # 5 - 相关
    {"content": "Java是一种面向对象的编程语言，广泛用于企业级应用开发。"},  # 6 - 噪声
]

test_query = "为什么这个项目选择微服务架构？有什么风险？"
ideal_top3 = [1, 5, 2]

# ============ 方法对比 ============

def method1_current(query: str, documents: list) -> list:
    """当前实现：纯 Listwise 排序"""
    docs_text = "\n".join([
        f"{i+1}. {doc['content'][:180]}"
        for i, doc in enumerate(documents)
    ])

    prompt = f"""问题：{query}

文档：
{docs_text}

按相关性从高到低排序，输出编号，用逗号分隔。
例如：5,1,7,3

只输出编号。"""

    response = llm.generate(prompt, model=TEST_MODEL)

    import re
    numbers = re.findall(r'\d+', response)
    return [int(n) for n in numbers[:len(documents)] if 1 <= int(n) <= len(documents)]

def method2_two_stage(query: str, documents: list) -> list:
    """两阶段法：
    阶段1：识别无用文档（反事实评估）
    阶段2：对剩余文档排序
    """
    import re

    # 阶段1：识别无用文档
    docs_text = "\n".join([
        f"{i+1}. {doc['content'][:180]}"
        for i, doc in enumerate(documents)
    ])

    prompt_filter = f"""问题：{query}

文档：
{docs_text}

哪些文档完全不能或几乎不能帮助回答以上问题？输出编号。
例如：3,6

只输出编号，例如：3,6"""

    response = llm.generate(prompt_filter, model=model_config.SMALL_MODEL)

    # 解析无用文档编号
    useless = set()
    for num in re.findall(r'\d+', response):
        n = int(num)
        if 1 <= n <= len(documents):
            useless.add(n)

    # 可用文档
    available_indices = [i for i in range(1, len(documents)+1) if i not in useless]

    if not available_indices:
        return list(range(1, len(documents)+1))

    if len(available_indices) <= 3:
        return available_indices

    # 阶段2：对可用文档排序
    available_docs = [documents[i-1] for i in available_indices]
    avail_text = "\n".join([
        f"{idx}. {doc['content'][:180]}"
        for idx, doc in zip(available_indices, available_docs)
    ])

    prompt_rank = f"""问题：{query}

文档：
{avail_text}

按相关性从高到低排序，输出编号，用逗号分隔。

只输出编号。"""

    response = llm.generate(prompt_rank, model=model_config.SMALL_MODEL)

    # 解析并映射回原始编号
    numbers = re.findall(r'\d+', response)
    ranked = []
    for num in numbers[:len(available_docs)]:
        n = int(num)
        if 1 <= n <= len(available_docs):
            ranked.append(available_indices[n-1])

    # 如果排序不完整，补充剩余文档
    if len(ranked) < len(available_indices):
        ranked.extend([i for i in available_indices if i not in ranked])

    return ranked

# ============ 测试函数 ============

def run_test():
    print("=" * 70)
    print("反事实评估 - 两阶段法测试")
    print(f"问题: {test_query}")
    print("=" * 70)

    print("\n文档列表：")
    for i, doc in enumerate(test_documents, 1):
        tag = ""
        if i in ideal_top3:
            tag = " ✓"
        elif i in [3, 6]:
            tag = " ✗ 噪声"
        print(f"  {i}. {doc['content'][:50]}...{tag}")

    print(f"\n理想前3: {ideal_top3}")
    print("-" * 70)

    # 方法1：当前实现
    print("\n【方法1 - 当前实现（纯Listwise）】")
    order1 = method1_current(test_query, test_documents)
    top3_1 = order1[:3]
    hit1 = len(set(top3_1) & set(ideal_top3))
    print(f"  排序结果: {order1}")
    print(f"  前3名: {top3_1}")
    print(f"  命中: {hit1}/3")

    # 方法2：两阶段法
    print("\n【方法2 - 两阶段法（反事实评估）】")
    print("  阶段1：识别无用文档...")
    order2 = method2_two_stage(test_query, test_documents)
    top3_2 = order2[:3]
    hit2 = len(set(top3_2) & set(ideal_top3))
    print(f"  排序结果: {order2}")
    print(f"  前3名: {top3_2}")
    print(f"  命中: {hit2}/3")

    # 对比
    print("\n" + "=" * 70)
    print("对比结果")
    print("=" * 70)
    if hit2 > hit1:
        print(f"✓ 两阶段法更好：{hit1}/3 → {hit2}/3 (+{hit2-hit1})")
    elif hit2 < hit1:
        print(f"✗ 当前实现更好：{hit1}/3 → {hit2}/3 ({hit2-hit1})")
    else:
        print(f"= 两者持平：{hit1}/3")

    # 验证噪声是否被正确过滤
    useless_docs = {3, 6}  # 文档3和6是噪声
    if set(top3_2) & useless_docs:
        print(f"⚠ 两阶段法仍包含噪声文档")
    else:
        print(f"✓ 两阶段法正确过滤了噪声文档")

    print("=" * 70)

# ============ 额外测试：多个问题场景 ============

def test_multiple_scenarios():
    """测试多个场景"""
    print("\n\n" + "=" * 70)
    print("多场景测试")
    print("=" * 70)

    test_scenarios = [
        {
            "query": "为什么这个项目选择微服务架构？有什么风险？",
            "docs": test_documents,
            "ideal": [1, 5, 2]
        },
        {
            "query": "项目使用什么技术栈？",
            "docs": [
                {"content": "本项目采用微服务架构，主要原因包括：系统复杂度高需要解耦。"},
                {"content": "项目使用Python开发Web应用，采用Django框架，数据库使用PostgreSQL。"},
                {"content": "微服务架构的主要风险包括：服务间通信延迟增加。"},
                {"content": "Java是一种面向对象的编程语言。"},
            ],
            "ideal": [2, 1, 3]  # 文档2最相关
        },
        {
            "query": "微服务架构有什么缺点？",
            "docs": [
                {"content": "本项目采用微服务架构，主要原因包括：系统复杂度高需要解耦。"},
                {"content": "微服务架构虽然带来灵活性，但也增加了运维复杂度，需要考虑服务发现、熔断等问题。"},
                {"content": "项目使用Python开发Web应用。"},
                {"content": "单体架构适合小型项目，部署简单。"},
                {"content": "微服务架构的主要风险包括：服务间通信延迟增加、运维成本上升。"},
            ],
            "ideal": [2, 5, 4]
        }
    ]

    for i, scenario in enumerate(test_scenarios, 1):
        print(f"\n--- 场景 {i} ---")
        print(f"问题: {scenario['query']}")

        order1 = method1_current(scenario['query'], scenario['docs'])
        order2 = method2_two_stage(scenario['query'], scenario['docs'])

        hit1 = len(set(order1[:3]) & set(scenario['ideal']))
        hit2 = len(set(order2[:3]) & set(scenario['ideal']))

        print(f"  当前实现: {order1[:3]} → 命中 {hit1}/3")
        print(f"  两阶段法: {order2[:3]} → 命中 {hit2}/3")

        if hit2 > hit1:
            print(f"  → 两阶段法更优")
        elif hit2 < hit1:
            print(f"  → 当前实现更优")
        else:
            print(f"  → 持平")

if __name__ == "__main__":
    run_test()
    test_multiple_scenarios()

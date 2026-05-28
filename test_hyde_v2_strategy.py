# test_hyde_v2_strategy.py
# 使用 V2 策略测试 HyDE 触发逻辑
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from retrieval.hyde import HyDE
from config import rag_config

# 切换到 V2 策略
original_strategy = rag_config.HYDE_STRATEGY
rag_config.HYDE_STRATEGY = "v2"

print("=" * 70)
print("使用 V2 策略测试 HyDE 触发逻辑")
print("=" * 70)
print(f"HYDE_STRATEGY 已切换为: {rag_config.HYDE_STRATEGY}")

def simulate_stage1_hyde_decision(query, use_hyde_explicit=False):
    """模拟阶段1的 HyDE 决策逻辑"""
    print(f"\n查询: {query}")
    print(f"用户显式指定 use_hyde: {use_hyde_explicit}")
    print("-" * 60)

    # 1. 分类查询类型
    hyde = HyDE()
    hyde_query_type = hyde.classify_query_type(query)
    print(f"分类结果: {hyde_query_type}")

    # 2. 判断是否触发 HyDE (模拟 main.py 的逻辑)
    should_use_hyde = use_hyde_explicit

    if rag_config.AUTO_HYDE_ENABLED:
        if not should_use_hyde:
            should_use_hyde = (hyde_query_type == "reasoning")
            if should_use_hyde:
                print(f">>> 触发 HyDE! (因为 hyde_query_type == '{hyde_query_type}')")
            else:
                print(f">>> 不触发 HyDE (因为 hyde_query_type == '{hyde_query_type}')")
        else:
            print(f">>> 使用用户显式指定的 HyDE: {should_use_hyde}")

    return should_use_hyde, hyde_query_type


# 测试查询
query = "LLMRAG项目的核心技术栈中使用的向量模型是什么"

# 测试多次调用，检查稳定性
results = []
for i in range(5):
    print(f"\n>>> 测试 {i+1}/5")
    should_use_hyde, hyde_type = simulate_stage1_hyde_decision(query)
    results.append((should_use_hyde, hyde_type))

print("\n" + "=" * 70)
print("V2 策略多次测试结果汇总")
print("=" * 70)
print(f"查询: {query}")
print(f"\nV2 策略分类结果:")
for i, (triggered, qtype) in enumerate(results):
    print(f"  第{i+1}次: hyde_query_type={qtype}, 触发HyDE={triggered}")

# 检查是否一致
unique_types = set(r[1] for r in results)
unique_triggers = set(r[0] for r in results)
print(f"\n分类类型种类: {unique_types}")
print(f"触发结果种类: {unique_triggers}")

if len(unique_types) == 1:
    print("\n✅ V2 策略分类结果稳定!")
else:
    print("\n⚠️ V2 策略分类结果仍不稳定!")

print("\n" + "=" * 70)
print("V2 策略 vs V1 策略对比")
print("=" * 70)

# 重新创建 V2 HyDE 实例获取 trace 信息
hyde_v2 = HyDE()
result_v2_trace = hyde_v2.classify_query_type_with_trace(query)
print(f"""
V2 prompt:
{result_v2_trace['trace']['prompt']}
""")
print(f"V2 raw_llm_response: {result_v2_trace['trace']['raw_llm_response']}")

# 测试假设文档生成
print("\n" + "=" * 70)
print("V2 策略生成的假设文档")
print("=" * 70)
hyde_test_v2 = HyDE()
hyde_doc_v2 = hyde_test_v2.generate_hypothetical_doc(query)
print(f"\n{hyde_doc_v2}")

# 恢复原配置
rag_config.HYDE_STRATEGY = original_strategy

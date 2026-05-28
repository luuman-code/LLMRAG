# test_hyde_trigger_logic.py
# 测试 HyDE 触发逻辑
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from retrieval.hyde import HyDE
from config import rag_config

def simulate_stage1_hyde_decision(query, use_hyde_explicit=False):
    """模拟阶段1的 HyDE 决策逻辑"""
    print(f"\n查询: {query}")
    print(f"用户显式指定 use_hyde: {use_hyde_explicit}")
    print(f"AUTO_HYDE_ENABLED: {rag_config.AUTO_HYDE_ENABLED}")
    print(f"HYDE_STRATEGY: {rag_config.HYDE_STRATEGY}")
    print("-" * 60)

    # 1. 分类查询类型
    hyde = HyDE()
    hyde_query_type = hyde.classify_query_type(query)
    print(f"分类结果: {hyde_query_type}")

    # 2. 判断是否触发 HyDE (模拟 main.py 的逻辑)
    should_use_hyde = use_hyde_explicit

    if rag_config.AUTO_HYDE_ENABLED:
        if not should_use_hyde:
            # 只有当分类结果是 "reasoning" 时才触发 HyDE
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

print("=" * 70)
print("模拟阶段1 HyDE 触发逻辑 (V1 策略)")
print("=" * 70)

# 测试多次调用，看看是否有随机性
results = []
for i in range(5):
    print(f"\n>>> 测试 {i+1}/5")
    should_use_hyde, hyde_type = simulate_stage1_hyde_decision(query)
    results.append((should_use_hyde, hyde_type))

print("\n" + "=" * 70)
print("多次测试结果汇总")
print("=" * 70)
print(f"查询: {query}")
print(f"\nV1 策略分类结果:")
for i, (triggered, qtype) in enumerate(results):
    print(f"  第{i+1}次: hyde_query_type={qtype}, 触发HyDE={triggered}")

# 检查是否一致
unique_types = set(r[1] for r in results)
unique_triggers = set(r[0] for r in results)
print(f"\n分类类型种类: {unique_types}")
print(f"触发结果种类: {unique_triggers}")

if len(unique_types) > 1:
    print("\n⚠️ 发现问题: V1 策略分类结果不稳定！")
    print("这解释了为什么报告中说 factual 查询被误判为 reasoning")

print("\n" + "=" * 70)
print("问题根因分析")
print("=" * 70)
print("""
根据问题链条2的描述：
- HyDE 查询类型分类器将 factual 查询误判为 "reasoning" 类型
- 触发 HyDE 生成假设文档
- 假设文档误解 "向量模型" 为 "Vector Space Model"
- 使用错误的假设文档检索

问题原因：
1. V1 prompt 可能不够精确，导致 LLM 误判
2. "LLMRAG项目的核心技术栈中使用的向量模型是什么" 这个问题
   - 表面上看是在问"技术栈"和"模型"，可能被误认为需要推理
   - 但实际上只是在问具体的模型名称（bge-large-zh-v1.5）
   - 属于事实类问题
""")

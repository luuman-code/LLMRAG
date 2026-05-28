# test_hyde_stage1.py
# 测试阶段1: HyDE 决策
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from retrieval.hyde import HyDE
from config import rag_config

# 测试查询
query = "LLMRAG项目的核心技术栈中使用的向量模型是什么"

print("=" * 60)
print("阶段1测试: HyDE 决策")
print("=" * 60)
print(f"\n查询: {query}")
print(f"\n当前配置:")
print(f"  - AUTO_HYDE_ENABLED = {rag_config.AUTO_HYDE_ENABLED}")
print(f"  - HYDE_STRATEGY = {rag_config.HYDE_STRATEGY}")

# 创建 HyDE 实例
hyde = HyDE()

# 测试 V1 版本
print("\n" + "-" * 60)
print("测试 V1 策略:")
print("-" * 60)

# 不带 trace 的版本
result_v1 = hyde.classify_query_type(query)
print(f"  classify_query_type() 返回: {result_v1}")

# 带 trace 的版本
result_v1_trace = hyde.classify_query_type_with_trace(query)
print(f"\n  classify_query_type_with_trace() 返回:")
print(f"    - classification: {result_v1_trace['classification']}")
print(f"    - generation_time_ms: {result_v1_trace['trace']['generation_time_ms']:.2f}ms")
print(f"    - raw_llm_response: {result_v1_trace['trace']['raw_llm_response']}")

# 测试 V2 版本
print("\n" + "-" * 60)
print("测试 V2 策略:")
print("-" * 60)

# 临时修改策略为 v2 进行测试
original_strategy = rag_config.HYDE_STRATEGY
rag_config.HYDE_STRATEGY = "v2"

hyde_v2 = HyDE()
result_v2_trace = hyde_v2.classify_query_type_with_trace(query)
print(f"  classify_query_type_with_trace() 返回:")
print(f"    - classification: {result_v2_trace['classification']}")
print(f"    - generation_time_ms: {result_v2_trace['trace']['generation_time_ms']:.2f}ms")
print(f"    - raw_llm_response: {result_v2_trace['trace']['raw_llm_response']}")

# 恢复原配置
rag_config.HYDE_STRATEGY = original_strategy

# 总结
print("\n" + "=" * 60)
print("预期 vs 实际结果")
print("=" * 60)
print(f"""
查询分析: "{query}"
- 这个问题询问的是具体的"向量模型"名称
- 属于事实类问题（具体名称/定义查询）

预期结果:
- 应该被分类为 "factual"（事实类）
- 因为这是询问具体的模型名称，属于可从文档直接提取的信息
- 如果是 factual，则不应该触发 HyDE

实际结果:
- V1 策略: {result_v1}
- V2 策略: {result_v2_trace['classification']}
""")

# 测试如果触发 HyDE 会生成什么
print("=" * 60)
print("如果触发 HyDE，会生成什么假设文档?")
print("=" * 60)
rag_config.HYDE_STRATEGY = "v1"
hyde_test = HyDE()
hyde_doc = hyde_test.generate_hypothetical_doc(query)
print(f"\nV1 生成的假设文档:\n{hyde_doc}")
print("\n" + "-" * 60)

rag_config.HYDE_STRATEGY = "v2"
hyde_test_v2 = HyDE()
hyde_doc_v2 = hyde_test_v2.generate_hypothetical_doc(query)
print(f"\nV2 生成的假设文档:\n{hyde_doc_v2}")

# 恢复配置
rag_config.HYDE_STRATEGY = original_strategy

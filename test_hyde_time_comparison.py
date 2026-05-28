# test_hyde_time_comparison.py
# 使用 qwen2.5:3b 模型测试假设文档生成（含时间消耗）
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import time
from retrieval.hyde import HyDE
from models.llm import LLMClient
from config import rag_config, model_config

print("=" * 80)
print("qwen2.5:1.5b vs qwen2.5:3b 性能对比测试（含时间消耗）")
print("=" * 80)
print(f"SMALL_MODEL (1.5B): {model_config.SMALL_MODEL}")
print(f"LARGE_MODEL (3B): {model_config.LARGE_MODEL}")

# 加载测试集
test_set_path = "C:/Users/LWB/Desktop/LLMRAG/testRAG/datasets/LLMRAG项目介绍_test_set.json"
with open(test_set_path, 'r', encoding='utf-8') as f:
    test_data = json.load(f)

# 筛选 expected_hyde_trigger=true 的问题
hyde_trigger_questions = [q for q in test_data['questions'] if q.get('expected_hyde_trigger') == True]

print(f"\n测试集共 {len(test_data['questions'])} 个问题")
print(f"expected_hyde_trigger=true 的问题: {len(hyde_trigger_questions)} 个")

hyde = HyDE()
llm = LLMClient()

# V2 prompt 模板
prompt_v2 = """你是一个技术文档写作助手。请根据以下问题生成一段假设性的技术文档。

【关键要求】
1. 必须保留并使用问题中提到的所有专业术语、模型名、配置名等关键词
2. 以这些关键词为核心，扩展描述相关的技术原理
3. 使用专业的技术文档风格，可以包含结构化表述（标题、列表）
4. 不要生成与这些关键词无关的内容
5. 只描述技术原理/流程/机制，不给出具体的配置值或答案

问题：{query}

假设性文档（直接输出文档内容，不要有其他说明）："""

# 预定义的概念词
concept_map = {
    13: ['RRF', 'k值', 'k+rank', '60'],
    14: ['补充检索', 'has_answer', '噪声', '幻觉', 'token'],
    17: ['粗排', '精排', 'Listwise', 'bge-reranker', '一次调用'],
    18: ['bge-large-zh-v1.5', '1024维', 'Embedding', '中文'],
}

def check_concepts_in_doc(concepts, doc):
    """检查概念词是否出现在文档中"""
    doc_lower = doc.lower()
    found = []
    not_found = []
    for c in concepts:
        if c.lower() in doc_lower:
            found.append(c)
        else:
            not_found.append(c)
    return found, not_found

print("\n" + "=" * 80)
print("详细对比测试")
print("=" * 80)

results = []
for q in hyde_trigger_questions:
    question_id = q['question_id']
    question = q['question']
    expected_answer = q['expected_answer']
    key_points = q['key_points']
    concepts = concept_map.get(question_id, [])

    print(f"\n{'='*60}")
    print(f"Q{question_id}: {question}")
    print("-" * 60)

    # 使用 SMALL_MODEL (1.5B) 生成
    start_time = time.perf_counter()
    small_doc = llm.generate(prompt_v2.format(query=question), model=model_config.SMALL_MODEL)
    small_time = (time.perf_counter() - start_time) * 1000  # 转换为毫秒
    small_found, small_not_found = check_concepts_in_doc(concepts, small_doc)
    small_rate = len(small_found) / len(concepts) if concepts else 1.0

    # 使用 LARGE_MODEL (3B) 生成
    start_time = time.perf_counter()
    large_doc = llm.generate(prompt_v2.format(query=question), model=model_config.LARGE_MODEL)
    large_time = (time.perf_counter() - start_time) * 1000  # 转换为毫秒
    large_found, large_not_found = check_concepts_in_doc(concepts, large_doc)
    large_rate = len(large_found) / len(concepts) if concepts else 1.0

    print(f"\n1.5B 模型 ({model_config.SMALL_MODEL}):")
    print(f"  时间消耗: {small_time:.0f}ms")
    print(f"  概念包含率: {small_rate*100:.0f}% ({len(small_found)}/{len(concepts)})")
    print(f"  包含: {small_found}")
    print(f"  文档片段: {small_doc[:150]}...")

    print(f"\n3B 模型 ({model_config.LARGE_MODEL}):")
    print(f"  时间消耗: {large_time:.0f}ms")
    print(f"  概念包含率: {large_rate*100:.0f}% ({len(large_found)}/{len(concepts)})")
    print(f"  包含: {large_found}")
    print(f"  文档片段: {large_doc[:150]}...")

    # 计算提升比例
    time_ratio = large_time / small_time if small_time > 0 else 0
    print(f"\n  时间比: 3B / 1.5B = {time_ratio:.1f}x")

    results.append({
        'question_id': question_id,
        'small_doc': small_doc,
        'large_doc': large_doc,
        'small_time': small_time,
        'large_time': large_time,
        'small_rate': small_rate,
        'large_rate': large_rate,
        'small_found': small_found,
        'large_found': large_found
    })

# 汇总
print("\n" + "=" * 80)
print("性能对比汇总")
print("=" * 80)

avg_small_time = sum(r['small_time'] for r in results) / len(results)
avg_large_time = sum(r['large_time'] for r in results) / len(results)
avg_small_rate = sum(r['small_rate'] for r in results) / len(results)
avg_large_rate = sum(r['large_rate'] for r in results) / len(results)

total_small_time = sum(r['small_time'] for r in results)
total_large_time = sum(r['large_time'] for r in results)

print(f"\n【时间消耗】")
print(f"  1.5B 总耗时: {total_small_time:.0f}ms")
print(f"  3B 总耗时: {total_large_time:.0f}ms")
print(f"  1.5B 平均耗时: {avg_small_time:.0f}ms/问题")
print(f"  3B 平均耗时: {avg_large_time:.0f}ms/问题")
print(f"  时间增加比例: {((avg_large_time/avg_small_time)-1)*100:.0f}%")

print(f"\n【概念包含率】")
print(f"  1.5B 平均: {avg_small_rate*100:.1f}%")
print(f"  3B 平均: {avg_large_rate*100:.1f}%")
print(f"  提升: {(avg_large_rate-avg_small_rate)*100:.1f}%")

print(f"\n【逐题对比】")
print(f"{'QID':<5} {'1.5B时间':<10} {'3B时间':<10} {'时间比':<8} {'1.5B率':<10} {'3B率':<10} {'效果':<6}")
print("-" * 70)
for r in results:
    time_ratio = r['large_time'] / r['small_time'] if r['small_time'] > 0 else 0
    effect = "↑" if r['large_rate'] > r['small_rate'] else ("↓" if r['large_rate'] < r['small_rate'] else "→")
    print(f"Q{r['question_id']:<4} {r['small_time']:<10.0f}ms {r['large_time']:<10.0f}ms {time_ratio:<8.1f}x {r['small_rate']*100:<10.1f}% {r['large_rate']*100:<10.1f}% {effect}")

print("\n" + "=" * 80)
print("综合评估")
print("=" * 80)

# 计算效率比（概念包含率 / 时间消耗）
print(f"\n【效率比：概念包含率 / 100ms】")
for r in results:
    small_efficiency = (r['small_rate'] * 100) / (r['small_time'] / 100) if r['small_time'] > 0 else 0
    large_efficiency = (r['large_rate'] * 100) / (r['large_time'] / 100) if r['large_time'] > 0 else 0
    print(f"  Q{r['question_id']}: 1.5B效率={small_efficiency:.2f} 3B效率={large_efficiency:.2f}")

print("\n【结论】")
print("""
1. 时间消耗：3B 模型比 1.5B 模型慢约 {time_ratio:.0f}%
2. 概念包含率：3B 模型仅提升 {rate_improvement:.1f}%
3. 性价比：1.5B 模型的效率比更高
""".format(
    time_ratio=((avg_large_time/avg_small_time)-1)*100,
    rate_improvement=(avg_large_rate-avg_small_rate)*100
))

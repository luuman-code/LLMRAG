# test_hyde_large_model.py
# 使用 qwen2.5:3b 模型测试假设文档生成
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
from retrieval.hyde import HyDE
from models.llm import LLMClient
from config import rag_config, model_config

print("=" * 80)
print("qwen2.5:3b 模型测试")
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
print("qwen2.5:1.5b vs qwen2.5:3b 对比测试")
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
    print(f"预期答案: {expected_answer}")
    print(f"应包含的概念: {concepts}")
    print("-" * 60)

    # 使用 SMALL_MODEL (1.5B)
    small_doc = hyde.generate_hypothetical_doc(question)
    small_found, small_not_found = check_concepts_in_doc(concepts, small_doc)
    small_rate = len(small_found) / len(concepts) if concepts else 1.0

    # 使用 LARGE_MODEL (3B)
    large_doc = llm.generate(
        hyde._generate_hypothetical_doc_v2.__func__(hyde, question).__self__,
        model=model_config.LARGE_MODEL
    ) if False else llm.generate(
        hyde.generate_hypothetical_doc(question),
        model=model_config.LARGE_MODEL
    )

    # 实际上我们直接用 3B 模型重新生成
    prompt_v2 = """你是一个技术文档写作助手。请根据以下问题生成一段假设性的技术文档。

【关键要求】
1. 必须保留并使用问题中提到的所有专业术语、模型名、配置名等关键词
2. 以这些关键词为核心，扩展描述相关的技术原理
3. 使用专业的技术文档风格，可以包含结构化表述（标题、列表）
4. 不要生成与这些关键词无关的内容
5. 只描述技术原理/流程/机制，不给出具体的配置值或答案

问题：{query}

假设性文档（直接输出文档内容，不要有其他说明）："""

    large_doc = llm.generate(prompt_v2.format(query=question), model=model_config.LARGE_MODEL)
    large_found, large_not_found = check_concepts_in_doc(concepts, large_doc)
    large_rate = len(large_found) / len(concepts) if concepts else 1.0

    print(f"\n1.5B 模型生成 ({model_config.SMALL_MODEL}):")
    print(f"  概念包含率: {small_rate*100:.0f}% ({len(small_found)}/{len(concepts)})")
    print(f"  包含: {small_found}")
    print(f"  文档片段: {small_doc[:200]}...")

    print(f"\n3B 模型生成 ({model_config.LARGE_MODEL}):")
    print(f"  概念包含率: {large_rate*100:.0f}% ({len(large_found)}/{len(concepts)})")
    print(f"  包含: {large_found}")
    print(f"  文档片段: {large_doc[:200]}...")

    results.append({
        'question_id': question_id,
        'small_doc': small_doc,
        'large_doc': large_doc,
        'small_rate': small_rate,
        'large_rate': large_rate,
        'small_found': small_found,
        'large_found': large_found
    })

# 汇总
print("\n" + "=" * 80)
print("模型对比汇总")
print("=" * 80)

avg_small = sum(r['small_rate'] for r in results) / len(results)
avg_large = sum(r['large_rate'] for r in results) / len(results)

print(f"\n1.5B 平均概念包含率: {avg_small*100:.1f}%")
print(f"3B 平均概念包含率: {avg_large*100:.1f}%")
print(f"提升: {(avg_large-avg_small)*100:.1f}%")

print("\n逐题对比:")
for r in results:
    arrow = "↑" if r['large_rate'] > r['small_rate'] else ("↓" if r['large_rate'] < r['small_rate'] else "→")
    print(f"  Q{r['question_id']:2d}: 1.5B={r['small_rate']*100:5.1f}% 3B={r['large_rate']*100:5.1f}% {arrow}")

print("\n" + "=" * 80)
print("结论")
print("=" * 80)

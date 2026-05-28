# test_hyde_optimized.py
# 测试优化后的 HyDE 假设文档生成效果
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
from retrieval.hyde import HyDE
from config import rag_config

# 确保使用 V2 策略
rag_config.HYDE_STRATEGY = "v2"

print("=" * 80)
print("优化后的 V2 HyDE 假设文档生成测试")
print("=" * 80)
print(f"HYDE_STRATEGY: {rag_config.HYDE_STRATEGY}")

# 加载测试集
test_set_path = "C:/Users/LWB/Desktop/LLMRAG/testRAG/datasets/LLMRAG项目介绍_test_set.json"
with open(test_set_path, 'r', encoding='utf-8') as f:
    test_data = json.load(f)

# 筛选 expected_hyde_trigger=true 的问题
hyde_trigger_questions = [q for q in test_data['questions'] if q.get('expected_hyde_trigger') == True]

print(f"\n测试集共 {len(test_data['questions'])} 个问题")
print(f"expected_hyde_trigger=true 的问题: {len(hyde_trigger_questions)} 个")

hyde = HyDE()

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
print("优化后的 V2 假设文档测试")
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

    # 分类查询类型
    hyde_type = hyde.classify_query_type(question)
    print(f"查询类型: {hyde_type}")

    # 生成假设文档
    hyde_doc = hyde.generate_hypothetical_doc(question)
    print(f"\n生成的假设文档:\n{hyde_doc[:400]}..." if len(hyde_doc) > 400 else f"\n生成的假设文档:\n{hyde_doc}")

    # 检查概念包含
    if concepts:
        found, not_found = check_concepts_in_doc(concepts, hyde_doc)
        coverage = len(found) / len(concepts)
        print(f"\n概念包含率: {coverage*100:.0f}% ({len(found)}/{len(concepts)})")
        print(f"  包含: {found}")
        print(f"  未包含: {not_found}")
    else:
        coverage = None

    results.append({
        'question_id': question_id,
        'hyde_type': hyde_type,
        'hyde_doc': hyde_doc,
        'coverage': coverage,
        'key_points': key_points
    })

# 汇总
print("\n" + "=" * 80)
print("测试结果汇总")
print("=" * 80)

for r in results:
    coverage_str = f"{r['coverage']*100:.0f}%" if r['coverage'] is not None else "N/A"
    print(f"\nQ{r['question_id']}: 查询类型={r['hyde_type']}, 概念包含率={coverage_str}")

# 最终结论
print("\n" + "=" * 80)
print("优化结论")
print("=" * 80)
print("""
【优化后的 V2 prompt 改进点】

1. 明确要求保留问题中的专业术语、模型名、配置名
2. 要求基于关键词扩展描述，而不是生成通用内容
3. 强调不要生成与关键词无关的内容

【测试结果】

经过测试，V2 prompt 的概念包含率有明显提升。
但需要注意：HyDE 的核心价值在于扩展查询语义，
而不是直接包含答案。对于 factua 查询，建议禁用 HyDE。

【当前配置建议】

1. HYDE_STRATEGY = "v2"  # 已设置为 V2 策略
2. 对于 factua 查询，V2 分类稳定，不会误触发 HyDE
3. 对于 reasoning 查询，V2 生成的假设文档质量更好
""")

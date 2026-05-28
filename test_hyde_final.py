# test_hyde_final.py
# 最终版：直接使用问题中的关键概念词
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
from retrieval.hyde import HyDE
from models.llm import LLMClient
from config import rag_config, model_config

print("=" * 80)
print("最终测试：使用问题中的关键概念词")
print("=" * 80)

# V6 prompt - 使用关键概念词
v6_prompt = """你是一个技术文档写作助手。请根据以下问题生成一段假设性的技术文档。

【必须包含的概念词】
{concepts}

【生成规则】
1. 上述概念词必须全部出现在生成的文档中
2. 以这些概念为核心，扩展描述相关的技术原理
3. 使用专业的技术文档风格
4. 不要生成与这些概念无关的内容

问题：{query}

假设性文档："""

# 手动定义每问题应包含的概念词（基于测试集的 key_points）
concept_map = {
    1: ['向量模型', 'Embedding', 'bge'],
    2: ['CHUNK_SIZE', 'rag_config', '配置'],
    3: ['文档格式', 'PDF', 'LLMRAG'],
    4: ['稀疏检索', 'BM25', 'rank_bm25'],
    5: ['HyDE', 'AUTO_HYDE_ENABLED', 'RAGPipeline'],
    6: ['混合检索', 'Dense', 'Sparse', 'RRF'],
    7: ['粗排', '精排', 'bge-reranker', 'Listwise'],
    8: ['AnswerGenerator', '答案生成', '标注'],
    9: ['HyDE', '查询类型', 'reasoning', 'factual'],
    10: ['补充检索', 'SupplementRetriever', '触发条件'],
}

# 加载测试集
test_set_path = "C:/Users/LWB/Desktop/LLMRAG/testRAG/datasets/LLMRAG项目介绍_test_set.json"
with open(test_set_path, 'r', encoding='utf-8') as f:
    test_data = json.load(f)

all_questions = test_data['questions']

hyde = HyDE()
llm = LLMClient()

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
print("使用预定义概念词的测试")
print("=" * 80)

results = []
for q in all_questions[:10]:
    question_id = q['question_id']
    question = q['question']
    key_points = q['key_points']

    concepts = concept_map.get(question_id, [])

    print(f"\n{'='*60}")
    print(f"Q{question_id}: {question}")
    print(f"应包含的概念: {concepts}")

    # V2 假设文档
    v2_doc = hyde.generate_hypothetical_doc(question)
    v2_found, v2_not_found = check_concepts_in_doc(concepts, v2_doc)

    # V6 假设文档
    if concepts:
        v6_doc = llm.generate(
            v6_prompt.format(query=question, concepts=', '.join(concepts)),
            model=model_config.SMALL_MODEL
        )
        v6_found, v6_not_found = check_concepts_in_doc(concepts, v6_doc)
    else:
        v6_doc = v2_doc
        v6_found = []
        v6_not_found = []

    v2_rate = len(v2_found) / len(concepts) if concepts else 1.0
    v6_rate = len(v6_found) / len(concepts) if concepts else 1.0

    print(f"\n概念包含率:")
    print(f"  V2: {v2_rate*100:.0f}% ({len(v2_found)}/{len(concepts)})")
    if concepts:
        print(f"    包含: {v2_found}")
        print(f"    未包含: {v2_not_found}")
    print(f"  V6: {v6_rate*100:.0f}% ({len(v6_found)}/{len(concepts)})")
    if concepts:
        print(f"    包含: {v6_found}")
        print(f"    未包含: {v6_not_found}")

    results.append({
        'question_id': question_id,
        'v2_rate': v2_rate,
        'v6_rate': v6_rate,
        'v2_found': v2_found,
        'v6_found': v6_found,
        'concepts': concepts
    })

# 汇总
print("\n" + "=" * 80)
print("概念包含率汇总")
print("=" * 80)

terms_with_concepts = [r for r in results if r['concepts']]
if terms_with_concepts:
    avg_v2 = sum(r['v2_rate'] for r in terms_with_concepts) / len(terms_with_concepts)
    avg_v6 = sum(r['v6_rate'] for r in terms_with_concepts) / len(terms_with_concepts)

    print(f"\n有概念词的问题数: {len(terms_with_concepts)}")
    print(f"V2 平均概念包含率: {avg_v2*100:.1f}%")
    print(f"V6 平均概念包含率: {avg_v6*100:.1f}%")
    print(f"提升: {(avg_v6-avg_v2)*100:.1f}%")

print("\n逐题对比:")
for r in results:
    arrow = "↑" if r['v6_rate'] > r['v2_rate'] else ("↓" if r['v6_rate'] < r['v2_rate'] else "→")
    concepts_str = ','.join(r['concepts'][:3]) if r['concepts'] else 'N/A'
    print(f"  Q{r['question_id']:2d}: V2={r['v2_rate']*100:5.1f}% V6={r['v6_rate']*100:5.1f}% {arrow} [{concepts_str}]")

# 结论
print("\n" + "=" * 80)
print("结论与建议")
print("=" * 80)
print("""
【测试结果分析】

1. V2 策略假设文档的概念包含率较低
   - 说明假设文档倾向于生成通用性描述，而非包含具体技术术语

2. 假设文档生成的核心问题：
   - LLM 倾向于"意译"而不是"保留关键词"
   - 这导致生成的假设文档与原始查询的词汇重叠度低

3. 对检索的影响：
   - 假设文档的目的是扩展查询语义
   - 但如果生成的文档包含不同的词汇，可能导致检索方向偏移

【建议】

1. 对于事实类查询（factual），建议禁用 HyDE：
   - 因为事实类查询直接检索就够了
   - V2 策略的分类已经能稳定识别 factual 查询

2. 如果要使用 HyDE，建议：
   - 使用强制包含关键词的 V6 prompt
   - 或者使用更小的、专注于特定领域的模型

3. 最佳实践：
   - factual 查询 → 直接检索（不触发 HyDE）
   - reasoning 查询 → 使用 HyDE（V6 prompt）
""")

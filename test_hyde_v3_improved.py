# test_hyde_v3_improved.py
# 测试 V3 改进后的假设文档生成
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
from retrieval.hyde import HyDE
from models.llm import LLMClient
from config import rag_config, model_config

print("=" * 80)
print("V3 Prompt 改进版测试")
print("=" * 80)

# V3 prompt - 改进版
# 核心改进：
# 1. 明确要求保留问题中的关键词
# 2. 要求基于关键词生成，不是生成通用内容
# 3. 避免幻觉，不要生成不准确的技术细节
v3_improved_prompt = """你是一个技术文档写作助手。请根据用户问题生成一段假设性的技术文档。

【关键要求】
1. 必须保留并使用问题中提到的所有专业术语和关键词
2. 基于这些关键词生成描述性内容，不是回答问题
3. 只描述技术原理/流程/机制，不给出具体的配置值或答案
4. 如果某个关键词你不确定其具体含义，只描述其通用含义

【写作风格】
- 使用专业技术文档风格
- 可以包含结构化表述（标题、列表）
- 内容应该是该技术领域可能出现的文档风格

问题：{query}

假设性文档（只输出内容，不要有其他说明）："""

# 加载测试集
test_set_path = "C:/Users/LWB/Desktop/LLMRAG/testRAG/datasets/LLMRAG项目介绍_test_set.json"
with open(test_set_path, 'r', encoding='utf-8') as f:
    test_data = json.load(f)

all_questions = test_data['questions']

print(f"\n测试集共 {len(all_questions)} 个问题")

hyde = HyDE()
llm = LLMClient()

def extract_keywords(text):
    """提取文本中的关键术语"""
    # 简单提取长度>=3的词/短语
    import re
    # 匹配常见的技术术语模式
    pattern = r'[\w\-\.]+'
    words = re.findall(pattern, text)
    # 过滤停用词和短词
    stopwords = {'的', '是', '在', '和', '了', '有', '个', '与', '或', '等', '为', '所', '以', '及', '当', '该', '这', '那', '时', '应', '可', '会', '能', '将', '用于', '如何', '什么', '哪些', '为什么', '怎么'}
    keywords = [w for w in words if len(w) >= 3 and w not in stopwords]
    return set(keywords)

def keyword_retention_rate(query, doc):
    """计算关键词保留率"""
    query_keywords = extract_keywords(query)
    doc_keywords = extract_keywords(doc)

    if not query_keywords:
        return 0

    retained = query_keywords & doc_keywords
    return len(retained) / len(query_keywords), retained, query_keywords

print("\n" + "=" * 80)
print("改进版 V3 Prompt 测试")
print("=" * 80)

results = []
for q in all_questions[:10]:  # 测试前10个问题
    question_id = q['question_id']
    question = q['question']
    key_points = q['key_points']
    expected_hyde = q.get('expected_hyde_trigger', False)

    print(f"\n{'='*60}")
    print(f"Q{question_id}: {question}")
    print(f"预期HyDE触发: {expected_hyde}")

    # 当前 V2 假设文档
    v2_doc = hyde.generate_hypothetical_doc(question)

    # V3 改进版假设文档
    v3_doc = llm.generate(v3_improved_prompt.format(query=question), model=model_config.SMALL_MODEL)

    # 计算关键词保留率
    v2_retention, v2_retained, v2_total = keyword_retention_rate(question, v2_doc)
    v3_retention, v3_retained, v3_total = keyword_retention_rate(question, v3_doc)

    print(f"\n关键词保留率:")
    print(f"  V2: {v2_retention*100:.0f}% ({len(v2_retained)}/{len(v2_total)})")
    print(f"  V3: {v3_retention*100:.0f}% ({len(v3_retained)}/{len(v3_total)})")
    print(f"  保留的关键词: {v3_retained}")

    # 显示假设文档片段
    print(f"\nV3 假设文档片段:")
    v3_lines = v3_doc.split('\n')[:5]
    for line in v3_lines:
        if line.strip():
            print(f"  {line[:80]}...")

    results.append({
        'question_id': question_id,
        'v2_retention': v2_retention,
        'v3_retention': v3_retention,
        'improvement': v3_retention - v2_retention
    })

# 汇总
print("\n" + "=" * 80)
print("关键词保留率汇总")
print("=" * 80)

total_v2 = sum(r['v2_retention'] for r in results)
total_v3 = sum(r['v3_retention'] for r in results)
avg_v2 = total_v2 / len(results) if results else 0
avg_v3 = total_v3 / len(results) if results else 0

print(f"\nV2 平均关键词保留率: {avg_v2*100:.1f}%")
print(f"V3 平均关键词保留率: {avg_v3*100:.1f}%")
print(f"提升: {(avg_v3-avg_v2)*100:.1f}%")

print("\n逐题对比:")
for r in results:
    arrow = "↑" if r['improvement'] > 0 else ("↓" if r['improvement'] < 0 else "→")
    print(f"  Q{r['question_id']:2d}: V2={r['v2_retention']*100:5.1f}% V3={r['v3_retention']*100:5.1f}% {arrow}")

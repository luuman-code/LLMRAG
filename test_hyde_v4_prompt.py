# test_hyde_v4_prompt.py
# V4: 强制包含关键词的假设文档生成
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import re
from retrieval.hyde import HyDE
from models.llm import LLMClient
from config import rag_config, model_config

print("=" * 80)
print("V4 Prompt: 强制包含关键词")
print("=" * 80)

# V4 prompt - 强制包含关键词
# 核心改进：明确列出问题中的关键词，要求必须包含
v4_prompt = """你是一个技术文档写作助手。请根据以下问题生成一段假设性的技术文档。

【强制要求】
1. 问题中出现的以下关键词必须出现在生成的文档中：
{keywords}

2. 以这些关键词为核心，扩展生成相关的技术描述

【生成规则】
- 以自然的方式将这些关键词融入技术文档中
- 基于这些关键词扩展描述其相关的技术原理
- 不要生成与这些关键词无关的内容
- 只描述技术原理，不给出具体答案

问题：{query}

假设性文档（直接输出内容，不要有其他说明）："""

# 加载测试集
test_set_path = "C:/Users/LWB/Desktop/LLMRAG/testRAG/datasets/LLMRAG项目介绍_test_set.json"
with open(test_set_path, 'r', encoding='utf-8') as f:
    test_data = json.load(f)

all_questions = test_data['questions']

hyde = HyDE()
llm = LLMClient()

def extract_keywords(text):
    """提取文本中的关键术语"""
    import re
    pattern = r'[\w\-\.]+'
    words = re.findall(pattern, text)
    stopwords = {'的', '是', '在', '和', '了', '有', '个', '与', '或', '等', '为', '所', '以', '及', '当', '该', '这', '那', '时', '应', '可', '会', '能', '将', '用于', '如何', '什么', '哪些', '为什么', '怎么', '一个', '什么', '项目', '系统', '方法', '使用', '进行', '通过', '可以', '实现'}
    keywords = [w for w in words if len(w) >= 3 and w not in stopwords]
    return set(keywords)

def check_keywords_in_doc(keywords, doc):
    """检查关键词是否出现在文档中"""
    doc_lower = doc.lower()
    found = []
    not_found = []
    for kw in keywords:
        if kw.lower() in doc_lower:
            found.append(kw)
        else:
            not_found.append(kw)
    return found, not_found

print("\n" + "=" * 80)
print("V4 Prompt 测试：强制包含关键词")
print("=" * 80)

results = []
for q in all_questions[:10]:  # 测试前10个问题
    question_id = q['question_id']
    question = q['question']
    key_points = q['key_points']

    print(f"\n{'='*60}")
    print(f"Q{question_id}: {question}")

    # 提取关键词
    keywords = extract_keywords(question)
    print(f"提取的关键词: {keywords}")

    # V2 假设文档
    v2_doc = hyde.generate_hypothetical_doc(question)
    v2_found, v2_not_found = check_keywords_in_doc(keywords, v2_doc)

    # V4 假设文档
    v4_doc = llm.generate(
        v4_prompt.format(query=question, keywords=', '.join(keywords)),
        model=model_config.SMALL_MODEL
    )
    v4_found, v4_not_found = check_keywords_in_doc(keywords, v4_doc)

    v2_rate = len(v2_found) / len(keywords) if keywords else 0
    v4_rate = len(v4_found) / len(keywords) if keywords else 0

    print(f"\n关键词包含率:")
    print(f"  V2: {v2_rate*100:.0f}% ({len(v2_found)}/{len(keywords)}) - 包含: {v2_found}")
    print(f"  V4: {v4_rate*100:.0f}% ({len(v4_found)}/{len(keywords)}) - 包含: {v4_found}")

    if v4_not_found:
        print(f"  V4未包含: {v4_not_found}")

    # 显示 V4 假设文档片段
    print(f"\nV4 假设文档片段:")
    for line in v4_doc.split('\n')[:4]:
        if line.strip():
            print(f"  {line[:70]}...")

    results.append({
        'question_id': question_id,
        'v2_rate': v2_rate,
        'v4_rate': v4_rate,
        'improvement': v4_rate - v2_rate
    })

# 汇总
print("\n" + "=" * 80)
print("关键词包含率汇总")
print("=" * 80)

avg_v2 = sum(r['v2_rate'] for r in results) / len(results)
avg_v4 = sum(r['v4_rate'] for r in results) / len(results)

print(f"\nV2 平均关键词包含率: {avg_v2*100:.1f}%")
print(f"V4 平均关键词包含率: {avg_v4*100:.1f}%")
print(f"提升: {(avg_v4-avg_v2)*100:.1f}%")

print("\n逐题对比:")
for r in results:
    arrow = "↑" if r['improvement'] > 0 else ("↓" if r['improvement'] < 0 else "→")
    print(f"  Q{r['question_id']:2d}: V2={r['v2_rate']*100:5.1f}% V4={r['v4_rate']*100:5.1f}% {arrow}")

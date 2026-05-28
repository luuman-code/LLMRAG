# test_hyde_v5_prompt.py
# V5: 使用更智能的关键词提取和强制包含
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
import re
from retrieval.hyde import HyDE
from models.llm import LLMClient
from config import rag_config, model_config

print("=" * 80)
print("V5 Prompt: 智能关键词提取 + 强制包含")
print("=" * 80)

# V5 prompt - 智能关键词提取
v5_prompt = """你是一个技术文档写作助手。请根据以下问题生成一段假设性的技术文档。

【必须包含的关键词】
{keywords}

【生成规则】
1. 上述关键词必须全部出现在生成的文档中
2. 以这些技术术语为核心，扩展描述相关的技术原理
3. 使用专业的技术文档风格
4. 不要生成与关键词无关的内容
5. 不要给出具体的配置值或答案（因为这是假设性文档）

问题：{query}

假设性文档："""

# 加载测试集
test_set_path = "C:/Users/LWB/Desktop/LLMRAG/testRAG/datasets/LLMRAG项目介绍_test_set.json"
with open(test_set_path, 'r', encoding='utf-8') as f:
    test_data = json.load(f)

all_questions = test_data['questions']

hyde = HyDE()
llm = LLMClient()

def extract_technical_terms(text):
    """提取技术术语（更智能的方式）"""
    # 常见的的技术术语模式
    import re

    # 匹配驼峰命名、点号分隔、下划线分隔的术语
    patterns = [
        r'\b[A-Z][a-z]+(?:[A-Z][a-z]+)+',  # CamelCase: RAGPipeline, HyDE
        r'\b[a-z]+_[a-z]+',  # snake_case: chunk_size
        r'\b[A-Z]+_[A-Z]+\b',  # UPPER_SNAKE: CHUNK_SIZE
        r'\bBM25\b',  # BM25
        r'\bRRF\b',  # RRF
        r'\bHyDE\b',  # HyDE
        r'\bLLM\b',  # LLM
        r'\bRAG\b',  # RAG
        r'\bPDF\b',  # PDF
        r'\bDOCX\b',  # DOCX
    ]

    terms = set()
    for pattern in patterns:
        matches = re.findall(pattern, text)
        terms.update(matches)

    # 过滤太短的
    terms = {t for t in terms if len(t) >= 3}

    return terms

def check_terms_in_doc(terms, doc):
    """检查术语是否出现在文档中"""
    doc_lower = doc.lower()
    found = []
    not_found = []
    for term in terms:
        if term.lower() in doc_lower:
            found.append(term)
        else:
            not_found.append(term)
    return found, not_found

print("\n" + "=" * 80)
print("V5 Prompt 测试：智能关键词提取")
print("=" * 80)

results = []
for q in all_questions[:10]:
    question_id = q['question_id']
    question = q['question']
    key_points = q['key_points']

    print(f"\n{'='*60}")
    print(f"Q{question_id}: {question}")

    # 提取技术术语
    terms = extract_technical_terms(question)
    print(f"提取的技术术语: {terms}")

    # V2 假设文档
    v2_doc = hyde.generate_hypothetical_doc(question)
    v2_found, v2_not_found = check_terms_in_doc(terms, v2_doc)

    # V5 假设文档
    if terms:
        v5_doc = llm.generate(
            v5_prompt.format(query=question, keywords=', '.join(terms)),
            model=model_config.SMALL_MODEL
        )
    else:
        v5_doc = v2_doc
    v5_found, v5_not_found = check_terms_in_doc(terms, v5_doc)

    v2_rate = len(v2_found) / len(terms) if terms else 1.0
    v5_rate = len(v5_found) / len(terms) if terms else 1.0

    print(f"\n技术术语包含率:")
    print(f"  V2: {v2_rate*100:.0f}% ({len(v2_found)}/{len(terms)})")
    print(f"  V5: {v5_rate*100:.0f}% ({len(v5_found)}/{len(terms)})")

    if v5_not_found and terms:
        print(f"  V5未包含: {v5_not_found}")

    # 显示 V5 假设文档片段
    if terms:
        print(f"\nV5 假设文档片段:")
        for line in v5_doc.split('\n')[:3]:
            if line.strip():
                print(f"  {line[:70]}...")

    results.append({
        'question_id': question_id,
        'v2_rate': v2_rate,
        'v5_rate': v5_rate,
        'terms': terms,
        'v2_found': v2_found,
        'v5_found': v5_found
    })

# 汇总
print("\n" + "=" * 80)
print("技术术语包含率汇总")
print("=" * 80)

terms_with_results = [r for r in results if r['terms']]
if terms_with_results:
    avg_v2 = sum(r['v2_rate'] for r in terms_with_results) / len(terms_with_results)
    avg_v5 = sum(r['v5_rate'] for r in terms_with_results) / len(terms_with_results)

    print(f"\n有技术术语的问题数: {len(terms_with_results)}")
    print(f"V2 平均术语包含率: {avg_v2*100:.1f}%")
    print(f"V5 平均术语包含率: {avg_v5*100:.1f}%")
    print(f"提升: {(avg_v5-avg_v2)*100:.1f}%")

print("\n逐题对比:")
for r in results:
    if r['terms']:
        arrow = "↑" if r['v5_rate'] > r['v2_rate'] else ("↓" if r['v5_rate'] < r['v2_rate'] else "→")
        print(f"  Q{r['question_id']:2d}: V2={r['v2_rate']*100:5.1f}% V5={r['v5_rate']*100:5.1f}% {arrow} {r['terms']}")
    else:
        print(f"  Q{r['question_id']:2d}: 无技术术语")

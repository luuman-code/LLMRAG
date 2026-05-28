# test_hyde_v3_prompt.py
# 测试 V3 优化后的 HyDE 假设文档生成质量
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
from retrieval.hyde import HyDE
from models.llm import LLMClient
from config import rag_config, model_config

# 确保使用 V2 策略（用于对比）
rag_config.HYDE_STRATEGY = "v2"

print("=" * 80)
print("V2 vs V3 HyDE 假设文档生成对比测试")
print("=" * 80)

# V2 prompt
v2_prompt = """你是一个文档生成器。请根据以下问题生成一个假设性的文档片段。

这个假设性文档应该：
1. 包含可能回答该问题的合理信息
2. 使用事实性的、信息性的写作风格
3. 适当组织结构（如果适用）

问题：{query}

假设性文档（直接输出文档内容，不要有其他说明）："""

# V3 prompt - 优化版
v3_prompt = """你是一个专业的技术文档写作助手。请根据用户问题生成一段假设性的技术文档内容。

生成规则：
1. 【核心要求】只基于问题中明确提到的概念/关键词生成描述，不要编造具体数值、名称或配置
2. 【写作风格】使用客观、专业的技术文档风格，包含适当的结构（标题、列表等）
3. 【内容边界】只描述与问题相关的技术原理、流程、机制，不要添加问题未涉及的具体答案
4. 【假设性质】这是假设性文档，用于检索匹配，不需要完整回答问题，只需要包含相关概念

问题：{query}

假设性文档（只输出文档内容，不要有其他说明）："""

# 加载测试集
test_set_path = "C:/Users/LWB/Desktop/LLMRAG/testRAG/datasets/LLMRAG项目介绍_test_set.json"
with open(test_set_path, 'r', encoding='utf-8') as f:
    test_data = json.load(f)

# 筛选标记为 expected_hyde_trigger=true 的问题
hyde_trigger_questions = [q for q in test_data['questions'] if q.get('expected_hyde_trigger') == True]

print(f"\n测试集共 {len(test_data['questions'])} 个问题")
print(f"expected_hyde_trigger=true 的问题: {len(hyde_trigger_questions)} 个")

llm = LLMClient()

print("\n" + "=" * 80)
print("详细对比测试")
print("=" * 80)

results = []
for q in hyde_trigger_questions:
    question_id = q['question_id']
    question = q['question']
    expected_answer = q['expected_answer']
    key_points = q['key_points']

    print(f"\n{'='*60}")
    print(f"Q{question_id}: {question}")
    print(f"预期答案: {expected_answer}")
    print(f"关键点: {key_points}")
    print("-" * 60)

    # V2 假设文档
    v2_doc = llm.generate(v2_prompt.format(query=question), model=model_config.SMALL_MODEL)
    print(f"\n【V2 生成】:\n{v2_doc[:300]}..." if len(v2_doc) > 300 else f"\n【V2 生成】:\n{v2_doc}")

    # V3 假设文档
    v3_doc = llm.generate(v3_prompt.format(query=question), model=model_config.SMALL_MODEL)
    print(f"\n【V3 生成】:\n{v3_doc[:300]}..." if len(v3_doc) > 300 else f"\n【V3 生成】:\n{v3_doc}")

    # 分析关键点匹配
    def analyze_key_points(doc, key_points):
        matched = []
        not_matched = []
        for key in key_points:
            # 精确匹配（忽略大小写）
            if key.lower() in doc.lower():
                matched.append(key)
            else:
                not_matched.append(key)
        return matched, not_matched

    v2_matched, v2_not_matched = analyze_key_points(v2_doc, key_points)
    v3_matched, v3_not_matched = analyze_key_points(v3_doc, key_points)

    v2_match_ratio = len(v2_matched) / len(key_points) if key_points else 0
    v3_match_ratio = len(v3_matched) / len(key_points) if key_points else 0

    print(f"\n【关键点匹配分析】")
    print(f"  V2: {len(v2_matched)}/{len(key_points)} ({v2_match_ratio*100:.0f}%) - 包含: {v2_matched}, 缺失: {v2_not_matched}")
    print(f"  V3: {len(v3_matched)}/{len(key_points)} ({v3_match_ratio*100:.0f}%) - 包含: {v3_matched}, 缺失: {v3_not_matched}")

    results.append({
        'question_id': question_id,
        'question': question,
        'v2_doc': v2_doc,
        'v3_doc': v3_doc,
        'key_points': key_points,
        'v2_matched': v2_matched,
        'v2_not_matched': v2_not_matched,
        'v3_matched': v3_matched,
        'v3_not_matched': v3_not_matched,
        'v2_match_ratio': v2_match_ratio,
        'v3_match_ratio': v3_match_ratio
    })

# 汇总统计
print("\n" + "=" * 80)
print("测试结果汇总")
print("=" * 80)

v2_total = sum(r['v2_match_ratio'] for r in results)
v3_total = sum(r['v3_match_ratio'] for r in results)
v2_avg = v2_total / len(results) if results else 0
v3_avg = v3_total / len(results) if results else 0

print(f"\n关键点匹配率对比:")
print(f"  V2 prompt: {v2_avg*100:.1f}%")
print(f"  V3 prompt: {v3_avg*100:.1f}%")
print(f"  提升: {(v3_avg - v2_avg)*100:.1f}%")

print(f"\n逐题对比:")
for r in results:
    improvement = r['v3_match_ratio'] - r['v2_match_ratio']
    arrow = "↑" if improvement > 0 else ("↓" if improvement < 0 else "→")
    print(f"  Q{r['question_id']:2d}: V2={r['v2_match_ratio']*100:5.1f}% V3={r['v3_match_ratio']*100:5.1f}% {arrow}")

# 进一步分析：假设文档的"有用性"
print("\n" + "=" * 80)
print("假设文档'有用性'分析（能否用于检索）")
print("=" * 80)

print("""
【有用性评估标准】
1. 是否包含问题相关的关键词（用于向量匹配）
2. 是否不包含错误信息（避免误导）
3. 是否提供了足够的上下文（帮助精排判断）

【注意】假设文档的价值不在于直接匹配答案关键点，
        而在于生成与问题语义相似的文档用于初步检索。
""")

# 语义相似度分析（简单统计关键词重叠）
def keyword_overlap(query, doc):
    """计算查询关键词与文档的重叠度"""
    # 简单分词
    query_words = set(query.replace('？', '').replace(' ', ''))
    doc_words = set(doc.replace('？', '').replace(' ', ''))
    # 过滤单字
    query_words = {w for w in query_words if len(w) > 1}
    doc_words = {w for w in doc_words if len(w) > 1}
    if not query_words:
        return 0
    overlap = query_words & doc_words
    return len(overlap) / len(query_words)

print(f"\n查询关键词与假设文档的重叠度:")
for r in results:
    v2_overlap = keyword_overlap(r['question'], r['v2_doc'])
    v3_overlap = keyword_overlap(r['question'], r['v3_doc'])
    print(f"  Q{r['question_id']:2d}: V2={v2_overlap*100:5.1f}% V3={v3_overlap*100:5.1f}%")

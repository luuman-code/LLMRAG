# test_hyde_v2_quality.py
# 测试 V2 策略 HyDE 假设文档生成质量
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
from retrieval.hyde import HyDE
from config import rag_config

# 确保使用 V2 策略
original_strategy = rag_config.HYDE_STRATEGY
rag_config.HYDE_STRATEGY = "v2"

print("=" * 80)
print("V2 策略 HyDE 假设文档生成质量测试")
print("=" * 80)
print(f"HYDE_STRATEGY: {rag_config.HYDE_STRATEGY}")

# 加载测试集
test_set_path = "C:/Users/LWB/Desktop/LLMRAG/testRAG/datasets/LLMRAG项目介绍_test_set.json"
with open(test_set_path, 'r', encoding='utf-8') as f:
    test_data = json.load(f)

# 筛选标记为 expected_hyde_trigger: true 的问题
hyde_trigger_questions = [q for q in test_data['questions'] if q.get('expected_hyde_trigger') == True]

print(f"\n测试集共 {len(test_data['questions'])} 个问题")
print(f"其中 expected_hyde_trigger=true 的问题: {len(hyde_trigger_questions)} 个")

hyde = HyDE()

print("\n" + "=" * 80)
print("V2 假设文档生成测试")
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

    # 分类查询类型
    hyde_type = hyde.classify_query_type(question)
    print(f"查询类型: {hyde_type}")

    # 生成假设文档
    hyde_doc = hyde.generate_hypothetical_doc(question)
    print(f"\n生成的假设文档:\n{hyde_doc[:500]}..." if len(hyde_doc) > 500 else f"\n生成的假设文档:\n{hyde_doc}")

    # 检查假设文档是否包含关键信息
    key_in_hyde_doc = []
    key_not_in_hyde_doc = []
    for key in key_points:
        if key.lower() in hyde_doc.lower():
            key_in_hyde_doc.append(key)
        else:
            key_not_in_hyde_doc.append(key)

    print(f"\n关键点匹配分析:")
    print(f"  ✅ 包含: {key_in_hyde_doc}")
    print(f"  ❌ 不包含: {key_not_in_hyde_doc}")

    # 评估结果
    match_ratio = len(key_in_hyde_doc) / len(key_points) if key_points else 0
    result = {
        'question_id': question_id,
        'question': question,
        'expected_answer': expected_answer,
        'hyde_doc': hyde_doc,
        'key_points': key_points,
        'key_in_hyde_doc': key_in_hyde_doc,
        'key_not_in_hyde_doc': key_not_in_hyde_doc,
        'match_ratio': match_ratio,
        'hyde_type': hyde_type
    }
    results.append(result)

print("\n" + "=" * 80)
print("测试结果汇总")
print("=" * 80)

# 统计
for r in results:
    print(f"\nQ{r['question_id']}: {r['question'][:40]}...")
    print(f"  查询类型: {r['hyde_type']}")
    print(f"  关键点匹配率: {r['match_ratio']*100:.0f}% ({len(r['key_in_hyde_doc'])}/{len(r['key_points'])})")
    print(f"  包含的关键点: {r['key_in_hyde_doc']}")
    print(f"  缺失的关键点: {r['key_not_in_hyde_doc']}")

# 计算总体匹配率
total_match = sum(r['match_ratio'] for r in results)
avg_match = total_match / len(results) if results else 0
print(f"\n{'='*80}")
print(f"总体关键点匹配率: {avg_match*100:.1f}%")
print(f"{'='*80}")

# 问题分析
print("\n" + "=" * 80)
print("假设文档有效性分析")
print("=" * 80)

for r in results:
    print(f"\nQ{r['question_id']}: {r['question'][:50]}...")

    # 检查假设文档是否有"幻觉"信息
    hyde_lower = r['hyde_doc'].lower()

    # 检查是否有合理的文档结构
    has_structured_info = any(marker in hyde_doc for marker in ['1.', '2.', '：', '、', '\n'])
    print(f"  有结构化信息: {'是' if has_structured_info else '否'}")

    # 检查是否与原始查询相关
    query_keywords = r['question'].replace('？', '').replace('？', '').split()
    relevant_keywords = [k for k in query_keywords if len(k) > 2 and k in hyde_lower]
    print(f"  查询关键词相关度: {len(relevant_keywords)}/{len([k for k in query_keywords if len(k) > 2])}")

# 恢复配置
rag_config.HYDE_STRATEGY = original_strategy

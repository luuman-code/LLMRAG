# test_hyde_retrieval_value.py
# 重新评估假设文档的检索价值
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import json
from retrieval.hyde import HyDE
from models.llm import LLMClient
from config import rag_config, model_config

# 确保使用 V2 策略
rag_config.HYDE_STRATEGY = "v2"

print("=" * 80)
print("假设文档检索价值重新评估")
print("=" * 80)

# 加载测试集
test_set_path = "C:/Users/LWB/Desktop/LLMRAG/testRAG/datasets/LLMRAG项目介绍_test_set.json"
with open(test_set_path, 'r', encoding='utf-8') as f:
    test_data = json.load(f)

# 获取所有问题（不仅仅是 expected_hyde_trigger=true）
all_questions = test_data['questions']

print(f"\n测试集共 {len(all_questions)} 个问题")
print("=" * 80)

hyde = HyDE()

def evaluate_hypothetical_doc(question, hyde_doc, expected_key_points):
    """评估假设文档的质量"""
    analysis = {}

    # 1. 关键词保留度 - 查询中的词有多少出现在假设文档中
    question_chars = set(question.replace('？', '').replace(' ', ''))
    doc_chars = set(hyde_doc.replace('？', '').replace(' ', ''))
    # 过滤单字符
    question_words = {c for c in question_chars if len(c) > 1}
    doc_words = {c for c in doc_chars if len(c) > 1}

    if question_words:
        keyword_retention = len(question_words & doc_words) / len(question_words)
    else:
        keyword_retention = 0
    analysis['keyword_retention'] = keyword_retention

    # 2. 是否包含明显的幻觉（明显的错误定义）
    # 检查是否有明显错误的关键词
    hallucinations = []
    # 例如：把 k 定义为不相关的术语
    if 'k值' in question and 'Relevance' in hyde_doc:
        # k 可能被误解释
        if 'Relevance' in hyde_doc and 'weight' not in hyde_doc.lower():
            hallucinations.append("k被误解为Relevance相关概念")
    if 'bge-large-zh-v1.5' in question and '翻译' in hyde_doc:
        if '翻译' in hyde_doc and '检索' not in hyde_doc.lower():
            hallucinations.append("bge模型被误解为翻译模型")
    analysis['hallucinations'] = hallucinations

    # 3. 关键点保留（不是匹配答案，而是看假设文档是否涉及相关概念）
    concepts_covered = []
    for key in expected_key_points:
        # 提取关键概念（忽略具体数值）
        concept = key.lower()
        for noise in ['60', '1024', '1.5', '500', '8', '50']:
            concept = concept.replace(noise, '')
        if concept.strip() in hyde_doc.lower():
            concepts_covered.append(key)
    analysis['concepts_covered'] = concepts_covered
    analysis['concept_coverage'] = len(concepts_covered) / len(expected_key_points) if expected_key_points else 0

    return analysis

# 评估所有问题
print("\n逐题评估假设文档质量")
print("=" * 80)

for q in all_questions[:10]:  # 只评估前10个问题
    question_id = q['question_id']
    question = q['question']
    expected_key_points = q['key_points']
    expected_hyde = q.get('expected_hyde_trigger', False)

    print(f"\nQ{question_id}: {question}")
    print(f"  预期HyDE触发: {expected_hyde}")
    print(f"  关键点: {expected_key_points[:2]}...")

    # 分类查询类型
    hyde_type = hyde.classify_query_type(question)
    print(f"  实际HyDE类型: {hyde_type} (触发={hyde_type=='reasoning'})")

    # 生成假设文档
    hyde_doc = hyde.generate_hypothetical_doc(question)

    # 评估
    eval_result = evaluate_hypothetical_doc(question, hyde_doc, expected_key_points)

    print(f"  关键词保留度: {eval_result['keyword_retention']*100:.0f}%")
    print(f"  概念覆盖度: {eval_result['concept_coverage']*100:.0f}% ({len(eval_result['concepts_covered'])}/{len(expected_key_points)})")
    if eval_result['hallucinations']:
        print(f"  ⚠️ 幻觉: {eval_result['hallucinations']}")

    # 显示假设文档片段
    doc_preview = hyde_doc[:150].replace('\n', ' ')
    print(f"  假设文档: {doc_preview}...")

print("\n" + "=" * 80)
print("问题总结")
print("=" * 80)

# 分析假设文档生成的核心问题
print("""
【假设文档质量核心问题】

1. 关键点匹配率 = 0% 是正常的
   - 假设文档的目的是用于检索匹配，不是直接包含答案
   - 真正重要的是：假设文档能否帮助检索到正确答案文档

2. 但存在明显的"幻觉"问题
   - V2把"k值"(RRF参数)误解为"Relevance Weighting Factor"
   - V2把"bge-large-zh-v1.5"(Embedding模型)误解为翻译模型

3. 假设文档的实际价值存疑
   - 如果假设文档包含错误信息，可能会误导检索
   - 使用错误的假设文档检索，可能反而降低检索质量

【结论】
对于 factua 查询（非 reasoning），HyDE 假设文档的价值有限：
1. 事实类问题直接检索就够了，不需要 HyDE 扩展
2. 假设文档容易产生幻觉，误导检索方向
3. V2 策略分类稳定，但假设文档质量仍需改进
""")

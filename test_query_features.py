# test_query_features.py
# 测试 analyze_query_features() 方法
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from retrieval.query_router import QueryRouter, QueryFeatures

print("=" * 80)
print("测试 analyze_query_features() 方法")
print("=" * 80)

# 创建 QueryRouter 实例
router = QueryRouter()

# 测试查询
query = "LLMRAG项目的核心技术栈中使用的向量模型是什么"

print(f"\n测试查询: {query}")
print("-" * 60)

# 调用 analyze_query_features
features = router.analyze_query_features(query)

print("\n【查询特征分析结果】")
print(f"  length: {features.length}")
print(f"  char_count: {features.char_count}")
print(f"  has_question_word: {features.has_question_word}")
print(f"  question_types: {features.question_types}")
print(f"  matched_patterns: {features.matched_patterns}")
print(f"  pattern_types: {features.pattern_types}")
print(f"  is_chinese: {features.is_chinese}")
print(f"  has_numbers: {features.has_numbers}")
print(f"  has_special_chars: {features.has_special_chars}")

print("\n" + "=" * 80)
print("特征含义分析")
print("=" * 80)

print("""
【特征分析】

1. length: {} (MEDIUM 表示 10-50 字符)
   - 查询长度适中，不会因为太短而降低置信度

2. has_question_word: {}
   - 查询包含"什么"，这是一个疑问词
   - 但这只影响置信度，不影响路由结果

3. matched_patterns: {}
   - 没有匹配到预定义的模式类型

4. pattern_types: {}
   - faq_specific 包含: 如何, 怎么, 什么, 为什么, 是不是, 能不能...
   - 由于查询包含"什么"，应该匹配 faq_specific 模式
""".format(
    features.length,
    features.has_question_word,
    features.matched_patterns,
    features.pattern_types
))

# 检查为什么 pattern_types 没有匹配到
print("=" * 80)
print("问题分析：为什么 pattern_types 没有匹配到？")
print("=" * 80)

# 查看 PATTERN_TYPES 定义
from retrieval.query_router import PATTERN_TYPES

print("\n【faq_specific 模式】")
for pattern in PATTERN_TYPES["faq_specific"]:
    if "什么" in pattern:
        print(f"  包含 '什么' 的模式: {pattern}")

# 检查查询中是否真的包含"什么"
print(f"\n查询中是否包含'什么': {'什么' in query}")

# 实际测试路由
print("\n" + "=" * 80)
print("完整路由结果")
print("=" * 80)

route_decision = router.route(query)
print(f"\n路由决策:")
print(f"  doc_type: {route_decision.doc_type}")
print(f"  confidence: {route_decision.confidence}")
print(f"  reason: {route_decision.reason}")
print(f"  matched_keywords: {route_decision.matched_keywords}")

# 详细解释
print("\n" + router.explain_route(query))

print("\n" + "=" * 80)
print("结论")
print("=" * 80)
print("""
【问题发现】

1. 查询"LLMRAG项目的核心技术栈中使用的向量模型是什么"
   - 包含问词"什么"
   - 应该匹配 faq_specific 模式

2. 但 analyze_query_features 返回的 pattern_types = []
   - 这说明模式匹配失败了

3. 可能的原因：
   - PATTERN_TYPES 中"什么"模式是正则 r"什么"
   - 但 re.search(r"什么", query) 应该能匹配到

【需要检查】
- re.search(r"什么", query) 是否能正常工作
""")

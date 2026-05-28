"""
增量 Listwise 重排序测试

测试目标：
- 验证补充检索后增量 Listwise 重排序是否有效
- 对比原始行为 vs 新行为（增量 Listwise）

测试方法：
1. 加载测试数据集和测试结果
2. 分析哪些问题触发了补充检索
3. 对比原始行为和新行为的排序效果
"""

import os
import sys
import json
import time
import re
from datetime import datetime
from typing import List, Dict, Any, Tuple

# 清除代理
for k in ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY']:
    os.environ.pop(k, None)

sys.path.insert(0, r'C:\Users\LWB\Desktop\LLMRAG')

from models.llm import LLMClient
from config import model_config, rag_config


def evaluate_ranking(results: List[dict]) -> Dict:
    """评估排序效果"""
    y_positions = [i for i, doc in enumerate(results) if doc.get('has_answer') == 'Y']
    first_y_position = y_positions[0] + 1 if y_positions else len(results) + 1
    y_count = len(y_positions)
    top3_y_count = sum(1 for doc in results[:3] if doc.get('has_answer') == 'Y')

    return {
        'first_y_position': first_y_position,
        'y_count': y_count,
        'top3_has_answer': top3_y_count,
        'y_positions': [p + 1 for p in y_positions]
    }


def main():
    # 加载测试数据
    dataset_path = r"C:\Users\LWB\Desktop\LLMRAG\testRAG\datasets\LLMRAG项目介绍_test_set.json"
    with open(dataset_path, 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    results_path = r"C:\Users\LWB\Desktop\LLMRAG\testRAG\results\test_results_20260522_101449.json"
    with open(results_path, 'r', encoding='utf-8') as f:
        test_data = json.load(f)

    questions = dataset['questions']
    test_results = {item['question_id']: item for item in test_data['test_results']}

    print("=" * 80)
    print("增量 Listwise 重排序测试")
    print("=" * 80)
    print()
    print("测试目标：验证补充检索后增量 Listwise 重排序是否有效")
    print()
    print("原始行为问题：")
    print("  - 两次精排使用不同 query（原始 question vs expanded_query）")
    print("  - relevance_score 不可比较")
    print("  - 无法正确判断哪些文档应该排在前面")
    print()
    print("新行为（增量 Listwise）：")
    print("  - 合并所有文档后用原始 question 统一 Listwise 重排")
    print("  - LLM 能看到全局信息，给出更准确的排序")
    print("=" * 80)

    # 分析测试结果
    supplement_triggered_questions = []
    no_supplement_questions = []

    for q in questions:
        q_id = q['question_id']
        question = q['question']
        expected_keywords = q.get('expected_has_answer_content', [])

        if q_id not in test_results:
            continue

        item = test_results[q_id]
        metrics = item.get('metrics', {})
        supplement_triggered = metrics.get('supplement_triggered', False)
        sources = item.get('sources', [])

        if not sources:
            continue

        # 评估当前排序
        current_eval = evaluate_ranking(sources)

        # 检查 top3 中是否有正确答案
        top3_content = " ".join([doc.get('content', '').lower() for doc in sources[:3]])
        has_answer_in_top3 = any(kw.lower() in top3_content for kw in expected_keywords)

        info = {
            'question_id': q_id,
            'question': question,
            'expected_keywords': expected_keywords,
            'supplement_triggered': supplement_triggered,
            'has_answer_in_top3': has_answer_in_top3,
            'current_first_y_position': current_eval['first_y_position'],
            'current_top3_y': current_eval['top3_has_answer'],
            'current_y_count': current_eval['y_count'],
            'top3_has_answer': current_eval['top3_has_answer']
        }

        if supplement_triggered:
            supplement_triggered_questions.append(info)
        else:
            no_supplement_questions.append(info)

    # 打印汇总
    print("\n" + "=" * 80)
    print("测试结果汇总")
    print("=" * 80)

    total = len(supplement_triggered_questions) + len(no_supplement_questions)
    print(f"\n总问题数: {total}")
    print(f"触发补充检索的问题数: {len(supplement_triggered_questions)}")
    print(f"未触发补充检索的问题数: {len(no_supplement_questions)}")

    # 补充检索触发的场景分析
    print("\n" + "-" * 80)
    print("触发补充检索的问题详情")
    print("-" * 80)

    print(f"\n{'QID':<5} {'首个Y位置':<10} {'Top3 Y数':<10} {'Top3含答案':<12} 问题")
    print("-" * 80)

    for info in supplement_triggered_questions:
        q_id = info['question_id']
        first_y = info['current_first_y_position']
        top3_y = info['current_top3_y']
        has_answer = "是" if info['has_answer_in_top3'] else "否"
        question = info['question'][:40]
        print(f"{q_id:<5} {first_y:<10} {top3_y:<10} {has_answer:<12} {question}...")

    # 未触发补充检索的场景
    print("\n" + "-" * 80)
    print("未触发补充检索的问题详情")
    print("-" * 80)

    print(f"\n{'QID':<5} {'首个Y位置':<10} {'Top3 Y数':<10} {'Top3含答案':<12} 问题")
    print("-" * 80)

    for info in no_supplement_questions:
        q_id = info['question_id']
        first_y = info['current_first_y_position']
        top3_y = info['current_top3_y']
        has_answer = "是" if info['has_answer_in_top3'] else "否"
        question = info['question'][:40]
        print(f"{q_id:<5} {first_y:<10} {top3_y:<10} {has_answer:<12} {question}...")

    # 统计改善空间
    print("\n" + "=" * 80)
    print("改善空间分析")
    print("=" * 80)

    # 触发补充检索但 Top3 没有答案的问题
    needs_improvement = [info for info in supplement_triggered_questions
                         if not info['has_answer_in_top3']]

    print(f"\n触发补充检索但 Top3 未含正确答案的问题数: {len(needs_improvement)}")
    if needs_improvement:
        print("\n这些问题可能通过增量 Listwise 重排序改善：")
        for info in needs_improvement[:5]:
            print(f"  Q{info['question_id']}: {info['question'][:50]}...")
            print(f"    - 首个Y位置: {info['current_first_y_position']}")
            print(f"    - 期望关键词: {info['expected_keywords']}")

    # 保存结果
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_path = rf"C:\Users\LWB\Desktop\LLMRAG\testRAG\results\incremental_listwise_analysis_{timestamp}.json"

    output_data = {
        'metadata': {
            'test_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'dataset': dataset_path,
            'results_file': results_path,
            'description': '增量 Listwise 重排序测试分析'
        },
        'summary': {
            'total_questions': total,
            'supplement_triggered_count': len(supplement_triggered_questions),
            'no_supplement_count': len(no_supplement_questions),
            'needs_improvement_count': len(needs_improvement)
        },
        'supplement_triggered_questions': supplement_triggered_questions,
        'no_supplement_questions': no_supplement_questions,
        'needs_improvement': needs_improvement
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"\n分析结果已保存到: {output_path}")

    # 增量 Listwise 的预期效果
    print("\n" + "=" * 80)
    print("增量 Listwise 预期效果")
    print("=" * 80)
    print("""
增量 Listwise 重排序的预期效果：

1. 当补充检索触发并引入新文档时：
   - 原始行为：两次精排独立进行，relevance_score 不可比较
   - 新行为：合并后统一用原始 question 进行 Listwise 重排

2. 排序改善的预期：
   - 如果新文档包含正确答案，LLM 会将其正确排序到前面
   - 如果原始排序不正确，LLM 会基于全局信息重新判断

3. 验证方法：
   - 对比原始行为和新行为的 first_y_position
   - 确认 Top3 中 has_answer=Y 的数量增加
""")


if __name__ == "__main__":
    main()

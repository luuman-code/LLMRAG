"""
FineRanker has_answer 判断优化测试 (真实 LLM 版本)

测试不同 prompt 配置和 content 截断长度对 has_answer 标记准确性的影响。
"""

import json
import os
import re
import time
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
from itertools import product

from models.llm import LLMClient
from config import model_config

# 配置路径
TEST_DATASET_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "testRAG",
    "datasets",
    "数据结构课程设计要求与选题_test_set.json"
)

TEST_RESULTS_PATH = os.path.join(
    os.path.dirname(TEST_DATASET_PATH),
    "..",
    "results",
    "test_results_20260511_204311.json"
)

OUTPUT_DIR = os.path.join(
    os.path.dirname(TEST_DATASET_PATH),
    "..",
    "prompt_optimization"
)


@dataclass
class TestCase:
    """单个测试用例"""
    question_id: int
    question: str
    expected_keywords: List[str]
    documents: List[Dict]  # 包含 id, content_preview


@dataclass
class PromptConfig:
    """Prompt 配置"""
    name: str
    template: str
    content_truncation: int  # content 截断长度


def load_test_cases() -> List[TestCase]:
    """加载测试用例"""
    with open(TEST_DATASET_PATH, 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    with open(TEST_RESULTS_PATH, 'r', encoding='utf-8') as f:
        test_results = json.load(f)

    # 构建 question_id -> fine_ranking 映射
    fine_ranking_map = {}
    for result in test_results['test_results']:
        q_id = result['question_id']
        fine_ranking = result.get('metrics', {}).get('pipeline_trace', {}).get('fine_ranking', [])
        fine_ranking_map[q_id] = fine_ranking

    test_cases = []
    for q in dataset['questions']:
        q_id = q['question_id']
        expected_keywords = q.get('expected_has_answer_content', [])

        # 获取该问题的精排结果
        fine_ranking = fine_ranking_map.get(q_id, [])

        documents = []
        for doc in fine_ranking:
            doc_id = doc['id']
            content_preview = doc.get('content_preview', '')
            documents.append({
                'id': doc_id,
                'content': content_preview
            })

        test_cases.append(TestCase(
            question_id=q_id,
            question=q['question'],
            expected_keywords=expected_keywords,
            documents=documents
        ))

    return test_cases


def build_prompt_configs() -> List[PromptConfig]:
    """构建不同的 prompt 配置"""
    configs = []

    # 配置1: 原始 prompt (600字符截断)
    configs.append(PromptConfig(
        name="original_600",
        template="""问题：{query}

文档：
{docs_text}

请分析每个文档是否包含能够回答上述问题的答案内容。
对于每个文档，判断标准：
- 包含具体的数值、名称、步骤、方法等直接答案信息 → Y
- 只有相关背景知识但没有直接答案 → N
- 不确定 → N

输出格式：
对于每个文档，输出一行：文档序号: Y 或 N
例如：
文档1: Y
文档2: N
文档3: N

只输出判断结果，不要其他内容。""",
        content_truncation=600
    ))

    # 配置2: 严格 prompt (600字符截断)
    configs.append(PromptConfig(
        name="strict_600",
        template="""问题：{query}

文档：
{docs_text}

你是一个严格的答案验证专家。请判断每个文档是否包含可以直接回答问题的完整答案。

严格判断标准：
- 必须包含能直接回答问题的具体答案内容（如具体数值、名称、完整步骤等）→ Y
- 仅包含问题相关背景知识但没有直接答案 → N
- 只有标题、目录、章节名等不完整信息 → N
- 答案不完整或部分匹配 → N
- 不确定时默认 → N

输出格式（必须严格按此格式）：
文档1: Y 或 N
文档2: Y 或 N
...
只输出判断，不要其他内容。""",
        content_truncation=600
    ))

    # 配置3: 原始 prompt (400字符截断)
    configs.append(PromptConfig(
        name="original_400",
        template="""问题：{query}

文档：
{docs_text}

请分析每个文档是否包含能够回答上述问题的答案内容。
对于每个文档，判断标准：
- 包含具体的数值、名称、步骤、方法等直接答案信息 → Y
- 只有相关背景知识但没有直接答案 → N
- 不确定 → N

输出格式：
对于每个文档，输出一行：文档序号: Y 或 N
例如：
文档1: Y
文档2: N
文档3: N

只输出判断结果，不要其他内容。""",
        content_truncation=400
    ))

    # 配置4: 严格 prompt (400字符截断)
    configs.append(PromptConfig(
        name="strict_400",
        template="""问题：{query}

文档：
{docs_text}

你是一个严格的答案验证专家。请判断每个文档是否包含可以直接回答问题的完整答案。

严格判断标准：
- 必须包含能直接回答问题的具体答案内容（如具体数值、名称、完整步骤等）→ Y
- 仅包含问题相关背景知识但没有直接答案 → N
- 只有标题、目录、章节名等不完整信息 → N
- 答案不完整或部分匹配 → N
- 不确定时默认 → N

输出格式（必须严格按此格式）：
文档1: Y 或 N
文档2: Y 或 N
...
只输出判断，不要其他内容。""",
        content_truncation=400
    ))

    # 配置5: 关键词引导 prompt (600字符截断)
    configs.append(PromptConfig(
        name="keyword_600",
        template="""问题：{query}

期望答案包含以下关键词：
{keywords}

文档：
{docs_text}

请判断每个文档是否同时满足以下条件：
1. 包含上述所有关键词（全部！不是部分）
2. 包含能够直接回答问题的完整答案内容

两个条件必须同时满足才能标记为 Y，否则为 N。

输出格式：
文档1: Y 或 N
文档2: Y 或 N
...
只输出判断，不要其他内容。""",
        content_truncation=600
    ))

    # 配置6: 关键词引导 prompt (400字符截断)
    configs.append(PromptConfig(
        name="keyword_400",
        template="""问题：{query}

期望答案包含以下关键词：
{keywords}

文档：
{docs_text}

请判断每个文档是否同时满足以下条件：
1. 包含上述所有关键词（全部！不是部分）
2. 包含能够直接回答问题的完整答案内容

两个条件必须同时满足才能标记为 Y，否则为 N。

输出格式：
文档1: Y 或 N
文档2: Y 或 N
...
只输出判断，不要其他内容。""",
        content_truncation=400
    ))

    return configs


def evaluate_keywords_match(content: str, keywords: List[str]) -> Tuple[bool, List[str]]:
    """检查内容是否包含所有关键词"""
    content_lower = content.lower()
    matched = []
    for kw in keywords:
        if kw.lower() in content_lower:
            matched.append(kw)
    all_matched = len(matched) == len(keywords)
    return all_matched, matched


def parse_llm_response(response: str, num_docs: int) -> List[bool]:
    """解析 LLM 响应"""
    result = [False] * num_docs

    # 匹配 "文档X: Y" 或 "文档X:Y" 或 "Doc X: Y" 等模式
    patterns = [
        r'文档(\d+)\s*:\s*([YN])',
        r'Doc(\d+)\s*:\s*([YN])',
        r'doc(\d+)\s*:\s*([YN])',
    ]

    for pattern in patterns:
        matches = re.findall(pattern, response, re.IGNORECASE)
        for match in matches:
            doc_num = int(match[0])
            has_answer = match[1].upper() == 'Y'
            if 1 <= doc_num <= num_docs:
                result[doc_num - 1] = has_answer

    return result


def call_llm_for_judgment(
    query: str,
    documents: List[Dict],
    keywords: List[str],
    config: PromptConfig,
    llm: LLMClient
) -> List[bool]:
    """调用 LLM 判断文档是否包含答案"""
    # 截断文档内容
    truncated_docs = []
    for i, doc in enumerate(documents):
        content = doc['content'][:config.content_truncation] if len(doc['content']) > config.content_truncation else doc['content']
        truncated_docs.append(f"文档{i+1}: {content}")

    docs_text = "\n".join(truncated_docs)
    keywords_text = ", ".join(keywords) if keywords else "无"

    prompt = config.template.format(
        query=query,
        docs_text=docs_text,
        keywords=keywords_text
    )

    try:
        response = llm.generate(prompt, model=model_config.SMALL_MODEL)
        return parse_llm_response(response, len(documents))
    except Exception as e:
        print(f"    LLM 调用失败: {e}")
        return [False] * len(documents)


def run_single_config_test(
    test_cases: List[TestCase],
    config: PromptConfig,
    llm: LLMClient,
    verbose: bool = False
) -> Dict:
    """运行单个配置的测试"""
    results = []
    details = []

    for tc in test_cases:
        if verbose:
            print(f"    Q{tc.question_id}...", end=" ", flush=True)

        # 调用 LLM
        actual_results = call_llm_for_judgment(
            tc.question,
            tc.documents,
            tc.expected_keywords,
            config,
            llm
        )

        # 计算期望值
        for i, doc in enumerate(tc.documents):
            expected, matched_kw = evaluate_keywords_match(
                doc['content'],
                tc.expected_keywords
            )

            results.append({
                'config': config.name,
                'question_id': tc.question_id,
                'doc_id': doc['id'],
                'expected': expected,
                'actual': actual_results[i],
                'correct': expected == actual_results[i],
                'keywords_matched': matched_kw
            })

            details.append({
                'question_id': tc.question_id,
                'question': tc.question,
                'doc_id': doc['id'],
                'content_preview': doc['content'][:100],
                'expected_keywords': tc.expected_keywords,
                'expected': expected,
                'actual': actual_results[i],
                'correct': expected == actual_results[i],
                'matched_keywords': matched_kw
            })

        if verbose:
            print("done")

    return {'results': results, 'details': details}


def analyze_results(results: List[Dict]) -> Dict:
    """分析测试结果"""
    total = len(results)
    correct = sum(1 for r in results if r['correct'])
    true_positive = sum(1 for r in results if r['actual'] and r['expected'])
    false_positive = sum(1 for r in results if r['actual'] and not r['expected'])
    true_negative = sum(1 for r in results if not r['actual'] and not r['expected'])
    false_negative = sum(1 for r in results if not r['actual'] and r['expected'])

    precision = true_positive / (true_positive + false_positive) if (true_positive + false_positive) > 0 else 0
    recall = true_positive / (true_positive + false_negative) if (true_positive + false_negative) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    accuracy = correct / total if total > 0 else 0

    return {
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "true_negative": true_negative,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }


def generate_report(
    test_cases: List[TestCase],
    all_results: Dict[str, Dict],
    elapsed_times: Dict[str, float]
) -> str:
    """生成测试报告"""
    report = []
    report.append("# FineRanker has_answer 判断优化测试报告\n")
    report.append(f"测试时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
    report.append(f"测试问题数: {len(test_cases)}\n")

    # 1. 按配置统计
    report.append("\n## 各配置测试结果\n")
    report.append("| 配置 | 耗时(秒) | 准确率 | 精确率 | 召回率 | F1 | TP | FP | TN | FN |")
    report.append("|------|----------|--------|--------|-------|----|----|----|----|----|")

    config_stats = {}
    for config_name, data in all_results.items():
        stats = analyze_results(data['results'])
        config_stats[config_name] = stats
        elapsed = elapsed_times.get(config_name, 0)
        report.append(f"| {config_name} | {elapsed:.1f}s | {stats['accuracy']:.2%} | {stats['precision']:.2%} | "
                    f"{stats['recall']:.2%} | {stats['f1']:.2%} | {stats['true_positive']} | "
                    f"{stats['false_positive']} | {stats['true_negative']} | {stats['false_negative']} |")

    # 2. 找出最佳配置
    best_config = max(config_stats.items(), key=lambda x: x[1]['f1'])
    worst_config = min(config_stats.items(), key=lambda x: x[1]['f1'])

    report.append(f"\n**最佳配置**: {best_config[0]} (F1={best_config[1]['f1']:.2%}, 准确率={best_config[1]['accuracy']:.2%})")
    report.append(f"\n**最差配置**: {worst_config[0]} (F1={worst_config[1]['f1']:.2%}, 准确率={worst_config[1]['accuracy']:.2%})")

    # 3. 配置对比分析
    report.append("\n## 配置对比分析\n")
    report.append("### 截断长度影响\n")
    for name_base in ['original', 'strict', 'keyword']:
        for suffix in ['_400', '_600']:
            config_name = name_base + suffix
            if config_name in config_stats:
                stats = config_stats[config_name]
                report.append(f"- {config_name}: 准确率={stats['accuracy']:.2%}, F1={stats['f1']:.2%}\n")

    report.append("\n### Prompt 风格影响\n")
    for truncation in ['_400', '_600']:
        orig = config_stats.get('original' + truncation, None)
        strict = config_stats.get('strict' + truncation, None)
        keyword = config_stats.get('keyword' + truncation, None)

        if orig and strict and keyword:
            report.append(f"\n**{truncation} 截断**:\n")
            report.append(f"- original: 准确率={orig['accuracy']:.2%}, F1={orig['f1']:.2%}\n")
            report.append(f"- strict: 准确率={strict['accuracy']:.2%}, F1={strict['f1']:.2%}\n")
            report.append(f"- keyword: 准确率={keyword['accuracy']:.2%}, F1={keyword['f1']:.2%}\n")

    # 4. 各问题详细分析
    report.append("\n## 各问题详细分析\n")
    for tc in test_cases:
        report.append(f"\n### Q{tc.question_id}: {tc.question}\n")
        report.append(f"期望关键词: {tc.expected_keywords}\n")
        report.append("\n| 配置 | 期望 | 实际 | 正确 |")
        report.append("|------|------|------|------|")

        for config_name, data in all_results.items():
            r = next((x for x in data['results']
                     if x['question_id'] == tc.question_id and x['config'] == config_name), None)
            if r:
                correct_mark = "✓" if r['correct'] else "✗"
                report.append(f"| {config_name} | {'Y' if r['expected'] else 'N'} | "
                            f"{'Y' if r['actual'] else 'N'} | {correct_mark} |")

    # 5. 改进建议
    report.append("\n## 改进建议\n")
    best_f1 = best_config[1]['f1']

    if best_f1 >= 0.8:
        report.append(f"- 最佳配置 {best_config[0]} 已达到良好水平 (F1={best_f1:.2%})\n")
        report.append("- 建议采用该配置作为 FineRanker 的 has_answer 判断标准\n")
    elif best_f1 >= 0.6:
        report.append(f"- 最佳配置 {best_config[0]} 效果一般 (F1={best_f1:.2%})\n")
        report.append("- 建议：\n")
        report.append("  1. 结合关键词匹配和 LLM 判断\n")
        report.append("  2. 增加 content 截断长度\n")
        report.append("  3. 使用多轮 LLM 判断提高准确性\n")
    else:
        report.append(f"- 当前配置效果较差 (最高 F1={best_f1:.2%})\n")
        report.append("- 建议：\n")
        report.append("  1. 使用关键词引导的 prompt\n")
        report.append("  2. 增大 content 截断长度以获取更多上下文\n")
        report.append("  3. 考虑基于关键词匹配的规则作为主要判断\n")

    # 6. 错误案例分析
    report.append("\n## 错误案例分析\n")
    error_cases = []
    for config_name, data in all_results.items():
        for r in data['results']:
            if not r['correct']:
                error_cases.append({**r, 'config': config_name})

    if error_cases:
        report.append(f"共 {len(error_cases)} 个错误判断:\n")
        # 按问题分组
        by_question = {}
        for ec in error_cases:
            qid = ec['question_id']
            if qid not in by_question:
                by_question[qid] = []
            by_question[qid].append(ec)

        for qid, cases in sorted(by_question.items(), key=lambda x: x[0]):
            tc = next((x for x in test_cases if x.question_id == qid), None)
            if tc:
                report.append(f"\n**Q{qid}: {tc.question}**\n")
                report.append(f"期望关键词: {tc.expected_keywords}\n")
                for ec in cases:
                    report.append(f"- [{ec['config']}] doc={ec['doc_id']}: "
                                f"期望={'Y' if ec['expected'] else 'N'}, 实际={'Y' if ec['actual'] else 'N'}\n")
                    report.append(f"  内容: {ec.get('content_preview', '')[:80]}...\n")
                    if ec.get('matched_keywords'):
                        report.append(f"  匹配关键词: {ec['matched_keywords']}\n")

    return "\n".join(report)


def main():
    """主函数"""
    print("=" * 70)
    print("FineRanker has_answer 判断优化测试 (真实 LLM 版本)")
    print("=" * 70)

    # 加载测试用例
    print("\n[1/5] 加载测试用例...")
    test_cases = load_test_cases()
    print(f"  加载了 {len(test_cases)} 个测试问题")
    total_docs = sum(len(tc.documents) for tc in test_cases)
    print(f"  共 {total_docs} 个文档待测试")

    # 构建配置
    print("\n[2/5] 构建 Prompt 配置...")
    configs = build_prompt_configs()
    print(f"  生成了 {len(configs)} 种配置:")
    for c in configs:
        print(f"    - {c.name}: truncation={c.content_truncation}")

    # 初始化 LLM
    print("\n[3/5] 初始化 LLM...")
    llm = LLMClient()
    print("  LLM 初始化完成")

    # 运行测试
    print("\n[4/5] 运行测试...")
    all_results = {}
    elapsed_times = {}

    for config in configs:
        print(f"\n  测试配置: {config.name}...")
        start_time = time.time()

        data = run_single_config_test(test_cases, config, llm, verbose=True)
        all_results[config.name] = data

        elapsed = time.time() - start_time
        elapsed_times[config.name] = elapsed

        stats = analyze_results(data['results'])
        print(f"    -> 准确率: {stats['accuracy']:.2%}, F1: {stats['f1']:.2%}, 耗时: {elapsed:.1f}s")

    # 生成报告
    print("\n[5/5] 生成报告...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    report = generate_report(test_cases, all_results, elapsed_times)

    report_path = os.path.join(OUTPUT_DIR, "prompt_optimization_report.md")
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report)

    print(f"\n报告已保存到: {report_path}")

    # 保存详细结果
    detailed_path = os.path.join(OUTPUT_DIR, "prompt_optimization_details.json")
    with open(detailed_path, 'w', encoding='utf-8') as f:
        json.dump({
            'test_cases': [
                {
                    'question_id': tc.question_id,
                    'question': tc.question,
                    'expected_keywords': tc.expected_keywords,
                    'documents': [{'id': d['id'], 'content': d['content'][:100]} for d in tc.documents]
                }
                for tc in test_cases
            ],
            'config_results': {
                config_name: {
                    'stats': analyze_results(data['results']),
                    'elapsed_seconds': elapsed_times[config_name],
                    'details': data['details']
                }
                for config_name, data in all_results.items()
            }
        }, f, ensure_ascii=False, indent=2)

    print(f"详细结果已保存到: {detailed_path}")

    # 打印最终摘要
    print("\n" + "=" * 70)
    print("最终结果摘要")
    print("=" * 70)

    # 构建 config_stats
    config_stats = {}
    for config_name, data in all_results.items():
        config_stats[config_name] = analyze_results(data['results'])

    sorted_configs = sorted(config_stats.items(), key=lambda x: x[1]['f1'], reverse=True)
    for config_name, stats in sorted_configs:
        elapsed = elapsed_times.get(config_name, 0)
        print(f"\n{config_name}:")
        print(f"  准确率: {stats['accuracy']:.2%}")
        print(f"  精确率: {stats['precision']:.2%}")
        print(f"  召回率: {stats['recall']:.2%}")
        print(f"  F1: {stats['f1']:.2%}")
        print(f"  耗时: {elapsed:.1f}s")

    print(f"\n**推荐配置**: {sorted_configs[0][0]}")


if __name__ == "__main__":
    main()

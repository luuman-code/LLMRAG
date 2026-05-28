"""
精排模式 Prompt 优化对照测试
评估不同 prompt 设计对 has_answer 判断准确性的影响

Prompt 策略：
1. original: 原始详细版（包含多种判断标准）
2. simple: 简化版（只保留核心判断）
3. minimalist: 极简版（最少的指导）
4. direct: 直接问答版（让 LLM 直接判断问题能否被回答）
"""

import os
import sys
import re
import json
import time
from datetime import datetime
from typing import List, Dict, Any
from dataclasses import dataclass

# 清除代理
for k in ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY']:
    os.environ.pop(k, None)

sys.path.insert(0, r'C:\Users\LWB\Desktop\LLMRAG')

from models.llm import LLMClient


@dataclass
class FineRankResult:
    content: str
    metadata: dict
    relevance_score: float
    has_answer: str


class PromptCompareRanker:
    """不同 Prompt 策略的精排器"""

    def __init__(self, model: str = "qwen2.5:1.5b-instruct-q4_K_M"):
        self.llm = LLMClient()
        self.model = model

    def _extract_keywords(self, query: str) -> List[str]:
        """从查询中提取关键词"""
        stop_words = {'的', '是', '在', '有', '和', '与', '或', '了', '吗', '呢', '吧', '啊',
                      '什么', '怎么', '如何', '为什么', '默认', '多少', '哪些', '哪个', '怎样',
                      '是不是', '能不能'}
        words = re.findall(r'[\u4e00-\u9fff]+|[a-zA-Z_][a-zA-Z0-9_.]*|\d+', query)
        keywords = []
        for w in words:
            if w in stop_words:
                continue
            if re.search(r'[\u4e00-\u9fff]', w):
                if len(w) >= 2:
                    keywords.append(w)
            else:
                if len(w) >= 3:
                    keywords.append(w)
        return keywords[:5]

    def _analyze_keyword(self, query: str, doc_contents: List[dict]) -> Dict[int, Dict]:
        """Keyword 分析"""
        keywords = self._extract_keywords(query)
        result = {}
        for i, doc_info in enumerate(doc_contents):
            content = doc_info['content']
            matched_kws = [kw for kw in keywords if kw in content]
            match_count = len(matched_kws)
            result[i] = {
                'keywords': keywords,
                'matched_keywords': matched_kws,
                'match_count': match_count,
                'has_answer': match_count >= 1 if keywords else False
            }
        return result

    def _parse_response(self, response: str, doc_contents: List[dict]) -> Dict[int, bool]:
        """解析 LLM 响应"""
        result = {i: False for i in range(len(doc_contents))}
        pattern = r'文档(\d+)\s*:\s*([YN])'
        matches = re.findall(pattern, response)
        for match in matches:
            doc_num = int(match[0])
            has_answer = match[1] == 'Y'
            if 1 <= doc_num <= len(doc_contents):
                result[doc_num - 1] = has_answer
        return result

    # ========== 不同的 Prompt 策略 ==========

    def _build_prompt_original(self, query: str, doc_contents: List[dict]) -> str:
        """原始详细版 prompt"""
        docs_text = "\n".join([
            f"文档{i+1}: {d['content']}"
            for i, d in enumerate(doc_contents)
        ])
        return f"""问题：{query}

文档：
{docs_text}

请分析每个文档是否包含能够回答上述问题的答案内容。
判断标准：
- 包含具体的数值、名称、步骤、方法等直接答案信息 → Y
- 包含代码/配置中的定义、赋值、参数值等（如 CONFIG = value）→ Y
- 包含表格中的相关数据行 → Y
- 只有相关背景知识但没有直接答案 → N
- 文档内容与问题完全不相关 → N
- 不确定 → N

输出格式：
对于每个文档，输出一行：文档序号: Y 或 N
例如：
文档1: Y
文档2: N
文档3: N

只输出判断结果，不要其他内容。"""

    def _build_prompt_simple(self, query: str, doc_contents: List[dict]) -> str:
        """简化版 prompt"""
        docs_text = "\n".join([
            f"文档{i+1}: {d['content']}"
            for i, d in enumerate(doc_contents)
        ])
        return f"""问题：{query}

文档：
{docs_text}

判断：每个文档是否包含答案？
包含答案 → Y
不包含答案 → N

输出：
文档1: Y/N
文档2: Y/N
..."""

    def _build_prompt_minimalist(self, query: str, doc_contents: List[dict]) -> str:
        """极简版 prompt"""
        docs_text = "\n".join([
            f"文档{i+1}: {d['content']}"
            for i, d in enumerate(doc_contents)
        ])
        return f"""Q: {query}

Docs:
{docs_text}

答案在哪个文档？
Y/N format:
1:Y 2:N 3:Y"""

    def _build_prompt_direct(self, query: str, doc_contents: List[dict]) -> str:
        """直接问答版 prompt"""
        docs_text = "\n".join([
            f"文档{i+1}: {d['content']}"
            for i, d in enumerate(doc_contents)
        ])
        return f"""基于以下文档，能否回答问题「{query}」？

{docs_text}

对于每个文档，判断是否能回答问题。
- 能回答 → Y
- 不能回答 → N

输出格式：
文档1: Y
文档2: N"""

    def _build_prompt_binary(self, query: str, doc_contents: List[dict]) -> str:
        """二元判断版 prompt"""
        docs_text = "\n".join([
            f"[文档{i+1}] {d['content'][:150]}..."
            for i, d in enumerate(doc_contents)
        ])
        return f"""问题: {query}

{docs_text}

包含答案的文档编号（无则填0）："""

    def rank(self, query: str, documents: List[dict], prompt_type: str = "original") -> List[FineRankResult]:
        if not documents:
            return []

        doc_contents = []
        for i, doc in enumerate(documents):
            content = doc['content'][:600] if len(doc['content']) > 600 else doc['content']
            doc_contents.append({
                'index': i,
                'content': content,
                'original': doc
            })

        # 选择 prompt
        if prompt_type == "original":
            prompt = self._build_prompt_original(query, doc_contents)
        elif prompt_type == "simple":
            prompt = self._build_prompt_simple(query, doc_contents)
        elif prompt_type == "minimalist":
            prompt = self._build_prompt_minimalist(query, doc_contents)
        elif prompt_type == "direct":
            prompt = self._build_prompt_direct(query, doc_contents)
        elif prompt_type == "binary":
            prompt = self._build_prompt_binary(query, doc_contents)
        else:
            prompt = self._build_prompt_original(query, doc_contents)

        try:
            response = self.llm.generate(prompt, model=self.model)
        except Exception as e:
            print(f"    LLM failed: {e}")
            # 回退到 keyword
            keyword_results = self._analyze_keyword(query, doc_contents)
            result = {i: keyword_results[i]['has_answer'] for i in range(len(doc_contents))}
        else:
            result = self._parse_response(response, doc_contents)
            # 如果解析失败，回退到 keyword
            if not any(result.values()):
                keyword_results = self._analyze_keyword(query, doc_contents)
                result = {i: keyword_results[i]['has_answer'] for i in range(len(doc_contents))}

        # 排序：Y 在前
        ranking_order = sorted(
            doc_contents,
            key=lambda x: (0 if result.get(x['index'], False) else 1, x['index'])
        )

        results = []
        for doc_info in ranking_order:
            original = doc_info['original']
            has_answer = "Y" if result.get(doc_info['index'], False) else "N"
            results.append(FineRankResult(
                content=original['content'],
                metadata=original.get('metadata', {}),
                relevance_score=1.0 if has_answer == "Y" else 0.0,
                has_answer=has_answer
            ))
        return results


def main():
    # 加载测试数据集
    dataset_path = r"C:\Users\LWB\Desktop\LLMRAG\testRAG\datasets\LLMRAG项目介绍_test_set.json"
    with open(dataset_path, 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    questions = dataset['questions']

    # 加载测试数据
    test_data_path = r"C:\Users\LWB\Desktop\LLMRAG\testRAG\results\objective_scorer_test_20260522_110212.json"
    with open(test_data_path, 'r', encoding='utf-8') as f:
        test_data = json.load(f)

    # 构建检索结果映射
    retrieval_results = {}
    for item in test_data['test_results']:
        q_id = item['question_id']
        sources = item.get('sources', [])
        if sources:
            retrieval_results[q_id] = sources

    # 初始化精排器
    ranker = PromptCompareRanker()

    # 测试不同的 prompt 类型
    prompt_types = ['original', 'simple', 'minimalist', 'direct']

    # 存储结果
    results = {pt: [] for pt in prompt_types}
    results['keyword'] = []  # 添加 keyword 作为 baseline

    print("=" * 80)
    print("精排模式 Prompt 优化对照测试")
    print("=" * 80)
    print("\nPrompt 策略：")
    print("  1. original    - 原始详细版（包含多种判断标准）")
    print("  2. simple      - 简化版（只保留核心判断）")
    print("  3. minimalist  - 极简版（最少的指导）")
    print("  4. direct      - 直接问答版")
    print("  5. keyword     - 纯关键词匹配（baseline）")
    print("=" * 80)

    for q in questions:
        q_id = q['question_id']
        question = q['question']
        expected_content = q.get('expected_has_answer_content', [])

        print(f"\nQ{q_id}: {question[:50]}...")

        # 获取检索结果
        if q_id not in retrieval_results:
            print(f"  [SKIP] No retrieval results")
            continue

        documents = retrieval_results[q_id]
        if len(documents) < 3:
            print(f"  [SKIP] Not enough documents ({len(documents)})")
            continue

        # 计算 ground truth
        top3_docs = documents[:3]
        top3_content = " ".join([doc.get('content', '')[:300].lower() for doc in top3_docs])
        ground_truth_y = any(kw.lower() in top3_content for kw in expected_content)

        print(f"  Ground truth: {'Y' if ground_truth_y else 'N'}")

        # Keyword baseline
        kw_results = ranker.rank(question, documents, prompt_type="original")
        # 直接用 keyword 结果
        kw_top3 = [r.has_answer for r in kw_results[:3]]
        kw_y_count = kw_top3.count('Y')
        if ground_truth_y:
            kw_correct = kw_y_count >= 1
        else:
            kw_correct = kw_y_count == 0
        results['keyword'].append({
            'question_id': q_id,
            'expected': ground_truth_y,
            'has_answer_count': kw_y_count,
            'top3_has_answer': kw_top3,
            'is_correct': kw_correct
        })
        print(f"  keyword  : Y={kw_y_count} {'✓' if kw_correct else '✗'}")

        # 测试不同的 prompt 类型
        for pt in prompt_types:
            ranked_results = ranker.rank(question, documents, prompt_type=pt)
            top3_has_answer = [r.has_answer for r in ranked_results[:3]]
            y_count = top3_has_answer.count('Y')

            if ground_truth_y:
                is_correct = y_count >= 1
            else:
                is_correct = y_count == 0

            results[pt].append({
                'question_id': q_id,
                'expected': ground_truth_y,
                'has_answer_count': y_count,
                'top3_has_answer': top3_has_answer,
                'is_correct': is_correct
            })

            status = "✓" if is_correct else "✗"
            print(f"  {pt:10s}: Y={y_count} {status}")

        # 避免请求过快
        time.sleep(0.3)

    # 汇总结果
    print("\n" + "=" * 80)
    print("汇总结果")
    print("=" * 80)

    print(f"\n{'策略':<15} {'正确数':<10} {'错误数':<10} {'准确率':<12}")
    print("-" * 50)

    summary_data = []
    for pt in ['keyword'] + prompt_types:
        r = results[pt]
        correct = sum(1 for x in r if x['is_correct'])
        total = len(r)
        accuracy = correct / total if total > 0 else 0
        print(f"{pt:<15} {correct:<10} {total - correct:<10} {accuracy:<12.2%}")
        summary_data.append({
            'strategy': pt,
            'correct': correct,
            'wrong': total - correct,
            'accuracy': accuracy
        })

    # 详细对比表
    print("\n" + "=" * 80)
    print("详细对比")
    print("=" * 80)

    header = f"{'QID':<5} {'Ground':<8}"
    for pt in ['keyword'] + prompt_types:
        header += f" {pt[:6]:<10}"
    print(header)
    print("-" * 80)

    for i in range(len(questions)):
        q_id = questions[i]['question_id']
        ground = 'Y' if results['keyword'][i]['expected'] else 'N'
        row = f"{q_id:<5} {ground:<8}"
        for pt in ['keyword'] + prompt_types:
            y_count = results[pt][i]['has_answer_count']
            val = 'Y' if y_count > 0 else 'N'
            correct = '✓' if results[pt][i]['is_correct'] else '✗'
            row += f" {val}{correct:<9}"
        print(row)

    # 保存结果
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_path = rf"C:\Users\LWB\Desktop\LLMRAG\testRAG\results\prompt_compare_{timestamp}.json"

    output_data = {
        'metadata': {
            'test_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'dataset': dataset_path,
            'description': 'Prompt 优化对照测试'
        },
        'summary': summary_data,
        'results': results
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"\n结果已保存到: {output_path}")


if __name__ == "__main__":
    main()

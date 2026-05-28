"""
自适应 Prompt 混合模式测试
- Y 类（keyword 判断为 Y）：使用激进 prompt，降低 LLM 判断 Y 的门槛
- N 类（keyword 判断为 N）：使用保守 prompt，提高 LLM 判断 Y 的门槛

这种设计结合两者优势：
- 激进 prompt：让 LLM 更倾向于判断 Y，减少漏判
- 保守 prompt：让 LLM 更倾向于判断 N，减少误判
"""

import os
import sys
import re
import json
import time
from datetime import datetime
from typing import List, Dict, Any, Tuple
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


class AdaptivePromptRanker:
    """自适应 Prompt 混合模式精排器"""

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
        pattern = r'文档?(\d+)\s*[:：]\s*([YN])'
        matches = re.findall(pattern, response)
        for match in matches:
            doc_num = int(match[0])
            has_answer = match[1] == 'Y'
            if 1 <= doc_num <= len(doc_contents):
                result[doc_num - 1] = has_answer
        return result

    def _build_prompt_aggressive(self, query: str, doc_contents: List[dict], doc_indices: List[int], kw_results: Dict) -> str:
        """激进版 Prompt - 针对 keyword 判断为 Y 的文档

        特点：
        - 明确告诉 LLM 这个文档匹配了关键词，很可能是答案
        - 降低判断 Y 的门槛
        - 如果文档内容与问题相关，就判断 Y
        """
        docs_parts = []
        for idx in doc_indices:
            d = doc_contents[idx]
            kw_data = kw_results.get(idx, {})
            matched_kws = kw_data.get('matched_keywords', [])
            docs_parts.append(
                f"文档{idx+1}: {d['content'][:200]}...\n"
                f"  → 关键词 {matched_kws} 匹配"
            )

        docs_text = "\n".join(docs_parts)

        return f"""问题：{query}

{docs_text}

这些文档匹配了问题相关的关键词，很可能包含答案。

请判断每个文档是否包含能够回答问题的内容。
- 如果文档内容与问题相关，包含答案的关键信息 → Y
- 如果文档内容与问题不相关 → N

输出格式：
文档1: Y 或 N
文档2: Y 或 N
..."""

    def _build_prompt_conservative(self, query: str, doc_contents: List[dict], doc_indices: List[int], kw_results: Dict) -> str:
        """保守版 Prompt - 针对 keyword 判断为 N 的文档

        特点：
        - 明确告诉 LLM 这个文档没有匹配关键词，需要仔细判断
        - 提高判断 Y 的门槛
        - 只有当文档明确包含答案时才判断 Y
        """
        docs_parts = []
        for idx in doc_indices:
            d = doc_contents[idx]
            kw_data = kw_results.get(idx, {})
            matched_kws = kw_data.get('matched_keywords', [])
            docs_parts.append(
                f"文档{idx+1}: {d['content'][:200]}...\n"
                f"  → 关键词 {matched_kws if matched_kws else '无'} 未匹配"
            )

        docs_text = "\n".join(docs_parts)

        return f"""问题：{query}

{docs_text}

注意：这些文档没有匹配问题的关键词。
请仔细判断文档内容是否真正包含答案。

严格判断标准：
- 只有当文档明确包含具体答案（数值、名称、步骤等）时才 → Y
- 只有相关背景但无直接答案 → N
- 不确定 → N

输出格式：
文档1: Y 或 N
文档2: Y 或 N
..."""

    def _build_prompt_neutral(self, query: str, doc_contents: List[dict]) -> str:
        """中性版 Prompt - 用于对比测试"""
        docs_text = "\n".join([
            f"文档{i+1}: {d['content'][:200]}..."
            for i, d in enumerate(doc_contents)
        ])
        return f"""问题：{query}

{docs_text}

判断每个文档是否包含答案。
包含答案 → Y
不包含答案 → N

输出格式：
文档1: Y
文档2: N"""

    def rank_adaptive(self, query: str, documents: List[dict]) -> List[FineRankResult]:
        """自适应 Prompt 混合模式"""
        if not documents:
            return []

        # 准备文档
        doc_contents = []
        for i, doc in enumerate(documents):
            content = doc['content'][:600] if len(doc['content']) > 600 else doc['content']
            doc_contents.append({
                'index': i,
                'content': content,
                'original': doc
            })

        # Step 1: Keyword 分析
        kw_results = self._analyze_keyword(query, doc_contents)

        # 分离 Y 类和 N 类文档
        y_indices = [i for i in range(len(doc_contents)) if kw_results.get(i, {}).get('has_answer', False)]
        n_indices = [i for i in range(len(doc_contents)) if not kw_results.get(i, {}).get('has_answer', False)]

        # Step 2: Y 类文档用激进 prompt
        llm_results = {}
        if y_indices:
            prompt = self._build_prompt_aggressive(query, doc_contents, y_indices, kw_results)
            try:
                response = self.llm.generate(prompt, model=self.model)
                partial_results = self._parse_response(response, doc_contents)
                for idx in y_indices:
                    llm_results[idx] = partial_results.get(idx, False)
            except Exception as e:
                print(f"    Aggressive prompt failed: {e}")
                for idx in y_indices:
                    llm_results[idx] = kw_results[idx]['has_answer']

        # Step 3: N 类文档用保守 prompt
        if n_indices:
            prompt = self._build_prompt_conservative(query, doc_contents, n_indices, kw_results)
            try:
                response = self.llm.generate(prompt, model=self.model)
                partial_results = self._parse_response(response, doc_contents)
                for idx in n_indices:
                    llm_results[idx] = partial_results.get(idx, False)
            except Exception as e:
                print(f"    Conservative prompt failed: {e}")
                for idx in n_indices:
                    llm_results[idx] = kw_results[idx]['has_answer']

        # Step 4: 共识策略 - Y 类需要两者都 Y，N 类直接用 LLM
        final_results = {}
        for i in range(len(doc_contents)):
            kw_has_answer = kw_results.get(i, {}).get('has_answer', False)
            llm_has_answer = llm_results.get(i, False)

            if kw_has_answer:
                # Y 类：共识策略
                final_results[i] = kw_has_answer and llm_has_answer
            else:
                # N 类：使用 LLM 判断
                final_results[i] = llm_has_answer

        # 排序
        ranking_order = sorted(
            doc_contents,
            key=lambda x: (0 if final_results.get(x['index'], False) else 1, x['index'])
        )

        return self._build_results(ranking_order, final_results)

    def rank_consensus(self, query: str, documents: List[dict]) -> List[FineRankResult]:
        """原始共识策略（统一 prompt）"""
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

        kw_results = self._analyze_keyword(query, doc_contents)

        prompt = self._build_prompt_neutral(query, doc_contents)

        try:
            response = self.llm.generate(prompt, model=self.model)
            llm_results = self._parse_response(response, doc_contents)
        except Exception as e:
            print(f"    LLM failed: {e}")
            llm_results = {i: False for i in range(len(doc_contents))}

        # 共识策略
        final_results = {}
        for i in range(len(doc_contents)):
            kw_has_answer = kw_results.get(i, {}).get('has_answer', False)
            llm_has_answer = llm_results.get(i, False)
            final_results[i] = kw_has_answer and llm_has_answer

        ranking_order = sorted(
            doc_contents,
            key=lambda x: (0 if final_results.get(x['index'], False) else 1, x['index'])
        )

        return self._build_results(ranking_order, final_results)

    def rank_keyword_only(self, query: str, documents: List[dict]) -> List[FineRankResult]:
        """纯 Keyword 模式"""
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

        kw_results = self._analyze_keyword(query, doc_contents)

        ranking_order = sorted(
            doc_contents,
            key=lambda x: (0 if kw_results.get(x['index'], {}).get('has_answer', False) else 1, x['index'])
        )

        return self._build_results_from_kw(ranking_order, kw_results)

    def _build_results(self, ranking_order: List[dict], results: Dict[int, bool]) -> List[FineRankResult]:
        result_list = []
        for doc_info in ranking_order:
            original = doc_info['original']
            has_answer = "Y" if results.get(doc_info['index'], False) else "N"
            result_list.append(FineRankResult(
                content=original['content'],
                metadata=original.get('metadata', {}),
                relevance_score=1.0 if has_answer == "Y" else 0.0,
                has_answer=has_answer
            ))
        return result_list

    def _build_results_from_kw(self, ranking_order: List[dict], kw_results: Dict) -> List[FineRankResult]:
        result_list = []
        for doc_info in ranking_order:
            original = doc_info['original']
            has_answer = "Y" if kw_results.get(doc_info['index'], {}).get('has_answer', False) else "N"
            result_list.append(FineRankResult(
                content=original['content'],
                metadata=original.get('metadata', {}),
                relevance_score=1.0 if has_answer == "Y" else 0.0,
                has_answer=has_answer
            ))
        return result_list


def main():
    dataset_path = r"C:\Users\LWB\Desktop\LLMRAG\testRAG\datasets\LLMRAG项目介绍_test_set.json"
    with open(dataset_path, 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    questions = dataset['questions']

    test_data_path = r"C:\Users\LWB\Desktop\LLMRAG\testRAG\results\objective_scorer_test_20260522_110212.json"
    with open(test_data_path, 'r', encoding='utf-8') as f:
        test_data = json.load(f)

    retrieval_results = {}
    for item in test_data['test_results']:
        q_id = item['question_id']
        sources = item.get('sources', [])
        if sources:
            retrieval_results[q_id] = sources

    ranker = AdaptivePromptRanker()

    modes = ['keyword', 'consensus', 'adaptive']

    results = {mode: [] for mode in modes}

    print("=" * 80)
    print("自适应 Prompt 混合模式测试")
    print("=" * 80)
    print("\n模式设计：")
    print("  1. keyword   - 纯关键词匹配")
    print("  2. consensus - 原始共识策略（统一 prompt）")
    print("  3. adaptive  - 自适应 Prompt（Y类激进，N类保守）")
    print("=" * 80)

    for q in questions:
        q_id = q['question_id']
        question = q['question']
        expected_content = q.get('expected_has_answer_content', [])

        print(f"\nQ{q_id}: {question[:50]}...")

        if q_id not in retrieval_results:
            print(f"  [SKIP] No retrieval results")
            continue

        documents = retrieval_results[q_id]
        if len(documents) < 3:
            print(f"  [SKIP] Not enough documents ({len(documents)})")
            continue

        top3_docs = documents[:3]
        top3_content = " ".join([doc.get('content', '')[:300].lower() for doc in top3_docs])
        ground_truth_y = any(kw.lower() in top3_content for kw in expected_content)

        print(f"  Ground truth: {'Y' if ground_truth_y else 'N'}")

        for mode in modes:
            if mode == 'keyword':
                ranked = ranker.rank_keyword_only(question, documents)
            elif mode == 'consensus':
                ranked = ranker.rank_consensus(question, documents)
            else:
                ranked = ranker.rank_adaptive(question, documents)

            top3 = [r.has_answer for r in ranked[:3]]
            y_count = top3.count('Y')

            if ground_truth_y:
                is_correct = y_count >= 1
            else:
                is_correct = y_count == 0

            results[mode].append({
                'question_id': q_id,
                'expected': ground_truth_y,
                'has_answer_count': y_count,
                'top3_has_answer': top3,
                'is_correct': is_correct
            })

            status = "✓" if is_correct else "✗"
            print(f"  {mode:10s}: Y={y_count} {status}")

        time.sleep(0.3)

    # 汇总结果
    print("\n" + "=" * 80)
    print("汇总结果")
    print("=" * 80)

    print(f"\n{'模式':<15} {'正确数':<10} {'错误数':<10} {'准确率':<12}")
    print("-" * 50)

    summary_data = []
    for mode in modes:
        r = results[mode]
        correct = sum(1 for x in r if x['is_correct'])
        total = len(r)
        accuracy = correct / total if total > 0 else 0
        print(f"{mode:<15} {correct:<10} {total - correct:<10} {accuracy:<12.2%}")
        summary_data.append({
            'mode': mode,
            'correct': correct,
            'wrong': total - correct,
            'accuracy': accuracy
        })

    # 详细对比
    print("\n" + "=" * 80)
    print("详细对比")
    print("=" * 80)

    header = f"{'QID':<5} {'Ground':<8}"
    for mode in modes:
        header += f" {mode[:8]:<10}"
    print(header)
    print("-" * 80)

    for i in range(len(questions)):
        q_id = questions[i]['question_id']
        ground = 'Y' if results['keyword'][i]['expected'] else 'N'
        row = f"{q_id:<5} {ground:<8}"
        for mode in modes:
            y_count = results[mode][i]['has_answer_count']
            val = 'Y' if y_count > 0 else 'N'
            correct = '✓' if results[mode][i]['is_correct'] else '✗'
            row += f" {val}{correct:<9}"
        print(row)

    # 保存结果
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_path = rf"C:\Users\LWB\Desktop\LLMRAG\testRAG\results\adaptive_prompt_{timestamp}.json"

    output_data = {
        'metadata': {
            'test_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'dataset': dataset_path,
            'description': '自适应 Prompt 混合模式测试'
        },
        'summary': summary_data,
        'results': results
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"\n结果已保存到: {output_path}")


if __name__ == "__main__":
    main()

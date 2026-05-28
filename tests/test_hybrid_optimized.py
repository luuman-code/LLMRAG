"""
Hybrid 混合模式优化测试
目标：减少假阳性（FP）和假阴性（FN）

优化策略：
1. 假阳性优化：对于 keyword 匹配的情况，要求更严格的 LLM 验证
   - 如果 keyword 匹配但 LLM 判断为 N，相信 LLM
2. 假阴性优化：对于 keyword 不匹配的情况，降低 LLM 判断 Y 的门槛
   - 如果 keyword 不匹配但 LLM 判断为 Y，考虑接受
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


class HybridOptimizedRanker:
    """优化版 Hybrid 混合模式精排器"""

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

    def _build_prompt(self, query: str, doc_contents: List[dict]) -> str:
        """构建简洁 prompt"""
        docs_text = "\n".join([
            f"文档{i+1}: {d['content']}"
            for i, d in enumerate(doc_contents)
        ])
        return f"""问题：{query}

文档：
{docs_text}

判断每个文档是否包含答案。
包含答案 → Y
不包含答案 → N

输出格式：
文档1: Y
文档2: N"""

    def rank_hybrid_original(self, query: str, documents: List[dict]) -> List[FineRankResult]:
        """原始 hybrid - 共识策略"""
        if not documents:
            return []

        doc_contents = self._prepare_documents(documents)
        kw_results = self._analyze_keyword(query, doc_contents)

        prompt = self._build_prompt(query, doc_contents)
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

        return self._build_results(doc_contents, final_results)

    def rank_hybrid_optimized_v1(self, query: str, documents: List[dict]) -> List[FineRankResult]:
        """优化版 v1 - 反向共识策略

        策略：
        - keyword 匹配 AND LLM 判断 Y → Y（共识）
        - keyword 不匹配 BUT LLM 判断 Y → 考虑 Y（补救漏判）
        - keyword 匹配 BUT LLM 判断 N → N（LLM 修正）
        - keyword 不匹配 AND LLM 判断 N → N
        """
        if not documents:
            return []

        doc_contents = self._prepare_documents(documents)
        kw_results = self._analyze_keyword(query, doc_contents)

        prompt = self._build_prompt(query, doc_contents)
        try:
            response = self.llm.generate(prompt, model=self.model)
            llm_results = self._parse_response(response, doc_contents)
        except Exception as e:
            print(f"    LLM failed: {e}")
            llm_results = {i: False for i in range(len(doc_contents))}

        # 反向共识策略
        final_results = {}
        for i in range(len(doc_contents)):
            kw_has_answer = kw_results.get(i, {}).get('has_answer', False)
            llm_has_answer = llm_results.get(i, False)

            if kw_has_answer and llm_has_answer:
                # 共识 → Y
                final_results[i] = True
            elif not kw_has_answer and llm_has_answer:
                # 反向共识（补救漏判）→ Y
                final_results[i] = True
            elif kw_has_answer and not llm_has_answer:
                # LLM 修正 → N
                final_results[i] = False
            else:
                # 两者都 N → N
                final_results[i] = False

        return self._build_results(doc_contents, final_results)

    def rank_hybrid_optimized_v2(self, query: str, documents: List[dict]) -> List[FineRankResult]:
        """优化版 v2 - 双阈值策略

        策略：
        - keyword 匹配 >= 2 个词 → 更倾向于 Y（降低 LLM 门槛）
        - keyword 匹配 = 1 个词 → 标准共识策略
        - keyword 匹配 = 0 个词 → 更倾向于 N（提高 LLM 门槛）
        """
        if not documents:
            return []

        doc_contents = self._prepare_documents(documents)
        kw_results = self._analyze_keyword(query, doc_contents)

        prompt = self._build_prompt(query, doc_contents)
        try:
            response = self.llm.generate(prompt, model=self.model)
            llm_results = self._parse_response(response, doc_contents)
        except Exception as e:
            print(f"    LLM failed: {e}")
            llm_results = {i: False for i in range(len(doc_contents))}

        # 双阈值策略
        final_results = {}
        for i in range(len(doc_contents)):
            kw_has_answer = kw_results.get(i, {}).get('has_answer', False)
            llm_has_answer = llm_results.get(i, False)
            match_count = kw_results.get(i, {}).get('match_count', 0)

            if match_count >= 2:
                # 高匹配：更倾向于 Y
                final_results[i] = kw_has_answer or llm_has_answer
            elif match_count == 1:
                # 中等匹配：标准共识
                final_results[i] = kw_has_answer and llm_has_answer
            else:
                # 无匹配：更倾向于 N
                final_results[i] = kw_has_answer and llm_has_answer

        return self._build_results(doc_contents, final_results)

    def rank_hybrid_optimized_v3(self, query: str, documents: List[dict]) -> List[FineRankResult]:
        """优化版 v3 - 宽松共识 + 补救

        策略：
        - 共识（kw AND llm） → Y
        - keyword 强匹配（>=2）但 llm 判断 N → 仍然 Y（信任 keyword）
        - keyword 弱匹配（=1）但 llm 判断 Y → Y（LLM 增强）
        """
        if not documents:
            return []

        doc_contents = self._prepare_documents(documents)
        kw_results = self._analyze_keyword(query, doc_contents)

        prompt = self._build_prompt(query, doc_contents)
        try:
            response = self.llm.generate(prompt, model=self.model)
            llm_results = self._parse_response(response, doc_contents)
        except Exception as e:
            print(f"    LLM failed: {e}")
            llm_results = {i: False for i in range(len(doc_contents))}

        final_results = {}
        for i in range(len(doc_contents)):
            kw_has_answer = kw_results.get(i, {}).get('has_answer', False)
            llm_has_answer = llm_results.get(i, False)
            match_count = kw_results.get(i, {}).get('match_count', 0)

            if kw_has_answer and llm_has_answer:
                # 标准共识 → Y
                final_results[i] = True
            elif match_count >= 2 and llm_has_answer:
                # 强匹配 + LLM Y → Y
                final_results[i] = True
            elif match_count >= 2 and not llm_has_answer:
                # 强匹配但 LLM N → 仍然 Y（信任 keyword）
                final_results[i] = True
            elif match_count == 1 and llm_has_answer:
                # 弱匹配但 LLM Y → Y（LLM 增强）
                final_results[i] = True
            else:
                final_results[i] = False

        return self._build_results(doc_contents, final_results)

    def _prepare_documents(self, documents: List[dict]) -> List[dict]:
        doc_contents = []
        for i, doc in enumerate(documents):
            content = doc['content'][:600] if len(doc['content']) > 600 else doc['content']
            doc_contents.append({
                'index': i,
                'content': content,
                'original': doc
            })
        return doc_contents

    def _build_results(self, doc_contents: List[dict], results: Dict[int, bool]) -> List[FineRankResult]:
        # 排序：Y 在前
        ranking_order = sorted(
            doc_contents,
            key=lambda x: (0 if results.get(x['index'], False) else 1, x['index'])
        )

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

    ranker = HybridOptimizedRanker()

    # 模式列表
    modes = ['original', 'v1_reverse', 'v2_dual_threshold', 'v3_loose']

    results = {mode: [] for mode in modes}

    print("=" * 80)
    print("Hybrid 混合模式优化测试")
    print("=" * 80)
    print("\n模式：")
    print("  1. original       - 原始共识策略（AND）")
    print("  2. v1_reverse    - 反向共识（kw不匹配但llm判断Y也接受）")
    print("  3. v2_dual_threshold - 双阈值（高匹配更宽松，低匹配更严格）")
    print("  4. v3_loose      - 宽松共识（强匹配时信任keyword）")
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
            if mode == 'original':
                ranked = ranker.rank_hybrid_original(question, documents)
            elif mode == 'v1_reverse':
                ranked = ranker.rank_hybrid_optimized_v1(question, documents)
            elif mode == 'v2_dual_threshold':
                ranked = ranker.rank_hybrid_optimized_v2(question, documents)
            else:
                ranked = ranker.rank_hybrid_optimized_v3(question, documents)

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
            print(f"  {mode:18s}: Y={y_count} {status}")

        time.sleep(0.3)

    # 汇总结果
    print("\n" + "=" * 80)
    print("汇总结果")
    print("=" * 80)

    print(f"\n{'模式':<20} {'正确数':<10} {'错误数':<10} {'准确率':<12}")
    print("-" * 55)

    summary_data = []
    for mode in modes:
        r = results[mode]
        correct = sum(1 for x in r if x['is_correct'])
        total = len(r)
        accuracy = correct / total if total > 0 else 0
        print(f"{mode:<20} {correct:<10} {total - correct:<10} {accuracy:<12.2%}")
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
        ground = 'Y' if results['original'][i]['expected'] else 'N'
        row = f"{q_id:<5} {ground:<8}"
        for mode in modes:
            y_count = results[mode][i]['has_answer_count']
            val = 'Y' if y_count > 0 else 'N'
            correct = '✓' if results[mode][i]['is_correct'] else '✗'
            row += f" {val}{correct:<9}"
        print(row)

    # 保存结果
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_path = rf"C:\Users\LWB\Desktop\LLMRAG\testRAG\results\hybrid_optimized_{timestamp}.json"

    output_data = {
        'metadata': {
            'test_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'dataset': dataset_path,
            'description': 'Hybrid 混合模式优化测试'
        },
        'summary': summary_data,
        'results': results
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"\n结果已保存到: {output_path}")


if __name__ == "__main__":
    main()

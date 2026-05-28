"""
精排模式 Hybrid + 最优 Prompt 组合测试
验证 hybrid 共识策略 + minimalist prompt 的组合效果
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


class HybridBestPromptRanker:
    """混合模式 + 最优 Prompt 精排器"""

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

    def _build_prompt_minimalist(self, query: str, doc_contents: List[dict]) -> str:
        """极简版 prompt - 最优版本"""
        docs_text = "\n".join([
            f"{i+1}: {d['content'][:200]}"
            for i, d in enumerate(doc_contents)
        ])
        return f"""Q: {query}
Docs: {docs_text}
Ans: Y/N?"""

    def rank_keyword_only(self, query: str, documents: List[dict]) -> List[FineRankResult]:
        """纯 Keyword 模式"""
        doc_contents = self._prepare_documents(documents)
        keyword_results = self._analyze_keyword(query, doc_contents)

        ranking_order = sorted(
            doc_contents,
            key=lambda x: (0 if keyword_results.get(x['index'], {}).get('has_answer', False) else 1, x['index'])
        )

        return self._build_results(ranking_order, keyword_results)

    def rank_semantic_minimalist(self, query: str, documents: List[dict]) -> List[FineRankResult]:
        """Semantic 模式 + Minimalist Prompt"""
        doc_contents = self._prepare_documents(documents)

        prompt = self._build_prompt_minimalist(query, doc_contents)

        try:
            response = self.llm.generate(prompt, model=self.model)
            result = self._parse_response(response, doc_contents)
        except Exception as e:
            print(f"    LLM failed: {e}")
            keyword_results = self._analyze_keyword(query, doc_contents)
            result = {i: keyword_results[i]['has_answer'] for i in range(len(doc_contents))}

        ranking_order = sorted(
            doc_contents,
            key=lambda x: (0 if result.get(x['index'], False) else 1, x['index'])
        )

        return self._build_results_from_bool(ranking_order, result)

    def rank_hybrid_consensus(self, query: str, documents: List[dict]) -> List[FineRankResult]:
        """混合模式 - 共识策略 + Minimalist Prompt"""
        doc_contents = self._prepare_documents(documents)

        # Step 1: Keyword 分析
        keyword_results = self._analyze_keyword(query, doc_contents)

        # Step 2: LLM 语义判断（使用 minimalist prompt）
        prompt = self._build_prompt_minimalist(query, doc_contents)

        try:
            response = self.llm.generate(prompt, model=self.model)
            llm_results = self._parse_response(response, doc_contents)
        except Exception as e:
            print(f"    LLM failed: {e}")
            llm_results = {i: False for i in range(len(doc_contents))}

        # Step 3: 共识策略 - 只有两者都 Y 才 Y
        final_results = {}
        for i in range(len(doc_contents)):
            kw_has_answer = keyword_results.get(i, {}).get('has_answer', False)
            llm_has_answer = llm_results.get(i, False)
            final_results[i] = kw_has_answer and llm_has_answer

        ranking_order = sorted(
            doc_contents,
            key=lambda x: (0 if final_results.get(x['index'], False) else 1, x['index'])
        )

        return self._build_results_from_bool(ranking_order, final_results)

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

    def _build_results(self, ranking_order: List[dict], keyword_results: Dict) -> List[FineRankResult]:
        results = []
        for doc_info in ranking_order:
            original = doc_info['original']
            has_answer = "Y" if keyword_results.get(doc_info['index'], {}).get('has_answer', False) else "N"
            results.append(FineRankResult(
                content=original['content'],
                metadata=original.get('metadata', {}),
                relevance_score=1.0 if has_answer == "Y" else 0.0,
                has_answer=has_answer
            ))
        return results

    def _build_results_from_bool(self, ranking_order: List[dict], results: Dict[int, bool]) -> List[FineRankResult]:
        results_list = []
        for doc_info in ranking_order:
            original = doc_info['original']
            has_answer = "Y" if results.get(doc_info['index'], False) else "N"
            results_list.append(FineRankResult(
                content=original['content'],
                metadata=original.get('metadata', {}),
                relevance_score=1.0 if has_answer == "Y" else 0.0,
                has_answer=has_answer
            ))
        return results_list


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
    ranker = HybridBestPromptRanker()

    # 模式列表
    modes = ['keyword', 'semantic_minimalist', 'hybrid_consensus']

    # 存储结果
    results = {mode: [] for mode in modes}

    print("=" * 80)
    print("Hybrid + 最优 Prompt 组合测试")
    print("=" * 80)
    print("\n模式：")
    print("  1. keyword            - 纯关键词匹配")
    print("  2. semantic_minimalist - Semantic + Minimalist Prompt")
    print("  3. hybrid_consensus   - Hybrid共识 + Minimalist Prompt")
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

        # 计算 ground truth
        top3_docs = documents[:3]
        top3_content = " ".join([doc.get('content', '')[:300].lower() for doc in top3_docs])
        ground_truth_y = any(kw.lower() in top3_content for kw in expected_content)

        print(f"  Ground truth: {'Y' if ground_truth_y else 'N'}")

        # 测试各模式
        for mode in modes:
            if mode == 'keyword':
                ranked = ranker.rank_keyword_only(question, documents)
            elif mode == 'semantic_minimalist':
                ranked = ranker.rank_semantic_minimalist(question, documents)
            else:
                ranked = ranker.rank_hybrid_consensus(question, documents)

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
            print(f"  {mode:20s}: Y={y_count} {status}")

        time.sleep(0.3)

    # 汇总结果
    print("\n" + "=" * 80)
    print("汇总结果")
    print("=" * 80)

    print(f"\n{'模式':<25} {'正确数':<10} {'错误数':<10} {'准确率':<12}")
    print("-" * 60)

    summary_data = []
    for mode in modes:
        r = results[mode]
        correct = sum(1 for x in r if x['is_correct'])
        total = len(r)
        accuracy = correct / total if total > 0 else 0
        print(f"{mode:<25} {correct:<10} {total - correct:<10} {accuracy:<12.2%}")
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
    output_path = rf"C:\Users\LWB\Desktop\LLMRAG\testRAG\results\hybrid_best_prompt_{timestamp}.json"

    output_data = {
        'metadata': {
            'test_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'dataset': dataset_path,
            'description': 'Hybrid + 最优 Prompt 组合测试'
        },
        'summary': summary_data,
        'results': results
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"\n结果已保存到: {output_path}")


if __name__ == "__main__":
    main()

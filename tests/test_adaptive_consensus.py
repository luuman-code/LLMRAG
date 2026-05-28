"""
自适应共识策略测试
根据 keyword 匹配度采用不同策略

策略设计：
- 高匹配度 (>=2) + keyword Y → 宽松 prompt
- 低匹配度 (<2) + keyword Y → 严格共识
- 高匹配度 (>=2) + keyword N → 严格共识
- 低匹配度 (<2) + keyword N → 宽松 prompt

宽松 prompt：让 LLM 更倾向于判断 Y
严格 prompt：让 LLM 更倾向于判断 N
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


class AdaptiveConsensusRanker:
    """自适应共识策略精排器"""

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
                'has_answer': match_count >= 1 if keywords else False,
                'high_match': match_count >= 2  # 高匹配度：>=2 个关键词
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

    def _build_prompt_loose(self, query: str, doc_contents: List[dict], doc_indices: List[int]) -> str:
        """宽松 prompt - 让 LLM 更倾向于判断 Y"""
        docs_parts = []
        for idx in doc_indices:
            d = doc_contents[idx]
            docs_parts.append(f"文档{idx+1}: {d['content'][:200]}...")

        docs_text = "\n".join(docs_parts)

        return f"""问题：{query}

{docs_text}

这些文档可能包含答案，请仔细判断。
如果文档内容与问题相关，很可能有答案 → Y
只有完全不相关才 → N

输出：
文档1: Y/N"""

    def _build_prompt_strict(self, query: str, doc_contents: List[dict], doc_indices: List[dict]) -> str:
        """严格 prompt - 让 LLM 更倾向于判断 N"""
        docs_parts = []
        for idx in doc_indices:
            d = doc_contents[idx]
            docs_parts.append(f"文档{idx+1}: {d['content'][:200]}...")

        docs_text = "\n".join(docs_parts)

        return f"""问题：{query}

{docs_text}

请严格判断每个文档是否包含能够直接回答问题的答案。
- 只有包含具体的数值、名称、步骤等直接答案时才 → Y
- 只有相关背景知识但没有直接答案 → N
- 不确定时 → N

输出：
文档1: Y/N"""

    def _build_prompt_neutral(self, query: str, doc_contents: List[dict]) -> str:
        """中性 prompt"""
        docs_text = "\n".join([
            f"文档{i+1}: {d['content']}"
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

    def rank_adaptive_consensus(self, query: str, documents: List[dict]) -> List[FineRankResult]:
        """自适应共识策略"""
        if not documents:
            return []

        doc_contents = self._prepare_documents(documents)
        kw_results = self._analyze_keyword(query, doc_contents)

        # 分类文档
        high_match_y = []  # 高匹配 + keyword Y
        high_match_n = []  # 高匹配 + keyword N
        low_match_y = []   # 低匹配 + keyword Y
        low_match_n = []   # 低匹配 + keyword N

        for i in range(len(doc_contents)):
            kw_data = kw_results[i]
            if kw_data['high_match']:
                if kw_data['has_answer']:
                    high_match_y.append(i)
                else:
                    high_match_n.append(i)
            else:
                if kw_data['has_answer']:
                    low_match_y.append(i)
                else:
                    low_match_n.append(i)

        llm_results = {}

        # 场景1: 高匹配 + keyword Y → 宽松 prompt
        if high_match_y:
            prompt = self._build_prompt_loose(query, doc_contents, high_match_y)
            try:
                response = self.llm.generate(prompt, model=self.model)
                partial = self._parse_response(response, doc_contents)
                for idx in high_match_y:
                    llm_results[idx] = partial.get(idx, True)  # 宽松：默认 True
            except:
                for idx in high_match_y:
                    llm_results[idx] = True

        # 场景2: 低匹配 + keyword Y → 严格共识
        if low_match_y:
            prompt = self._build_prompt_strict(query, doc_contents, low_match_y)
            try:
                response = self.llm.generate(prompt, model=self.model)
                partial = self._parse_response(response, doc_contents)
                for idx in low_match_y:
                    llm_results[idx] = partial.get(idx, False)  # 严格：默认 False
            except:
                for idx in low_match_y:
                    llm_results[idx] = False

        # 场景3: 高匹配 + keyword N → 严格共识
        if high_match_n:
            prompt = self._build_prompt_strict(query, doc_contents, high_match_n)
            try:
                response = self.llm.generate(prompt, model=self.model)
                partial = self._parse_response(response, doc_contents)
                for idx in high_match_n:
                    llm_results[idx] = partial.get(idx, False)  # 严格：默认 False
            except:
                for idx in high_match_n:
                    llm_results[idx] = False

        # 场景4: 低匹配 + keyword N → 宽松 prompt
        if low_match_n:
            prompt = self._build_prompt_loose(query, doc_contents, low_match_n)
            try:
                response = self.llm.generate(prompt, model=self.model)
                partial = self._parse_response(response, doc_contents)
                for idx in low_match_n:
                    llm_results[idx] = partial.get(idx, False)  # 默认 False
            except:
                for idx in low_match_n:
                    llm_results[idx] = False

        # 最终判断
        final_results = {}
        for i in range(len(doc_contents)):
            kw_data = kw_results[i]
            kw_has_answer = kw_data['has_answer']
            high_match = kw_data['high_match']
            llm_has_answer = llm_results.get(i, False)

            if high_match and kw_has_answer:
                # 场景1: 高匹配 + Y → 宽松（LLM 为主）
                final_results[i] = llm_has_answer
            elif not high_match and kw_has_answer:
                # 场景2: 低匹配 + Y → 严格共识
                final_results[i] = kw_has_answer and llm_has_answer
            elif high_match and not kw_has_answer:
                # 场景3: 高匹配 + N → 严格共识
                final_results[i] = kw_has_answer and llm_has_answer
            else:
                # 场景4: 低匹配 + N → 宽松
                final_results[i] = llm_has_answer

        return self._build_results(doc_contents, final_results)

    def rank_original_consensus(self, query: str, documents: List[dict]) -> List[FineRankResult]:
        """原始共识策略（对照组）"""
        if not documents:
            return []

        doc_contents = self._prepare_documents(documents)
        kw_results = self._analyze_keyword(query, doc_contents)

        prompt = self._build_prompt_neutral(query, doc_contents)
        try:
            response = self.llm.generate(prompt, model=self.model)
            llm_results = self._parse_response(response, doc_contents)
        except:
            llm_results = {i: False for i in range(len(doc_contents))}

        # 共识策略
        final_results = {}
        for i in range(len(doc_contents)):
            kw_has_answer = kw_results[i]['has_answer']
            llm_has_answer = llm_results.get(i, False)
            final_results[i] = kw_has_answer and llm_has_answer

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

    test_data_path = r"C:\Users\LWB\Desktop\LLMRAG\testRAG\results\test_results_20260522_101449.json"
    with open(test_data_path, 'r', encoding='utf-8') as f:
        test_data = json.load(f)

    retrieval_results = {}
    for item in test_data['test_results']:
        q_id = item['question_id']
        sources = item.get('sources', [])
        if sources:
            retrieval_results[q_id] = sources

    ranker = AdaptiveConsensusRanker()

    modes = ['original_consensus', 'adaptive_consensus']

    results = {mode: [] for mode in modes}

    print("=" * 80)
    print("自适应共识策略测试")
    print("=" * 80)
    print("\n策略说明：")
    print("  高匹配度: >= 2 个关键词匹配")
    print("  低匹配度: < 2 个关键词匹配")
    print()
    print("  场景1: 高匹配 + keyword Y → 宽松 prompt")
    print("  场景2: 低匹配 + keyword Y → 严格共识")
    print("  场景3: 高匹配 + keyword N → 严格共识")
    print("  场景4: 低匹配 + keyword N → 宽松 prompt")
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
            if mode == 'original_consensus':
                ranked = ranker.rank_original_consensus(question, documents)
            else:
                ranked = ranker.rank_adaptive_consensus(question, documents)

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
        header += f" {mode[:10]:<12}"
    print(header)
    print("-" * 80)

    for i in range(len(questions)):
        q_id = questions[i]['question_id']
        ground = 'Y' if results['original_consensus'][i]['expected'] else 'N'
        row = f"{q_id:<5} {ground:<8}"
        for mode in modes:
            y_count = results[mode][i]['has_answer_count']
            val = 'Y' if y_count > 0 else 'N'
            correct = '✓' if results[mode][i]['is_correct'] else '✗'
            row += f" {val}{correct:<11}"
        print(row)

    # 保存结果
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_path = rf"C:\Users\LWB\Desktop\LLMRAG\testRAG\results\adaptive_consensus_{timestamp}.json"

    output_data = {
        'metadata': {
            'test_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'dataset': dataset_path,
            'description': '自适应共识策略测试'
        },
        'summary': summary_data,
        'results': results
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"\n结果已保存到: {output_path}")


if __name__ == "__main__":
    main()

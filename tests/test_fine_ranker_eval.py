"""
精排模式评估测试
评估 keyword、semantic、hybrid 三种模式的 has_answer 判断准确性

Ground Truth: 每个问题的 expected_has_answer_content 是否出现在 top-3 文档中
"""

import os
import sys

# 清除代理
for k in ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY']:
    os.environ.pop(k, None)

sys.path.insert(0, r'C:\Users\LWB\Desktop\LLMRAG')

from dataclasses import dataclass
from typing import List, Dict, Any, Tuple
from models.llm import LLMClient


@dataclass
class FineRankResult:
    content: str
    metadata: dict
    relevance_score: float
    has_answer: str


class HybridFineRanker:
    """混合模式精排器"""

    def __init__(self):
        self.llm = LLMClient()
        self.keyword_threshold = 1

    def rank(self, query: str, documents: List[dict], mode: str = "hybrid") -> List[FineRankResult]:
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

        if mode == "keyword":
            return self._rank_keyword(query, doc_contents)
        elif mode == "semantic":
            return self._rank_semantic(query, doc_contents)
        elif mode == "hybrid":
            return self._rank_hybrid(query, doc_contents)
        else:
            raise ValueError(f"Unknown mode: {mode}")

    def _rank_keyword(self, query: str, doc_contents: List[dict]) -> List[FineRankResult]:
        import re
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
        keywords = keywords[:5]

        result = {}
        for i, doc_info in enumerate(doc_contents):
            content = doc_info['content']
            match_count = sum(1 for kw in keywords if kw in content)
            result[i] = match_count >= self.keyword_threshold if keywords else False

        # 简单排序：keyword 匹配的在前面
        ranking_order = sorted(doc_contents, key=lambda x: 0 if result.get(x['index'], False) else 1)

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

    def _rank_semantic(self, query: str, doc_contents: List[dict]) -> List[FineRankResult]:
        docs_text = "\n".join([f"文档{i+1}: {d['content']}" for i, d in enumerate(doc_contents)])

        prompt = f"""问题：{query}

文档：
{docs_text}

请分析每个文档是否包含能够回答上述问题的答案内容。
判断标准：
- 包含具体的数值、名称、步骤、方法等直接答案信息 → Y
- 包含代码/配置中的定义、赋值、参数值等（如 CONFIG = value）→ Y
- 只有相关背景知识但没有直接答案 → N
- 文档内容与问题完全不相关 → N
- 不确定 → N

输出格式：
对于每个文档，输出一行：文档序号: Y 或 N
例如：
文档1: Y
文档2: N"""

        try:
            response = self.llm.generate(prompt, model="qwen2.5:1.5b-instruct-q4_K_M")
        except Exception as e:
            print(f"    LLM failed: {e}")
            return self._rank_keyword(query, doc_contents)

        # 解析响应
        result = {}
        for i in range(len(doc_contents)):
            result[i] = False

        import re
        pattern = r'文档(\d+)\s*:\s*([YN])'
        matches = re.findall(pattern, response)
        for match in matches:
            doc_num = int(match[0])
            has_answer = match[1] == 'Y'
            if 1 <= doc_num <= len(doc_contents):
                result[doc_num - 1] = has_answer

        # 排序：Y 在前
        ranking_order = sorted(doc_contents, key=lambda x: 0 if result.get(x['index'], False) else 1)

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

    def _rank_hybrid(self, query: str, doc_contents: List[dict]) -> List[FineRankResult]:
        """
        混合模式：keyword 粗筛 + semantic 精筛
        1. 用 keyword 筛选出候选文档（命中 >= 1 个关键词）
        2. 如果 keyword 筛选出 2-5 个文档，用 semantic 对这些文档进行判断
        3. 如果 keyword 筛选出 > 5 个文档，用 semantic 对所有文档进行判断
        4. 如果 keyword 筛选出 < 2 个文档，用 semantic 对所有文档进行判断
        """
        import re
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
        keywords = keywords[:5]

        # Step 1: Keyword 粗筛
        keyword_result = {}
        for i, doc_info in enumerate(doc_contents):
            content = doc_info['content']
            matched_kws = [kw for kw in keywords if kw in content]
            match_count = len(matched_kws)
            keyword_result[i] = {
                'matched_kws': matched_kws,
                'has_answer': match_count >= self.keyword_threshold if keywords else False
            }

        keyword_positive = {idx for idx, data in keyword_result.items() if data['has_answer']}

        # Step 2: 根据 keyword 筛选结果数量决定策略
        if len(keyword_positive) < 2 or len(keyword_positive) > 5:
            # 筛选结果过少或过多，退化为纯 semantic
            return self._rank_semantic(query, doc_contents)

        # Step 3: Semantic 只对 keyword 筛选出的文档进行判断
        candidate_indices = list(keyword_positive)
        candidate_docs = [doc_contents[i] for i in candidate_indices]

        docs_text = "\n".join([f"文档{i+1}: {d['content']}" for i, d in enumerate(candidate_docs)])

        prompt = f"""问题：{query}

文档：
{docs_text}

请分析每个文档是否包含能够回答上述问题的答案内容。
判断标准：
- 包含具体的数值、名称、步骤、方法等直接答案信息 → Y
- 包含代码/配置中的定义、赋值、参数值等（如 CONFIG = value）→ Y
- 只有相关背景知识但没有直接答案 → N
- 文档内容与问题完全不相关 → N
- 不确定 → N

输出格式：
对于每个文档，输出一行：文档序号: Y 或 N"""

        try:
            response = self.llm.generate(prompt, model="qwen2.5:1.5b-instruct-q4_K_M")
        except Exception:
            return self._rank_keyword(query, doc_contents)

        # Step 4: 解析响应
        import re
        pattern = r'文档(\d+)\s*:\s*([YN])'
        matches = re.findall(pattern, response)

        semantic_result = {}
        for i in range(len(candidate_docs)):
            semantic_result[candidate_indices[i]] = False

        for match in matches:
            doc_num = int(match[0])
            has_answer = match[1] == 'Y'
            if 1 <= doc_num <= len(candidate_docs):
                semantic_result[candidate_indices[doc_num - 1]] = has_answer

        # Step 5: 合并结果
        final_result = {}
        for i in range(len(doc_contents)):
            if i in semantic_result:
                # 在 semantic_result 中的文档，使用 semantic 判断
                final_result[i] = semantic_result[i]
            else:
                # 不在 semantic_result 中的文档（LLM 没有对此文档做判断），使用 keyword 原始判断
                final_result[i] = keyword_result.get(i, {}).get('has_answer', False)

        # 排序：Y 在前
        ranking_order = sorted(doc_contents, key=lambda x: 0 if final_result.get(x['index'], False) else 1)
        ranking_order = sorted(doc_contents, key=lambda x: 0 if final_result.get(x['index'], False) else 1)

        results = []
        for doc_info in ranking_order:
            original = doc_info['original']
            has_answer = "Y" if final_result.get(doc_info['index'], False) else "N"
            results.append(FineRankResult(
                content=original['content'],
                metadata=original.get('metadata', {}),
                relevance_score=1.0 if has_answer == "Y" else 0.0,
                has_answer=has_answer
            ))
        return results


def compute_ground_truth(documents: List[dict], expected_content: List[str]) -> List[bool]:
    """计算 ground truth: top-3 文档是否包含 expected_content 中的关键信息"""
    top3_content = " ".join([doc['content'].lower() for doc in documents[:3]])
    return [kw.lower() in top3_content for kw in expected_content]


def main():
    import json
    from datetime import datetime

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
        elif 'metrics' in item and 'pipeline_trace' in item['metrics']:
            pt = item['metrics']['pipeline_trace']
            if 'candidates' in pt:
                retrieval_results[q_id] = pt['candidates']

    # 初始化精排器
    ranker = HybridFineRanker()

    modes = ['keyword', 'semantic', 'hybrid']

    # 存储结果
    results = {mode: [] for mode in modes}

    print("=" * 80)
    print("精排模式评估测试")
    print("=" * 80)

    for q in questions:
        q_id = q['question_id']
        question = q['question']
        expected_content = q.get('expected_has_answer_content', [])

        print(f"\nQ{q_id}: {question[:50]}...")
        print(f"  Expected content: {expected_content[:2]}...")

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

        # 对每种模式进行评估
        for mode in modes:
            ranked_results = ranker.rank(question, documents, mode=mode)

            # 获取 top-3 的 has_answer
            top3_has_answer = [r.has_answer for r in ranked_results[:3]]
            mode_y_count = top3_has_answer.count('Y')

            # 判断是否正确
            # 正确的条件：
            # 1. ground_truth_y=True 时，mode 应该判断至少一个 Y
            # 2. ground_truth_y=False 时，mode 应该判断全部 N
            if ground_truth_y:
                is_correct = mode_y_count >= 1
            else:
                is_correct = mode_y_count == 0

            results[mode].append({
                'question_id': q_id,
                'expected': ground_truth_y,
                'has_answer_count': mode_y_count,
                'top3_has_answer': top3_has_answer,
                'is_correct': is_correct
            })

            status = "✓" if is_correct else "✗"
            print(f"  {mode:10s}: Y={mode_y_count} {status}")

    # 汇总结果
    print("\n" + "=" * 80)
    print("汇总结果")
    print("=" * 80)

    print(f"\n{'模式':<12} {'正确数':<8} {'错误数':<8} {'准确率':<10} {'预期Y数量':<10} {'实际Y数量':<10}")
    print("-" * 60)

    for mode in modes:
        r = results[mode]
        correct = sum(1 for x in r if x['is_correct'])
        total = len(r)
        expected_y = sum(1 for x in r if x['expected'])
        actual_y = sum(1 for x in r if x['has_answer_count'] > 0)
        accuracy = correct / total if total > 0 else 0

        print(f"{mode:<12} {correct:<8} {total - correct:<8} {accuracy:<10.2%} {expected_y:<10} {actual_y:<10}")

    # 详细对比
    print("\n" + "=" * 80)
    print("详细对比")
    print("=" * 80)

    print(f"\n{'QID':<5} {'Ground':<8} {'Keyword':<12} {'Semantic':<12} {'Hybrid':<12}")
    print("-" * 50)

    for i in range(len(questions)):
        q_id = questions[i]['question_id']
        ground = 'Y' if results['keyword'][i]['expected'] else 'N'
        kw = 'Y' if results['keyword'][i]['has_answer_count'] > 0 else 'N'
        sem = 'Y' if results['semantic'][i]['has_answer_count'] > 0 else 'N'
        hyb = 'Y' if results['hybrid'][i]['has_answer_count'] > 0 else 'N'

        kw_ok = "✓" if (ground == kw) else "✗"
        sem_ok = "✓" if (ground == sem) else "✗"
        hyb_ok = "✓" if (ground == hyb) else "✗"

        print(f"{q_id:<5} {ground:<8} {kw}{kw_ok:<11} {sem}{sem_ok:<11} {hyb}{hyb_ok:<11}")

    # 保存结果
    output_path = rf"C:\Users\LWB\Desktop\LLMRAG\testRAG\results\fine_ranker_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump({
            'metadata': {
                'test_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                'dataset': dataset_path
            },
            'results': results
        }, f, ensure_ascii=False, indent=2)

    print(f"\n结果已保存到: {output_path}")


if __name__ == "__main__":
    main()

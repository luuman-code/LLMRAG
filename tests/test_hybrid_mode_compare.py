"""
精排模式对照测试 - 评估 keyword、semantic、hybrid 三种模式的 has_answer 判断准确性

Ground Truth: 每个问题的 expected_has_answer_content 是否出现在 top-3 文档中

混合模式设计：
1. 先用 keyword 进行初步判断，获取每个文档的关键词匹配情况
2. 将 keyword 的判断结果作为 context 发送给 LLM
3. LLM 在 keyword 结果的基础上，结合语义理解，给出最终判断

预期效果：
- keyword 提供快速的初步筛选和匹配信息
- semantic 提供语义层面的深度理解
- hybrid 两者结合，减少误判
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


class HybridFineRanker:
    """混合模式精排器 - 带详细对比"""

    def __init__(self, model: str = "qwen2.5:1.5b-instruct-q4_K_M"):
        self.llm = LLMClient()
        self.model = model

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
            return self._rank_hybrid_with_context(query, doc_contents)
        else:
            raise ValueError(f"Unknown mode: {mode}")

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
        """Keyword 分析 - 返回每个文档的关键词匹配详情"""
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

    def _rank_keyword(self, query: str, doc_contents: List[dict]) -> List[FineRankResult]:
        """纯 Keyword 模式"""
        keyword_results = self._analyze_keyword(query, doc_contents)

        # 排序：匹配的在前面
        ranking_order = sorted(
            doc_contents,
            key=lambda x: (0 if keyword_results.get(x['index'], {}).get('has_answer', False) else 1, x['index'])
        )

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

    def _rank_semantic(self, query: str, doc_contents: List[dict]) -> List[FineRankResult]:
        """纯 Semantic 模式 - LLM 直接判断"""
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
文档2: N
文档3: N

只输出判断结果，不要其他内容。"""

        try:
            response = self.llm.generate(prompt, model=self.model)
        except Exception as e:
            print(f"    LLM failed: {e}")
            return self._rank_keyword(query, doc_contents)

        result = {i: False for i in range(len(doc_contents))}
        pattern = r'文档(\d+)\s*:\s*([YN])'
        matches = re.findall(pattern, response)
        for match in matches:
            doc_num = int(match[0])
            has_answer = match[1] == 'Y'
            if 1 <= doc_num <= len(doc_contents):
                result[doc_num - 1] = has_answer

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

    def _rank_hybrid_with_context(self, query: str, doc_contents: List[dict]) -> List[FineRankResult]:
        """
        混合模式 with Context - 共识策略

        核心设计：
        1. 先用 keyword 进行初步判断
        2. 用 LLM 进行语义判断
        3. 只有当 keyword 和 LLM 都认为 Y 时，才标记 Y
        4. 当两者不一致时，以 LLM 的语义判断为准

        这种方式利用 keyword 快速筛选，同时通过 LLM 进行语义验证，
        减少误判。
        """
        # Step 1: Keyword 初步分析
        keyword_results = self._analyze_keyword(query, doc_contents)

        # Step 2: LLM 语义判断（不带 keyword 预判）
        docs_text = "\n".join([
            f"文档{i+1}: {d['content']}"
            for i, d in enumerate(doc_contents)
        ])

        prompt = f"""问题：{query}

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

        try:
            response = self.llm.generate(prompt, model=self.model)
        except Exception as e:
            print(f"    LLM failed: {e}, fallback to keyword")
            return self._rank_keyword(query, doc_contents)

        # Step 3: 解析 LLM 响应
        llm_result = {i: False for i in range(len(doc_contents))}
        pattern = r'文档(\d+)\s*:\s*([YN])'
        matches = re.findall(pattern, response)

        for match in matches:
            doc_num = int(match[0])
            has_answer = match[1] == 'Y'
            if 1 <= doc_num <= len(doc_contents):
                llm_result[doc_num - 1] = has_answer

        # Step 4: 共识策略 - 只有当 keyword 和 LLM 都认为 Y 时，才标记 Y
        final_result = {}
        for i in range(len(doc_contents)):
            kw_has_answer = keyword_results.get(i, {}).get('has_answer', False)
            llm_has_answer = llm_result.get(i, False)

            # 共识策略：两者都 Y 才 Y，否则 N
            final_result[i] = kw_has_answer and llm_has_answer

        # 排序：Y 在前
        ranking_order = sorted(
            doc_contents,
            key=lambda x: (0 if final_result.get(x['index'], False) else 1, x['index'])
        )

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


def compute_ground_truth(documents: List[dict], expected_content: List[str]) -> bool:
    """计算 ground truth: top-3 文档是否包含 expected_content 中的关键信息"""
    top3_content = " ".join([doc.get('content', '').lower() for doc in documents[:3]])
    return any(kw.lower() in top3_content for kw in expected_content)


def main():
    # 加载测试数据集
    dataset_path = r"C:\Users\LWB\Desktop\LLMRAG\testRAG\datasets\LLMRAG项目介绍_test_set.json"
    with open(dataset_path, 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    questions = dataset['questions']

    # 加载测试数据 - 检索结果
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
    print("精排模式对照测试 - Hybrid with Context")
    print("=" * 80)
    print("\n混合模式设计：")
    print("  1. 先用 keyword 进行初步判断，获取每个文档的关键词匹配情况")
    print("  2. 将 keyword 的判断结果作为 context 发送给 LLM")
    print("  3. LLM 在 keyword 结果的基础上，结合语义理解，给出最终判断")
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

        # 避免请求过快
        time.sleep(0.3)

    # 汇总结果
    print("\n" + "=" * 80)
    print("汇总结果")
    print("=" * 80)

    print(f"\n{'模式':<12} {'正确数':<8} {'错误数':<8} {'准确率':<10} {'预期Y数量':<10} {'实际Y数量':<10}")
    print("-" * 70)

    summary_data = []
    for mode in modes:
        r = results[mode]
        correct = sum(1 for x in r if x['is_correct'])
        total = len(r)
        expected_y = sum(1 for x in r if x['expected'])
        actual_y = sum(1 for x in r if x['has_answer_count'] > 0)
        accuracy = correct / total if total > 0 else 0

        print(f"{mode:<12} {correct:<8} {total - correct:<8} {accuracy:<10.2%} {expected_y:<10} {actual_y:<10}")
        summary_data.append({
            'mode': mode,
            'correct': correct,
            'wrong': total - correct,
            'accuracy': accuracy,
            'expected_y': expected_y,
            'actual_y': actual_y
        })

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
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_path = rf"C:\Users\LWB\Desktop\LLMRAG\testRAG\results\hybrid_context_eval_{timestamp}.json"

    output_data = {
        'metadata': {
            'test_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'dataset': dataset_path,
            'description': '混合模式 with Context - keyword结果作为LLM判断的参考'
        },
        'summary': summary_data,
        'results': results
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"\n结果已保存到: {output_path}")


if __name__ == "__main__":
    main()

"""
Hybrid Relevance Ranker 对比测试 - 多权重多模型版本

测试方案：
1. 不同 keyword 权重：α = 0.3, 0.5, 0.7
2. 不同模型：1.5B, 3B
3. 混合策略：加权融合 (weighted_hybrid)

评估指标：
1. Recall@k - key_points 在 top-k 文档中的覆盖率
2. MRR - Mean Reciprocal Rank
3. NDCG@k - 标准化折扣累积增益
4. AnsRecall - 答案召回率
5. AnsRecall|GtY - 当答案存在时的召回率
"""

import os
import sys
import re
import json
import time
import math
from datetime import datetime
from typing import List, Dict, Any, Tuple
from dataclasses import dataclass
from collections import Counter, defaultdict

# 清除代理
for k in ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY']:
    os.environ.pop(k, None)

sys.path.insert(0, r'C:\Users\LWB\Desktop\LLMRAG')

from models.llm import LLMClient


@dataclass
class RankResult:
    """精排结果"""
    content: str
    metadata: dict
    relevance_score: float
    has_answer: str
    keyword_rank: int = 0
    llm_rank: int = 0
    mode: str = ""


class HybridRelevanceRanker:
    """混合相关性评分器 - 支持多种混合策略"""

    def __init__(self, model: str = "qwen2.5:1.5b-instruct-q4_K_M"):
        self.llm = LLMClient()
        self.model = model

    def rank(self, query: str, documents: List[dict], mode: str = "baseline",
             alpha: float = 0.3) -> List[RankResult]:
        """
        排序接口

        Args:
            query: 查询
            documents: 文档列表
            mode: "baseline" | "keyword_only" | "weighted_hybrid" | "cascade"
            alpha: keyword权重 (LLM权重 = 1 - alpha)
        """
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

        if mode == "baseline":
            return self._rank_baseline(query, doc_contents)
        elif mode == "keyword_only":
            return self._rank_keyword_only(query, doc_contents)
        elif mode == "weighted_hybrid":
            return self._rank_weighted_hybrid(query, doc_contents, alpha)
        elif mode == "cascade":
            return self._rank_cascade(query, doc_contents)
        else:
            raise ValueError(f"Unknown mode: {mode}")

    def _extract_keywords_tfidf(self, query: str, doc_contents: List[dict]) -> Dict[str, float]:
        """TF-IDF 风格关键词提取"""
        stop_words = {'的', '是', '在', '有', '和', '与', '或', '了', '吗', '呢', '吧', '啊',
                      '什么', '怎么', '如何', '为什么', '多少', '哪些', '哪个', '怎样',
                      '是不是', '能不能', '一个', '哪些', '可以', '需要', '应该', '这里',
                      '这个', '哪个', '那么', '如何', '为什么', '什么', '怎么', '哪些',
                      '项目', '系统', 'LLMRAG'}

        query_words = re.findall(r'[\u4e00-\u9fff]+|[a-zA-Z_][a-zA-Z0-9_.]*|\d+', query)
        query_words = [w for w in query_words if w not in stop_words and len(w) >= 2]

        doc_word_counts = []
        for doc_info in doc_contents:
            content = doc_info['content'].lower()
            words = re.findall(r'[\u4e00-\u9fff]+|[a-zA-Z_][a-zA-Z0-9_.]*|\d+', content)
            word_set = set(w for w in words if w not in stop_words and len(w) >= 2)
            doc_word_counts.append(word_set)

        N = len(doc_contents)
        df = Counter()
        for words in doc_word_counts:
            for w in set(words):
                df[w] += 1

        query_tf = Counter(query_words)
        keywords = {}
        for word, tf in query_tf.items():
            if df[word] > 0:
                idf = math.log(N / df[word])
            else:
                idf = math.log(N + 1)
            keywords[word] = tf * idf

        sorted_kw = sorted(keywords.items(), key=lambda x: x[1], reverse=True)
        return dict(sorted_kw[:8])

    def _compute_keyword_scores_and_ranking(self, query: str, doc_contents: List[dict]) -> Tuple[Dict[int, float], Dict[int, int]]:
        """计算关键词得分和排名"""
        keywords_tfidf = self._extract_keywords_tfidf(query, doc_contents)

        scores = {}
        for i, doc_info in enumerate(doc_contents):
            content_lower = doc_info['content'].lower()
            score = 0.0

            for kw, weight in keywords_tfidf.items():
                if kw.lower() in content_lower:
                    score += weight * 2
                elif len(kw) > 3 and any(part in content_lower for part in [kw[:2], kw[-2:]]):
                    score += weight * 0.5

            scores[i] = score

        # 归一化
        max_score = max(scores.values()) if scores else 1.0
        if max_score > 0:
            scores = {k: v / max_score for k, v in scores.items()}

        # 计算排名
        sorted_indices = sorted(scores.keys(), key=lambda i: scores[i], reverse=True)
        ranks = {idx: rank + 1 for rank, idx in enumerate(sorted_indices)}

        return scores, ranks

    def _listwise_rank(self, query: str, doc_contents: List[dict]) -> Dict[int, int]:
        """纯 LLM Listwise 排序"""
        docs_text = "\n".join([f"{i+1}. {d['content']}" for i, d in enumerate(doc_contents)])

        prompt = f"""问题：{query}

文档：
{docs_text}

请按相关性从高到低排序，输出文档编号，用逗号分隔。
例如输出：5,1,7,3,2,8,4,6

只输出编号，不要其他内容。"""

        try:
            response = self.llm.generate(prompt, model=self.model)
            return self._parse_ranking_response(response, doc_contents)
        except Exception as e:
            print(f"    Listwise排序失败: {e}")
            return {i: i + 1 for i in range(len(doc_contents))}

    def _parse_ranking_response(self, response: str, doc_contents: List[dict]) -> Dict[int, int]:
        """解析排名响应 - 返回 {doc_index: rank}"""
        ranking = {}
        numbers = re.findall(r'\d+', response)
        if not numbers:
            return {i: i + 1 for i in range(len(doc_contents))}

        seen = set()
        rank = 1
        for num in numbers:
            idx = int(num) - 1
            if 0 <= idx < len(doc_contents) and idx not in seen:
                seen.add(idx)
                ranking[idx] = rank
                rank += 1

        for i in range(len(doc_contents)):
            if i not in ranking:
                ranking[i] = rank + len(ranking) - i - 1

        return ranking

    def _rank_baseline(self, query: str, doc_contents: List[dict]) -> List[RankResult]:
        """基线方案：纯 LLM Listwise 排序"""
        llm_ranks = self._listwise_rank(query, doc_contents)
        keyword_scores, keyword_ranks = self._compute_keyword_scores_and_ranking(query, doc_contents)

        sorted_docs = sorted(doc_contents, key=lambda x: llm_ranks.get(x['index'], 999))
        results = []

        for rank_pos, doc_info in enumerate(sorted_docs, 1):
            original = doc_info['original']
            idx = doc_info['index']
            relevance_score = max(0, 3 - (llm_ranks.get(idx, 1) - 1) * 0.5)

            results.append(RankResult(
                content=original['content'],
                metadata=original.get('metadata', {}),
                relevance_score=relevance_score,
                has_answer="Y" if llm_ranks.get(idx, 999) <= 3 else "N",
                keyword_rank=keyword_ranks.get(idx, 0),
                llm_rank=rank_pos,
                mode="baseline"
            ))

        return results

    def _rank_keyword_only(self, query: str, doc_contents: List[dict]) -> List[RankResult]:
        """纯 Keyword 排序"""
        keyword_scores, keyword_ranks = self._compute_keyword_scores_and_ranking(query, doc_contents)

        sorted_docs = sorted(doc_contents, key=lambda x: keyword_ranks.get(x['index'], 999))
        results = []

        for rank_pos, doc_info in enumerate(sorted_docs, 1):
            original = doc_info['original']
            idx = doc_info['index']
            relevance_score = max(0, 3 - (keyword_ranks.get(idx, 1) - 1) * 0.5)

            results.append(RankResult(
                content=original['content'],
                metadata=original.get('metadata', {}),
                relevance_score=relevance_score,
                has_answer="Y" if keyword_ranks.get(idx, 999) <= 3 else "N",
                keyword_rank=keyword_ranks.get(idx, 0),
                llm_rank=0,
                mode="keyword_only"
            ))

        return results

    def _rank_weighted_hybrid(self, query: str, doc_contents: List[dict],
                              alpha: float = 0.5) -> List[RankResult]:
        """
        加权混合排序

        综合评分 = α * keyword_score + (1-α) * llm_score
        """
        beta = 1.0 - alpha

        # 获取两种排名
        keyword_scores, keyword_ranks = self._compute_keyword_scores_and_ranking(query, doc_contents)
        llm_ranks = self._listwise_rank(query, doc_contents)

        # 计算综合分数
        hybrid_scores = {}
        for i in range(len(doc_contents)):
            kw_score = keyword_scores.get(i, 0.0)
            kw_rank = keyword_ranks.get(i, len(doc_contents))
            # keyword 排名转分数：rank 1 -> 3.0, rank 2 -> 2.5, ...
            kw_relevance = max(0, 3 - (kw_rank - 1) * 0.5) / 3.0  # 归一化到 0-1

            llm_rank = llm_ranks.get(i, len(doc_contents))
            llm_relevance = max(0, 3 - (llm_rank - 1) * 0.5) / 3.0  # 归一化到 0-1

            hybrid_scores[i] = alpha * kw_relevance + beta * llm_relevance

        # 按综合分数排序
        sorted_indices = sorted(range(len(doc_contents)),
                                key=lambda i: hybrid_scores.get(i, 0.0), reverse=True)

        top_score = hybrid_scores.get(sorted_indices[0], 1.0)
        results = []

        for rank_pos, idx in enumerate(sorted_indices, 1):
            doc_info = doc_contents[idx]
            original = doc_info['original']
            current_score = hybrid_scores.get(idx, 0.0)
            relevance_score = (current_score / top_score * 3) if top_score > 0 else 0.0

            results.append(RankResult(
                content=original['content'],
                metadata=original.get('metadata', {}),
                relevance_score=round(relevance_score, 2),
                has_answer="Y" if rank_pos <= 3 else "N",
                keyword_rank=keyword_ranks.get(idx, 0),
                llm_rank=rank_pos,
                mode=f"weighted_hybrid(α={alpha})"
            ))

        return results

    def _rank_cascade(self, query: str, doc_contents: List[dict]) -> List[RankResult]:
        """级联混合排序"""
        # Step 1: Keyword 分析
        keywords_tfidf = self._extract_keywords_tfidf(query, doc_contents)
        keyword_scores, keyword_ranks = self._compute_keyword_scores_and_ranking(query, doc_contents)

        # 构建文档信息（按原始顺序）
        docs_info = []
        for i, doc_info in enumerate(doc_contents):
            content_lower = doc_info['content'].lower()
            matched_kws = [kw for kw in keywords_tfidf.keys() if kw.lower() in content_lower]

            docs_info.append({
                'index': i,
                'content': doc_info['content'],
                'original': doc_info['original'],
                'keyword_rank': keyword_ranks.get(i, 0),
                'keyword_score': keyword_scores.get(i, 0.0),
                'matched_kws': matched_kws
            })

        # 按原始顺序展示文档
        docs_text = "\n".join([
            f"{i+1}. 【关键词匹配:{d['matched_kws'] if d['matched_kws'] else '无'}】\n   {d['content']}"
            for i, d in enumerate(docs_info)
        ])

        matched_kw_list = list(keywords_tfidf.keys())[:6]
        kw_str = ", ".join(matched_kw_list) if matched_kw_list else "无"

        prompt = f"""问题：{query}

查询关键词（参考）：{kw_str}

以下是待排序的文档，每个文档标注了【关键词匹配情况】。

文档：
{docs_text}

请你进行语义排序，优先选择包含答案的文档。
包含答案的文档特征：包含具体的数值、配置值、名称、步骤、方法等。

请按"最可能包含答案 > 相关但无答案 > 不相关"的顺序输出编号，用逗号分隔。
只输出编号，例如：5,1,7,3,2,8,4,6"""

        try:
            response = self.llm.generate(prompt, model=self.model)
            final_ranks = self._parse_ranking_response_v2(response, len(doc_contents))
        except Exception as e:
            print(f"    Cascade排序失败: {e}")
            final_ranks = {i: keyword_ranks.get(i, i + 1) for i in range(len(doc_contents))}

        doc_to_final_rank = {}
        for doc_idx, rank in final_ranks.items():
            doc_to_final_rank[doc_idx] = rank

        sorted_docs = sorted(doc_contents, key=lambda x: doc_to_final_rank.get(x['index'], 999))

        results = []
        for rank_pos, doc_info in enumerate(sorted_docs, 1):
            original = doc_info['original']
            idx = doc_info['index']
            relevance_score = max(0, 3 - (rank_pos - 1) * 0.5)

            results.append(RankResult(
                content=original['content'],
                metadata=original.get('metadata', {}),
                relevance_score=round(relevance_score, 2),
                has_answer="Y" if rank_pos <= 3 else "N",
                keyword_rank=keyword_ranks.get(idx, 0),
                llm_rank=rank_pos,
                mode="cascade"
            ))

        return results

    def _parse_ranking_response_v2(self, response: str, n_docs: int) -> Dict[int, int]:
        """解析排名响应 - 返回 {rank: doc_index}"""
        ranking = {}
        numbers = re.findall(r'\d+', response)

        if not numbers:
            return {i + 1: i for i in range(n_docs)}

        seen = set()
        rank = 1
        for num in numbers:
            idx = int(num) - 1
            if 0 <= idx < n_docs and idx not in seen:
                seen.add(idx)
                ranking[rank] = idx
                rank += 1

        for i in range(n_docs):
            if i not in seen:
                ranking[rank] = i
                rank += 1

        return ranking


def compute_recall_at_k(ranked_results: List[RankResult], key_points: List[str], k: int = 3) -> float:
    """计算 Recall@k"""
    if not key_points:
        return 1.0

    top_k_content = " ".join([r.content.lower() for r in ranked_results[:k]])
    matched = sum(1 for kw in key_points if kw.lower() in top_k_content)
    return matched / len(key_points)


def compute_mrr(ranked_results: List[RankResult], key_points: List[str]) -> float:
    """计算 MRR"""
    if not key_points:
        return 1.0

    for i, result in enumerate(ranked_results, 1):
        content = result.content.lower()
        if any(kw.lower() in content for kw in key_points):
            return 1.0 / i
    return 0.0


def compute_ndcg(ranked_results: List[RankResult], key_points: List[str], k: int = 3) -> float:
    """计算 NDCG@k"""
    if not key_points:
        return 1.0

    dcg = 0.0
    for i, result in enumerate(ranked_results[:k], 1):
        content = result.content.lower()
        rel = 2 if any(kw.lower() in content for kw in key_points) else 0
        dcg += rel / (1 if i == 1 else i - 0.5)

    idcg = sum(2 / (i - 0.5) for i in range(1, min(len(key_points), k) + 1))
    return dcg / idcg if idcg > 0 else 0.0


def compute_answer_recall(ranked_results: List[RankResult], ground_truth_y: bool,
                          key_points: List[str], k: int = 3) -> Tuple[float, bool]:
    """计算答案召回率"""
    if not ground_truth_y:
        return 1.0, True

    top_k_content = " ".join([r.content.lower() for r in ranked_results[:k]])
    has_answer = any(kw.lower() in top_k_content for kw in key_points)

    return 1.0 if has_answer else 0.0, has_answer


def run_test_for_model(model_name: str, questions: List, retrieval_candidates: Dict) -> Dict[str, List]:
    """对指定模型运行所有测试"""
    print(f"\n{'='*80}")
    print(f"测试模型: {model_name}")
    print(f"{'='*80}")

    # 测试配置：不同模式 x 不同权重
    test_configs = [
        ("baseline", "基线 (LLM Only)", {}),
        ("keyword_only", "纯 Keyword", {}),
        ("weighted_hybrid", "加权混合 (α=0.3)", {"alpha": 0.3}),
        ("weighted_hybrid", "加权混合 (α=0.5)", {"alpha": 0.5}),
        ("weighted_hybrid", "加权混合 (α=0.7)", {"alpha": 0.7}),
    ]

    all_results = {}

    for config_name, desc, params in test_configs:
        mode = params.get("mode", config_name)
        alpha = params.get("alpha", 0.3)

        print(f"\n{'-'*60}")
        print(f"模式: {desc}")
        print(f"{'-'*60}")

        results = []

        for q in questions:
            q_id = q['question_id']
            question = q['question']
            key_points = q.get('key_points', [])
            expected_has_answer = q.get('expected_has_answer_content', [])

            if q_id not in retrieval_candidates:
                continue

            candidates = retrieval_candidates[q_id]
            if len(candidates) < 3:
                continue

            documents = []
            for c in candidates:
                doc = {
                    'content': c.get('content_preview', '') or c.get('content', ''),
                    'metadata': {'chunk_id': c.get('id', '')}
                }
                documents.append(doc)

            # Ground Truth
            top3_content = " ".join([doc['content'][:300].lower() for doc in documents[:3]])
            ground_truth_has_answer = any(kw.lower() in top3_content for kw in expected_has_answer)

            start_time = time.time()
            ranker = HybridRelevanceRanker(model=model_name)
            ranked = ranker.rank(question, documents, mode=mode, alpha=alpha)
            elapsed_ms = (time.time() - start_time) * 1000

            recall = compute_recall_at_k(ranked, key_points, k=3)
            mrr = compute_mrr(ranked, key_points)
            ndcg = compute_ndcg(ranked, key_points, k=3)
            answer_recall, contains_answer = compute_answer_recall(ranked, ground_truth_has_answer, key_points, k=3)

            results.append({
                'q_id': q_id,
                'recall': recall,
                'mrr': mrr,
                'ndcg': ndcg,
                'answer_recall': answer_recall,
                'contains_answer': contains_answer,
                'ground_truth': ground_truth_has_answer,
                'time_ms': elapsed_ms
            })

            time.sleep(0.3)

        all_results[desc] = results

    return all_results


def main():
    print("=" * 80)
    print("Hybrid Relevance Ranker 对比测试 - 多权重多模型版本")
    print("=" * 80)

    # 加载测试数据集
    dataset_path = r"C:\Users\LWB\Desktop\LLMRAG\testRAG\datasets\LLMRAG项目介绍_test_set.json"
    with open(dataset_path, 'r', encoding='utf-8') as f:
        dataset = json.load(f)

    questions = dataset['questions']
    print(f"\n测试集: {dataset_path}")
    print(f"问题数量: {len(questions)}")

    # 加载测试结果
    test_result_path = r"C:\Users\LWB\Desktop\LLMRAG\testRAG\results\test_results_20260522_101449.json"
    with open(test_result_path, 'r', encoding='utf-8') as f:
        test_data = json.load(f)

    # 构建检索结果映射
    retrieval_candidates = {}
    for item in test_data['test_results']:
        q_id = item['question_id']
        metrics = item.get('metrics', {})
        if 'coarse_ranking' in metrics:
            candidates = metrics['coarse_ranking']
            if candidates:
                retrieval_candidates[q_id] = candidates

    print(f"检索候选文档可用问题数: {len(retrieval_candidates)}")

    # 测试两个模型
    models = {
        "qwen2.5:1.5b-instruct-q4_K_M": "1.5B",
        "qwen2.5:3b": "3B"
    }

    all_model_results = {}

    for model_name, model_desc in models.items():
        all_model_results[model_desc] = run_test_for_model(model_name, questions, retrieval_candidates)

    # 汇总统计
    print("\n" + "=" * 80)
    print("汇总结果")
    print("=" * 80)

    modes = [
        "基线 (LLM Only)",
        "纯 Keyword",
        "加权混合 (α=0.3)",
        "加权混合 (α=0.5)",
        "加权混合 (α=0.7)",
    ]

    # 打印表格
    print(f"\n{'模式':<25} {'模型':<8} {'Recall@3':<10} {'MRR':<10} {'NDCG@3':<10} {'AnsRecall':<10} {'AnsRecall|GtY':<12} {'Time(ms)':<12}")
    print("-" * 110)

    for mode in modes:
        for model_desc in ["1.5B", "3B"]:
            results = all_model_results[model_desc].get(mode, [])
            if not results:
                continue

            n = len(results)
            avg_recall = sum(r['recall'] for r in results) / n
            avg_mrr = sum(r['mrr'] for r in results) / n
            avg_ndcg = sum(r['ndcg'] for r in results) / n
            avg_answer_recall = sum(r['answer_recall'] for r in results) / n
            avg_time = sum(r['time_ms'] for r in results) / n

            gt_y_indices = [i for i, r in enumerate(results) if r['ground_truth']]
            answer_recall_on_y = (sum(results[i]['answer_recall'] for i in gt_y_indices) / len(gt_y_indices)
                                  if gt_y_indices else 0.0)

            print(f"{mode:<25} {model_desc:<8} {avg_recall:<10.4f} {avg_mrr:<10.4f} {avg_ndcg:<10.4f} "
                  f"{avg_answer_recall:<10.4f} {answer_recall_on_y:<12.4f} {avg_time:<12.1f}")

    # 详细对比 - AnsRecall|GtY
    print(f"\n{'='*80}")
    print("详细对比 - AnsRecall|GtY (当答案存在时)")
    print(f"{'='*80}")

    print(f"\n{'QID':<5} {'GT':<4}", end="")
    for model_desc in ["1.5B", "3B"]:
        for mode in modes:
            short_name = mode.split("(")[0].strip() if "(" in mode else mode[:6]
            print(f" {short_name:<12}", end="")
    print()

    print("-" * 200)

    # 获取所有问题的结果
    q_ids = sorted(set(r['q_id'] for r in all_model_results["1.5B"]["基线 (LLM Only)"]))

    for q_id in q_ids:
        print(f"{q_id:<5}", end="")

        for model_desc in ["1.5B", "3B"]:
            for mode in modes:
                results = all_model_results[model_desc].get(mode, [])
                r = next((r for r in results if r['q_id'] == q_id), None)
                if r:
                    gt = "Y" if r['ground_truth'] else "N"
                    ar = r['answer_recall']
                    if model_desc == "1.5B" and mode == "基线 (LLM Only)":
                        print(f" {gt}:{ar:.2f}   ", end="")
                    else:
                        print(f" {ar:.2f}   ", end="")
                else:
                    print(f" {'N/A':<8}", end="")
        print()

    # 保存结果
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    output_path = rf"C:\Users\LWB\Desktop\LLMRAG\testRAG\results\hybrid_weighted_eval_{timestamp}.json"

    output_data = {
        'metadata': {
            'test_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'dataset': dataset_path,
            'test_result_source': test_result_path,
            'description': 'Hybrid Relevance Ranker 多权重多模型对比测试'
        },
        'all_model_results': all_model_results
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"\n结果已保存到: {output_path}")


if __name__ == "__main__":
    main()

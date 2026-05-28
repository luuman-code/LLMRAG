"""
混合模式精排测试
对比 keyword、semantic、hybrid 三种模式的效果

混合模式流程：
1. 先用 keyword 模式筛选出候选文档
2. 再用 semantic 模式对候选文档进行精细判断
"""

# ===== 必须在导入任何其他模块之前清除代理设置 =====
import os
import sys

# 清除所有代理环境变量
os.environ["no_proxy"] = "localhost,127.0.0.1"
os.environ["NO_PROXY"] = "localhost,127.0.0.1"
for key in ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY', 'ALL_PROXY', 'all_proxy']:
    os.environ.pop(key, None)

# 清除可能已缓存的 requests 相关模块
for mod_name in list(sys.modules.keys()):
    if 'requests' in mod_name or 'urllib' in mod_name:
        del sys.modules[mod_name]

# 导入 requests 并禁用代理
import requests
requests.trust_env = False

# ===== 现在可以安全地导入其他模块 =====
import json
import time
from datetime import datetime
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Tuple, Optional

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import rag_config
from retrieval.fine_ranker import FineRanker
from models.llm import LLMClient


@dataclass
class FineRankResult:
    """精排结果"""
    content: str
    metadata: dict
    relevance_score: float
    has_answer: str
    reasoning: str = ""


class HybridFineRanker:
    """混合模式精排器

    流程：
    1. Keyword 粗筛：提取问题关键词，在候选文档中快速筛选
    2. Semantic 精筛：对 keyword 筛选出的候选文档，使用 LLM 进行精细判断
    """

    def __init__(self):
        self.llm = LLMClient()
        self.keyword_threshold = 1  # keyword 至少匹配 1 个关键词
        self.semantic_top_k = 5   # semantic 最多处理 5 个文档

    def rank(
        self,
        query: str,
        documents: List[dict],
        mode: str = "hybrid"
    ) -> List[FineRankResult]:
        """执行精排

        Args:
            query: 查询问题
            documents: 候选文档列表
            mode: 模式 - "keyword", "semantic", "hybrid"

        Returns:
            精排结果列表
        """
        if not documents:
            return []

        # 准备文档内容（截断过长内容）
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
        """纯 Keyword 模式"""
        # Keyword 粗筛
        keyword_results = self._analyze_answer_presence_keyword(query, doc_contents)

        # Listwise 排序
        ranking_order = self._listwise_rank(query, doc_contents)

        # 构建结果
        results = []
        for rank_pos, doc_info in enumerate(ranking_order, 1):
            original = doc_info['original']
            score = max(0, 3 - (rank_pos - 1) * 0.5)
            doc_idx = doc_info['index']
            has_answer = keyword_results.get(doc_idx, False)

            results.append(FineRankResult(
                content=original['content'],
                metadata=original.get('metadata', {}),
                relevance_score=score,
                has_answer="Y" if has_answer else "N",
                reasoning=f"Keyword排名: {rank_pos}"
            ))

        return results

    def _rank_semantic(self, query: str, doc_contents: List[dict]) -> List[FineRankResult]:
        """纯 Semantic 模式"""
        # Semantic 精筛
        semantic_results = self._analyze_answer_presence_semantic(query, doc_contents)

        # Listwise 排序
        ranking_order = self._listwise_rank(query, doc_contents)

        # 构建结果
        results = []
        for rank_pos, doc_info in enumerate(ranking_order, 1):
            original = doc_info['original']
            score = max(0, 3 - (rank_pos - 1) * 0.5)
            doc_idx = doc_info['index']
            has_answer = semantic_results.get(doc_idx, False)

            results.append(FineRankResult(
                content=original['content'],
                metadata=original.get('metadata', {}),
                relevance_score=score,
                has_answer="Y" if has_answer else "N",
                reasoning=f"Semantic排名: {rank_pos}"
            ))

        return results

    def _rank_hybrid(self, query: str, doc_contents: List[dict]) -> List[FineRankResult]:
        """混合模式：Keyword 粗筛 + Semantic 精筛"""
        # Step 1: Keyword 粗筛
        keyword_results = self._analyze_answer_presence_keyword(query, doc_contents)

        # 找出 keyword 判断为有答案的文档
        keyword_positive_indices = {
            idx for idx, has_ans in keyword_results.items() if has_ans
        }

        # Step 2: Semantic 精筛（只对 keyword 筛选出的候选文档）
        # 如果 keyword 筛选结果太少（< 2个），补充一些高排名的文档
        if len(keyword_positive_indices) < 2:
            # 补充所有文档让 semantic 重新判断
            semantic_results = self._analyze_answer_presence_semantic(query, doc_contents)
            keyword_positive_indices = set(range(len(doc_contents)))
        else:
            # 只对 keyword 判断为有答案的文档进行 semantic 判断
            candidate_indices = list(keyword_positive_indices)
            candidate_docs = [doc_contents[i] for i in candidate_indices]

            # 单独对这些文档进行 semantic 判断
            semantic_results = self._analyze_answer_presence_semantic_on_candidates(
                query, candidate_docs, candidate_indices
            )

        # Listwise 排序
        ranking_order = self._listwise_rank(query, doc_contents)

        # 构建结果
        results = []
        for rank_pos, doc_info in enumerate(ranking_order, 1):
            original = doc_info['original']
            score = max(0, 3 - (rank_pos - 1) * 0.5)
            doc_idx = doc_info['index']

            # 优先使用 semantic 结果，如果没有则回退到 keyword 结果
            if doc_idx in semantic_results:
                has_answer = semantic_results[doc_idx]
            else:
                has_answer = keyword_results.get(doc_idx, False)

            results.append(FineRankResult(
                content=original['content'],
                metadata=original.get('metadata', {}),
                relevance_score=score,
                has_answer="Y" if has_answer else "N",
                reasoning=f"Hybrid排名: {rank_pos}, keyword_pos={doc_idx in keyword_positive_indices}"
            ))

        return results

    def _analyze_answer_presence_keyword(
        self,
        query: str,
        doc_contents: List[dict]
    ) -> Dict[int, bool]:
        """Keyword 模式：关键词匹配"""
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

        return result

    def _analyze_answer_presence_semantic(
        self,
        query: str,
        doc_contents: List[dict]
    ) -> Dict[int, bool]:
        """Semantic 模式：LLM 判断"""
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
            response = self.llm.generate(prompt, model="qwen2.5:1.5b-instruct-q4_K_M")
            return self._parse_answer_presence_response(response, doc_contents)
        except Exception as e:
            print(f"Semantic 判断失败: {e}")
            return {i: False for i in range(len(doc_contents))}

    def _analyze_answer_presence_semantic_on_candidates(
        self,
        query: str,
        candidate_docs: List[dict],
        original_indices: List[int]
    ) -> Dict[int, bool]:
        """Semantic 模式：只对候选文档进行判断"""
        docs_text = "\n".join([
            f"文档{i+1}: {d['content']}"
            for i, d in enumerate(candidate_docs)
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

只输出判断结果，不要其他内容。"""

        try:
            response = self.llm.generate(prompt, model="qwen2.5:1.5b-instruct-q4_K_M")
            return self._parse_answer_presence_response_on_candidates(
                response, candidate_docs, original_indices
            )
        except Exception as e:
            print(f"Semantic 判断失败: {e}")
            return {i: False for i in original_indices}

    def _parse_answer_presence_response(
        self,
        response: str,
        doc_contents: List[dict]
    ) -> Dict[int, bool]:
        """解析语义判断响应"""
        import re
        result = {i: False for i in range(len(doc_contents))}

        pattern = r'文档(\d+)\s*:\s*([YN])'
        matches = re.findall(pattern, response)

        for match in matches:
            doc_num = int(match[0])
            has_answer = match[1] == 'Y'
            if 1 <= doc_num <= len(doc_contents):
                result[doc_num - 1] = has_answer

        return result

    def _parse_answer_presence_response_on_candidates(
        self,
        response: str,
        candidate_docs: List[dict],
        original_indices: List[int]
    ) -> Dict[int, bool]:
        """解析候选文档的语义判断响应"""
        import re
        result = {i: False for i in original_indices}

        pattern = r'文档(\d+)\s*:\s*([YN])'
        matches = re.findall(pattern, response)

        for match in matches:
            doc_num = int(match[0])
            has_answer = match[1] == 'Y'
            if 1 <= doc_num <= len(original_indices):
                result[original_indices[doc_num - 1]] = has_answer

        return result

    def _listwise_rank(self, query: str, doc_contents: List[dict]) -> List[dict]:
        """Listwise 排序"""
        import re

        docs_text = "\n".join([
            f"{i+1}. {d['content']}"
            for i, d in enumerate(doc_contents)
        ])

        prompt = f"""问题：{query}

文档：
{docs_text}

请按相关性从高到低排序，输出文档编号，用逗号分隔。
例如输出：5,1,7,3,2,8,4,6

只输出编号，不要其他内容。"""

        try:
            response = self.llm.generate(prompt, model="qwen2.5:1.5b-instruct-q4_K_M")

            # 解析结果
            numbers = re.findall(r'\d+', response)
            results = []
            seen = set()

            for num in numbers:
                idx = int(num) - 1
                if 0 <= idx < len(doc_contents) and idx not in seen:
                    seen.add(idx)
                    results.append(doc_contents[idx])

            # 补全剩余文档
            if len(results) < len(doc_contents):
                all_indices = set(range(len(doc_contents)))
                missing = all_indices - seen
                for idx in missing:
                    results.append(doc_contents[idx])

            return results

        except Exception as e:
            print(f"Listwise 排序失败: {e}")
            return doc_contents


def load_test_dataset(dataset_path: str) -> Tuple[List[Dict], Dict]:
    """加载测试数据集"""
    with open(dataset_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data['questions'], data['metadata']


def load_test_results(baseline_path: str) -> Dict:
    """加载基线测试结果"""
    with open(baseline_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def run_test_for_mode(
    mode: str,
    questions: List[Dict],
    vector_store
) -> Dict[str, Any]:
    """使用指定模式运行测试"""
    from retrieval.multi_retriever import MultiRetriever
    from retrieval.coarse_ranker import CoarseRanker

    results = {
        "mode": mode,
        "questions": [],
        "summary": {
            "total": 0,
            "keyword_y_count": 0,
            "semantic_y_count": 0,
            "hybrid_y_count": 0,
            "has_answer_precision": 0,
            "has_answer_recall": 0,
            "has_answer_f1": 0,
        }
    }

    hybrid_ranker = HybridFineRanker()

    for q in questions:
        q_id = q['question_id']
        question = q['question']
        key_points = q.get('key_points', [])

        # 检索候选文档
        search_results = vector_store.search(query=question, top_k=8)
        if not search_results:
            continue

        documents = [{"content": r['content'], "metadata": r.get('metadata', {})} for r in search_results]

        # 使用混合模式获取结果
        hybrid_results = hybrid_ranker.rank(question, documents, mode=mode)

        # 统计 has_answer = Y 的数量
        y_count = sum(1 for r in hybrid_results if r.has_answer == 'Y')

        # 检查 key_points 是否在 top-3 答案中
        top3_content = " ".join([r.content for r in hybrid_results[:3]])
        key_points_matched = sum(1 for kp in key_points if any(kp.lower() in r.content.lower() for r in hybrid_results[:3]))

        result = {
            "question_id": q_id,
            "question": question,
            "key_points": key_points,
            "has_answer_y_count": y_count,
            "key_points_matched": key_points_matched,
            "key_points_total": len(key_points),
            "key_points_match_rate": key_points_matched / len(key_points) if key_points else 0,
        }

        results["questions"].append(result)

    # 计算汇总
    total = len(results["questions"])
    if total > 0:
        results["summary"]["total"] = total
        results["summary"]["keyword_y_count"] = sum(1 for r in results["questions"] if r["key_points_match_rate"] > 0)
        results["summary"]["avg_key_points_match_rate"] = sum(r["key_points_match_rate"] for r in results["questions"]) / total

    return results


def main():
    """主函数"""
    print("=" * 80)
    print("混合模式精排测试")
    print("=" * 80)

    # 路径配置
    base_dir = r"C:\Users\LWB\Desktop\LLMRAG"
    dataset_path = os.path.join(base_dir, "testRAG", "datasets", "LLMRAG项目介绍_test_set.json")
    baseline_path = os.path.join(base_dir, "testRAG", "results", "test_results_20260522_101449.json")
    output_path = os.path.join(base_dir, "testRAG", "results", f"hybrid_fine_ranker_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")

    # 加载测试数据集
    print(f"\n加载测试数据集: {dataset_path}")
    questions, metadata = load_test_dataset(dataset_path)
    print(f"共 {len(questions)} 个问题")

    # 加载基线结果
    print(f"\n加载基线测试结果: {baseline_path}")
    baseline_data = load_test_results(baseline_path)
    baseline_summary = baseline_data.get('summary', {})

    # 初始化 RAG Pipeline 获取 vector_store
    print("\n初始化 RAG Pipeline...")
    try:
        from main import RAGPipeline
        rag_pipeline = RAGPipeline()
        print("RAG Pipeline 初始化成功")
    except Exception as e:
        print(f"RAG Pipeline 初始化失败: {e}")
        return

    # 获取向量存储
    vector_store = rag_pipeline.vector_store
    if not vector_store:
        print("无法获取 vector_store")
        return

    # 测试三种模式
    modes = ["keyword", "semantic", "hybrid"]
    all_results = {}

    for mode in modes:
        print(f"\n{'='*60}")
        print(f"测试模式: {mode}")
        print(f"{'='*60}")

        mode_results = run_test_for_mode(mode, questions, vector_store)
        all_results[mode] = mode_results

        print(f"  总问题数: {mode_results['summary']['total']}")
        print(f"  有答案(Y)的问题数: {mode_results['summary'].get('keyword_y_count', 0)}")
        print(f"  平均 key_points 匹配率: {mode_results['summary'].get('avg_key_points_match_rate', 0):.2%}")

    # 对比分析
    print("\n" + "=" * 80)
    print("对比分析结果")
    print("=" * 80)

    print(f"\n{'指标':<30} {'Keyword':<12} {'Semantic':<12} {'Hybrid':<12}")
    print("-" * 60)

    for key in ['total', 'keyword_y_count', 'avg_key_points_match_rate']:
        key_label = key.replace('_', ' ').title()
        kw_val = all_results['keyword']['summary'].get(key, 0)
        sem_val = all_results['semantic']['summary'].get(key, 0)
        hyb_val = all_results['hybrid']['summary'].get(key, 0)

        if 'rate' in key:
            print(f"{key_label:<30} {kw_val:<12.2%} {sem_val:<12.2%} {hyb_val:<12.2%}")
        else:
            print(f"{key_label:<30} {kw_val:<12} {sem_val:<12} {hyb_val:<12}")

    # 详细问题对比
    print("\n" + "=" * 80)
    print("详细问题对比 (key_points 匹配情况)")
    print("=" * 80)

    print(f"\n{'QID':<5} {'Keyword匹配':<12} {'Semantic匹配':<12} {'Hybrid匹配':<12}")
    print("-" * 50)

    kw_questions = all_results['keyword']['questions']
    sem_questions = all_results['semantic']['questions']
    hyb_questions = all_results['hybrid']['questions']

    for i in range(len(kw_questions)):
        q_id = kw_questions[i]['question_id']
        kw_rate = kw_questions[i]['key_points_match_rate']
        sem_rate = sem_questions[i]['key_points_match_rate']
        hyb_rate = hyb_questions[i]['key_points_match_rate']

        print(f"{q_id:<5} {kw_rate:<12.2%} {sem_rate:<12.2%} {hyb_rate:<12.2%}")

    # 保存结果
    output_data = {
        "metadata": {
            "test_time": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            "dataset": dataset_path,
            "baseline": baseline_path,
        },
        "results": all_results,
        "baseline_summary": baseline_summary,
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"\n结果已保存到: {output_path}")

    # 给出建议
    print("\n" + "=" * 80)
    print("结论与建议")
    print("=" * 80)

    kw_rate = all_results['keyword']['summary'].get('avg_key_points_match_rate', 0)
    sem_rate = all_results['semantic']['summary'].get('avg_key_points_match_rate', 0)
    hyb_rate = all_results['hybrid']['summary'].get('avg_key_points_match_rate', 0)

    print(f"\nkey_points 匹配率对比:")
    print(f"  Keyword: {kw_rate:.2%}")
    print(f"  Semantic: {sem_rate:.2%}")
    print(f"  Hybrid: {hyb_rate:.2%}")

    best_mode = max([('keyword', kw_rate), ('semantic', sem_rate), ('hybrid', hyb_rate)], key=lambda x: x[1])
    print(f"\n最佳模式: {best_mode[0]} (匹配率: {best_mode[1]:.2%})")

    if best_mode[0] == 'hybrid' and hyb_rate > sem_rate * 1.1:
        print("\n建议: 采用混合模式 (Hybrid) 用于精排阶段")
    elif best_mode[0] == 'semantic':
        print("\n建议: 采用语义模式 (Semantic) 用于精排阶段")
    else:
        print("\n建议: 采用关键词模式 (Keyword) 用于精排阶段")

    return output_data


if __name__ == "__main__":
    main()

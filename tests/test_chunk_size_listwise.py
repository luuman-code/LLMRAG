# tests/test_chunk_size_listwise.py
"""
测试 CHUNK_SIZE 对批量 Listwise 精排效果的影响

测试不同 CHUNK_SIZE 下：
1. 排名准确性（Relevant 文档是否排在前面）
2. 解析成功率（LLM 返回是否能正确解析）
3. 响应延迟（不同 chunk 长度对推理速度的影响）
4. has_answer 准确率（前3名是否包含正确答案）
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import statistics
from typing import List, Dict, Tuple
from dataclasses import dataclass

# 测试用例：查询 + 候选文档（标注是否相关）
TEST_CASES = [
    {
        "query": "Python 如何定义一个装饰器函数？",
        "documents": [
            {"content": "装饰器是 Python 中一种强大的语法糖，可以在不修改原函数的情况下增强其功能。装饰器本质上是一个接受函数作为参数并返回新函数的函数。", "relevant": True},
            {"content": "Python 的列表推导式是一种简洁创建列表的方式。例如 [x**2 for x in range(10)] 可以快速生成平方数列表。", "relevant": False},
            {"content": "装饰器函数需要使用 @functools.wraps 来保留原函数的元数据，如 __name__ 和 __doc__。", "relevant": True},
            {"content": "Python 支持多继承，一个类可以同时继承多个父类。例如 class Child(A, B): pass。", "relevant": False},
            {"content": "常见的装饰器包括 @staticmethod、@classmethod、@property 等内置装饰器。", "relevant": True},
            {"content": "Python 的 GIL（全局解释器锁）限制了多线程执行 CPU 密集型任务的能力。", "relevant": False},
        ]
    },
    {
        "query": "RAG 系统的混合检索包含哪些技术？",
        "documents": [
            {"content": "混合检索通常结合 Dense（向量检索）和 Sparse（BM25）两种技术，通过 RRF 融合获得更好的召回率。", "relevant": True},
            {"content": "RAG 的检索阶段可以使用多种算法，包括向量相似度搜索、关键词匹配、稀疏检索等。", "relevant": True},
            {"content": "CHUNK_SIZE 是分块大小参数，建议设置为 300-800 字符。", "relevant": False},
            {"content": "RRF（Reciprocal Rank Fusion）公式：score += 1 / (k + rank)，其中 k 通常设为 60。", "relevant": True},
            {"content": "Python 的 requests 库用于发送 HTTP 请求。", "relevant": False},
            {"content": "HyDE 可以通过生成假想文档来扩展查询，适合推理类问题。", "relevant": True},
        ]
    },
    {
        "query": "如何优化 LLM 的推理速度？",
        "documents": [
            {"content": "使用量化技术（如 Q4_K_M）可以显著减少模型大小和推理延迟。", "relevant": True},
            {"content": "批量推理（batch inference）比逐个推理更高效，可以充分利用 GPU 并行能力。", "relevant": True},
            {"content": "CHUNK_SIZE 影响检索但不直接影响 LLM 推理速度。", "relevant": False},
            {"content": "KV Cache 可以缓存已计算的 Key-Value 避免重复计算。", "relevant": True},
            {"content": "Python 的 asyncio 用于异步编程。", "relevant": False},
            {"content": "使用更小的模型（如 1.5B）比大模型推理更快但效果可能下降。", "relevant": True},
        ]
    },
    {
        "query": "什么是 sentence-transformers 的 embedding 维度？",
        "documents": [
            {"content": "bge-large-zh-v1.5 模型的 embedding 维度是 1024。", "relevant": True},
            {"content": "sentence-transformers 支持多种预训练模型，输出维度因模型而异。", "relevant": True},
            {"content": "Ollama 支持本地部署 LLM 模型。", "relevant": False},
            {"content": "bge-reranker-base 用于重排任务，是 CrossEncoder 架构。", "relevant": False},
            {"content": "CLS token 通常用于句子级别的表示学习。", "relevant": True},
            {"content": "ChromaDB 是一个向量数据库。", "relevant": False},
        ]
    },
    {
        "query": "tree-sitter 支持哪些编程语言？",
        "documents": [
            {"content": "tree-sitter 支持 Python、JavaScript、TypeScript、Java、C++、Go、Rust 等多种语言。", "relevant": True},
            {"content": "tree-sitter 是一个增量解析器，用于代码分块和语法分析。", "relevant": True},
            {"content": "Python 的 re 模块用于正则表达式匹配。", "relevant": False},
            {"content": "BM25 是一种基于词频的检索算法。", "relevant": False},
            {"content": "tree-sitter 可以解析代码的 AST（抽象语法树）。", "relevant": True},
            {"content": "Gradio 是一个 Python Web UI 框架。", "relevant": False},
        ]
    },
]


@dataclass
class TestResult:
    """单次测试结果"""
    chunk_size: int
    query: str
    num_docs: int
    parse_success: bool
    parsed_order: List[int]
    expected_order: List[int]
    ndcg: float
    mrr: float
    top3_has_answer_acc: float
    latency_ms: float
    prompt_tokens: int  # 估算


def calculate_ndcg(relevance_scores: List[int], k: int = None) -> float:
    """计算 NDCG (Normalized Discounted Cumulative Gain)"""
    if k is None:
        k = len(relevance_scores)

    # DCG
    dcg = 0.0
    for i, rel in enumerate(relevance_scores[:k]):
        dcg += (2 ** rel - 1) / (i + 1) ** 0.5

    # IDCG (ideal DCG)
    ideal_scores = sorted(relevance_scores, reverse=True)
    idcg = 0.0
    for i, rel in enumerate(ideal_scores[:k]):
        idcg += (2 ** rel - 1) / (i + 1) ** 0.5

    if idcg == 0:
        return 0.0
    return dcg / idcg


def calculate_mrr(relevance_scores: List[int]) -> float:
    """计算 MRR (Mean Reciprocal Rank)"""
    for i, rel in enumerate(relevance_scores):
        if rel > 0:
            return 1.0 / (i + 1)
    return 0.0


def estimate_tokens(text: str) -> int:
    """估算 token 数量（中英文混合）"""
    # 粗略估算：中文约 1.5 token/字符，英文约 0.25 token/字符
    chinese_chars = sum(1 for c in text if '\u4e00' <= c <= '\u9fff')
    other_chars = len(text) - chinese_chars
    return int(chinese_chars * 1.5 + other_chars * 0.25)


class ChunkSizeListwiseTester:
    """测试不同 CHUNK_SIZE 对 Listwise 精排的影响"""

    def __init__(self, chunk_sizes: List[int] = None):
        """初始化测试器

        Args:
            chunk_sizes: 要测试的 CHUNK_SIZE 列表，默认 [200, 300, 400, 500, 600, 800, 1000]
        """
        self.chunk_sizes = chunk_sizes or [200, 300, 400, 500, 600, 800, 1000]
        self.llm_client = None

    def _init_llm(self):
        """延迟初始化 LLM 客户端"""
        if self.llm_client is None:
            from models.llm import LLMClient
            self.llm_client = LLMClient()

    def _build_prompt(self, query: str, docs: List[dict], chunk_size: int) -> Tuple[str, int]:
        """构建 Listwise prompt

        Returns:
            (prompt, estimated_tokens)
        """
        doc_contents = []
        for i, doc in enumerate(docs):
            content = doc['content']
            # 模拟实际处理：根据 CHUNK_SIZE 截断
            if len(content) > chunk_size:
                content = content[:chunk_size] + "..."
            doc_contents.append({
                'index': i,
                'content': content,
            })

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

        return prompt, estimate_tokens(prompt)

    def _parse_response(self, response: str, num_docs: int) -> Tuple[bool, List[int]]:
        """解析 LLM 响应

        Returns:
            (parse_success, parsed_order)
        """
        import re
        numbers = re.findall(r'\d+', response)

        if not numbers:
            return False, list(range(num_docs))

        seen = set()
        order = []

        for num in numbers:
            idx = int(num) - 1
            if 0 <= idx < num_docs and idx not in seen:
                seen.add(idx)
                order.append(idx)

        # 补全未解析到的文档
        if len(order) < num_docs:
            for i in range(num_docs):
                if i not in seen:
                    order.append(i)

        return True, order

    def run_single_test(self, query: str, documents: List[dict],
                        chunk_size: int) -> TestResult:
        """运行单次测试"""
        self._init_llm()

        # 构建 prompt
        prompt, prompt_tokens = self._build_prompt(query, documents, chunk_size)

        # 调用 LLM
        start_time = time.perf_counter()
        try:
            response = self.llm_client.generate(
                prompt,
                model="qwen2.5:1.5b-instruct-q4_K_M"
            )
        except Exception as e:
            print(f"  [错误] LLM 调用失败: {e}")
            return TestResult(
                chunk_size=chunk_size,
                query=query,
                num_docs=len(documents),
                parse_success=False,
                parsed_order=list(range(len(documents))),
                expected_order=[],
                ndcg=0.0,
                mrr=0.0,
                top3_has_answer_acc=0.0,
                latency_ms=time.perf_counter() - start_time,
                prompt_tokens=prompt_tokens
            )
        latency_ms = (time.perf_counter() - start_time) * 1000

        # 解析响应
        parse_success, parsed_order = self._parse_response(response, len(documents))

        # 计算期望顺序（相关文档在前）
        relevance = [1 if doc['relevant'] else 0 for doc in documents]
        expected_order = sorted(range(len(documents)),
                               key=lambda i: relevance[i],
                               reverse=True)

        # 计算指标
        # 构建按解析顺序的相关性分数
        parsed_relevance = [relevance[i] for i in parsed_order]
        ndcg = calculate_ndcg(parsed_relevance)
        mrr = calculate_mrr(parsed_relevance)

        # Top-3 has_answer 准确率
        top3_indices = parsed_order[:3]
        top3_has_answer_acc = any(relevance[i] for i in top3_indices) * 1.0

        return TestResult(
            chunk_size=chunk_size,
            query=query,
            num_docs=len(documents),
            parse_success=parse_success,
            parsed_order=parsed_order,
            expected_order=expected_order,
            ndcg=ndcg,
            mrr=mrr,
            top3_has_answer_acc=top3_has_answer_acc,
            latency_ms=latency_ms,
            prompt_tokens=prompt_tokens
        )

    def run_all_tests(self) -> Dict[int, List[TestResult]]:
        """运行所有测试"""
        all_results = {}

        for chunk_size in self.chunk_sizes:
            print(f"\n{'='*60}")
            print(f"测试 CHUNK_SIZE = {chunk_size}")
            print(f"{'='*60}")

            results = []
            for i, test_case in enumerate(TEST_CASES):
                print(f"\n[测试用例 {i+1}/{len(TEST_CASES)}] {test_case['query'][:30]}...")

                result = self.run_single_test(
                    test_case['query'],
                    test_case['documents'],
                    chunk_size
                )

                print(f"  - 解析成功: {result.parse_success}")
                print(f"  - NDCG: {result.ndcg:.4f}")
                print(f"  - MRR: {result.mrr:.4f}")
                print(f"  - Top-3 准确率: {result.top3_has_answer_acc:.2f}")
                print(f"  - 延迟: {result.latency_ms:.0f}ms")
                print(f"  - Prompt tokens (估算): {result.prompt_tokens}")

                results.append(result)

            all_results[chunk_size] = results

        return all_results

    def print_summary(self, all_results: Dict[int, List[TestResult]]):
        """打印汇总报告"""
        print("\n" + "="*80)
        print("CHUNK_SIZE 对 Listwise 精排效果影响 - 汇总报告")
        print("="*80)

        # 表头
        print(f"\n{'CHUNK_SIZE':<12} {'NDCG(avg)':<10} {'MRR(avg)':<10} {'Top-3 Acc':<10} "
              f"{'Latency(avg)':<14} {'Parse Rate':<10} {'Tokens(avg)':<12}")
        print("-" * 80)

        summary_data = []

        for chunk_size in sorted(all_results.keys()):
            results = all_results[chunk_size]

            ndcg_avg = statistics.mean(r.ndcg for r in results)
            mrr_avg = statistics.mean(r.mrr for r in results)
            top3_acc_avg = statistics.mean(r.top3_has_answer_acc for r in results)
            latency_avg = statistics.mean(r.latency_ms for r in results)
            parse_rate = sum(1 for r in results if r.parse_success) / len(results) * 100
            tokens_avg = statistics.mean(r.prompt_tokens for r in results)

            print(f"{chunk_size:<12} {ndcg_avg:<10.4f} {mrr_avg:<10.4f} "
                  f"{top3_acc_avg:<10.2f} {latency_avg:<14.1f} {parse_rate:<10.1f} "
                  f"{tokens_avg:<12.0f}")

            summary_data.append({
                'chunk_size': chunk_size,
                'ndcg': ndcg_avg,
                'mrr': mrr_avg,
                'top3_acc': top3_acc_avg,
                'latency': latency_avg,
                'parse_rate': parse_rate,
                'tokens': tokens_avg
            })

        # 找出最佳配置
        print("\n" + "="*80)
        print("分析结论：")
        print("="*80)

        best_ndcg = max(summary_data, key=lambda x: x['ndcg'])
        best_mrr = max(summary_data, key=lambda x: x['mrr'])
        best_top3 = max(summary_data, key=lambda x: x['top3_acc'])
        fastest = min(summary_data, key=lambda x: x['latency'])

        print(f"  - NDCG 最佳: CHUNK_SIZE={best_ndcg['chunk_size']} (NDCG={best_ndcg['ndcg']:.4f})")
        print(f"  - MRR 最佳: CHUNK_SIZE={best_mrr['chunk_size']} (MRR={best_mrr['mrr']:.4f})")
        print(f"  - Top-3 准确率最佳: CHUNK_SIZE={best_top3['chunk_size']} (Acc={best_top3['top3_acc']:.2f})")
        print(f"  - 延迟最低: CHUNK_SIZE={fastest['chunk_size']} (Latency={fastest['latency']:.1f}ms)")

        # 分析趋势
        print("\n趋势分析：")
        if summary_data[0]['tokens'] < summary_data[-1]['tokens']:
            print(f"  - Token 数量: {summary_data[0]['chunk_size']} ({summary_data[0]['tokens']:.0f}) → "
                  f"{summary_data[-1]['chunk_size']} ({summary_data[-1]['tokens']:.0f})")
            print(f"    (CHUNK_SIZE 越大，Prompt token 越多)")

        if summary_data[0]['latency'] < summary_data[-1]['latency']:
            print(f"  - 推理延迟: {summary_data[0]['chunk_size']} ({summary_data[0]['latency']:.0f}ms) → "
                  f"{summary_data[-1]['chunk_size']} ({summary_data[-1]['latency']:.0f}ms)")
            print(f"    (CHUNK_SIZE 越大，延迟越高)")

        print("\n" + "="*80)
        print("建议：")
        print("="*80)
        print("  - 如果追求准确性：选择 NDCG/MRR 最佳的 CHUNK_SIZE")
        print("  - 如果追求速度：选择延迟最低的 CHUNK_SIZE")
        print("  - 如果追求平衡：考虑 NDCG 与延迟的 trade-off")


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="测试 CHUNK_SIZE 对 Listwise 精排的影响")
    parser.add_argument("--chunk-sizes", "-c",
                       nargs="+",
                       type=int,
                       default=[200, 300, 400, 500, 600, 800, 1000],
                       help="要测试的 CHUNK_SIZE 列表")
    parser.add_argument("--single", "-s",
                       type=int,
                       default=None,
                       help="只测试单个 CHUNK_SIZE")
    args = parser.parse_args()

    tester = ChunkSizeListwiseTester(
        chunk_sizes=[args.single] if args.single else args.chunk_sizes
    )

    print("="*80)
    print("CHUNK_SIZE 对批量 Listwise 精排效果影响测试")
    print("="*80)
    print(f"测试 CHUNK_SIZE: {tester.chunk_sizes}")
    print(f"测试用例数: {len(TEST_CASES)}")
    print(f"每用例文档数: {len(TEST_CASES[0]['documents'])}")
    print("="*80)

    all_results = tester.run_all_tests()
    tester.print_summary(all_results)


if __name__ == "__main__":
    main()

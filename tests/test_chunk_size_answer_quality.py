# tests/test_chunk_size_answer_quality.py
"""
测试 CHUNK_SIZE 对 qwen2.5:3b 生成回答质量的影响

评估指标：
1. 回答完整性 - 是否涵盖问题的所有方面
2. 回答准确性 - 是否基于文档内容，无幻觉
3. 参考引用正确性 - 引用标记是否与内容匹配
4. 回答长度 - 是否适中
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
from typing import List, Dict, Tuple
from dataclasses import dataclass
from collections import Counter


# 测试用例：查询 + 候选文档 + 参考答案（用于评估）
TEST_CASES = [
    {
        "query": "Python 如何定义一个装饰器函数？",
        "documents": [
            {"content": "装饰器是 Python 中一种强大的语法糖，可以在不修改原函数的情况下增强其功能。装饰器本质上是一个接受函数作为参数并返回新函数的函数。", "source": "python_decorator.md"},
            {"content": "Python 的列表推导式是一种简洁创建列表的方式。例如 [x**2 for x in range(10)] 可以快速生成平方数列表。", "source": "python_list.md"},
            {"content": "装饰器函数需要使用 @functools.wraps 来保留原函数的元数据，如 __name__ 和 __doc__。这是装饰器的标准实现方式。", "source": "python_decorator.md"},
            {"content": "Python 支持多继承，一个类可以同时继承多个父类。例如 class Child(A, B): pass。", "source": "python_oop.md"},
            {"content": "常见的装饰器包括 @staticmethod、@classmethod、@property 等内置装饰器。", "source": "python_decorator.md"},
            {"content": "Python 的 GIL（全局解释器锁）限制了多线程执行 CPU 密集型任务的能力。", "source": "python_async.md"},
        ],
        "reference_answer": "Python 装饰器是一个接受函数并返回新函数的函数，用于在不修改原函数的情况下增强其功能。定义装饰器时通常使用 @functools.wraps 保留原函数的元数据。常见的内置装饰器包括 @staticmethod、@classmethod、@property 等。"
    },
    {
        "query": "RAG 系统的混合检索包含哪些技术？",
        "documents": [
            {"content": "混合检索通常结合 Dense（向量检索）和 Sparse（BM25）两种技术，通过 RRF 融合获得更好的召回率。", "source": "rag_retrieval.md"},
            {"content": "RAG 的检索阶段可以使用多种算法，包括向量相似度搜索、关键词匹配、稀疏检索等。", "source": "rag_retrieval.md"},
            {"content": "CHUNK_SIZE 是分块大小参数，建议设置为 300-800 字符。", "source": "rag_config.md"},
            {"content": "RRF（Reciprocal Rank Fusion）公式：score += 1 / (k + rank)，其中 k 通常设为 60。", "source": "rag_retrieval.md"},
            {"content": "Python 的 requests 库用于发送 HTTP 请求。", "source": "python_lib.md"},
            {"content": "HyDE 可以通过生成假想文档来扩展查询，适合推理类问题。", "source": "rag_hyde.md"},
        ],
        "reference_answer": "RAG 系统的混合检索主要包含 Dense（向量检索）和 Sparse（BM25）两种技术。Dense 检索使用向量模型捕捉语义相似度，Sparse 检索使用 BM25 算法精确匹配关键词。两种检索结果通过 RRF（Reciprocal Rank Fusion）公式融合，公式为 score += 1 / (k + rank)，k 通常设为 60。"
    },
    {
        "query": "如何优化 LLM 的推理速度？",
        "documents": [
            {"content": "使用量化技术（如 Q4_K_M）可以显著减少模型大小和推理延迟。", "source": "llm_optimize.md"},
            {"content": "批量推理（batch inference）比逐个推理更高效，可以充分利用 GPU 并行能力。", "source": "llm_optimize.md"},
            {"content": "CHUNK_SIZE 影响检索但不直接影响 LLM 推理速度。", "source": "rag_config.md"},
            {"content": "KV Cache 可以缓存已计算的 Key-Value 避免重复计算。", "source": "llm_optimize.md"},
            {"content": "Python 的 asyncio 用于异步编程。", "source": "python_lib.md"},
            {"content": "使用更小的模型（如 1.5B）比大模型推理更快但效果可能下降。", "source": "llm_optimize.md"},
        ],
        "reference_answer": "优化 LLM 推理速度的方法包括：1) 使用量化技术（如 Q4_K_M）减少模型大小和延迟；2) 使用 KV Cache 缓存已计算的 Key-Value 避免重复计算；3) 批量推理充分利用 GPU 并行能力；4) 使用更小的模型可以提升速度但可能影响效果。"
    },
    {
        "query": "什么是 sentence-transformers 的 embedding 维度？",
        "documents": [
            {"content": "bge-large-zh-v1.5 模型的 embedding 维度是 1024。", "source": "embedding_model.md"},
            {"content": "sentence-transformers 支持多种预训练模型，输出维度因模型而异。", "source": "embedding_model.md"},
            {"content": "Ollama 支持本地部署 LLM 模型。", "source": "ollama_guide.md"},
            {"content": "bge-reranker-base 用于重排任务，是 CrossEncoder 架构。", "source": "reranker_model.md"},
            {"content": "CLS token 通常用于句子级别的表示学习。", "source": "embedding_model.md"},
            {"content": "ChromaDB 是一个向量数据库。", "source": "vector_db.md"},
        ],
        "reference_answer": "sentence-transformers 的 embedding 维度因模型而异。例如 bge-large-zh-v1.5 模型的 embedding 维度是 1024。不同的预训练模型输出维度不同，CLS token 通常用于句子级别的表示学习。"
    },
    {
        "query": "tree-sitter 支持哪些编程语言？",
        "documents": [
            {"content": "tree-sitter 支持 Python、JavaScript、TypeScript、Java、C++、Go、Rust 等多种语言。", "source": "treesitter_guide.md"},
            {"content": "tree-sitter 是一个增量解析器，用于代码分块和语法分析。", "source": "treesitter_guide.md"},
            {"content": "Python 的 re 模块用于正则表达式匹配。", "source": "python_lib.md"},
            {"content": "BM25 是一种基于词频的检索算法。", "source": "rag_retrieval.md"},
            {"content": "tree-sitter 可以解析代码的 AST（抽象语法树）。", "source": "treesitter_guide.md"},
            {"content": "Gradio 是一个 Python Web UI 框架。", "source": "gradio_guide.md"},
        ],
        "reference_answer": "tree-sitter 支持多种编程语言，包括 Python、JavaScript、TypeScript、Java、C++、Go、Rust 等。它是一个增量解析器，可以解析代码的 AST（抽象语法树），常用于代码分块和语法分析。"
    },
]


@dataclass
class AnswerResult:
    """单次回答生成结果"""
    chunk_size: int
    query: str
    answer: str
    latency_ms: float
    answer_length: int
    citation_count: int
    has_citation: bool


@dataclass
class EvaluationResult:
    """LLM 评估结果"""
    chunk_size: int
    query: str
    completeness: int  # 1-5
    accuracy: int  # 1-5
    citation_correctness: int  # 1-5
    overall_score: int  # 1-5
    reasoning: str


class ChunkSizeAnswerQualityTester:
    """测试不同 CHUNK_SIZE 对生成回答质量的影响"""

    def __init__(self, chunk_sizes: List[int] = None):
        """初始化测试器

        Args:
            chunk_sizes: 要测试的 CHUNK_SIZE 列表
        """
        self.chunk_sizes = chunk_sizes or [200, 300, 400, 500, 600, 800, 1000]
        self.llm_large = None  # qwen2.5:3b for answer generation
        self.llm_small = None  # qwen2.5:1.5b for evaluation

    def _init_llms(self):
        """延迟初始化 LLM 客户端"""
        if self.llm_large is None:
            from models.llm import LLMClient
            self.llm_large = LLMClient()
            self.llm_small = LLMClient()

    def _prepare_documents(self, documents: List[dict], chunk_size: int) -> List[dict]:
        """根据 CHUNK_SIZE 准备文档

        Args:
            documents: 原始文档列表
            chunk_size: CHUNK_SIZE 大小

        Returns:
            处理后的文档列表
        """
        prepared = []
        for doc in documents:
            content = doc['content']
            if len(content) > chunk_size:
                content = content[:chunk_size] + "..."
            prepared.append({
                'content': content,
                'metadata': {'source': doc.get('source', 'Unknown')}
            })
        return prepared

    def _generate_answer(self, query: str, documents: List[dict]) -> Tuple[str, float, int]:
        """生成回答

        Returns:
            (answer, latency_ms, answer_length)
        """
        # 构建上下文
        context_parts = []
        for i, doc in enumerate(documents, 1):
            source = doc.get('metadata', {}).get('source', 'Unknown')
            context_parts.append(f"[{i}] 来源：{source}\n{doc['content']}")

        context = "\n\n".join(context_parts)

        prompt = f"""你是一个知识库问答助手。请根据以下参考文档回答用户问题。
要求：
1. 只基于提供的文档回答，不要编造信息
2. 在回答中用 [n] 格式标注参考来源
3. 如果文档中没有相关信息，请说明"根据现有资料无法回答"

参考文档：
{context}

用户问题：{query}

回答："""

        start_time = time.perf_counter()
        try:
            answer = self.llm_large.generate(
                prompt,
                model="qwen2.5:3b"
            )
        except Exception as e:
            print(f"  [错误] 回答生成失败: {e}")
            return f"生成失败: {e}", 0, 0
        latency_ms = (time.perf_counter() - start_time) * 1000

        # 统计引用数量
        import re
        citations = re.findall(r'\[(\d+)\]', answer)
        citation_count = len(set(citations))  # 去重

        return answer, latency_ms, len(answer)

    def _evaluate_answer(self, query: str, answer: str, reference: str,
                        documents: List[dict]) -> EvaluationResult:
        """使用 LLM 评估回答质量

        Returns:
            EvaluationResult
        """
        eval_prompt = f"""你是一个回答质量评估专家。请评估以下回答的质量。

用户问题：{query}

生成的回答：
{answer}

参考答案（理想回答）：
{reference}

参考文档：
{chr(10).join([f"[{i+1}] {d['content']}" for i, d in enumerate(documents)])}

请从以下维度评估（每项 1-5 分）：
1. 完整性(Completeness)：回答是否涵盖问题的所有方面
2. 准确性(Accuracy)：回答是否基于文档内容，无幻觉
3. 引用正确性(Citation)：引用标记是否与文档内容匹配
4. 总体评分(Overall)：综合质量评分

请以以下格式输出：
Completeness: X
Accuracy: X
Citation: X
Overall: X
Reasoning: <简要说明>
"""

        try:
            response = self.llm_small.generate(
                eval_prompt,
                model="qwen2.5:1.5b-instruct-q4_K_M"
            )

            # 解析评估结果
            completeness = 3
            accuracy = 3
            citation_correctness = 3
            overall = 3
            reasoning = ""

            for line in response.split('\n'):
                line = line.strip()
                if line.startswith('Completeness:'):
                    completeness = int(line.split(':')[1].strip())
                elif line.startswith('Accuracy:'):
                    accuracy = int(line.split(':')[1].strip())
                elif line.startswith('Citation:'):
                    citation_correctness = int(line.split(':')[1].strip())
                elif line.startswith('Overall:'):
                    overall = int(line.split(':')[1].strip())
                elif line.startswith('Reasoning:'):
                    reasoning = line.split(':', 1)[1].strip()

            return EvaluationResult(
                chunk_size=0,  # 稍后填充
                query=query,
                completeness=completeness,
                accuracy=accuracy,
                citation_correctness=citation_correctness,
                overall_score=overall,
                reasoning=reasoning
            )
        except Exception as e:
            print(f"  [警告] 评估失败: {e}")
            return EvaluationResult(
                chunk_size=0,
                query=query,
                completeness=3,
                accuracy=3,
                citation_correctness=3,
                overall_score=3,
                reasoning=f"评估失败: {e}"
            )

    def run_single_test(self, test_case: dict, chunk_size: int,
                       evaluate: bool = True) -> Tuple[AnswerResult, EvaluationResult]:
        """运行单次测试

        Args:
            test_case: 测试用例
            chunk_size: CHUNK_SIZE
            evaluate: 是否进行 LLM 评估

        Returns:
            (AnswerResult, EvaluationResult)
        """
        self._init_llms()

        # 准备文档
        documents = self._prepare_documents(test_case['documents'], chunk_size)

        # 生成回答
        print(f"  生成回答中 (CHUNK_SIZE={chunk_size})...")
        answer, latency, length = self._generate_answer(
            test_case['query'],
            documents
        )

        answer_result = AnswerResult(
            chunk_size=chunk_size,
            query=test_case['query'],
            answer=answer,
            latency_ms=latency,
            answer_length=length,
            citation_count=answer.count('[') // 2,  # 粗略估计
            has_citation='[' in answer
        )

        # 评估回答
        eval_result = None
        if evaluate:
            print(f"  评估回答质量中...")
            eval_result = self._evaluate_answer(
                test_case['query'],
                answer,
                test_case.get('reference_answer', ''),
                documents
            )
            eval_result.chunk_size = chunk_size

        return answer_result, eval_result

    def run_all_tests(self, evaluate: bool = True) -> Tuple[Dict, Dict]:
        """运行所有测试

        Args:
            evaluate: 是否进行 LLM 评估

        Returns:
            (answer_results, evaluation_results)
        """
        all_answers = {}
        all_evaluations = {}

        for chunk_size in self.chunk_sizes:
            print(f"\n{'='*70}")
            print(f"测试 CHUNK_SIZE = {chunk_size}")
            print(f"{'='*70}")

            answers = []
            evaluations = []

            for i, test_case in enumerate(TEST_CASES):
                print(f"\n[测试用例 {i+1}/{len(TEST_CASES)}]")
                print(f"  问题: {test_case['query'][:40]}...")

                answer_result, eval_result = self.run_single_test(
                    test_case, chunk_size, evaluate
                )

                print(f"  回答长度: {answer_result.answer_length} 字符")
                print(f"  生成延迟: {answer_result.latency_ms:.0f}ms")
                print(f"  有引用: {answer_result.has_citation}")

                if eval_result:
                    print(f"  评估 - 完整性: {eval_result.completeness}, "
                          f"准确性: {eval_result.accuracy}, "
                          f"总体: {eval_result.overall_score}")

                answers.append(answer_result)
                evaluations.append(eval_result)

            all_answers[chunk_size] = answers
            all_evaluations[chunk_size] = evaluations

        return all_answers, all_evaluations

    def print_summary(self, all_evaluations: Dict[int, List[EvaluationResult]]):
        """打印汇总报告"""
        import statistics

        print("\n" + "="*80)
        print("CHUNK_SIZE 对 qwen2.5:3b 生成回答质量影响 - 汇总报告")
        print("="*80)

        # 表头
        print(f"\n{'CHUNK_SIZE':<12} {'完整性':<8} {'准确性':<8} {'引用':<8} "
              f"{'总体':<8} {'延迟(ms)':<12} {'回答长度':<10}")
        print("-" * 70)

        summary_data = []

        for chunk_size in sorted(all_evaluations.keys()):
            evals = all_evaluations[chunk_size]

            completeness_avg = statistics.mean(e.completeness for e in evals if e)
            accuracy_avg = statistics.mean(e.accuracy for e in evals if e)
            citation_avg = statistics.mean(e.citation_correctness for e in evals if e)
            overall_avg = statistics.mean(e.overall_score for e in evals if e)

            # 获取延迟和长度（从答案结果）
            # 这里简化处理，使用占位值
            latency_avg = 0
            length_avg = 0

            print(f"{chunk_size:<12} {completeness_avg:<8.2f} {accuracy_avg:<8.2f} "
                  f"{citation_avg:<8.2f} {overall_avg:<8.2f} {latency_avg:<12} {length_avg:<10}")

            summary_data.append({
                'chunk_size': chunk_size,
                'completeness': completeness_avg,
                'accuracy': accuracy_avg,
                'citation': citation_avg,
                'overall': overall_avg,
            })

        # 找出最佳配置
        print("\n" + "="*80)
        print("分析结论：")
        print("="*80)

        best_completeness = max(summary_data, key=lambda x: x['completeness'])
        best_accuracy = max(summary_data, key=lambda x: x['accuracy'])
        best_overall = max(summary_data, key=lambda x: x['overall'])

        print(f"  - 完整性最佳: CHUNK_SIZE={best_completeness['chunk_size']} "
              f"(分数={best_completeness['completeness']:.2f})")
        print(f"  - 准确性最佳: CHUNK_SIZE={best_accuracy['chunk_size']} "
              f"(分数={best_accuracy['accuracy']:.2f})")
        print(f"  - 总体评分最佳: CHUNK_SIZE={best_overall['chunk_size']} "
              f"(分数={best_overall['overall']:.2f})")

        # 趋势分析
        print("\n" + "="*80)
        print("趋势分析：")
        print("="*80)

        # 检查是否有单调趋势
        first_half = sum(1 for s in summary_data[:len(summary_data)//2] if s['overall'] >= 3) / len(summary_data)//2
        second_half = sum(1 for s in summary_data[len(summary_data)//2:] if s['overall'] >= 3) / (len(summary_data) - len(summary_data)//2)

        if first_half > second_half:
            print("  - 较小 CHUNK_SIZE 的回答质量更稳定")
        elif first_half < second_half:
            print("  - 较大 CHUNK_SIZE 的回答质量更稳定")
        else:
            print("  - 不同 CHUNK_SIZE 对回答质量影响不明显")

        # 分析引用质量
        citation_scores = [s['citation'] for s in summary_data]
        if citation_scores[0] > citation_scores[-1]:
            print("  - 较小 CHUNK_SIZE 的引用准确性更高（信息集中）")
        elif citation_scores[0] < citation_scores[-1]:
            print("  - 较大 CHUNK_SIZE 的引用准确性更高（上下文完整）")

        print("\n" + "="*80)
        print("建议：")
        print("="*80)
        print(f"  - 当前配置 CHUNK_SIZE=500 的总体评分: "
              f"{next((s['overall'] for s in summary_data if s['chunk_size'] == 500), 'N/A'):.2f}")
        print("  - 如发现回答不完整：可尝试减小 CHUNK_SIZE（如 300-400）")
        print("  - 如发现回答有幻觉：可尝试增大 CHUNK_SIZE（如 600-800）以增加上下文")
        print("  - 如引用经常错误：可尝试减小 CHUNK_SIZE 使每个 chunk 更精确")

    def print_detailed_answers(self, all_answers: Dict[int, List[AnswerResult]]):
        """打印详细回答对比"""
        print("\n" + "="*80)
        print("详细回答对比（同一问题，不同 CHUNK_SIZE）")
        print("="*80)

        for i, test_case in enumerate(TEST_CASES[:2]):  # 只显示前2个
            print(f"\n{'='*70}")
            print(f"[问题 {i+1}] {test_case['query']}")
            print(f"{'='*70}")

            for chunk_size in self.chunk_sizes:
                if chunk_size in all_answers and i < len(all_answers[chunk_size]):
                    result = all_answers[chunk_size][i]
                    print(f"\n--- CHUNK_SIZE={chunk_size} ---")
                    print(f"长度: {result.answer_length} 字符 | "
                          f"延迟: {result.latency_ms:.0f}ms | "
                          f"有引用: {result.has_citation}")
                    print(f"回答:\n{result.answer[:500]}{'...' if len(result.answer) > 500 else ''}")


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="测试 CHUNK_SIZE 对生成回答质量的影响")
    parser.add_argument("--chunk-sizes", "-c",
                       nargs="+",
                       type=int,
                       default=[200, 300, 400, 500, 600, 800, 1000],
                       help="要测试的 CHUNK_SIZE 列表")
    parser.add_argument("--skip-eval", "-s",
                       action="store_true",
                       help="跳过 LLM 评估（加速测试）")
    parser.add_argument("--show-answers", "-a",
                       action="store_true",
                       help="显示详细回答对比")
    args = parser.parse_args()

    tester = ChunkSizeAnswerQualityTester(chunk_sizes=args.chunk_sizes)

    print("="*80)
    print("CHUNK_SIZE 对 qwen2.5:3b 生成回答质量影响测试")
    print("="*80)
    print(f"测试 CHUNK_SIZE: {tester.chunk_sizes}")
    print(f"测试用例数: {len(TEST_CASES)}")
    print(f"每用例文档数: {len(TEST_CASES[0]['documents'])}")
    print(f"LLM 评估: {'启用' if not args.skip_eval else '跳过'}")
    print("="*80)

    all_answers, all_evaluations = tester.run_all_tests(evaluate=not args.skip_eval)
    tester.print_summary(all_evaluations)

    if args.show_answers:
        tester.print_detailed_answers(all_answers)


if __name__ == "__main__":
    main()

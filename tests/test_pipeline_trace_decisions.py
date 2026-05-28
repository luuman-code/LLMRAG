"""
Pipeline Trace 决策日志增强效果测试脚本

测试目标：
1. 验证 HyDE.classify_query_type_with_trace() 返回完整的 trace 数据
2. 验证 FineRanker._analyze_answer_presence_semantic_with_trace() 返回完整的 trace 数据
3. 验证 QueryRewrite.rewrite_with_trace() 返回完整的 trace 数据
4. 验证各 trace 字段的完整性和正确性

运行方式：
    python tests/test_pipeline_trace_decisions.py
    python tests/test_pipeline_trace_decisions.py --verbose

验证内容：
- trace 结构完整性
- 必填字段存在性检查
- prompt 和 raw_llm_response 记录验证
- variant_sources 来源追踪验证
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime
from typing import Dict, Any, List

# 添加项目根目录到 path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import rag_config, model_config
from retrieval.hyde import HyDE
from retrieval.fine_ranker import FineRanker
from retrieval.query_rewrite import QueryRewrite


class TraceDecisionTester:
    """Pipeline Trace 决策日志测试器"""

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.hyde = HyDE()
        self.fine_ranker = FineRanker()
        self.query_rewrite = QueryRewrite()
        self.results = {
            "hyde": {"passed": 0, "failed": 0, "errors": []},
            "fine_ranker": {"passed": 0, "failed": 0, "errors": []},
            "query_rewrite": {"passed": 0, "failed": 0, "errors": []}
        }
        self.details = []

    def run_all_tests(self):
        """运行所有测试"""
        print("=" * 70)
        print("Pipeline Trace 决策日志增强效果测试")
        print("=" * 70)

        # 1. 测试 HyDE.classify_query_type_with_trace()
        print("\n[1/3] 测试 HyDE.classify_query_type_with_trace()...")
        self._test_hyde_trace()

        # 2. 测试 FineRanker._analyze_answer_presence_semantic_with_trace()
        print("\n[2/3] 测试 FineRanker._analyze_answer_presence_semantic_with_trace()...")
        self._test_fine_ranker_trace()

        # 3. 测试 QueryRewrite.rewrite_with_trace()
        print("\n[3/3] 测试 QueryRewrite.rewrite_with_trace()...")
        self._test_query_rewrite_trace()

        # 打印汇总
        self._print_summary()

        return self.results

    def _test_hyde_trace(self):
        """测试 HyDE 分类 trace"""
        test_queries = [
            ("什么是RAG？", "factual"),
            ("为什么太阳会发光？", "reasoning"),
            ("如何安装Python？", "factual"),
            ("通货膨胀对普通人有什么影响？", "reasoning"),
        ]

        for query, expected_type in test_queries:
            try:
                result = self.hyde.classify_query_type_with_trace(query)

                # 验证返回结构
                failures = self._validate_hyde_trace(result, query, expected_type)

                if failures:
                    self.results["hyde"]["failed"] += 1
                    self.results["hyde"]["errors"].append(f"Query: {query[:30]}... - {failures}")
                    print(f"  ✗ {query[:40]}... - 失败")
                else:
                    self.results["hyde"]["passed"] += 1
                    print(f"  ✓ {query[:40]}... - 通过")

                if self.verbose and failures:
                    for f in failures:
                        print(f"      - {f}")

            except Exception as e:
                self.results["hyde"]["failed"] += 1
                self.results["hyde"]["errors"].append(f"Query: {query[:30]}... - Exception: {str(e)}")
                print(f"  ✗ {query[:40]}... - 异常: {str(e)}")

    def _validate_hyde_trace(self, result: Dict[str, Any], query: str, expected_type: str) -> List[str]:
        """验证 HyDE trace 结构"""
        failures = []

        # 1. 检查顶层结构
        if "classification" not in result:
            failures.append("缺少 'classification' 字段")
        if "trace" not in result:
            failures.append("缺少 'trace' 字段")
            return failures  # 后续检查无法进行

        # 2. 检查 classification 值
        if result.get("classification") not in ["factual", "reasoning"]:
            failures.append(f"classification 值无效: {result.get('classification')}")

        # 3. 检查 trace 字段完整性
        trace = result["trace"]
        required_fields = ["query", "strategy_version", "prompt", "raw_llm_response",
                          "classification_result", "generation_time_ms"]

        for field in required_fields:
            if field not in trace:
                failures.append(f"trace 缺少字段: {field}")

        # 4. 检查 prompt 是否包含查询
        if trace.get("prompt") and query not in trace.get("prompt", "") and query[:5] not in trace.get("prompt", ""):
            failures.append(f"prompt 未包含原始查询")

        # 5. 检查 raw_llm_response 是否非空
        if not trace.get("raw_llm_response"):
            failures.append("raw_llm_response 为空")

        # 6. 检查 generation_time_ms 是否合理
        if trace.get("generation_time_ms", 0) < 0:
            failures.append("generation_time_ms 不能为负数")

        # 记录详情
        self.details.append({
            "module": "hyde",
            "query": query,
            "expected_type": expected_type,
            "classification": result.get("classification"),
            "trace_fields": list(trace.keys()) if trace else [],
            "failures": failures
        })

        return failures

    def _test_fine_ranker_trace(self):
        """测试 FineRanker has_answer trace"""
        # 准备测试数据
        test_cases = [
            {
                "query": "课程设计的难度系数是多少？",
                "docs": [
                    {"content": "题目1的难度系数是0.75，题目2的难度系数是0.82。", "metadata": {"chunk_id": "doc_1"}},
                    {"content": "长整数存储通常使用链表或数组数据结构实现。", "metadata": {"chunk_id": "doc_2"}},
                    {"content": "评分采用等级制，分为优秀、良好、中等、及格和不及格五个等级。", "metadata": {"chunk_id": "doc_3"}},
                ],
                "expected_has_answer": [True, False, False]  # doc_1 有答案，其他没有
            },
            {
                "query": "二叉树的遍历方法有哪些？",
                "docs": [
                    {"content": "二叉树的遍历方法包括前序遍历、中序遍历和后序遍历。", "metadata": {"chunk_id": "doc_4"}},
                    {"content": "链表是一种线性数据结构。", "metadata": {"chunk_id": "doc_5"}},
                ],
                "expected_has_answer": [True, False]
            }
        ]

        for i, test_case in enumerate(test_cases):
            query = test_case["query"]
            docs = test_case["docs"]

            try:
                # 构建 doc_contents 格式
                doc_contents = []
                for idx, doc in enumerate(docs):
                    content = doc['content'][:600] if len(doc['content']) > 600 else doc['content']
                    doc_contents.append({
                        'index': idx,
                        'content': content,
                        'original': doc
                    })

                result = self.fine_ranker._analyze_answer_presence_semantic_with_trace(query, doc_contents)

                # 验证返回结构
                failures = self._validate_fine_ranker_trace(result, query, doc_contents)

                if failures:
                    self.results["fine_ranker"]["failed"] += 1
                    self.results["fine_ranker"]["errors"].append(f"Query: {query[:30]}... - {failures}")
                    print(f"  ✗ {query[:40]}... - 失败")
                else:
                    self.results["fine_ranker"]["passed"] += 1
                    print(f"  ✓ {query[:40]}... - 通过")

                if self.verbose and failures:
                    for f in failures:
                        print(f"      - {f}")

            except Exception as e:
                self.results["fine_ranker"]["failed"] += 1
                self.results["fine_ranker"]["errors"].append(f"Query: {query[:30]}... - Exception: {str(e)}")
                print(f"  ✗ {query[:40]}... - 异常: {str(e)}")

    def _validate_fine_ranker_trace(self, result: Dict[str, Any], query: str, doc_contents: List[dict]) -> List[str]:
        """验证 FineRanker trace 结构"""
        failures = []

        # 1. 检查顶层结构
        if "results" not in result:
            failures.append("缺少 'results' 字段")
        if "trace" not in result:
            failures.append("缺少 'trace' 字段")
            return failures

        # 2. 检查 results 结构
        results = result["results"]
        if not isinstance(results, dict):
            failures.append(f"results 应为 dict 类型，实际: {type(results)}")

        # 3. 检查 trace 字段完整性
        trace = result["trace"]
        required_fields = ["query", "prompt", "raw_llm_response", "num_docs", "judgments"]

        for field in required_fields:
            if field not in trace:
                failures.append(f"trace 缺少字段: {field}")

        # 4. 检查 prompt 是否包含查询和文档
        if trace.get("prompt"):
            prompt = trace.get("prompt")
            if query[:5] not in prompt:
                failures.append("prompt 未包含原始查询")
            if "文档" not in prompt and "doc" not in prompt.lower():
                failures.append("prompt 未包含文档信息")

        # 5. 检查 judgments 列表
        judgments = trace.get("judgments", [])
        if len(judgments) != len(doc_contents):
            failures.append(f"judgments 数量 ({len(judgments)}) 与文档数量 ({len(doc_contents)}) 不匹配")

        # 6. 检查每个 judgment 的结构
        for j in judgments:
            if "doc_index" not in j:
                failures.append("judgment 缺少 doc_index")
            if "judgment" not in j:
                failures.append("judgment 缺少 judgment 字段")
            if j.get("judgment") not in ["Y", "N", True, False]:
                failures.append(f"judgment 值无效: {j.get('judgment')}")

        # 记录详情
        self.details.append({
            "module": "fine_ranker",
            "query": query,
            "num_docs": len(doc_contents),
            "trace_fields": list(trace.keys()) if trace else [],
            "num_judgments": len(judgments),
            "failures": failures
        })

        return failures

    def _test_query_rewrite_trace(self):
        """测试 QueryRewrite trace"""
        test_queries = [
            "什么是RAG？",
            "如何实现长整数运算？",
            "请解释二叉搜索树的概念",
        ]

        for query in test_queries:
            try:
                result = self.query_rewrite.rewrite_with_trace(query)

                # 验证返回结构
                failures = self._validate_query_rewrite_trace(result, query)

                if failures:
                    self.results["query_rewrite"]["failed"] += 1
                    self.results["query_rewrite"]["errors"].append(f"Query: {query[:30]}... - {failures}")
                    print(f"  ✗ {query[:40]}... - 失败")
                else:
                    self.results["query_rewrite"]["passed"] += 1
                    print(f"  ✓ {query[:40]}... - 通过")

                if self.verbose and failures:
                    for f in failures:
                        print(f"      - {f}")

            except Exception as e:
                self.results["query_rewrite"]["failed"] += 1
                self.results["query_rewrite"]["errors"].append(f"Query: {query[:30]}... - Exception: {str(e)}")
                print(f"  ✗ {query[:40]}... - 异常: {str(e)}")

    def _validate_query_rewrite_trace(self, result: Dict[str, Any], query: str) -> List[str]:
        """验证 QueryRewrite trace 结构"""
        failures = []

        # 1. 检查顶层结构
        if "variants" not in result:
            failures.append("缺少 'variants' 字段")
        if "trace" not in result:
            failures.append("缺少 'trace' 字段")
            return failures

        # 2. 检查 variants
        variants = result["variants"]
        if not variants:
            failures.append("variants 列表为空")
        if variants and variants[0] != query:
            failures.append(f"第一个变体应为原始查询，实际: {variants[0]}")

        # 3. 检查 trace 字段完整性
        trace = result["trace"]
        required_fields = ["original_query", "num_variants_requested", "num_variants_returned",
                          "total_generation_time_ms", "variant_sources"]

        for field in required_fields:
            if field not in trace:
                failures.append(f"trace 缺少字段: {field}")

        # 4. 检查 num_variants_returned
        if trace.get("num_variants_returned", 0) != len(variants):
            failures.append(f"num_variants_returned ({trace.get('num_variants_returned')}) 与实际 variants 数量 ({len(variants)}) 不匹配")

        # 5. 检查 variant_sources
        variant_sources = trace.get("variant_sources", [])
        if len(variant_sources) != len(variants):
            failures.append(f"variant_sources 数量 ({len(variant_sources)}) 与 variants 数量 ({len(variants)}) 不匹配")

        # 6. 检查第一个变体来源（应为 original_query）
        if variant_sources:
            if variant_sources[0].get("source") != "original_query":
                failures.append("第一个变体来源应为 'original_query'")
            if not variant_sources[0].get("is_original"):
                failures.append("第一个变体应标记为 is_original=True")

        # 7. 检查 generation_time_ms
        if trace.get("total_generation_time_ms", 0) < 0:
            failures.append("total_generation_time_ms 不能为负数")

        # 8. 检查后续变体来源（应为 llm_generation）
        for i, vs in enumerate(variant_sources[1:], 1):
            if vs.get("source") != "llm_generation":
                failures.append(f"第 {i+1} 个变体来源应为 'llm_generation'")

        # 记录详情
        self.details.append({
            "module": "query_rewrite",
            "query": query,
            "num_variants": len(variants),
            "variant_sources": [vs.get("source") for vs in variant_sources],
            "failures": failures
        })

        return failures

    def _print_summary(self):
        """打印测试汇总"""
        print("\n" + "=" * 70)
        print("测试汇总")
        print("=" * 70)

        total_passed = sum(r["passed"] for r in self.results.values())
        total_failed = sum(r["failed"] for r in self.results.values())
        total_tests = total_passed + total_failed

        print(f"\n总测试数: {total_tests}")
        print(f"通过: {total_passed}")
        print(f"失败: {total_failed}")

        print("\n各模块详情:")
        for module, stats in self.results.items():
            status = "✓" if stats["failed"] == 0 else "✗"
            print(f"  {status} {module}: {stats['passed']}/{stats['passed'] + stats['failed']} 通过")

        if self.results["hyde"]["errors"]:
            print("\nHyDE 错误:")
            for err in self.results["hyde"]["errors"][:3]:
                print(f"  - {err[:100]}...")

        if self.results["fine_ranker"]["errors"]:
            print("\nFineRanker 错误:")
            for err in self.results["fine_ranker"]["errors"][:3]:
                print(f"  - {err[:100]}...")

        if self.results["query_rewrite"]["errors"]:
            print("\nQueryRewrite 错误:")
            for err in self.results["query_rewrite"]["errors"][:3]:
                print(f"  - {err[:100]}...")

        # 保存详细结果
        self._save_results()

    def _save_results(self):
        """保存测试结果到 JSON 文件"""
        output_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "testRAG",
            "results"
        )
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(output_dir, f"pipeline_trace_decisions_test_{timestamp}.json")

        output_data = {
            "test_time": datetime.now().isoformat(),
            "summary": {
                "total_passed": sum(r["passed"] for r in self.results.values()),
                "total_failed": sum(r["failed"] for r in self.results.values()),
            },
            "module_results": self.results,
            "details": self.details
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)

        print(f"\n详细结果已保存到: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Pipeline Trace 决策日志增强效果测试")
    parser.add_argument("--verbose", "-v", action="store_true", help="显示详细输出")
    args = parser.parse_args()

    tester = TraceDecisionTester(verbose=args.verbose)
    results = tester.run_all_tests()

    # 返回退出码
    total_failed = sum(r["failed"] for r in results.values())
    sys.exit(0 if total_failed == 0 else 1)


if __name__ == "__main__":
    main()

"""
测试脚本：验证 pipeline_trace 数据采集功能

运行方式:
    python tests/test_pipeline_trace.py

验证内容:
1. pipeline_trace 字段是否存在且非空
2. 各阶段耗时细项是否记录
3. 查询重写变体列表是否记录
4. 候选文档数量（融合前后）是否记录
5. 粗排排名和精排排名是否记录
6. 精排相对粗排的排名变化是否计算
7. HyDE 触发情况是否记录
8. 补充检索触发情况是否记录
"""

import json
import os
import sys
import time
from datetime import datetime

# 添加项目根目录到 path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from main import RAGPipeline, RAGResult


class PipelineTraceTester:
    """Pipeline Trace 测试器"""

    def __init__(self):
        self.rag = RAGPipeline()
        self.results = []
        self.passed = 0
        self.failed = 0
        self.errors = []

    def run_tests(self, test_questions: list, doc_path: str = None):
        """运行所有测试

        Args:
            test_questions: 测试问题列表
            doc_path: 可选，文档路径用于索引
        """
        print("=" * 60)
        print("Pipeline Trace 数据采集测试")
        print("=" * 60)

        # 索引文档
        if doc_path and os.path.exists(doc_path):
            print(f"\n[1] 索引文档: {doc_path}")
            result = self.rag.index_document(doc_path)
            print(f"    索引结果: {result.get('message', result)}")
        else:
            # 尝试查找测试数据集
            default_doc = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "testRAG",
                "datasets",
                "test_document.docx"
            )
            if os.path.exists(default_doc):
                print(f"\n[1] 索引默认文档")
                self.rag.index_document(default_doc)

        print(f"\n[2] 运行 {len(test_questions)} 个测试问题...")
        print("-" * 60)

        for i, question in enumerate(test_questions, 1):
            print(f"\n问题 {i}: {question[:50]}...")
            try:
                result = self.rag.query(question)
                test_result = self.validate_pipeline_trace(result, question, i)
                self.results.append(test_result)

                if test_result["all_passed"]:
                    self.passed += 1
                    print(f"    ✓ 通过 ({result.pipeline_trace.get('stages', {}).get('total_ms', 0):.0f}ms)")
                else:
                    self.failed += 1
                    print(f"    ✗ 失败")
                    for err in test_result["failures"]:
                        print(f"      - {err}")

            except Exception as e:
                self.failed += 1
                self.errors.append(f"问题 {i}: {str(e)}")
                print(f"    ✗ 错误: {str(e)}")

        self.print_summary()

    def validate_pipeline_trace(self, result: RAGResult, question: str, qid: int) -> dict:
        """验证 pipeline_trace 数据

        Returns:
            包含验证结果的字典
        """
        failures = []
        trace = result.pipeline_trace

        # 1. 检查 pipeline_trace 是否存在
        if not trace:
            failures.append("pipeline_trace 为空或不存在")
            return {"all_passed": False, "failures": failures}

        # 2. 检查各阶段耗时
        stages = trace.get("stages", {})
        required_stages = [
            "rewrite_ms", "retrieval_ms", "coarse_ranking_ms",
            "fine_ranking_ms", "generation_ms", "total_ms"
        ]
        for stage in required_stages:
            if stage not in stages:
                failures.append(f"缺少阶段耗时: {stage}")

        # 3. 检查查询重写变体
        if not trace.get("rewrite_queries"):
            failures.append("查询重写变体列表为空")

        # 4. 检查候选文档数量
        if trace.get("candidate_count_before_dedup", 0) == 0:
            failures.append("融合前候选文档数量为0")
        if trace.get("candidate_count_after_dedup", 0) == 0:
            failures.append("融合后候选文档数量为0")

        # 5. 检查粗排排名
        coarse_ranking = trace.get("coarse_ranking", [])
        if not coarse_ranking:
            failures.append("粗排排名列表为空")
        else:
            for item in coarse_ranking:
                if "coarse_score" not in item:
                    failures.append("粗排结果缺少 coarse_score")
                    break

        # 6. 检查精排排名
        fine_ranking = trace.get("fine_ranking", [])
        if not fine_ranking:
            failures.append("精排排名列表为空")
        else:
            for item in fine_ranking:
                if "relevance_score" not in item:
                    failures.append("精排结果缺少 relevance_score")
                    break

        # 7. 检查排名变化计算
        if coarse_ranking and fine_ranking:
            # 检查是否至少有部分文档有 rank_change
            rank_changes = [item.get("rank_change") for item in fine_ranking
                          if item.get("coarse_rank") is not None]
            if not any(r is not None for r in rank_changes):
                failures.append("排名变化未正确计算")

        # 8. 检查 HyDE 触发标识
        if "hyde_triggered" not in trace:
            failures.append("缺少 hyde_triggered 字段")

        # 9. 检查补充检索触发标识
        if "supplement_triggered" not in trace:
            failures.append("缺少 supplement_triggered 字段")

        return {
            "question_id": qid,
            "question": question,
            "all_passed": len(failures) == 0,
            "failures": failures,
            "trace": trace
        }

    def print_summary(self):
        """打印测试汇总"""
        print("\n" + "=" * 60)
        print("测试汇总")
        print("=" * 60)
        print(f"总问题数: {len(self.results)}")
        print(f"通过: {self.passed}")
        print(f"失败: {self.failed}")
        print(f"错误: {len(self.errors)}")

        if self.errors:
            print("\n运行时错误:")
            for err in self.errors:
                print(f"  - {err}")

        if self.failed > 0:
            print("\n失败详情:")
            for r in self.results:
                if not r["all_passed"]:
                    print(f"  问题 {r['question_id']}: {', '.join(r['failures'])}")

        # 打印详细统计
        self.print_statistics()

    def print_statistics(self):
        """打印 pipeline_trace 统计数据"""
        if not self.results:
            return

        print("\n" + "-" * 60)
        print("Pipeline Trace 统计")
        print("-" * 60)

        # 收集各阶段耗时
        all_stages = {}
        hyde_triggered_count = 0
        supplement_triggered_count = 0
        total_rank_changes = []

        for r in self.results:
            if not r["all_passed"]:
                continue
            trace = r["trace"]
            stages = trace.get("stages", {})

            for stage, ms in stages.items():
                if stage not in all_stages:
                    all_stages[stage] = []
                all_stages[stage].append(ms)

            if trace.get("hyde_triggered"):
                hyde_triggered_count += 1
            if trace.get("supplement_triggered"):
                supplement_triggered_count += 1

            for item in trace.get("fine_ranking", []):
                if item.get("rank_change") is not None:
                    total_rank_changes.append(item["rank_change"])

        if all_stages:
            print("\n各阶段平均耗时 (ms):")
            for stage in ["hyde_decision_ms", "rewrite_ms", "retrieval_ms",
                         "coarse_ranking_ms", "fine_ranking_ms", "supplement_ms",
                         "generation_ms", "total_ms"]:
                if stage in all_stages and all_stages[stage]:
                    avg = sum(all_stages[stage]) / len(all_stages[stage])
                    print(f"  {stage}: {avg:.1f}")

        print(f"\nHyDE 触发次数: {hyde_triggered_count}/{len(self.results)}")
        print(f"补充检索触发次数: {supplement_triggered_count}/{len(self.results)}")

        if total_rank_changes:
            avg_change = sum(total_rank_changes) / len(total_rank_changes)
            positive = sum(1 for c in total_rank_changes if c > 0)
            negative = sum(1 for c in total_rank_changes if c < 0)
            print(f"\n排名变化统计 (共 {len(total_rank_changes)} 个文档):")
            print(f"  平均变化: {avg_change:+.1f}")
            print(f"  排名提升 (正数): {positive}")
            print(f"  排名下降 (负数): {negative}")

    def save_detailed_results(self, output_path: str = None):
        """保存详细测试结果到 JSON 文件"""
        if output_path is None:
            output_dir = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "testRAG",
                "results"
            )
            os.makedirs(output_dir, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = os.path.join(output_dir, f"pipeline_trace_test_{timestamp}.json")

        output_data = {
            "test_time": datetime.now().isoformat(),
            "summary": {
                "total": len(self.results),
                "passed": self.passed,
                "failed": self.failed,
                "errors": len(self.errors)
            },
            "errors": self.errors,
            "results": [
                {
                    "question_id": r["question_id"],
                    "question": r["question"],
                    "passed": r["all_passed"],
                    "failures": r["failures"],
                    "pipeline_trace": r["trace"]
                }
                for r in self.results
            ]
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)

        print(f"\n详细结果已保存到: {output_path}")
        return output_path


def run_integration_test():
    """运行集成测试，使用实际测试数据集"""
    # 查找测试数据集
    dataset_paths = [
        os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "testRAG", "datasets",
            "数据结构课程设计要求与选题_test_set.json"
        )
    ]

    dataset_path = None
    for path in dataset_paths:
        if os.path.exists(path):
            dataset_path = path
            break

    if not dataset_path:
        print("警告: 未找到测试数据集，使用简单测试问题")
        test_questions = [
            "什么是链表？",
            "请解释二叉树的概念",
            "排序算法有哪些？"
        ]
        doc_path = None
    else:
        with open(dataset_path, 'r', encoding='utf-8') as f:
            dataset = json.load(f)
        test_questions = [q["question"] for q in dataset.get("questions", [])[:5]]
        doc_path = dataset.get("metadata", {}).get("document_path")
        if doc_path and not os.path.exists(doc_path):
            doc_path = None

    tester = PipelineTraceTester()
    tester.run_tests(test_questions, doc_path)
    tester.save_detailed_results()


if __name__ == "__main__":
    run_integration_test()

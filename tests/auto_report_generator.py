"""
自动报告生成器
直接拼装已有数据（测试集、测试结果、评分、元数据）生成 Markdown 格式报告。
不调用 LLM，纯数据组装。
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime


class AutoReportGenerator:
    """自动报告生成器"""

    def __init__(self):
        pass

    def generate(
        self,
        metadata_path: str,
        results_path: str,
        scores_path: str = None,
        dataset_path: str = None,
        output_path: str = None
    ) -> str:
        """组装数据生成报告

        Args:
            metadata_path: 测试集元数据文件路径
            results_path: 测试结果文件路径
            scores_path: 评分结果文件路径（可选）
            dataset_path: 测试集文件路径（包含key_points等元数据，可选）
            output_path: 报告输出路径（可选）

        Returns:
            生成的报告内容（Markdown 格式）
        """
        # 读取数据文件
        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)

        with open(results_path, 'r', encoding='utf-8') as f:
            results = json.load(f)

        scores = None
        if scores_path and os.path.exists(scores_path):
            with open(scores_path, 'r', encoding='utf-8') as f:
                scores = json.load(f)

        dataset = None
        if dataset_path and os.path.exists(dataset_path):
            with open(dataset_path, 'r', encoding='utf-8') as f:
                dataset = json.load(f)

        # 构建报告
        report_content = self._build_report(metadata, results, scores, dataset)

        # 保存报告
        if output_path:
            output_dir = os.path.dirname(output_path)
            if output_dir:  # 只有当有目录路径时才创建目录
                os.makedirs(output_dir, exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(report_content)

        return report_content

    def _build_report(
        self,
        metadata: Dict,
        results: Dict,
        scores: Dict = None,
        dataset: Dict = None
    ) -> str:
        """构建报告

        Args:
            metadata: 测试集元数据
            results: 测试结果
            scores: 评分结果（可选）
            dataset: 测试集数据（包含key_points等，可选）

        Returns:
            Markdown 格式的报告内容
        """
        sections = []

        # 1. 报告头部
        sections.extend(self._build_header(metadata, results))

        # 2. 评分配置
        sections.extend(self._build_scoring_config(metadata, scores))

        # 3. 整体性能分析
        sections.extend(self._build_performance_analysis(results, scores))

        # 4. 增强分析（需要dataset）
        if dataset:
            sections.extend(self._build_key_points_analysis(dataset, scores))
            sections.extend(self._build_rag_aspects_analysis(dataset, scores))
            # 新增：基于 pipeline_trace 的细粒度诊断
            sections.extend(self._build_pipeline_diagnosis(results, scores))
            # 新增：专项机制触发率统计
            sections.extend(self._build_mechanism_trigger_stats(dataset, results, scores))
            sections.extend(self._build_root_cause_analysis(dataset, results, scores))

        # 5. 按文件类型分析
        sections.extend(self._build_document_type_section(metadata, results))

        # 6. 详细测试结果
        sections.extend(self._build_detailed_results(results, scores, dataset))

        # 7. 结论
        sections.extend(self._build_conclusion(results, scores, dataset))

        # 8. 白盒验证报告（新增）
        sections.extend(self._build_white_box_report(results, dataset))

        return "\n\n".join(sections)

    def _build_header(self, metadata: Dict, results: Dict = None) -> List[str]:
        """组装报告头部：测试概览"""
        lines = [
            "# RAG 知识库测试分析报告",
            "",
            "## 一、测试概览",
            ""
        ]

        # 测试时间 - 优先从 results 的 version_snapshot 获取实际测试执行时间
        test_time = None
        if results:
            test_time = results.get("metadata", {}).get("version_snapshot", {}).get("test_time")

        # 如果 results 中没有，则从 metadata 获取（向后兼容）
        if not test_time:
            test_time = metadata.get("test_time", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

        lines.append(f"**测试时间**: {test_time}")
        lines.append("")

        # 文档信息
        documents = metadata.get("test_documents", [])
        if documents:
            lines.append("**测试文档**:")
            for doc in documents:
                lines.append(f"- {doc}")
            lines.append("")

        # 文档类型统计
        doc_types = metadata.get("document_types", {})
        if doc_types:
            lines.append("**文档类型分布**:")
            for doc_type, count in doc_types.items():
                lines.append(f"- {doc_type}: {count} 个文档")
            lines.append("")

        # 分块策略配置
        chunking_config = metadata.get("chunking_config", {})
        if chunking_config:
            lines.append("**分块策略配置**:")
            lines.append(f"- CHUNK_SIZE: {chunking_config.get('CHUNK_SIZE', 'N/A')}")
            lines.append(f"- CHUNK_OVERLAP: {chunking_config.get('CHUNK_OVERLAP', 'N/A')}")
            lines.append("")

        # 测试集统计
        questions = metadata.get("questions", [])
        lines.append("**测试集统计**:")
        lines.append(f"- 总问题数: {len(questions)}")

        # 问题类型分布
        type_dist = {}
        difficulty_dist = {}
        for q in questions:
            q_type = q.get("question_type", "unknown")
            difficulty = q.get("difficulty", "unknown")
            type_dist[q_type] = type_dist.get(q_type, 0) + 1
            difficulty_dist[difficulty] = difficulty_dist.get(difficulty, 0) + 1

        if type_dist:
            lines.append("- 问题类型分布:")
            for t, count in sorted(type_dist.items()):
                lines.append(f"  - {t}: {count} 题")

        if difficulty_dist:
            lines.append("- 难度分布:")
            for d, count in sorted(difficulty_dist.items()):
                lines.append(f"  - {d}: {count} 题")

        return lines

    def _build_scoring_config(self, metadata: Dict, scores: Dict = None) -> List[str]:
        """组装评分配置部分"""
        lines = [
            "",
            "## 二、评分配置",
            "",
            "### 评分指标",
            "",
            "| 指标 | 说明 | 权重 |",
            "|------|------|------|",
            "| relevance | 回答与问题的相关程度 | 25% |",
            "| efficiency | 检索效率和回答效率 | 25% |",
            "| answer_quality | 答案质量（准确性、完整性） | 25% |",
            "| retrieval_quality | 检索结果的相关性 | 25% |",
            ""
        ]

        # 评分模式
        scoring_mode = metadata.get("scoring_mode", "unknown")
        lines.append("### 评分模式")
        lines.append("")
        lines.append(f"**评分模式**: {scoring_mode}")

        if scores and "batch_info" in scores:
            batch_info = scores["batch_info"]
            if scoring_mode == "local":
                lines.append(f"- Batch Size: {batch_info.get('batch_size', 'N/A')}")
                lines.append(f"- LLM Model: {batch_info.get('model', 'N/A')}")
            else:
                lines.append(f"- Provider: {batch_info.get('provider', 'N/A')}")
                lines.append(f"- Model: {batch_info.get('model', 'N/A')}")

        return lines

    def _build_performance_analysis(
        self,
        results: Dict,
        scores: Dict = None
    ) -> List[str]:
        """组装性能分析：耗时指标统计"""
        lines = [
            "",
            "## 三、整体性能分析",
            ""
        ]

        # 按指标统计
        lines.append("### 3.1 按指标统计")
        lines.append("")

        if scores and "scores" in scores:
            scores_list = scores["scores"]
            if scores_list:
                avg_relevance = sum(s.get("relevance", 0) for s in scores_list) / len(scores_list)
                avg_efficiency = sum(s.get("efficiency", 0) for s in scores_list) / len(scores_list)
                avg_answer_quality = sum(s.get("answer_quality", 0) for s in scores_list) / len(scores_list)
                avg_retrieval_quality = sum(s.get("retrieval_quality", 0) for s in scores_list) / len(scores_list)
                avg_total = sum(s.get("total_score", 0) for s in scores_list) / len(scores_list)

                lines.append("| 指标 | 平均分 | 最高分 | 最低分 |")
                lines.append("|------|--------|--------|--------|")

                for metric, avg in [
                    ("relevance", avg_relevance),
                    ("efficiency", avg_efficiency),
                    ("answer_quality", avg_answer_quality),
                    ("retrieval_quality", avg_retrieval_quality)
                ]:
                    max_val = max(s.get(metric, 0) for s in scores_list)
                    min_val = min(s.get(metric, 0) for s in scores_list)
                    lines.append(f"| {metric} | {avg:.2f} | {max_val:.2f} | {min_val:.2f} |")

                lines.append("")
                lines.append(f"**整体平均得分**: {avg_total:.2f} / 10.00")

                # 得分分布
                excellent = sum(1 for s in scores_list if s.get("total_score", 0) >= 8)
                good = sum(1 for s in scores_list if 6 <= s.get("total_score", 0) < 8)
                needs_improvement = sum(1 for s in scores_list if s.get("total_score", 0) < 6)

                lines.append("")
                lines.append("**得分分布**:")
                lines.append(f"- 优秀 (≥8分): {excellent} 题 ({excellent/len(scores_list)*100:.1f}%)")
                lines.append(f"- 良好 (6-8分): {good} 题 ({good/len(scores_list)*100:.1f}%)")
                lines.append(f"- 需改进 (<6分): {needs_improvement} 题 ({needs_improvement/len(scores_list)*100:.1f}%)")
        else:
            lines.append("*暂无评分数据*")

        # 性能耗时分析
        lines.extend(self._build_timing_analysis(results))

        # 按类别统计
        lines.extend(self._build_category_stats(results, scores))

        # 按问题类型统计
        lines.extend(self._build_question_type_stats(results, scores))

        # 按 RAG 阶段统计
        lines.extend(self._build_rag_stage_stats(results, scores))

        # 按难度统计
        lines.extend(self._build_difficulty_stats(results, scores))

        return lines

    def _build_timing_analysis(self, results: Dict) -> List[str]:
        """组装耗时分析"""
        lines = [
            "",
            "### 3.2 性能耗时分析",
            ""
        ]

        test_results = results.get("test_results", [])

        # 提取各阶段耗时
        timing_keys = [
            "stage_rewrite_ms",
            "stage_retrieval_ms",
            "stage_coarse_ranking_ms",
            "stage_fine_ranking_ms",
            "stage_supplement_ms",
            "stage_generation_ms"
        ]

        timing_stats = {}
        for key in timing_keys:
            values = []
            for r in test_results:
                metrics = r.get("metrics", {})
                if key in metrics:
                    values.append(metrics[key])
            if values:
                timing_stats[key] = {
                    "avg": sum(values) / len(values),
                    "max": max(values),
                    "min": min(values),
                    "total": sum(values)
                }

        if timing_stats:
            lines.append("| 阶段 | 平均耗时(ms) | 最大耗时(ms) | 最小耗时(ms) | 总耗时(ms) |")
            lines.append("|------|--------------|--------------|--------------|------------|")

            stage_names = {
                "stage_rewrite_ms": "查询重写",
                "stage_retrieval_ms": "多路检索",
                "stage_coarse_ranking_ms": "粗排",
                "stage_fine_ranking_ms": "精排",
                "stage_supplement_ms": "补充检索",
                "stage_generation_ms": "答案生成"
            }

            for key, stats in timing_stats.items():
                stage_name = stage_names.get(key, key)
                lines.append(
                    f"| {stage_name} | {stats['avg']:.2f} | {stats['max']:.2f} | "
                    f"{stats['min']:.2f} | {stats['total']:.2f} |"
                )

            total_avg = sum(s["avg"] for s in timing_stats.values())
            lines.append("")
            lines.append(f"**端到端平均耗时**: {total_avg:.2f} ms")
        else:
            lines.append("*暂无耗时数据*")

        return lines

    def _build_category_stats(self, results: Dict, scores: Dict = None) -> List[str]:
        """组装按类别统计 (category)"""
        lines = [
            "",
            "### 3.3 按类别统计",
            ""
        ]

        test_results = results.get("test_results", [])
        scores_map = {}
        if scores and "scores" in scores:
            for s in scores["scores"]:
                scores_map[s["question_id"]] = s

        # 按 category 分组
        category_stats = {}
        for r in test_results:
            cat = r.get("category", "unknown")
            if cat not in category_stats:
                category_stats[cat] = {"count": 0, "total_score": 0, "scores": []}

            q_id = r.get("question_id")
            score_data = scores_map.get(q_id, {})
            total_score = score_data.get("total_score", 0)

            category_stats[cat]["count"] += 1
            if total_score > 0:
                category_stats[cat]["total_score"] += total_score
                category_stats[cat]["scores"].append(total_score)

        if category_stats:
            lines.append("| 类别 | 题数 | 平均分 | 得分率 |")
            lines.append("|------|------|--------|--------|")

            for cat, stats in sorted(category_stats.items()):
                count = stats["count"]
                if stats["scores"]:
                    avg_score = stats["total_score"] / len(stats["scores"])
                    score_rate = avg_score / 10.0 * 100
                else:
                    avg_score = 0
                    score_rate = 0
                lines.append(f"| {cat} | {count} | {avg_score:.2f} | {score_rate:.1f}% |")
        else:
            lines.append("*暂无类别数据*")

        return lines

    def _build_question_type_stats(self, results: Dict, scores: Dict = None) -> List[str]:
        """组装按问题类型统计 (question_type)"""
        lines = [
            "",
            "### 3.4 按问题类型统计",
            ""
        ]

        test_results = results.get("test_results", [])
        scores_map = {}
        if scores and "scores" in scores:
            for s in scores["scores"]:
                scores_map[s["question_id"]] = s

        # 按 question_type 分组
        type_stats = {}
        for r in test_results:
            q_type = r.get("question_type", "unknown")
            if q_type not in type_stats:
                type_stats[q_type] = {"count": 0, "total_score": 0, "scores": []}

            q_id = r.get("question_id")
            score_data = scores_map.get(q_id, {})
            total_score = score_data.get("total_score", 0)

            type_stats[q_type]["count"] += 1
            if total_score > 0:
                type_stats[q_type]["total_score"] += total_score
                type_stats[q_type]["scores"].append(total_score)

        if type_stats:
            lines.append("| 问题类型 | 题数 | 平均分 | 得分率 |")
            lines.append("|----------|------|--------|--------|")

            for q_type, stats in sorted(type_stats.items()):
                count = stats["count"]
                if stats["scores"]:
                    avg_score = stats["total_score"] / len(stats["scores"])
                    score_rate = avg_score / 10.0 * 100
                else:
                    avg_score = 0
                    score_rate = 0
                lines.append(f"| {q_type} | {count} | {avg_score:.2f} | {score_rate:.1f}% |")
        else:
            lines.append("*暂无问题类型数据*")

        return lines

    def _build_rag_stage_stats(self, results: Dict, scores: Dict = None) -> List[str]:
        """组装按 RAG 阶段统计 (rag_stage)"""
        lines = [
            "",
            "### 3.5 按 RAG 阶段统计",
            ""
        ]

        test_results = results.get("test_results", [])
        scores_map = {}
        if scores and "scores" in scores:
            for s in scores["scores"]:
                scores_map[s["question_id"]] = s

        # 按 rag_stage 分组
        stage_stats = {}
        for r in test_results:
            stage = r.get("rag_stage", "unknown")
            if stage not in stage_stats:
                stage_stats[stage] = {"count": 0, "total_score": 0, "scores": []}

            q_id = r.get("question_id")
            score_data = scores_map.get(q_id, {})
            total_score = score_data.get("total_score", 0)

            stage_stats[stage]["count"] += 1
            if total_score > 0:
                stage_stats[stage]["total_score"] += total_score
                stage_stats[stage]["scores"].append(total_score)

        if stage_stats:
            lines.append("| RAG 阶段 | 题数 | 平均分 | 得分率 |")
            lines.append("|----------|------|--------|--------|")

            for stage, stats in sorted(stage_stats.items()):
                count = stats["count"]
                if stats["scores"]:
                    avg_score = stats["total_score"] / len(stats["scores"])
                    score_rate = avg_score / 10.0 * 100
                else:
                    avg_score = 0
                    score_rate = 0
                lines.append(f"| {stage} | {count} | {avg_score:.2f} | {score_rate:.1f}% |")
        else:
            lines.append("*暂无 RAG 阶段数据*")

        return lines

    def _build_difficulty_stats(self, results: Dict, scores: Dict = None) -> List[str]:
        """组装按难度统计 (difficulty)"""
        lines = [
            "",
            "### 3.6 按难度统计",
            ""
        ]

        test_results = results.get("test_results", [])
        scores_map = {}
        if scores and "scores" in scores:
            for s in scores["scores"]:
                scores_map[s["question_id"]] = s

        # 按 difficulty 分组
        difficulty_stats = {}
        for r in test_results:
            diff = r.get("difficulty", "unknown")
            if diff not in difficulty_stats:
                difficulty_stats[diff] = {"count": 0, "total_score": 0, "scores": []}

            q_id = r.get("question_id")
            score_data = scores_map.get(q_id, {})
            total_score = score_data.get("total_score", 0)

            difficulty_stats[diff]["count"] += 1
            if total_score > 0:
                difficulty_stats[diff]["total_score"] += total_score
                difficulty_stats[diff]["scores"].append(total_score)

        if difficulty_stats:
            lines.append("| 难度 | 题数 | 平均分 | 得分率 |")
            lines.append("|------|------|--------|--------|")

            # 按 easy, medium, hard 顺序排列
            order = {"easy": 0, "medium": 1, "hard": 2}
            sorted_diffs = sorted(difficulty_stats.items(), key=lambda x: order.get(x[0], 3))

            for diff, stats in sorted_diffs:
                count = stats["count"]
                if stats["scores"]:
                    avg_score = stats["total_score"] / len(stats["scores"])
                    score_rate = avg_score / 10.0 * 100
                else:
                    avg_score = 0
                    score_rate = 0
                lines.append(f"| {diff} | {count} | {avg_score:.2f} | {score_rate:.1f}% |")
        else:
            lines.append("*暂无难度数据*")

        return lines

    def _build_key_points_analysis(
        self,
        dataset: Dict,
        scores: Dict = None
    ) -> List[str]:
        """组装关键点覆盖分析"""
        lines = [
            "",
            "## 四、关键点覆盖分析",
            "",
            "*基于测试集中的 key_points 和评分理由分析答案对关键点的覆盖情况*",
            ""
        ]

        questions = dataset.get("questions", [])
        if not questions:
            lines.append("*暂无测试集问题数据*")
            return lines

        scores_map = {}
        if scores and "scores" in scores:
            for s in scores["scores"]:
                scores_map[s["question_id"]] = s

        # 分析每道题的关键点覆盖
        coverage_stats = {
            "fully_covered": [],      # 全部覆盖
            "partially_covered": [],   # 部分覆盖
            "not_covered": [],        # 未覆盖
            "unknown": []              # 无法判断
        }

        for q in questions:
            q_id = q.get("question_id")
            key_points = q.get("key_points", [])
            score_data = scores_map.get(q_id, {})
            total_score = score_data.get("total_score", 0)

            if not key_points:
                coverage_stats["unknown"].append((q, score_data))
                continue

            # 检查评分理由中是否提及关键点
            reasons = [
                score_data.get("relevance_reason", ""),
                score_data.get("answer_quality_reason", "")
            ]

            covered_count = 0
            for kp in key_points:
                # 简单检查：关键点关键词是否出现在reason中
                kp_keywords = kp.replace("(", "").replace(")", "").split()
                for keyword in kp_keywords[:2]:  # 取前两个关键词
                    if any(keyword in reason for reason in reasons):
                        covered_count += 1
                        break

            coverage_rate = covered_count / len(key_points) if key_points else 0

            if total_score >= 8:
                coverage_stats["fully_covered"].append((q, score_data, coverage_rate))
            elif total_score >= 6:
                if coverage_rate >= 0.6:
                    coverage_stats["partially_covered"].append((q, score_data, coverage_rate))
                else:
                    coverage_stats["not_covered"].append((q, score_data, coverage_rate))
            elif total_score > 0:
                coverage_stats["not_covered"].append((q, score_data, coverage_rate))
            else:
                coverage_stats["unknown"].append((q, score_data))

        # 统计关键点覆盖情况
        total_with_kp = len(questions) - len(coverage_stats["unknown"])
        if total_with_kp > 0:
            fully_count = len(coverage_stats["fully_covered"])
            partial_count = len(coverage_stats["partially_covered"])
            not_count = len(coverage_stats["not_covered"])

            lines.append(f"**关键点覆盖统计** (共 {total_with_kp} 题有关键点定义):")
            lines.append("")
            lines.append(f"- 完全覆盖: {fully_count} 题 ({fully_count/total_with_kp*100:.1f}%)")
            lines.append(f"- 部分覆盖: {partial_count} 题 ({partial_count/total_with_kp*100:.1f}%)")
            lines.append(f"- 未充分覆盖: {not_count} 题 ({not_count/total_with_kp*100:.1f}%)")
            lines.append("")

            # 按关键点数量统计
            kp_count_dist = {}
            for q in questions:
                kp_count = len(q.get("key_points", []))
                if kp_count > 0:
                    kp_count_dist[kp_count] = kp_count_dist.get(kp_count, 0) + 1

            if kp_count_dist:
                lines.append("**关键点数量分布**:")
                lines.append("| 关键点数量 | 问题数 |")
                lines.append("|------------|--------|")
                for kp_count in sorted(kp_count_dist.keys()):
                    lines.append(f"| {kp_count} | {kp_count_dist[kp_count]} |")
                lines.append("")

            # 未充分覆盖的问题示例
            if coverage_stats["not_covered"]:
                lines.append("**未充分覆盖关键点的问题示例**:")
                lines.append("")
                for q, score_data, rate in coverage_stats["not_covered"][:3]:
                    lines.append(f"- 问题 {q.get('question_id')}: {q.get('question', '')[:60]}...")
                    lines.append(f"  - 期望关键点: {q.get('key_points', [])[:3]}")
                    lines.append(f"  - 得分: {score_data.get('total_score', 0):.2f}/10")
                    lines.append("")
        else:
            lines.append("*暂无关键点数据*")

        return lines

    def _build_rag_aspects_analysis(
        self,
        dataset: Dict,
        scores: Dict = None
    ) -> List[str]:
        """组装RAG方面有效性分析"""
        lines = [
            "",
            "## 五、RAG方面有效性分析",
            "",
            "*基于 test_rag_aspects 分析各RAG环节的表现*",
            ""
        ]

        questions = dataset.get("questions", [])
        if not questions:
            lines.append("*暂无测试集问题数据*")
            return lines

        scores_map = {}
        if scores and "scores" in scores:
            for s in scores["scores"]:
                scores_map[s["question_id"]] = s

        # 按RAG方面分组统计
        aspects_stats = {}
        for q in questions:
            q_id = q.get("question_id")
            test_aspects = q.get("test_rag_aspects", [])
            score_data = scores_map.get(q_id, {})
            total_score = score_data.get("total_score", 0)

            for aspect in test_aspects:
                if aspect not in aspects_stats:
                    aspects_stats[aspect] = {
                        "count": 0,
                        "total_score": 0,
                        "relevance_scores": [],
                        "efficiency_scores": [],
                        "answer_quality_scores": [],
                        "retrieval_quality_scores": [],
                        "question_ids": []
                    }

                aspects_stats[aspect]["count"] += 1
                aspects_stats[aspect]["question_ids"].append(q_id)
                if total_score > 0:
                    aspects_stats[aspect]["total_score"] += total_score
                    aspects_stats[aspect]["relevance_scores"].append(score_data.get("relevance", 0))
                    aspects_stats[aspect]["efficiency_scores"].append(score_data.get("efficiency", 0))
                    aspects_stats[aspect]["answer_quality_scores"].append(score_data.get("answer_quality", 0))
                    aspects_stats[aspect]["retrieval_quality_scores"].append(score_data.get("retrieval_quality", 0))

        if aspects_stats:
            lines.append("**各RAG方面得分统计**:")
            lines.append("")
            lines.append("| RAG方面 | 问题数 | 平均分 | relevance | efficiency | answer_quality | retrieval_quality |")
            lines.append("|---------|--------|--------|----------|------------|----------------|-------------------|")

            # 按平均分排序
            sorted_aspects = sorted(
                aspects_stats.items(),
                key=lambda x: x[1]["total_score"] / x[1]["count"] if x[1]["count"] > 0 else 0,
                reverse=True
            )

            for aspect, stats in sorted_aspects:
                count = stats["count"]
                avg_score = stats["total_score"] / count if count > 0 else 0

                avg_relevance = sum(stats["relevance_scores"]) / len(stats["relevance_scores"]) if stats["relevance_scores"] else 0
                avg_efficiency = sum(stats["efficiency_scores"]) / len(stats["efficiency_scores"]) if stats["efficiency_scores"] else 0
                avg_answer = sum(stats["answer_quality_scores"]) / len(stats["answer_quality_scores"]) if stats["answer_quality_scores"] else 0
                avg_retrieval = sum(stats["retrieval_quality_scores"]) / len(stats["retrieval_quality_scores"]) if stats["retrieval_quality_scores"] else 0

                lines.append(
                    f"| {aspect} | {count} | {avg_score:.2f} | {avg_relevance:.2f} | "
                    f"{avg_efficiency:.2f} | {avg_answer:.2f} | {avg_retrieval:.2f} |"
                )

            lines.append("")

            # RAG环节有效性排名
            lines.append("**RAG环节有效性排名** (从高到低):")
            ranked_aspects = [
                (aspect, stats["total_score"] / stats["count"] if stats["count"] > 0 else 0)
                for aspect, stats in sorted_aspects
            ]
            for i, (aspect, avg) in enumerate(ranked_aspects, 1):
                lines.append(f"{i}. {aspect}: {avg:.2f}")
            lines.append("")

            # 弱点分析
            weakest_aspect = ranked_aspects[-1][0] if ranked_aspects else None
            strongest_aspect = ranked_aspects[0][0] if ranked_aspects else None

            if weakest_aspect and strongest_aspect:
                lines.append(f"**最强环节**: {strongest_aspect}")
                lines.append(f"**最弱环节**: {weakest_aspect}")
                lines.append("")
        else:
            lines.append("*暂无RAG方面数据*")

        return lines

    def _build_pipeline_diagnosis(
        self,
        results: Dict,
        scores: Dict = None
    ) -> List[str]:
        """基于 pipeline_trace 的细粒度根因诊断

        Args:
            results: 测试结果
            scores: 评分结果

        Returns:
            诊断报告内容
        """
        lines = [
            "",
            "## 六、Pipeline 诊断矩阵",
            "",
            "*基于 pipeline_trace 各阶段状态数据进行细粒度根因定位*",
            ""
        ]

        test_results = results.get("test_results", [])

        if not test_results:
            lines.append("*暂无测试结果数据*")
            return lines

        # 检查是否有 pipeline_trace 数据
        has_pipeline_trace = any(
            result.get("metrics", {}).get("pipeline_trace")
            for result in test_results
        )

        if not has_pipeline_trace:
            lines.append("*当前测试结果不包含 pipeline_trace 数据，请确保使用更新后的测试引擎*")
            return lines

        # 创建诊断器并运行诊断
        diagnostics = PipelineDiagnostics()
        diagnosis_result = diagnostics.diagnose(test_results, scores)

        # 诊断汇总
        summary = diagnosis_result["summary"]
        diagnoses = diagnosis_result["diagnoses"]

        lines.append("### 6.1 诊断类型统计")
        lines.append("")

        # 统计各类型数量
        type_stats = summary.get("by_type", {})
        total_classified = sum(
            count for cause, count in type_stats.items()
            if cause != "success"
        )

        if type_stats:
            lines.append(f"**总问题数**: {summary['total']}")
            lines.append(f"**已分类问题**: {total_classified}")
            lines.append("")

            # 诊断类型分布表
            lines.append("| 诊断类型 | 问题数 | 占比 |")
            lines.append("|----------|--------|------|")

            for cause, count in sorted(type_stats.items(), key=lambda x: -x[1]):
                pct = count / summary["total"] * 100 if summary["total"] > 0 else 0
                lines.append(f"| {cause} | {count} | {pct:.1f}% |")

            lines.append("")
        else:
            lines.append("*暂无诊断数据*")
            return lines

        # 诊断汇总表格
        lines.extend(diagnostics.build_diagnosis_table(diagnoses))

        # 详细诊断信息
        lines.extend(diagnostics.build_diagnosis_details(diagnoses))

        # 优化建议
        lines.extend(diagnostics.build_optimization_suggestions(summary))

        return lines

    def _build_mechanism_trigger_stats(
        self,
        dataset: Dict,
        results: Dict,
        scores: Dict = None
    ) -> List[str]:
        """组装专项机制触发率统计

        比较测试集中标注的期望触发与实际触发情况，评估 HyDE 和补充检索机制的有效性。

        Args:
            dataset: 测试集数据（包含 expected_hyde_trigger 和 expected_supplement_trigger）
            results: 测试结果
            scores: 评分结果

        Returns:
            机制触发率统计报告内容
        """
        lines = [
            "",
            "## 七、专项机制触发率统计",
            "",
            "*对比期望触发与实际触发，评估 HyDE 和补充检索机制的有效性*",
            ""
        ]

        questions = dataset.get("questions", [])
        test_results = results.get("test_results", [])

        if not questions:
            lines.append("*暂无测试集问题数据*")
            return lines

        # 构建 question_id -> expected_trigger 映射
        expected_triggers = {}
        for q in questions:
            q_id = q.get("question_id")
            expected_triggers[q_id] = {
                "hyde": q.get("expected_hyde_trigger", False),
                "supplement": q.get("expected_supplement_trigger", False)
            }

        # 统计期望触发
        expected_hyde_count = sum(1 for q in questions if q.get("expected_hyde_trigger", False))
        expected_supplement_count = sum(1 for q in questions if q.get("expected_supplement_trigger", False))

        # 统计实际触发
        actual_hyde_count = 0
        actual_supplement_count = 0

        # 期望触发且实际触发
        hyde_expected_and_triggered = 0
        supplement_expected_and_triggered = 0

        # 期望触发但未触发
        hyde_expected_but_not_triggered = 0
        supplement_expected_but_not_triggered = 0

        # 未期望触发但触发了（意外触发）
        hyde_not_expected_but_triggered = 0
        supplement_not_expected_but_triggered = 0

        for r in test_results:
            q_id = r.get("question_id")
            metrics = r.get("metrics", {})
            expected = expected_triggers.get(q_id, {"hyde": False, "supplement": False})

            actual_hyde = metrics.get("hyde_triggered", False)
            actual_supplement = metrics.get("supplement_triggered", False)

            if actual_hyde:
                actual_hyde_count += 1
            if actual_supplement:
                actual_supplement_count += 1

            # HyDE 触发分析
            if expected["hyde"]:
                if actual_hyde:
                    hyde_expected_and_triggered += 1
                else:
                    hyde_expected_but_not_triggered += 1
            else:
                if actual_hyde:
                    hyde_not_expected_but_triggered += 1

            # 补充检索触发分析
            if expected["supplement"]:
                if actual_supplement:
                    supplement_expected_and_triggered += 1
                else:
                    supplement_expected_but_not_triggered += 1
            else:
                if actual_supplement:
                    supplement_not_expected_but_triggered += 1

        total_questions = len(questions)
        if total_questions == 0:
            lines.append("*无有效问题数据*")
            return lines

        # HyDE 触发率统计
        lines.append("### 7.1 HyDE 机制触发率")
        lines.append("")

        hyde_stats_table = [
            "| 指标 | 数量 | 占比 |",
            "|------|------|------|",
            f"| 期望触发 HyDE | {expected_hyde_count} | {expected_hyde_count/total_questions*100:.1f}% |",
            f"| 实际触发 HyDE | {actual_hyde_count} | {actual_hyde_count/total_questions*100:.1f}% |",
            f"| 期望触发且实际触发 | {hyde_expected_and_triggered} | {hyde_expected_and_triggered/expected_hyde_count*100:.1f}% |" if expected_hyde_count > 0 else "| 期望触发且实际触发 | 0 | N/A |",
            f"| 期望触发但未触发 | {hyde_expected_but_not_triggered} | {hyde_expected_but_not_triggered/expected_hyde_count*100:.1f}% |" if expected_hyde_count > 0 else "| 期望触发但未触发 | 0 | N/A |",
            f"| 未期望触发但触发（意外） | {hyde_not_expected_but_triggered} | {hyde_not_expected_but_triggered/(total_questions-expected_hyde_count)*100:.1f}% |" if total_questions > expected_hyde_count else "| 未期望触发但触发（意外） | 0 | N/A |",
        ]
        lines.extend(hyde_stats_table)
        lines.append("")

        # HyDE 有效性评估
        if expected_hyde_count > 0:
            hyde_recall = hyde_expected_and_triggered / expected_hyde_count * 100
            lines.append(f"**HyDE 召回率（期望触发中实际触发的比例）**: {hyde_recall:.1f}%")
            if hyde_recall < 50:
                lines.append("- ⚠️ HyDE 触发率偏低，建议检查 reasoning 类型问题的判断逻辑")
            elif hyde_recall >= 80:
                lines.append("- ✅ HyDE 触发正常")
        else:
            lines.append("- ℹ️ 测试集中无期望触发 HyDE 的问题")

        lines.append("")

        # 补充检索触发率统计
        lines.append("### 7.2 补充检索机制触发率")
        lines.append("")

        supplement_stats_table = [
            "| 指标 | 数量 | 占比 |",
            "|------|------|------|",
            f"| 期望触发补充检索 | {expected_supplement_count} | {expected_supplement_count/total_questions*100:.1f}% |",
            f"| 实际触发补充检索 | {actual_supplement_count} | {actual_supplement_count/total_questions*100:.1f}% |",
            f"| 期望触发且实际触发 | {supplement_expected_and_triggered} | {supplement_expected_and_triggered/expected_supplement_count*100:.1f}% |" if expected_supplement_count > 0 else "| 期望触发且实际触发 | 0 | N/A |",
            f"| 期望触发但未触发 | {supplement_expected_but_not_triggered} | {supplement_expected_but_not_triggered/expected_supplement_count*100:.1f}% |" if expected_supplement_count > 0 else "| 期望触发但未触发 | 0 | N/A |",
            f"| 未期望触发但触发（意外） | {supplement_not_expected_but_triggered} | {supplement_not_expected_but_triggered/(total_questions-expected_supplement_count)*100:.1f}% |" if total_questions > expected_supplement_count else "| 未期望触发但触发（意外） | 0 | N/A |",
        ]
        lines.extend(supplement_stats_table)
        lines.append("")

        # 补充检索有效性评估
        if expected_supplement_count > 0:
            supplement_recall = supplement_expected_and_triggered / expected_supplement_count * 100
            lines.append(f"**补充检索召回率（期望触发中实际触发的比例）**: {supplement_recall:.1f}%")
            if supplement_recall < 50:
                lines.append("- ⚠️ 补充检索触发率偏低，建议检查触发条件逻辑")
            elif supplement_recall >= 80:
                lines.append("- ✅ 补充检索触发正常")
        else:
            lines.append("- ℹ️ 测试集中无期望触发补充检索的问题")

        lines.append("")

        # 机制有效性综合评估
        lines.append("### 7.3 机制有效性综合评估")
        lines.append("")

        # 计算机制开启时 vs 关闭时的平均得分对比
        hyde_triggered_scores = []
        hyde_not_triggered_scores = []
        supplement_triggered_scores = []
        supplement_not_triggered_scores = []

        scores_map = {}
        if scores and "scores" in scores:
            for s in scores["scores"]:
                scores_map[s["question_id"]] = s

        for r in test_results:
            q_id = r.get("question_id")
            metrics = r.get("metrics", {})
            score_data = scores_map.get(q_id, {})
            total_score = score_data.get("total_score", 0)

            if total_score == 0:
                continue

            actual_hyde = metrics.get("hyde_triggered", False)
            actual_supplement = metrics.get("supplement_triggered", False)

            if actual_hyde:
                hyde_triggered_scores.append(total_score)
            else:
                hyde_not_triggered_scores.append(total_score)

            if actual_supplement:
                supplement_triggered_scores.append(total_score)
            else:
                supplement_not_triggered_scores.append(total_score)

        # HyDE 效果对比
        lines.append("**HyDE 效果对比**:")
        if hyde_triggered_scores:
            hyde_avg = sum(hyde_triggered_scores) / len(hyde_triggered_scores)
            lines.append(f"- 触发 HyDE 时平均得分: {hyde_avg:.2f} ({len(hyde_triggered_scores)} 题)")
        if hyde_not_triggered_scores:
            hyde_not_avg = sum(hyde_not_triggered_scores) / len(hyde_not_triggered_scores)
            lines.append(f"- 未触发 HyDE 时平均得分: {hyde_not_avg:.2f} ({len(hyde_not_triggered_scores)} 题)")
        if hyde_triggered_scores and hyde_not_triggered_scores:
            diff = hyde_avg - hyde_not_avg
            if diff > 0.5:
                lines.append(f"- **HyDE 有效**：触发时得分高 {diff:.2f} 分")
            elif diff < -0.5:
                lines.append(f"- ⚠️ **HyDE 负面影响**：触发时得分低 {abs(diff):.2f} 分，建议检查 HyDE 触发条件")
            else:
                lines.append(f"- ℹ️ HyDE 对得分影响不大")
        lines.append("")

        # 补充检索效果对比
        lines.append("**补充检索效果对比**:")
        if supplement_triggered_scores:
            supplement_avg = sum(supplement_triggered_scores) / len(supplement_triggered_scores)
            lines.append(f"- 触发补充检索时平均得分: {supplement_avg:.2f} ({len(supplement_triggered_scores)} 题)")
        if supplement_not_triggered_scores:
            supplement_not_avg = sum(supplement_not_triggered_scores) / len(supplement_not_triggered_scores)
            lines.append(f"- 未触发补充检索时平均得分: {supplement_not_avg:.2f} ({len(supplement_not_triggered_scores)} 题)")
        if supplement_triggered_scores and supplement_not_triggered_scores:
            diff = supplement_avg - supplement_not_avg
            if diff > 0.5:
                lines.append(f"- **补充检索有效**：触发时得分高 {diff:.2f} 分")
            elif diff < -0.5:
                lines.append(f"- ⚠️ **补充检索负面影响**：触发时得分低 {abs(diff):.2f} 分")
            else:
                lines.append(f"- ℹ️ 补充检索对得分影响不大")
        lines.append("")

        return lines

    def _build_root_cause_analysis(
        self,
        dataset: Dict,
        results: Dict,
        scores: Dict = None
    ) -> List[str]:
        """组装根因分类分析"""
        lines = [
            "",
            "## 七、根因分类分析",
            "",
            "*根据得分模式诊断RAG系统问题的根本原因*",
            ""
        ]

        questions = dataset.get("questions", [])
        test_results = results.get("test_results", [])

        if not questions or not scores:
            lines.append("*暂无足够数据进行分析*")
            return lines

        scores_map = {}
        if scores and "scores" in scores:
            for s in scores["scores"]:
                scores_map[s["question_id"]] = s

        results_map = {r.get("question_id"): r for r in test_results}

        # 根因分类定义
        root_causes = {
            "retrieval_failure": {  # 检索失败
                "description": "检索到的文档与问题不相关或缺失关键信息",
                "criteria": lambda s: s.get("retrieval_quality", 0) < 6 and s.get("relevance", 0) < 6,
                "questions": []
            },
            "ranking_failure": {  # 排序失败
                "description": "检索到了相关文档但排序靠后，精排后仍未能选中最佳文档",
                "criteria": lambda s: s.get("retrieval_quality", 0) >= 6 and s.get("relevance", 0) < 6,
                "questions": []
            },
            "generation_failure": {  # 生成失败
                "description": "检索到了正确内容，但答案生成不准确或不完整",
                "criteria": lambda s: s.get("relevance", 0) >= 6 and s.get("answer_quality", 0) < 6,
                "questions": []
            },
            "multi_aspect_failure": {  # 多方面失败
                "description": "多个RAG环节同时出现问题",
                "criteria": lambda s: (
                    s.get("retrieval_quality", 0) < 6 and
                    s.get("answer_quality", 0) < 6 and
                    s.get("relevance", 0) < 6
                ),
                "questions": []
            },
            "unknown_failure": {  # 未知原因（低分但不符合上述分类）
                "description": "无法明确归类的问题",
                "criteria": lambda s: s.get("total_score", 0) < 6 and s.get("total_score", 0) > 0,
                "questions": []
            }
        }

        # 分类问题
        for q in questions:
            q_id = q.get("question_id")
            score_data = scores_map.get(q_id, {})
            total_score = score_data.get("total_score", 0)

            if total_score == 0:
                continue

            classified = False
            for cause_name, cause_info in root_causes.items():
                if cause_name == "unknown_failure":
                    continue
                if cause_info["criteria"](score_data):
                    cause_info["questions"].append((q, score_data))
                    classified = True
                    break

            if not classified and total_score < 6:
                root_causes["unknown_failure"]["questions"].append((q, score_data))

        # 统计各根因数量
        lines.append("### 7.1 根因分布统计")
        lines.append("")

        total_classified = sum(
            len(info["questions"])
            for name, info in root_causes.items()
            if name != "unknown_failure"
        )

        if total_classified > 0:
            lines.append(f"**有效分类问题数**: {total_classified}")
            lines.append("")
            lines.append("| 根因类型 | 问题数 | 占比 | 说明 |")
            lines.append("|----------|--------|------|------|")

            for cause_name, cause_info in root_causes.items():
                count = len(cause_info["questions"])
                if count == 0:
                    continue
                pct = count / total_classified * 100 if total_classified > 0 else 0
                desc = cause_info["description"][:20] + "..." if len(cause_info["description"]) > 20 else cause_info["description"]
                lines.append(f"| {cause_name} | {count} | {pct:.1f}% | {desc} |")

            lines.append("")
        else:
            lines.append("*暂无低分问题可供分类*")
            lines.append("")

        # 各根因详细分析
        lines.append("### 7.2 各根因详细分析")
        lines.append("")

        for cause_name, cause_info in root_causes.items():
            if not cause_info["questions"]:
                continue

            lines.append(f"#### {cause_name.replace('_', ' ').title()}")
            lines.append("")
            lines.append(f"**定义**: {cause_info['description']}")
            lines.append("")
            lines.append(f"**涉及问题** ({len(cause_info['questions'])} 题):")

            for q, score_data in cause_info["questions"][:3]:  # 最多显示3个
                lines.append(f"- 问题 {q.get('question_id')}: {q.get('question', '')[:50]}...")
                lines.append(f"  - 得分: {score_data.get('total_score', 0):.2f}/10")
                lines.append(f"  - rag_stage: {q.get('rag_stage', 'unknown')}")
                lines.append(f"  - test_rag_aspects: {', '.join(q.get('test_rag_aspects', []))}")
                lines.append(f"  - 关键点: {q.get('key_points', [])[:2]}")

                # 失败原因简述
                if cause_name == "retrieval_failure":
                    lines.append(f"  - 原因: retrieval_quality={score_data.get('retrieval_quality', 0):.1f}, relevance={score_data.get('relevance', 0):.1f}")
                elif cause_name == "ranking_failure":
                    lines.append(f"  - 原因: retrieval_quality={score_data.get('retrieval_quality', 0):.1f} 但 relevance={score_data.get('relevance', 0):.1f}")
                elif cause_name == "generation_failure":
                    lines.append(f"  - 原因: relevance={score_data.get('relevance', 0):.1f} 但 answer_quality={score_data.get('answer_quality', 0):.1f}")
                lines.append("")

        # 优化建议
        lines.append("### 7.3 优化建议")
        lines.append("")

        for cause_name, cause_info in root_causes.items():
            if not cause_info["questions"]:
                continue

            suggestions = {
                "retrieval_failure": [
                    "优化分块策略（增加chunk大小或重叠）",
                    "调整embedding模型或检索参数",
                    "检查文档预处理是否正确"
                ],
                "ranking_failure": [
                    "优化精排模型或调整RRF参数",
                    "增加更多相关文档的召回",
                    "检查粗排与精排的衔接"
                ],
                "generation_failure": [
                    "优化答案生成prompt",
                    "增强上下文信息的组织",
                    "考虑更换更强的生成模型"
                ],
                "multi_aspect_failure": [
                    "系统性检查RAG流程各环节",
                    "可能需要重新评估测试集质量",
                    "考虑使用更强大的LLM模型"
                ],
                "unknown_failure": [
                    "需要进一步分析具体原因",
                    "检查是否为边界case或长尾问题"
                ]
            }

            lines.append(f"**针对 {cause_name.replace('_', ' ')}**:")
            for suggestion in suggestions.get(cause_name, []):
                lines.append(f"- {suggestion}")
            lines.append("")

        return lines

    def _build_document_type_section(
        self,
        metadata: Dict,
        results: Dict
    ) -> List[str]:
        """组装按文件类型分析"""
        lines = [
            "",
            "## 九、按文件类型分析",
            ""
        ]

        # 从metadata获取文档类型和分块策略
        document_type = metadata.get("document_type", "unknown")
        chunking_strategy = metadata.get("chunking_strategy", "unknown")

        # 分块策略映射表（硬编码）
        chunking_strategy_map = {
            ".pdf": "PDFChunkingStrategy",
            ".docx": "WordChunkingStrategy",
            ".md": "MarkdownChunkingStrategy",
            ".py": "CodeChunkingStrategy",
            ".txt": "GeneralTextChunkingStrategy"
        }

        # 如果metadata中没有chunking_strategy，从document_type推断
        if chunking_strategy == "unknown" and document_type != "unknown":
            for ext, strategy in chunking_strategy_map.items():
                if ext in document_type.lower():
                    chunking_strategy = strategy
                    break

        # 使用metadata中的chunking_strategy（如果存在）
        # 报告模板中写死的分块策略信息
        if chunking_strategy != "unknown":
            # 获取文件类型描述
            file_type_desc = {
                ".pdf": "PDF",
                ".docx": "Word",
                ".md": "Markdown",
                ".py": "Python",
                ".txt": "文本"
            }.get(document_type.lower(), document_type)

            lines.append(f"### {file_type_desc} 文档 ({chunking_strategy})")
            lines.append("")

            # 计算测试问题数（根据metadata中的num_questions）
            num_questions = metadata.get("num_questions", 0)
            lines.append(f"- 测试问题数: {num_questions}")

            # 从results获取评分统计
            scores_data = results.get("scores", {})
            if isinstance(scores_data, dict) and "scores" in scores_data:
                scores_list = scores_data["scores"]
                if scores_list:
                    total_score = sum(s.get("total_score", 0) for s in scores_list if s.get("total_score", 0) > 0)
                    count_with_score = sum(1 for s in scores_list if s.get("total_score", 0) > 0)
                    if count_with_score > 0:
                        avg_score = total_score / count_with_score
                        lines.append(f"- 平均得分: {avg_score:.2f} / 10.00")
        else:
            lines.append("*暂无文档类型数据*")

        lines.append("")
        return lines

    def _build_detailed_results(
        self,
        results: Dict,
        scores: Dict = None,
        dataset: Dict = None
    ) -> List[str]:
        """组装详细测试结果（包含所有LLM分析所需数据）"""
        lines = [
            "",
            "## 十、详细测试结果",
            "",
            "*以下包含每道题目的完整数据，供后续LLM分析使用*",
            ""
        ]

        test_results = results.get("test_results", [])

        if not test_results:
            lines.append("*暂无测试结果*")
            return lines

        scores_map = {}
        if scores and "scores" in scores:
            for s in scores["scores"]:
                scores_map[s["question_id"]] = s

        # 构建question映射（用于获取完整的key_points等）
        question_map = {}
        if dataset and "questions" in dataset:
            for q in dataset["questions"]:
                question_map[q.get("question_id")] = q

        # 遍历所有问题，按得分排序
        all_cases = []
        for r in test_results:
            q_id = r.get("question_id")
            score_data = scores_map.get(q_id, {})
            total_score = score_data.get("total_score", 0)
            all_cases.append((r, score_data, total_score))

        # 按得分降序排列，便于LLM分析
        all_cases.sort(key=lambda x: x[2], reverse=True)

        lines.append("### 10.1 所有问题详细数据")
        lines.append("")

        for i, (r, score_data, total_score) in enumerate(all_cases, 1):
            q_id = r.get("question_id")
            q_info = question_map.get(q_id, {})

            # 基本信息
            lines.append(f"#### 问题 {q_id} (得分: {total_score:.2f}/10)")
            lines.append("")
            lines.append(f"**问题**: {r.get('question', '')}")
            lines.append("")

            # 元数据
            lines.append("**元数据**:")
            lines.append(f"- category: {r.get('category', 'N/A')}")
            lines.append(f"- difficulty: {r.get('difficulty', 'N/A')}")
            lines.append(f"- question_type: {r.get('question_type', 'N/A')}")
            lines.append(f"- rag_stage: {r.get('rag_stage', 'N/A')}")
            lines.append(f"- test_rag_aspects: {r.get('test_rag_aspects', [])}")
            lines.append("")

            # 期望答案
            expected = r.get("expected_answer", "")
            if expected:
                lines.append(f"**期望答案**: {expected}")
                lines.append("")

            # 期望关键点
            key_points = q_info.get("key_points", []) or r.get("key_points", [])
            if key_points:
                lines.append(f"**期望关键点**: {key_points}")
                lines.append("")

            # 评估标准
            eval_criteria = q_info.get("evaluation_criteria", "") or r.get("evaluation_criteria", "")
            if eval_criteria:
                lines.append(f"**评估标准**: {eval_criteria}")
                lines.append("")

            # RAG生成的答案
            lines.append(f"**RAG答案**:")
            lines.append(r.get('answer', ''))
            lines.append("")

            # 检索来源
            sources = r.get("sources", [])
            if sources:
                lines.append(f"**检索来源** ({len(sources)}个):")
                for j, src in enumerate(sources[:5], 1):  # 最多5个来源
                    content = src.get('content', '')[:150] + "..." if len(src.get('content', '')) > 150 else src.get('content', '')
                    relevance = src.get('relevance_score', 'N/A')
                    has_answer = src.get('has_answer', 'N')
                    lines.append(f"- 来源{j}: relevance={relevance}, has_answer={has_answer}")
                    lines.append(f"  内容: {content}")
                lines.append("")

            # 评分详情
            if score_data:
                lines.append("**评分详情**:")
                lines.append(f"- relevance: {score_data.get('relevance', 'N/A')} - {score_data.get('relevance_reason', 'N/A')}")
                lines.append(f"- efficiency: {score_data.get('efficiency', 'N/A')} - {score_data.get('efficiency_reason', 'N/A')}")
                lines.append(f"- answer_quality: {score_data.get('answer_quality', 'N/A')} - {score_data.get('answer_quality_reason', 'N/A')}")
                lines.append(f"- retrieval_quality: {score_data.get('retrieval_quality', 'N/A')} - {score_data.get('retrieval_quality_reason', 'N/A')}")
                lines.append("")

            # 耗时指标
            metrics = r.get("metrics", {})
            if metrics and "total_ms" in metrics:
                lines.append(f"**总耗时**: {metrics.get('total_ms', 'N/A')} ms")
                lines.append("")

            lines.append("---")
            lines.append("")

        return lines

    def _build_conclusion(
        self,
        results: Dict,
        scores: Dict = None,
        dataset: Dict = None
    ) -> List[str]:
        """组装结论"""
        lines = [
            "",
            "## 十一、结论",
            ""
        ]

        if scores and "scores" in scores:
            scores_list = scores["scores"]
            if scores_list:
                avg_total = sum(s.get("total_score", 0) for s in scores_list) / len(scores_list)
                score_rate = avg_total / 10.0 * 100

                lines.append(f"### 整体评估")
                lines.append("")
                lines.append(f"**得分率**: {score_rate:.1f}%")
                lines.append("")

                # 评级
                if score_rate >= 80:
                    lines.append("**评级**: 优秀 (A)")
                    lines.append("")
                    lines.append("RAG 系统表现优异，能够准确检索相关文档并生成高质量回答。")
                elif score_rate >= 60:
                    lines.append("**评级**: 良好 (B)")
                    lines.append("")
                    lines.append("RAG 系统表现良好，但在某些方面仍有改进空间。")
                elif score_rate >= 40:
                    lines.append("**评级**: 一般 (C)")
                    lines.append("")
                    lines.append("RAG 系统表现一般，需要针对薄弱环节进行优化。")
                else:
                    lines.append("**评级**: 需改进 (D)")
                    lines.append("")
                    lines.append("RAG 系统表现不佳，建议全面检查检索和生成流程。")

                # 主要优化方向
                lines.append("")
                lines.append("### 主要优化方向")
                lines.append("")

                # 根据指标得分分析
                metrics_scores = {
                    "relevance": [],
                    "efficiency": [],
                    "answer_quality": [],
                    "retrieval_quality": []
                }

                for s in scores_list:
                    for m in metrics_scores:
                        if m in s:
                            metrics_scores[m].append(s[m])

                if metrics_scores["relevance"]:
                    weakest = min(metrics_scores.keys(), key=lambda k: sum(metrics_scores[k])/len(metrics_scores[k]))
                    strongest = max(metrics_scores.keys(), key=lambda k: sum(metrics_scores[k])/len(metrics_scores[k]))

                    lines.append(f"- **最强项**: {strongest} (平均 {sum(metrics_scores[strongest])/len(metrics_scores[strongest]):.2f} 分)")
                    lines.append(f"- **最弱项**: {weakest} (平均 {sum(metrics_scores[weakest])/len(metrics_scores[weakest]):.2f} 分)")
                    lines.append("")

                    # 具体建议
                    suggestions = {
                        "relevance": "建议优化查询重写策略或调整检索参数以提高相关性",
                        "efficiency": "建议优化检索流程或减少不必要的检索步骤",
                        "answer_quality": "建议检查答案生成 prompt 或更换更强的生成模型",
                        "retrieval_quality": "建议优化分块策略或调整 RRF 参数以提高检索精度"
                    }

                    lines.append(f"**针对 {weakest} 的建议**: {suggestions.get(weakest, '')}")

                # 基于dataset的增强优化建议
                if dataset and "questions" in dataset:
                    lines.append("")
                    lines.append("### 基于测试集的增强分析")
                    lines.append("")

                    # 按rag_stage统计
                    stage_scores = {}
                    for q in dataset["questions"]:
                        q_id = q.get("question_id")
                        for s in scores_list:
                            if s["question_id"] == q_id:
                                stage = q.get("rag_stage", "unknown")
                                if stage not in stage_scores:
                                    stage_scores[stage] = []
                                if s.get("total_score", 0) > 0:
                                    stage_scores[stage].append(s.get("total_score", 0))

                    if stage_scores:
                        lines.append("**按RAG阶段分析**:")
                        for stage, s_list in sorted(stage_scores.items(), key=lambda x: sum(x[1])/len(x[1]) if x[1] else 0):
                            if s_list:
                                avg = sum(s_list) / len(s_list)
                                lines.append(f"- {stage}: 平均 {avg:.2f} 分 ({len(s_list)} 题)")

                        # 找出最弱的阶段
                        weakest_stage = min(stage_scores.items(), key=lambda x: sum(x[1])/len(x[1]) if x[1] else 0)
                        if weakest_stage[1]:
                            stage_suggestions = {
                                "retrieval": "检索阶段较弱，建议优化分块策略、embedding模型或检索参数",
                                "ranking": "排序阶段较弱，建议优化精排模型或调整RRF融合参数",
                                "generation": "生成阶段较弱，建议优化答案生成prompt或使用更强的LLM"
                            }
                            suggestion = stage_suggestions.get(weakest_stage[0], "建议分析该阶段的具体问题")
                            lines.append(f"\n**{weakest_stage[0]}阶段最弱**: {suggestion}")

        else:
            lines.append("*暂无评分数据，无法给出结论*")

        # 添加报告生成信息
        lines.append("")
        lines.append("---")
        lines.append(f"*报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")
        lines.append("*由 RAG 测试系统自动生成*")

        return lines

    def _build_white_box_report(
        self,
        results: Dict,
        dataset: Dict = None
    ) -> List[str]:
        """构建白盒验证报告章节

        Args:
            results: 测试结果（包含 white_box_validations）
            dataset: 测试数据集

        Returns:
            Markdown 行列表
        """
        try:
            from tests.white_box_report import WhiteBoxReportGenerator
        except ImportError:
            return []

        white_box_validations = results.get("white_box_validations", {})
        if not white_box_validations:
            return []

        # 获取 test_results
        test_results = results.get("test_results", [])

        # 生成白盒报告
        generator = WhiteBoxReportGenerator()
        report = generator.generate_report(test_results, dataset)

        return [report]


    def generate_ab_report(
        self,
        ab_result: 'ABTestResult',
        output_path: str = None
    ) -> str:
        """生成 A/B 对比测试报告

        Args:
            ab_result: ABTestResult 对象，包含对比结果
            output_path: 报告输出路径（可选）

        Returns:
            Markdown 格式的报告内容
        """
        sections = []

        # 1. 报告头部
        sections.extend(self._build_ab_header(ab_result))

        # 2. 配置对比
        sections.extend(self._build_ab_config_comparison(ab_result))

        # 3. 性能对比表格
        sections.extend(self._build_ab_comparison(ab_result))

        # 4. 效应量与置信区间分析
        sections.extend(self._build_ab_effect_size(ab_result))

        # 5. 结论与建议
        sections.extend(self._build_ab_conclusion(ab_result))

        report_content = "\n\n".join(sections)

        if output_path:
            output_dir = os.path.dirname(output_path)
            if output_dir:
                os.makedirs(output_dir, exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(report_content)

        return report_content

    def _build_ab_header(self, ab_result: 'ABTestResult') -> List[str]:
        """构建 A/B 测试报告头部"""
        lines = [
            "# RAG A/B 对比测试报告",
            "",
            "## 一、测试概览",
            "",
            f"**报告生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            f"**重复测试次数**: {ab_result.repetitions} 次（取平均值降低随机性）",
            "",
            "### 执行策略",
            "",
            "| 阶段 | 执行方式 | 说明 |",
            "|------|----------|------|",
            "| 测试阶段 | 并行执行 | 基线和优化版本同时运行，提高测试效率 |",
            "| 评分阶段 | 顺序执行 | 避免显存压力，确保评分稳定性 |",
            ""
        ]
        return lines

    def _build_ab_config_comparison(self, ab_result: 'ABTestResult') -> List[str]:
        """构建配置对比部分"""
        lines = [
            "",
            "## 二、配置对比",
            "",
            "| 配置项 | 基线版本 (A) | 优化版本 (B) |",
            "|--------|---------------|---------------|"
        ]

        baseline = ab_result.baseline_config
        treatment = ab_result.treatment_config

        # 合并所有配置项
        all_keys = set(baseline.keys()) | set(treatment.keys())
        for key in sorted(all_keys):
            b_val = baseline.get(key, "（未设置）")
            t_val = treatment.get(key, "（未设置）")
            # 高亮变化的配置
            marker = " **← 变化**" if b_val != t_val else ""
            lines.append(f"| {key} | {b_val} | {t_val} |{marker}")

        lines.append("")
        return lines

    def _build_ab_comparison(self, ab_result: 'ABTestResult') -> List[str]:
        """构建 A/B 性能对比表格"""
        comparison = ab_result.comparison

        lines = [
            "",
            "## 三、性能对比",
            "",
            "### 3.1 整体指标对比",
            ""
        ]

        # 检查是否有评分数据
        baseline_scores = ab_result.baseline_results.get("scores", {})
        treatment_scores = ab_result.treatment_results.get("scores", {})
        baseline_summary = ab_result.baseline_results.get("summary", {})
        treatment_summary = ab_result.treatment_results.get("summary", {})

        # 诊断评分是否失败
        baseline_error = baseline_scores.get("error", "") if isinstance(baseline_scores, dict) else ""
        treatment_error = treatment_scores.get("error", "") if isinstance(treatment_scores, dict) else ""

        if not comparison:
            # 尝试从 summary 中提取可用数据
            lines.append("**⚠️ 评分数据不可用，正在分析可用数据...**")
            lines.append("")

            # 显示 RAG 阶段统计信息
            lines.append("#### RAG 阶段统计")
            lines.append("")
            lines.append("| 指标 | 基线版本 | 优化版本 |")
            lines.append("|------|----------|----------|")

            baseline_q = baseline_summary.get("total_questions", 0)
            treatment_q = treatment_summary.get("total_questions", 0)
            lines.append(f"| 测试问题数 | {baseline_q} | {treatment_q} |")

            baseline_succ = baseline_summary.get("successful", 0)
            treatment_succ = treatment_summary.get("successful", 0)
            lines.append(f"| 成功处理数 | {baseline_succ} | {treatment_succ} |")

            baseline_fail = baseline_summary.get("failed", 0)
            treatment_fail = treatment_summary.get("failed", 0)
            lines.append(f"| 处理失败数 | {baseline_fail} | {treatment_fail} |")

            baseline_time = baseline_summary.get("avg_time_ms", 0)
            treatment_time = treatment_summary.get("avg_time_ms", 0)
            lines.append(f"| 平均耗时(ms) | {baseline_time:.1f} | {treatment_time:.1f} |")

            lines.append("")

            # 显示错误诊断
            if baseline_error or treatment_error:
                lines.append("#### ❌ 评分失败诊断")
                lines.append("")
                if baseline_error:
                    lines.append(f"- **基线版本错误**: {baseline_error[:200]}")
                if treatment_error:
                    lines.append(f"- **优化版本错误**: {treatment_error[:200]}")
                lines.append("")
                lines.append("**可能原因**: LLM 服务（如 Ollama）连接失败或返回错误")
                lines.append("")
                lines.append("**建议**: ")
                lines.append("1. 检查 Ollama 服务是否运行: `ollama serve`")
                lines.append("2. 确认模型已加载: `ollama list`")
                lines.append("3. 检查模型是否支持当前任务")
                lines.append("4. 查看日志获取详细错误信息")
                lines.append("")
            else:
                lines.append("*评分阶段未返回有效数据*")
                lines.append("")

            # 即使没有对比数据，也尝试显示可用的得分信息
            baseline_avg = baseline_summary.get("avg_total_score")
            treatment_avg = treatment_summary.get("avg_total_score")

            if baseline_avg is not None or treatment_avg is not None:
                lines.append("#### 📊 可用得分信息")
                lines.append("")
                lines.append("| 指标 | 基线版本 | 优化版本 |")
                lines.append("|------|----------|----------|")

                if baseline_avg is not None and treatment_avg is not None:
                    lines.append(f"| 平均总分 | {baseline_avg:.3f} | {treatment_avg:.3f} |")

                for metric in ["avg_relevance", "avg_efficiency", "avg_answer_quality", "avg_retrieval_quality"]:
                    b_val = baseline_summary.get(metric)
                    t_val = treatment_summary.get(metric)
                    if b_val is not None and t_val is not None:
                        metric_name = metric.replace("avg_", "").replace("_", " ").title()
                        lines.append(f"| {metric_name} | {b_val:.3f} | {t_val:.3f} |")

                lines.append("")

            return lines

        # 表头
        lines.append("| 指标 | 基线版本 | 优化版本 | 绝对变化 | 相对变化 | 结论 |")
        lines.append("|------|----------|----------|----------|----------|------|")

        metric_names = {
            "relevance": "相关性 (relevance)",
            "efficiency": "效率 (efficiency)",
            "answer_quality": "答案质量 (answer_quality)",
            "retrieval_quality": "检索质量 (retrieval_quality)",
            "total_score": "总分 (total_score)"
        }

        for metric, data in comparison.items():
            metric_name = metric_names.get(metric, metric)
            b_mean = data.get("baseline_mean", 0)
            t_mean = data.get("treatment_mean", 0)
            abs_change = data.get("absolute_change", 0)
            rel_change = data.get("relative_change_pct", 0)

            # 判断结论
            if abs_change > 0.5:
                conclusion = "✅ 优化有效"
            elif abs_change < -0.5:
                conclusion = "❌ 优化负面"
            else:
                conclusion = "➖ 无显著差异"

            abs_str = f"+{abs_change:.3f}" if abs_change >= 0 else f"{abs_change:.3f}"
            rel_str = f"+{rel_change:.2f}%" if rel_change >= 0 else f"{rel_change:.2f}%"

            lines.append(f"| {metric_name} | {b_mean:.3f} | {t_mean:.3f} | {abs_str} | {rel_str} | {conclusion} |")

        lines.append("")
        return lines

    def _build_ab_effect_size(self, ab_result: 'ABTestResult') -> List[str]:
        """构建效应量与置信区间分析"""
        comparison = ab_result.comparison

        lines = [
            "",
            "### 3.2 效应量与置信区间分析",
            "",
            "**效应量 (Cohen's d) 解读**:",
            "- |d| < 0.2: 可忽略不计",
            "- 0.2 ≤ |d| < 0.5: 小效应",
            "- 0.5 ≤ |d| < 0.8: 中等效应",
            "- |d| ≥ 0.8: 大效应",
            "",
            "**置信区间 (95% CI) 解读**:",
            "- 如果区间不包含 0，说明差异统计显著",
            "- 区间越窄，说明估计越可靠",
            ""
        ]

        if not comparison:
            lines.append("*暂无统计数据（评分阶段未返回有效数据）*")
            lines.append("")
            lines.append("**说明**: 无法计算效应量，因为评分数据不可用。")
            lines.append("请先解决评分失败问题后再进行 A/B 对比测试。")
            return lines

        lines.append("| 指标 | Cohen's d | 效应量等级 | 95% 置信区间 | 统计显著性 |")
        lines.append("|------|-----------|-----------|--------------|------------|")

        for metric, data in comparison.items():
            baseline_values = data.get("baseline_values", [])
            treatment_values = data.get("treatment_values", [])

            if not baseline_values or not treatment_values:
                continue

            # 计算 Cohen's d
            cohen_d = self._calculate_cohens_d(baseline_values, treatment_values)

            # 计算置信区间
            ci = self._calculate_confidence_interval(baseline_values, treatment_values)

            # 效应量等级
            abs_d = abs(cohen_d)
            if abs_d < 0.2:
                effect_level = "可忽略"
            elif abs_d < 0.5:
                effect_level = "小效应"
            elif abs_d < 0.8:
                effect_level = "中等效应"
            else:
                effect_level = "大效应"

            # 统计显著性
            ci_str = f"[{ci[0]:.3f}, {ci[1]:.3f}]"
            significant = "✅ 显著" if (ci[0] > 0 or ci[1] < 0) else "❌ 不显著"

            lines.append(f"| {metric} | {cohen_d:.3f} | {effect_level} | {ci_str} | {significant} |")

        lines.append("")
        return lines

    def _calculate_cohens_d(self, baseline: List[float], treatment: List[float]) -> float:
        """计算 Cohen's d 效应量

        Args:
            baseline: 基线组数值列表
            treatment: 处理组数值列表

        Returns:
            Cohen's d 值
        """
        import math

        n1 = len(baseline)
        n2 = len(treatment)

        if n1 == 0 or n2 == 0:
            return 0.0

        mean1 = sum(baseline) / n1
        mean2 = sum(treatment) / n2

        var1 = sum((x - mean1) ** 2 for x in baseline) / n1
        var2 = sum((x - mean2) ** 2 for x in treatment) / n2

        # 合并标准差
        pooled_std = math.sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2))

        if pooled_std == 0:
            return 0.0

        return (mean2 - mean1) / pooled_std

    def _calculate_confidence_interval(
        self,
        baseline: List[float],
        treatment: List[float],
        confidence: float = 0.95
    ) -> tuple:
        """计算两组差异的置信区间（使用配对样本t检验）

        Args:
            baseline: 基线组数值列表
            treatment: 处理组数值列表
            confidence: 置信水平（默认 95%）

        Returns:
            (lower, upper) 置信区间元组
        """
        import math

        if len(baseline) != len(treatment) or len(baseline) < 2:
            # 无法计算配对置信区间，返回宽泛估计
            diff_mean = sum(t - b for b, t in zip(baseline, treatment)) / len(baseline) if baseline else 0
            return (diff_mean - 1, diff_mean + 1)

        # 计算差值
        diffs = [t - b for b, t in zip(baseline, treatment)]
        n = len(diffs)

        diff_mean = sum(diffs) / n
        diff_std = math.sqrt(sum((d - diff_mean) ** 2 for d in diffs) / (n - 1))

        if diff_std == 0:
            return (diff_mean - 0.5, diff_mean + 0.5)

        # t 分布临界值（使用近似值）
        # 常用 t 临界值表：
        # df=1: 12.706, df=2: 4.303, df=3: 3.182, df=4: 2.776
        # df=5: 2.571, df=10: 2.228, df=20: 2.086, df=30: 2.042
        # df=60: 2.000, df=120: 1.980, df=∞: 1.960
        t_critical_map = {
            1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
            10: 2.228, 15: 2.131, 20: 2.086, 25: 2.060, 30: 2.042,
            40: 2.021, 50: 2.009, 60: 2.000, 80: 1.990, 100: 1.984,
            120: 1.980, 200: 1.972, 300: 1.968, 500: 1.965, 1000: 1.962
        }

        if n <= 1:
            return (diff_mean - 1, diff_mean + 1)

        df = n - 1
        if df in t_critical_map:
            t_critical = t_critical_map[df]
        elif df < 1:
            t_critical = 12.706
        elif df <= 1000:
            # 线性插值
            lower_df = max(1, df - 10)
            upper_df = min(1000, df + 10)
            if lower_df in t_critical_map and upper_df in t_critical_map:
                ratio = (df - lower_df) / (upper_df - lower_df)
                t_critical = t_critical_map[lower_df] + ratio * (t_critical_map[upper_df] - t_critical_map[lower_df])
            else:
                t_critical = 2.0  # 默认近似
        else:
            t_critical = 1.96  # 正态近似

        margin = t_critical * diff_std / math.sqrt(n)

        return (diff_mean - margin, diff_mean + margin)

    def _build_ab_conclusion(self, ab_result: 'ABTestResult') -> List[str]:
        """构建 A/B 测试结论与建议"""
        comparison = ab_result.comparison

        lines = [
            "",
            "## 四、结论与建议",
            ""
        ]

        if not comparison:
            # 检查具体错误原因
            baseline_scores = ab_result.baseline_results.get("scores", {})
            treatment_scores = ab_result.treatment_results.get("scores", {})
            baseline_error = baseline_scores.get("error", "") if isinstance(baseline_scores, dict) else ""
            treatment_error = treatment_scores.get("error", "") if isinstance(treatment_scores, dict) else ""

            lines.append("### 4.1 测试状态分析")
            lines.append("")
            lines.append("**当前状态**: A/B 测试已执行，但由于评分阶段失败，无法生成有效对比结论")
            lines.append("")

            if baseline_error or treatment_error:
                lines.append("**检测到以下错误**:")
                lines.append("")
                if baseline_error:
                    lines.append(f"1. **基线版本评分失败**: {baseline_error[:150]}...")
                if treatment_error:
                    lines.append(f"2. **优化版本评分失败**: {treatment_error[:150]}...")
                lines.append("")

            # 提供 RAG 阶段成功的统计
            baseline_summary = ab_result.baseline_results.get("summary", {})
            treatment_summary = ab_result.treatment_results.get("summary", {})

            if baseline_summary or treatment_summary:
                lines.append("### 4.2 RAG 阶段执行情况")
                lines.append("")
                baseline_q = baseline_summary.get("total_questions", 0)
                treatment_q = treatment_summary.get("total_questions", 0)
                baseline_s = baseline_summary.get("successful", 0)
                treatment_s = treatment_summary.get("successful", 0)
                baseline_f = baseline_summary.get("failed", 0)
                treatment_f = treatment_summary.get("failed", 0)

                lines.append(f"- 基线版本: {baseline_s}/{baseline_q} 问题处理成功 ({baseline_f} 失败)")
                lines.append(f"- 优化版本: {treatment_s}/{treatment_q} 问题处理成功 ({treatment_f} 失败)")
                lines.append("")

            lines.append("### 4.3 后续建议")
            lines.append("")
            lines.append("1. **修复 LLM 服务**: 确保 Ollama 或其他 LLM 服务正常运行")
            lines.append("   - 检查服务状态: `ollama serve` 是否在运行")
            lines.append("   - 验证模型加载: `ollama list` 确认模型存在")
            lines.append("2. **增加重复次数**: 建议设置 3-5 次重复以获得统计显著性")
            lines.append("3. **检查日志**: 查看详细错误日志以定位具体失败原因")
            lines.append("4. **简化测试**: 先用单次普通测试验证系统功能是否正常")
            lines.append("")
            return lines

        # 分析总体趋势
        total_improvement = 0
        metrics_improved = 0
        metrics_declined = 0

        for metric, data in comparison.items():
            abs_change = data.get("absolute_change", 0)
            total_improvement += abs_change
            if abs_change > 0.1:
                metrics_improved += 1
            elif abs_change < -0.1:
                metrics_declined += 1

        # 总体评价
        lines.append("### 4.1 总体评价")
        lines.append("")

        if metrics_improved > metrics_declined and total_improvement > 0:
            lines.append("**优化版本整体表现优于基线版本**")
        elif metrics_declined > metrics_improved and total_improvement < 0:
            lines.append("**优化版本整体表现差于基线版本**")
        else:
            lines.append("**优化版本与基线版本无显著差异**")

        lines.append(f"- 指标改善数量: {metrics_improved}")
        lines.append(f"- 指标下降数量: {metrics_declined}")
        lines.append("")

        # 建议
        lines.append("### 4.2 优化建议")
        lines.append("")

        # 根据具体指标给出建议
        for metric, data in comparison.items():
            abs_change = data.get("absolute_change", 0)
            cohen_d = self._calculate_cohens_d(
                data.get("baseline_values", []),
                data.get("treatment_values", [])
            )

            if abs_change < -0.5 and abs(cohen_d) >= 0.5:
                suggestions = {
                    "relevance": "相关性下降，建议检查查询重写或检索策略",
                    "efficiency": "效率下降，建议优化检索流程或缓存机制",
                    "answer_quality": "答案质量下降，建议检查生成 prompt 或上下文组织",
                    "retrieval_quality": "检索质量下降，建议优化分块策略或 embedding 模型",
                    "total_score": "总分下降，建议综合检查各环节"
                }
                suggestion = suggestions.get(metric, "建议进一步分析")
                lines.append(f"- **{metric}** 下降较多: {suggestion}")

        if metrics_improved > metrics_declined:
            lines.append("- 优化版本整体有效，建议采用")
        elif metrics_declined > metrics_improved:
            lines.append("- 优化版本效果不佳，建议回退或进一步调优")
        else:
            lines.append("- 差异不显著，可根据其他因素（性能、复杂度）选择")

        lines.append("")
        lines.append("---")
        lines.append(f"*报告生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")
        lines.append("*由 RAG A/B 测试系统自动生成*")

        return lines

class PipelineDiagnostics:
    """基于 Pipeline Trace 的细粒度根因诊断器

    诊断类型：
    - retrieval_miss: 检索层失败（精排后无相关文档）
    - coarse_ranking_error: 粗排错误（相关文档在粗排中被淘汰）
    - fine_ranking_error: 精排排序错误（相关文档排名下降）
    - hyde_negative_impact: HyDE 负面影响（触发后质量下降）
    - generation_error: 生成失败（检索正确但生成差）
    - success: 成功
    """

    # 诊断阈值
    RANK_CHANGE_THRESHOLD = 3  # 排名下降超过3位视为异常
    RETRIEVAL_QUALITY_THRESHOLD = 6  # 检索质量阈值
    ANSWER_QUALITY_THRESHOLD = 6  # 答案质量阈值

    def __init__(self):
        pass

    def diagnose(self, test_results: List[Dict], scores: Dict = None) -> Dict:
        """对测试结果进行诊断

        Args:
            test_results: 测试结果列表（来自 test_results JSON）
            scores: 评分结果字典

        Returns:
            诊断结果，包含每个问题的诊断详情和汇总统计
        """
        scores_map = {}
        if scores and "scores" in scores:
            for s in scores["scores"]:
                scores_map[s["question_id"]] = s

        diagnoses = []
        summary = {
            "total": len(test_results),
            "by_type": {},
            "with_hyde_negative": 0,
            "coarse_ranking_errors": 0,
            "fine_ranking_errors": 0,
            "retrieval_misses": 0,
            "generation_errors": 0,
            "success": 0
        }

        for result in test_results:
            q_id = result.get("question_id", 0)
            metrics = result.get("metrics", {})
            score_data = scores_map.get(q_id, {})

            diagnosis = self._diagnose_single(
                result=result,
                metrics=metrics,
                score_data=score_data
            )
            diagnoses.append(diagnosis)

            # 更新汇总统计
            diag_type = diagnosis["primary_cause"]
            summary["by_type"][diag_type] = summary["by_type"].get(diag_type, 0) + 1

            if diag_type == "hyde_negative_impact":
                summary["with_hyde_negative"] += 1
            elif diag_type == "coarse_ranking_error":
                summary["coarse_ranking_errors"] += 1
            elif diag_type == "fine_ranking_error":
                summary["fine_ranking_errors"] += 1
            elif diag_type == "retrieval_miss":
                summary["retrieval_misses"] += 1
            elif diag_type == "generation_error":
                summary["generation_errors"] += 1
            elif diag_type == "success":
                summary["success"] += 1

        return {
            "diagnoses": diagnoses,
            "summary": summary
        }

    def _diagnose_single(
        self,
        result: Dict,
        metrics: Dict,
        score_data: Dict
    ) -> Dict:
        """对单个问题进行诊断

        Args:
            result: 单个测试结果
            metrics: metrics 字段（包含 pipeline_trace）
            score_data: 评分数据

        Returns:
            诊断结果字典
        """
        q_id = result.get("question_id", 0)
        question = result.get("question", "")

        # 提取 pipeline_trace
        pipeline_trace = metrics.get("pipeline_trace", {})
        fine_ranking = pipeline_trace.get("fine_ranking", [])
        coarse_ranking = pipeline_trace.get("coarse_ranking", [])

        # 提取粗排和精排的文档ID集合
        coarse_doc_ids = {item["id"] for item in coarse_ranking}
        fine_doc_ids = {item["id"] for item in fine_ranking}

        # 收集诊断证据
        evidence = {
            "fine_ranking_has_answer": [],      # 精排中有答案的文档
            "coarse_ranking_has_answer": [],    # 粗排中有答案的文档（但可能未进入精排）
            "fine_ranking_no_answer": [],       # 精排中无答案的文档
            "rank_changes": [],                 # 排名变化
            "hyde_triggered": pipeline_trace.get("hyde_triggered", False),
            "hyde_query_type": pipeline_trace.get("hyde_query_type", None),
            "supplement_triggered": pipeline_trace.get("supplement_triggered", False)
        }

        # 分析精排结果
        for item in fine_ranking:
            doc_info = {
                "id": item["id"],
                "content_preview": item.get("content_preview", "")[:50],
                "has_answer": item.get("has_answer", "N"),
                "relevance_score": item.get("relevance_score", 0),
                "coarse_rank": item.get("coarse_rank"),
                "fine_rank": item.get("fine_rank"),
                "rank_change": item.get("rank_change")
            }
            if item.get("has_answer") == "Y":
                evidence["fine_ranking_has_answer"].append(doc_info)
            else:
                evidence["fine_ranking_no_answer"].append(doc_info)

            if item.get("rank_change") is not None:
                evidence["rank_changes"].append(item["rank_change"])

        # 分析粗排结果（找出未进入精排的有答案文档）
        for item in coarse_ranking:
            if item["id"] not in fine_doc_ids and item.get("has_answer") == "Y":
                evidence["coarse_ranking_has_answer"].append({
                    "id": item["id"],
                    "content_preview": item.get("content_preview", "")[:50],
                    "coarse_rank": item.get("coarse_rank") or (coarse_ranking.index(item) + 1)
                })

        # 开始诊断
        primary_cause = "unknown"
        cause_details = ""
        confidence = 0.0

        # 1. 检查是否是检索失败 (retrieval_miss)
        if not evidence["fine_ranking_has_answer"]:
            primary_cause = "retrieval_miss"
            cause_details = "精排后无任何包含答案的文档，可能原因：查询改写不准、索引稀疏、文档分块不合理"
            confidence = 0.95
            if evidence["hyde_triggered"]:
                cause_details += "（HyDE被触发但未改善）"

        # 2. 检查 HyDE 负面影响
        elif evidence["hyde_triggered"] and score_data:
            retrieval_quality = score_data.get("retrieval_quality", 10)
            if retrieval_quality < self.RETRIEVAL_QUALITY_THRESHOLD:
                # HyDE触发且检索质量差，可能是负面影响
                primary_cause = "hyde_negative_impact"
                cause_details = f"HyDE触发后检索质量下降：retrieval_quality={retrieval_quality:.1f}"
                confidence = 0.75

        # 3. 检查粗排错误 (coarse_ranking_error)
        if primary_cause == "unknown" and evidence["coarse_ranking_has_answer"]:
            primary_cause = "coarse_ranking_error"
            cause_details = f"粗排淘汰了有答案的文档：{len(evidence['coarse_ranking_has_answer'])}个有答案文档未进入精排候选"
            confidence = 0.90

            # 提供具体证据
            dropped_docs = evidence["coarse_ranking_has_answer"]
            if dropped_docs:
                dropped_info = ", ".join([f"doc_{d['coarse_rank']}" for d in dropped_docs[:3]])
                cause_details += f"（被淘汰文档：{dropped_info}）"

        # 4. 检查精排排序错误 (fine_ranking_error)
        if primary_cause == "unknown":
            # 检查是否有答案文档排名下降过多
            significant_drop = [
                item for item in evidence["fine_ranking_has_answer"]
                if item.get("rank_change") and item["rank_change"] < -self.RANK_CHANGE_THRESHOLD
            ]
            if significant_drop:
                primary_cause = "fine_ranking_error"
                # 找出下降最多的文档
                worst = min(significant_drop, key=lambda x: x["rank_change"])
                cause_details = f"精排将答案文档排名从 {worst['coarse_rank']} 降至 {worst['fine_rank']}（下降 {-worst['rank_change']} 位）"
                confidence = 0.85

        # 5. 检查生成失败 (generation_error)
        if primary_cause == "unknown" and score_data:
            answer_quality = score_data.get("answer_quality", 10)
            retrieval_quality = score_data.get("retrieval_quality", 10)

            if (evidence["fine_ranking_has_answer"] and
                answer_quality < self.ANSWER_QUALITY_THRESHOLD and
                retrieval_quality >= self.RETRIEVAL_QUALITY_THRESHOLD):
                primary_cause = "generation_error"
                cause_details = f"检索正确但生成质量低：answer_quality={answer_quality:.1f}, retrieval_quality={retrieval_quality:.1f}"
                confidence = 0.80

        # 6. 如果以上都不是，检查是否是成功
        if primary_cause == "unknown":
            if score_data and score_data.get("total_score", 0) >= 8:
                primary_cause = "success"
                cause_details = "各项指标正常"
                confidence = 1.0
            else:
                # 无法归类
                primary_cause = "unknown_failure"
                cause_details = "无法明确归类到已知失败类型"
                confidence = 0.5

        # 构建证据摘要
        evidence_summary = {
            "fine_ranking_count": len(fine_ranking),
            "has_answer_in_fine": len(evidence["fine_ranking_has_answer"]),
            "has_answer_in_coarse_not_fine": len(evidence["coarse_ranking_has_answer"]),
            "rank_changes": evidence["rank_changes"],
            "avg_rank_change": sum(evidence["rank_changes"]) / len(evidence["rank_changes"]) if evidence["rank_changes"] else 0
        }

        return {
            "question_id": q_id,
            "question": question,
            "primary_cause": primary_cause,
            "confidence": confidence,
            "cause_details": cause_details,
            "evidence": evidence_summary,
            "fine_ranking_has_answer": evidence["fine_ranking_has_answer"],
            "coarse_ranking_dropped": evidence["coarse_ranking_has_answer"],
            "hyde_triggered": evidence["hyde_triggered"],
            "supplement_triggered": evidence["supplement_triggered"]
        }

    def build_diagnosis_table(self, diagnoses: List[Dict]) -> List[str]:
        """构建诊断结果表格（用于报告）

        Args:
            diagnoses: 诊断结果列表

        Returns:
            Markdown 格式的表格行
        """
        lines = []

        # 汇总表格
        lines.append("### 7.1 诊断汇总")
        lines.append("")
        lines.append("| 问题ID | 主导失败原因 | 置信度 | 证据 |")
        lines.append("|--------|--------------|--------|------|")

        for d in diagnoses:
            cause = d["primary_cause"]
            confidence = f"{d['confidence']:.0%}"
            evidence = d["cause_details"][:40] + "..." if len(d["cause_details"]) > 40 else d["cause_details"]

            lines.append(f"| {d['question_id']} | {cause} | {confidence} | {evidence} |")

        return lines

    def build_diagnosis_details(self, diagnoses: List[Dict]) -> List[str]:
        """构建详细诊断信息（用于报告）

        Args:
            diagnoses: 诊断结果列表

        Returns:
            Markdown 格式的详细诊断信息
        """
        lines = [
            "",
            "### 7.2 详细诊断信息",
            ""
        ]

        # 按诊断类型分组
        by_cause = {}
        for d in diagnoses:
            cause = d["primary_cause"]
            if cause not in by_cause:
                by_cause[cause] = []
            by_cause[cause].append(d)

        # 各类别的详细说明
        cause_descriptions = {
            "retrieval_miss": "检索层失败：精排结果中无任何包含答案的文档",
            "coarse_ranking_error": "粗排错误：有答案的文档在粗排后被淘汰，未进入精排候选",
            "fine_ranking_error": "精排排序错误：有答案的文档在精排中排名过低",
            "hyde_negative_impact": "HyDE 负面影响：HyDE 触发后检索质量反而下降",
            "generation_error": "生成失败：检索到了正确答案内容，但生成模型未正确使用或产生幻觉",
            "success": "成功：RAG 流程各环节正常",
            "unknown_failure": "未知失败：无法归类到已知失败类型"
        }

        for cause, cause_diagnoses in sorted(by_cause.items()):
            if cause == "success":
                continue  # 成功的不需要详细说明

            lines.append(f"#### {cause.replace('_', ' ').title()}")
            lines.append("")
            lines.append(f"**{cause_descriptions.get(cause, cause)}**")
            lines.append("")
            lines.append(f"涉及问题数: {len(cause_diagnoses)}")
            lines.append("")

            for d in cause_diagnoses[:5]:  # 最多显示5个
                lines.append(f"**问题 {d['question_id']}**: {d['question'][:60]}...")
                lines.append(f"- 原因: {d['cause_details']}")
                lines.append(f"- 置信度: {d['confidence']:.0%}")

                # 添加具体证据
                if d.get("fine_ranking_has_answer"):
                    lines.append(f"- 精排有答案文档: {len(d['fine_ranking_has_answer'])}个")
                if d.get("coarse_ranking_dropped"):
                    lines.append(f"- 粗排淘汰: {len(d['coarse_ranking_dropped'])}个有答案文档")

                lines.append("")

        return lines

    def build_optimization_suggestions(self, summary: Dict) -> List[str]:
        """根据诊断汇总生成优化建议

        Args:
            summary: 诊断汇总

        Returns:
            Markdown 格式的优化建议
        """
        lines = [
            "",
            "### 7.3 优化建议",
            ""
        ]

        suggestions = []

        # 根据各类型失败数量生成建议
        if summary.get("retrieval_misses", 0) > 0:
            suggestions.extend([
                "**检索层优化**（retrieval_miss 问题较多）：",
                "- 检查查询改写策略，确保生成的查询变体能覆盖不同表达方式",
                "- 评估分块策略，考虑增大 chunk_size 或调整重叠度",
                "- 检查 embedding 模型是否适合当前文档类型",
                "- 评估索引是否完整，是否覆盖文档关键信息",
                ""
            ])

        if summary.get("coarse_ranking_errors", 0) > 0:
            suggestions.extend([
                "**粗排优化**（coarse_ranking_error 问题较多）：",
                "- 检查 reranker 模型是否针对当前领域调优",
                "- 调整 COARSE_TOP_K 参数，增加粗排候选数量",
                "- 分析被淘汰文档的特征，更新训练数据或调整阈值",
                ""
            ])

        if summary.get("fine_ranking_errors", 0) > 0:
            suggestions.extend([
                "**精排优化**（fine_ranking_error 问题较多）：",
                "- 检查精排（Listwise）排序 prompt 是否有效",
                "- 评估精排模型规模是否足够（当前使用 1.5B 模型）",
                "- 分析排名下降案例，调整排名计算逻辑",
                ""
            ])

        if summary.get("with_hyde_negative", 0) > 0:
            suggestions.extend([
                "**HyDE 优化**（hyde_negative_impact 问题较多）：",
                "- 重新评估 HyDE 触发条件，减少误触发",
                "- 检查 hypothetical document 生成质量",
                "- 考虑对 HyDE 结果进行二次验证",
                ""
            ])

        if summary.get("generation_errors", 0) > 0:
            suggestions.extend([
                "**生成层优化**（generation_error 问题较多）：",
                "- 优化答案生成 prompt，增强上下文组织能力",
                "- 检查 relevant_docs 的排序是否合理",
                "- 考虑更换更强的生成模型",
                ""
            ])

        if not suggestions:
            suggestions.append("系统整体表现良好，未发现明显瓶颈。")

        lines.extend(suggestions)
        return lines



    # ==================== A/B 测试报告生成 ====================

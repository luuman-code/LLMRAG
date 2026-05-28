"""
白盒测试报告生成器
生成白盒验证报告，包括各机制验证通过率和问题详情
"""

from typing import Dict, List, Any


class WhiteBoxReportGenerator:
    """白盒测试报告生成器"""

    def __init__(self):
        """初始化白盒报告生成器"""
        pass

    def generate_report(
        self,
        test_results: List[Dict],
        dataset: Dict = None
    ) -> str:
        """生成白盒验证报告

        Args:
            test_results: 测试结果列表
            dataset: 测试数据集（包含 questions 和期望值）

        Returns:
            Markdown 格式的白盒报告
        """
        lines = []

        # 标题
        lines.append("## 八、白盒验证报告")
        lines.append("")
        lines.append("> 本报告验证 RAG 系统各内部机制是否正确执行")
        lines.append("")

        # 构建期望值映射
        expectations_map = self._build_expectations_map(dataset)

        # 收集所有验证结果
        all_validations = []
        for result in test_results:
            q_id = result.get("question_id")
            expectations = expectations_map.get(q_id, {})
            validation = self._extract_validation(result, expectations)
            if validation:
                validation["question_id"] = q_id
                all_validations.append(validation)

        if not all_validations:
            lines.append("**无可用的白盒验证数据**")
            lines.append("")
            return "\n".join(lines)

        # 汇总统计
        summary = self._generate_summary(all_validations)

        # 模块通过率统计表
        lines.extend(self._build_module_stats_table(summary))
        lines.append("")

        # 各模块详细统计
        lines.extend(self._build_module_details(summary))
        lines.append("")

        # 问题详情
        lines.extend(self._build_problem_details(all_validations, summary))

        return "\n".join(lines)

    def _build_expectations_map(self, dataset: Dict = None) -> Dict:
        """构建问题期望值映射

        Args:
            dataset: 测试数据集

        Returns:
            {question_id: expectations} 字典
        """
        if not dataset:
            return {}

        expectations_map = {}
        for q in dataset.get("questions", []):
            q_id = q.get("question_id")
            expectations_map[q_id] = q.get("white_box_expectations", {})
        return expectations_map

    def _extract_validation(
        self,
        result: Dict,
        expectations: Dict
    ) -> Dict:
        """从测试结果中提取验证数据

        Args:
            result: 测试结果
            expectations: 期望值

        Returns:
            验证结果字典
        """
        metrics = result.get("metrics", {})
        pipeline_trace = metrics.get("pipeline_trace", {})

        if not pipeline_trace:
            return {}

        validation = {}

        # HyDE 分类
        hyde_exp = expectations.get("hyde", {})
        validation["hyde_classification"] = {
            "expected": hyde_exp.get("expected_query_type"),
            "actual": pipeline_trace.get("hyde_query_type"),
            "triggered": pipeline_trace.get("hyde_triggered", False)
        }

        # 补充检索
        supplement_exp = expectations.get("supplement", {})
        validation["supplement_trigger"] = {
            "expected": supplement_exp.get("expected_trigger", False),
            "actual": pipeline_trace.get("supplement_triggered", False)
        }

        # 精排 has_answer
        fine_ranking = pipeline_trace.get("fine_ranking", [])
        expected_has_answer = set(expectations.get("expected_has_answer_doc_ids", []))
        actual_has_answer = {
            f.get("id") for f in fine_ranking if f.get("has_answer") == "Y"
        }
        validation["has_answer"] = {
            "expected": list(expected_has_answer),
            "actual": list(actual_has_answer),
            "correct": expected_has_answer == actual_has_answer
        }

        # 粗排/精排排序
        coarse_ranking = pipeline_trace.get("coarse_ranking", [])
        coarse_scores = [c.get("coarse_score", 0) for c in coarse_ranking]
        fine_scores = [f.get("relevance_score", 0) for f in fine_ranking]

        validation["coarse_descending"] = self._is_descending(coarse_scores)
        validation["fine_descending"] = self._is_descending(fine_scores)

        # RRF
        candidates = pipeline_trace.get("candidates", [])
        rrf_scores = [c.get("rrf_score", 0) for c in candidates]
        validation["rrf_descending"] = self._is_descending(rrf_scores) if rrf_scores else True

        return validation

    def _is_descending(self, scores: List[float]) -> bool:
        """检查分数列表是否降序"""
        if not scores:
            return True
        return all(scores[i] >= scores[i+1] for i in range(len(scores)-1))

    def _generate_summary(self, all_validations: List[Dict]) -> Dict:
        """生成验证汇总

        Args:
            all_validations: 所有验证结果

        Returns:
            汇总统计字典
        """
        modules = [
            "hyde_classification",
            "supplement_trigger",
            "has_answer",
            "coarse_descending",
            "fine_descending",
            "rrf_descending"
        ]

        summary = {m: {"total": 0, "passed": 0, "failed": 0} for m in modules}

        for val in all_validations:
            # HyDE 分类
            hc = val.get("hyde_classification", {})
            summary["hyde_classification"]["total"] += 1
            if hc.get("expected") is None:  # 跳过无期望的
                summary["hyde_classification"]["total"] -= 1
            elif hc.get("expected") == hc.get("actual"):
                summary["hyde_classification"]["passed"] += 1
            else:
                summary["hyde_classification"]["failed"] += 1

            # 补充检索触发
            st = val.get("supplement_trigger", {})
            summary["supplement_trigger"]["total"] += 1
            if st.get("expected") == st.get("actual"):
                summary["supplement_trigger"]["passed"] += 1
            else:
                summary["supplement_trigger"]["failed"] += 1

            # has_answer 标记
            ha = val.get("has_answer", {})
            summary["has_answer"]["total"] += 1
            if ha.get("correct", False):
                summary["has_answer"]["passed"] += 1
            else:
                summary["has_answer"]["failed"] += 1

            # 粗排降序
            cd = val.get("coarse_descending", True)
            summary["coarse_descending"]["total"] += 1
            if cd:
                summary["coarse_descending"]["passed"] += 1
            else:
                summary["coarse_descending"]["failed"] += 1

            # 精排降序
            fd = val.get("fine_descending", True)
            summary["fine_descending"]["total"] += 1
            if fd:
                summary["fine_descending"]["passed"] += 1
            else:
                summary["fine_descending"]["failed"] += 1

            # RRF 降序
            rd = val.get("rrf_descending", True)
            summary["rrf_descending"]["total"] += 1
            if rd:
                summary["rrf_descending"]["passed"] += 1
            else:
                summary["rrf_descending"]["failed"] += 1

        return summary

    def _build_module_stats_table(self, summary: Dict) -> List[str]:
        """构建模块通过率统计表

        Args:
            summary: 汇总统计

        Returns:
            Markdown 行列表
        """
        lines = []

        module_names = {
            "hyde_classification": "HyDE 分类",
            "supplement_trigger": "补充检索触发",
            "has_answer": "has_answer 标记",
            "coarse_descending": "粗排降序",
            "fine_descending": "精排降序",
            "rrf_descending": "RRF 融合降序"
        }

        lines.append("### 8.1 机制验证统计")
        lines.append("")
        lines.append("| 机制 | 通过率 | 通过/总数 | 状态 |")
        lines.append("|------|--------|----------|------|")

        for module, stats in summary.items():
            total = stats["total"]
            if total == 0:
                continue

            passed = stats["passed"]
            rate = passed / total * 100
            status = "✅" if rate >= 80 else ("⚠️" if rate >= 60 else "❌")

            lines.append(f"| {module_names.get(module, module)} | {rate:.1f}% | {passed}/{total} | {status} |")

        return lines

    def _build_module_details(self, summary: Dict) -> List[str]:
        """构建各模块详细统计

        Args:
            summary: 汇总统计

        Returns:
            Markdown 行列表
        """
        lines = []
        lines.append("### 8.2 各机制详细分析")
        lines.append("")

        # HyDE 分类
        hc = summary.get("hyde_classification", {})
        total = hc.get("total", 0)
        if total > 0:
            passed = hc.get("passed", 0)
            rate = passed / total * 100
            lines.append(f"**HyDE 分类准确性**: {rate:.1f}% ({passed}/{total})")
            if rate < 80:
                lines.append("  - ⚠️ 分类器准确性偏低，建议检查 `HyDE.classify_query_type()` 的判断逻辑")
            lines.append("")

        # 补充检索
        st = summary.get("supplement_trigger", {})
        total = st.get("total", 0)
        if total > 0:
            passed = st.get("passed", 0)
            rate = passed / total * 100
            lines.append(f"**补充检索触发**: {rate:.1f}% ({passed}/{total})")
            if rate < 80:
                lines.append("  - ⚠️ 触发决策准确性偏低，建议检查 `SupplementRetriever.should_retrieve()` 逻辑")
            lines.append("")

        # has_answer 标记
        ha = summary.get("has_answer", {})
        total = ha.get("total", 0)
        if total > 0:
            passed = ha.get("passed", 0)
            rate = passed / total * 100
            lines.append(f"**has_answer 标记准确性**: {rate:.1f}% ({passed}/{total})")
            if rate < 70:
                lines.append("  - ⚠️ 标记准确性偏低，建议检查 `FineRanker._listwise_rank()` 的答案判断逻辑")
            lines.append("")

        return lines

    def _build_problem_details(
        self,
        all_validations: List[Dict],
        summary: Dict
    ) -> List[str]:
        """构建问题详情

        Args:
            all_validations: 所有验证结果
            summary: 汇总统计

        Returns:
            Markdown 行列表
        """
        lines = []
        lines.append("### 8.3 问题详情")
        lines.append("")

        # 收集各类问题
        hyde_errors = []
        supplement_errors = []
        has_answer_errors = []
        ranking_errors = []

        for val in all_validations:
            q_id = val.get("question_id")

            # HyDE 分类错误
            hc = val.get("hyde_classification", {})
            if hc.get("expected") is not None and hc.get("expected") != hc.get("actual"):
                hyde_errors.append({
                    "q_id": q_id,
                    "expected": hc.get("expected"),
                    "actual": hc.get("actual"),
                    "triggered": hc.get("triggered")
                })

            # 补充检索错误
            st = val.get("supplement_trigger", {})
            if st.get("expected") != st.get("actual"):
                supplement_errors.append({
                    "q_id": q_id,
                    "expected": st.get("expected"),
                    "actual": st.get("actual")
                })

            # has_answer 错误
            ha = val.get("has_answer", {})
            if not ha.get("correct", False):
                has_answer_errors.append({
                    "q_id": q_id,
                    "expected": ha.get("expected"),
                    "actual": ha.get("actual")
                })

            # 排序错误
            if not val.get("coarse_descending", True):
                ranking_errors.append({"q_id": q_id, "type": "粗排"})
            if not val.get("fine_descending", True):
                ranking_errors.append({"q_id": q_id, "type": "精排"})

        # HyDE 分类错误
        if hyde_errors:
            lines.append("**HyDE 分类错误** (" + str(len(hyde_errors)) + "题):")
            for err in hyde_errors[:5]:  # 最多显示5个
                lines.append(f"- Q{err['q_id']}: expected={err['expected']}, actual={err['actual']}")
            if len(hyde_errors) > 5:
                lines.append(f"- ... 还有 {len(hyde_errors) - 5} 题")
            lines.append("")

        # 补充检索错误
        if supplement_errors:
            lines.append("**补充检索触发错误** (" + str(len(supplement_errors)) + "题):")
            for err in supplement_errors[:5]:
                lines.append(f"- Q{err['q_id']}: expected_trigger={err['expected']}, actual={err['actual']}")
            if len(supplement_errors) > 5:
                lines.append(f"- ... 还有 {len(supplement_errors) - 5} 题")
            lines.append("")

        # has_answer 错误
        if has_answer_errors:
            lines.append("**has_answer 标记错误** (" + str(len(has_answer_errors)) + "题):")
            for err in has_answer_errors[:5]:
                lines.append(f"- Q{err['q_id']}: expected={err['expected']}, actual={err['actual']}")
            if len(has_answer_errors) > 5:
                lines.append(f"- ... 还有 {len(has_answer_errors) - 5} 题")
            lines.append("")

        # 排序错误
        if ranking_errors:
            lines.append("**排序异常** (" + str(len(ranking_errors)) + "题):")
            for err in ranking_errors[:5]:
                lines.append(f"- Q{err['q_id']}: {err['type']} 分数未严格降序")
            if len(ranking_errors) > 5:
                lines.append(f"- ... 还有 {len(ranking_errors) - 5} 题")
            lines.append("")

        if not any([hyde_errors, supplement_errors, has_answer_errors, ranking_errors]):
            lines.append("✅ **所有机制验证通过，无异常问题**")
            lines.append("")

        return lines

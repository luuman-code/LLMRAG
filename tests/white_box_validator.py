"""
白盒验证器
对比 pipeline_trace 中的中间结果与期望值，验证各机制是否正确执行
"""

from typing import Dict, List, Any, Set, Optional


def _safe_float(value: Any, default: float = 0.0) -> float:
    """安全地将值转换为 float，处理 None 和无效值

    Args:
        value: 要转换的值
        default: 默认值

    Returns:
        转换后的 float 值
    """
    if value is None:
        return default
    try:
        return float(value)
    except (ValueError, TypeError):
        return default


class WhiteBoxValidator:
    """白盒验证器"""

    # has_answer 标记的 F1 阈值
    HAS_ANSWER_F1_THRESHOLD = 0.7

    def __init__(self):
        """初始化白盒验证器"""
        pass

    def validate_all(
        self,
        test_result: Dict,
        expectations: Optional[Dict] = None
    ) -> Dict:
        """验证所有机制

        Args:
            test_result: 测试结果（包含 metrics.pipeline_trace）
            expectations: 期望值字典（可选）

        Returns:
            验证结果字典
        """
        metrics = test_result.get("metrics", {})
        pipeline_trace = metrics.get("pipeline_trace", {})

        validation_results = {}

        # 1. HyDE 分类验证
        if expectations:
            hyde_exp = expectations.get("hyde", {})
            validation_results["hyde_classification"] = self.validate_hyde_classification(
                actual_type=pipeline_trace.get("hyde_query_type"),
                expected_type=hyde_exp.get("expected_query_type")
            )

        # 2. HyDE 生成验证（检查是否生成了假设文档）
        validation_results["hyde_generation"] = self.validate_hyde_generation(
            triggered=pipeline_trace.get("hyde_triggered", False),
            hyde_query=pipeline_trace.get("hyde_query")
        )

        # 3. RRF 融合验证
        validation_results["rrf_fusion"] = self.validate_rrf_fusion(
            candidates=pipeline_trace.get("candidates", [])
        )

        # 4. 粗排验证
        validation_results["coarse_ranking"] = self.validate_coarse_ranking(
            coarse_ranking=pipeline_trace.get("coarse_ranking", [])
        )

        # 5. 精排验证
        validation_results["fine_ranking"] = self.validate_fine_ranking(
            fine_ranking=pipeline_trace.get("fine_ranking", [])
        )

        # 6. has_answer 标记验证
        if expectations:
            # 支持两种格式：expected_has_answer_doc_ids (ID列表) 或 expected_has_answer_content (内容关键词)
            expected_has_answer_ids = set(expectations.get("expected_has_answer_doc_ids", []))
            expected_has_answer_content = expectations.get("expected_has_answer_content", [])
            validation_results["fine_ranking_has_answer"] = self.validate_has_answer_marking(
                fine_ranking=pipeline_trace.get("fine_ranking", []),
                expected_has_answer_ids=expected_has_answer_ids,
                expected_has_answer_content=expected_has_answer_content
            )

        # 7. 补充检索触发验证
        if expectations:
            supplement_exp = expectations.get("supplement", {})
            validation_results["supplement_trigger"] = self.validate_supplement_trigger(
                should_trigger=supplement_exp.get("expected_trigger", False),
                actually_triggered=pipeline_trace.get("supplement_triggered", False)
            )

        return validation_results

    def validate_hyde_classification(
        self,
        actual_type: Optional[str],
        expected_type: Optional[str]
    ) -> Dict:
        """验证 HyDE 分类准确性

        Args:
            actual_type: 实际分类类型
            expected_type: 期望分类类型

        Returns:
            验证结果
        """
        if expected_type is None:
            return {
                "module": "hyde_classification",
                "passed": True,
                "expected": None,
                "actual": actual_type,
                "skipped": True
            }

        correct = actual_type == expected_type
        return {
            "module": "hyde_classification",
            "passed": correct,
            "expected": expected_type,
            "actual": actual_type,
            "correct": correct,
            "skipped": False
        }

    def validate_hyde_generation(
        self,
        triggered: bool,
        hyde_query: Optional[str]
    ) -> Dict:
        """验证 HyDE 生成质量

        Args:
            triggered: 是否触发了 HyDE
            hyde_query: 生成的假设文档

        Returns:
            验证结果
        """
        if not triggered:
            return {
                "module": "hyde_generation",
                "passed": True,
                "triggered": False,
                "skipped": True,
                "reason": "HyDE 未触发，无需验证生成质量"
            }

        # 检查假设文档是否非空
        has_content = hyde_query is not None and len(hyde_query.strip()) > 0
        return {
            "module": "hyde_generation",
            "passed": has_content,
            "triggered": True,
            "has_hypothetical_doc": has_content,
            "doc_length": len(hyde_query) if hyde_query else 0,
            "skipped": False
        }

    def validate_rrf_fusion(
        self,
        candidates: List[Dict]
    ) -> Dict:
        """验证 RRF 融合分数计算

        Args:
            candidates: 候选文档列表（RRF融合后）

        Returns:
            验证结果
        """
        if not candidates:
            return {
                "module": "rrf_fusion",
                "passed": True,
                "candidate_count": 0,
                "skipped": True,
                "reason": "无候选文档"
            }

        # 验证 RRF 分数计算正确性
        # RRF_K = 60，RRF分数 = Σ 1/(60 + rank)
        RRF_K = 60
        score_errors = []
        total_verified = 0

        for candidate in candidates:
            rrf_score = _safe_float(candidate.get("rrf_score"))
            retrieval_types = candidate.get("retrieval_types", [])

            # 检查是否有 dense/sparse 贡献
            if retrieval_types:
                # 期望的分数应该是多个来源的累加
                # 这里只做基本验证：分数应该 > 0
                if rrf_score <= 0:
                    score_errors.append({
                        "doc_id": candidate.get("id"),
                        "error": "RRF score should be positive",
                        "score": rrf_score
                    })
                total_verified += 1

        # 验证排序是否按 RRF 分数降序
        scores = [_safe_float(c.get("rrf_score")) for c in candidates]
        is_descending = all(scores[i] >= scores[i+1] for i in range(len(scores)-1))

        return {
            "module": "rrf_fusion",
            "passed": is_descending and len(score_errors) == 0,
            "candidate_count": len(candidates),
            "scores_verified": total_verified,
            "score_errors": score_errors,
            "is_descending": is_descending,
            "skipped": False
        }

    def validate_coarse_ranking(
        self,
        coarse_ranking: List[Dict]
    ) -> Dict:
        """验证粗排排序是否降序

        Args:
            coarse_ranking: 粗排结果列表

        Returns:
            验证结果
        """
        if not coarse_ranking:
            return {
                "module": "coarse_ranking",
                "passed": True,
                "count": 0,
                "skipped": True,
                "reason": "无粗排结果"
            }

        # 提取分数并验证降序
        scores = [_safe_float(c.get("coarse_score")) for c in coarse_ranking]
        is_descending = all(scores[i] >= scores[i+1] for i in range(len(scores)-1))

        # 检查分数是否单调
        has_ties = len(scores) != len(set(scores))  # 有相同分数是正常的

        return {
            "module": "coarse_ranking",
            "passed": is_descending,
            "count": len(coarse_ranking),
            "scores": scores[:5] if len(scores) > 5 else scores,  # 只显示前5个
            "is_descending": is_descending,
            "has_ties": has_ties,
            "skipped": False
        }

    def validate_fine_ranking(
        self,
        fine_ranking: List[Dict]
    ) -> Dict:
        """验证精排排序是否降序

        Args:
            fine_ranking: 精排结果列表

        Returns:
            验证结果
        """
        if not fine_ranking:
            return {
                "module": "fine_ranking",
                "passed": True,
                "count": 0,
                "skipped": True,
                "reason": "无精排结果"
            }

        # 提取 relevance_score 并验证降序
        scores = [_safe_float(f.get("relevance_score")) for f in fine_ranking]
        is_descending = all(scores[i] >= scores[i+1] for i in range(len(scores)-1))

        # 提取 rank_change 统计
        rank_changes = [_safe_float(f.get("rank_change")) for f in fine_ranking]
        avg_rank_change = sum(rank_changes) / len(rank_changes) if rank_changes else 0

        return {
            "module": "fine_ranking",
            "passed": is_descending,
            "count": len(fine_ranking),
            "scores": scores[:5] if len(scores) > 5 else scores,
            "is_descending": is_descending,
            "avg_rank_change": round(avg_rank_change, 2),
            "skipped": False
        }

    def validate_has_answer_marking(
        self,
        fine_ranking: List[Dict],
        expected_has_answer_ids: Set[str] = None,
        expected_has_answer_content: List[str] = None
    ) -> Dict:
        """验证 has_answer 标记准确性

        Args:
            fine_ranking: 精排结果列表
            expected_has_answer_ids: 期望标记为有答案的文档 ID 集合（已废弃，使用 expected_has_answer_content）
            expected_has_answer_content: 期望答案所在内容的关键词列表（用于内容匹配验证）

        Returns:
            验证结果
        """
        # 处理默认参数
        if expected_has_answer_ids is None:
            expected_has_answer_ids = set()
        if expected_has_answer_content is None:
            expected_has_answer_content = []

        # 如果两种期望值都没有提供，则跳过验证
        if not expected_has_answer_ids and not expected_has_answer_content:
            return {
                "module": "fine_ranking_has_answer",
                "passed": True,
                "expected_count": 0,
                "skipped": True,
                "reason": "无期望标注"
            }

        # 如果提供了内容关键词，使用内容匹配验证
        if expected_has_answer_content:
            return self._validate_has_answer_by_content(
                fine_ranking, expected_has_answer_content
            )

        # 如果只提供了 ID 列表，使用 ID 匹配验证（已废弃）
        return self._validate_has_answer_by_ids(
            fine_ranking, expected_has_answer_ids
        )

    def _validate_has_answer_by_content(
        self,
        fine_ranking: List[Dict],
        expected_keywords: List[str]
    ) -> Dict:
        """通过内容关键词验证 has_answer 标记准确性

        Args:
            fine_ranking: 精排结果列表
            expected_keywords: 期望答案内容的关键词列表

        Returns:
            验证结果
        """
        # 检查每个文档的 content_preview 是否包含期望关键词
        docs_with_keywords = set()
        for doc in fine_ranking:
            content = doc.get("content_preview", "").lower()
            # 检查是否包含所有期望关键词
            if all(kw.lower() in content for kw in expected_keywords):
                docs_with_keywords.add(doc.get("id"))

        # 提取实际标记为有答案的文档 ID
        actual_has_answer = {
            f.get("id") for f in fine_ranking
            if f.get("has_answer") == "Y"
        }

        # 计算准确率指标
        true_positive = len(docs_with_keywords & actual_has_answer)
        false_positive = len(actual_has_answer - docs_with_keywords)
        false_negative = len(docs_with_keywords - actual_has_answer)

        precision = true_positive / (true_positive + false_positive) if actual_has_answer else 0
        recall = true_positive / (true_positive + false_negative) if docs_with_keywords else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        return {
            "module": "fine_ranking_has_answer",
            "passed": f1 >= self.HAS_ANSWER_F1_THRESHOLD,
            "expected_has_answer": list(docs_with_keywords),
            "actual_has_answer": list(actual_has_answer),
            "expected_keywords": expected_keywords,
            "matched_by_content": True,
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
            "threshold": self.HAS_ANSWER_F1_THRESHOLD,
            "skipped": False
        }

    def _validate_has_answer_by_ids(
        self,
        fine_ranking: List[Dict],
        expected_has_answer_ids: Set[str]
    ) -> Dict:
        """通过文档 ID 验证 has_answer 标记准确性（已废弃）

        Args:
            fine_ranking: 精排结果列表
            expected_has_answer_ids: 期望标记为有答案的文档 ID 集合

        Returns:
            验证结果
        """
        # 提取实际标记为有答案的文档 ID
        actual_has_answer = {
            f.get("id") for f in fine_ranking
            if f.get("has_answer") == "Y"
        }

        # 计算准确率指标
        true_positive = len(expected_has_answer_ids & actual_has_answer)
        false_positive = len(actual_has_answer - expected_has_answer_ids)
        false_negative = len(expected_has_answer_ids - actual_has_answer)

        precision = true_positive / (true_positive + false_positive) if actual_has_answer else 0
        recall = true_positive / (true_positive + false_negative) if expected_has_answer_ids else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

        return {
            "module": "fine_ranking_has_answer",
            "passed": f1 >= self.HAS_ANSWER_F1_THRESHOLD,
            "expected_has_answer": list(expected_has_answer_ids),
            "actual_has_answer": list(actual_has_answer),
            "matched_by_content": False,
            "true_positive": true_positive,
            "false_positive": false_positive,
            "false_negative": false_negative,
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
            "threshold": self.HAS_ANSWER_F1_THRESHOLD,
            "skipped": False
        }

    def validate_supplement_trigger(
        self,
        should_trigger: bool,
        actually_triggered: bool
    ) -> Dict:
        """验证补充检索触发决策

        Args:
            should_trigger: 是否应该触发
            actually_triggered: 是否实际触发了

        Returns:
            验证结果
        """
        correct = should_trigger == actually_triggered
        return {
            "module": "supplement_trigger",
            "passed": correct,
            "expected_trigger": should_trigger,
            "actual_trigger": actually_triggered,
            "correct": correct,
            "skipped": False
        }

    def get_module_summary(self, validation_results: Dict) -> Dict:
        """汇总各模块验证结果

        Args:
            validation_results: validate_all() 返回的结果

        Returns:
            汇总统计
        """
        total = 0
        passed = 0
        skipped = 0

        module_stats = {}

        for module, result in validation_results.items():
            if result.get("skipped", False):
                skipped += 1
                module_stats[module] = "skipped"
            else:
                total += 1
                if result.get("passed", False):
                    passed += 1
                    module_stats[module] = "passed"
                else:
                    module_stats[module] = "failed"

        pass_rate = passed / total if total > 0 else 0

        return {
            "total": total,
            "passed": passed,
            "failed": total - passed,
            "skipped": skipped,
            "pass_rate": round(pass_rate * 100, 1),
            "module_stats": module_stats
        }

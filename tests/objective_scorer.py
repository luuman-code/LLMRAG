"""
客观评分器 (ObjectiveScorer)
基于 key_points 匹配率和 has_answer 标记准确率进行客观评分

优化方向：
1. answer_quality: 基于 key_points 匹配率计算
2. relevance: 结合 key_points 匹配率和回答针对性
3. retrieval_quality: 基于 has_answer 标记准确率计算
"""

import json
import re
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Tuple

from models.llm import LLMClient
from tests.rag_info import (
    get_scoring_prompt_local,
    get_scoring_prompt_cloud,
    build_ground_truth_context,
    RAG_SYSTEM_INFO
)


@dataclass
class ObjectiveScoreResult:
    """客观评分结果"""
    question_id: int

    # 核心指标（基于客观计算）
    answer_quality: float = 0.0  # 基于 key_points 匹配率
    relevance: float = 0.0  # 基于 key_points 匹配 + 回答针对性
    retrieval_quality: float = 0.0  # 基于 has_answer 准确率

    # 辅助指标
    efficiency: float = 0.0  # 基于回答长度
    total_score: float = 0.0  # 加权平均

    # 评分理由
    answer_quality_reason: str = ""
    relevance_reason: str = ""
    retrieval_quality_reason: str = ""
    efficiency_reason: str = ""

    # 详细分析
    key_points_match: List[bool] = field(default_factory=list)  # 每个 key_point 是否匹配
    key_points_match_rate: float = 0.0  # key_points 匹配率
    has_answer_correct: bool = False  # has_answer 标记是否正确
    has_answer_accuracy: float = 0.0  # has_answer 准确率
    answer_targetedness: int = 0  # 回答针对性 (0-4)

    @property
    def total_score_weighted(self) -> float:
        """加权总分: answer_quality(40%) + relevance(30%) + retrieval_quality(30%)"""
        return (
            self.answer_quality * 0.4 +
            self.relevance * 0.3 +
            self.retrieval_quality * 0.3
        )


class ObjectiveScorer:
    """客观评分器

    核心改进：
    1. answer_quality: 使用 key_points 匹配率计算，而非 LLM 主观判断
    2. relevance: 结合 key_points 匹配率和回答针对性
    3. retrieval_quality: 使用 has_answer 标记准确率，而非 LLM 主观判断
    """

    def __init__(
        self,
        llm_client: LLMClient = None,
        model: str = "qwen2.5:3b",
        batch_size: int = 2,
        base_url: str = "http://localhost:11434"
    ):
        """
        Args:
            llm_client: LLM 客户端（可选）
            model: 使用的模型
            batch_size: 批次大小
            base_url: Ollama 服务地址
        """
        self._llm_client = llm_client or LLMClient(base_url=base_url)
        self._model = model
        self._batch_size = batch_size

    def score(self, test_results: List[Dict]) -> List[ObjectiveScoreResult]:
        """评分入口

        Args:
            test_results: 测试结果列表，每个元素包含:
                - question_id: 问题ID
                - question: 问题文本
                - answer: 生成的答案
                - key_points: 关键信息点列表
                - sources: 检索来源（含 has_answer 标记）
                - expected_answer: 期望答案

        Returns:
            评分结果列表
        """
        if not test_results:
            return []

        results = []
        for result in test_results:
            score_result = self._score_single(result)
            results.append(score_result)

        return results

    def _score_single(self, result: Dict) -> ObjectiveScoreResult:
        """对单个问题评分"""
        q_id = result.get('question_id', 0)
        question = result.get('question', '')
        answer = result.get('answer', '')
        key_points = result.get('key_points', [])
        sources = result.get('sources', [])
        expected_answer = result.get('expected_answer', '')

        # 1. 计算 key_points 匹配
        key_points_match, match_rate = self._calculate_key_points_match(answer, key_points)

        # 2. 计算 has_answer 准确率
        has_answer_correct, has_answer_accuracy = self._calculate_has_answer_accuracy(sources, key_points)

        # 3. 计算回答针对性
        answer_targetedness = self._calculate_answer_targetedness(question, answer, key_points_match)

        # 4. 计算各项分数
        # answer_quality = match_rate * 10
        answer_quality = match_rate * 10.0

        # relevance = match_rate * 6 + answer_targetedness * 1 (改为 0.4 权重)
        relevance = match_rate * 6.0 + answer_targetedness * 1.0

        # retrieval_quality = has_answer_accuracy * 10
        retrieval_quality = has_answer_accuracy * 10.0

        # efficiency 基于回答长度 (简洁得高分)
        efficiency = self._calculate_efficiency(answer)

        # 构建结果
        score_result = ObjectiveScoreResult(
            question_id=q_id,
            answer_quality=answer_quality,
            relevance=relevance,
            retrieval_quality=retrieval_quality,
            efficiency=efficiency,
            total_score=(answer_quality + relevance + retrieval_quality + efficiency) / 4,
            answer_quality_reason=self._build_answer_quality_reason(key_points, key_points_match, match_rate),
            relevance_reason=self._build_relevance_reason(match_rate, answer_targetedness),
            retrieval_quality_reason=self._build_retrieval_quality_reason(has_answer_correct, has_answer_accuracy, sources),
            efficiency_reason=f"回答长度 {len(answer)} 字符",
            key_points_match=key_points_match,
            key_points_match_rate=match_rate,
            has_answer_correct=has_answer_correct,
            has_answer_accuracy=has_answer_accuracy,
            answer_targetedness=answer_targetedness
        )

        return score_result

    def _calculate_key_points_match(
        self,
        answer: str,
        key_points: List[str]
    ) -> Tuple[List[bool], float]:
        """计算 key_points 匹配情况

        Args:
            answer: 生成的答案
            key_points: 期望的关键信息点列表

        Returns:
            (匹配列表, 匹配率)
        """
        if not key_points:
            return [True], 1.0

        answer_lower = answer.lower()
        matches = []

        for key_point in key_points:
            # 检查 key_point 是否出现在答案中
            key_point_lower = key_point.lower()
            # 简单关键词匹配
            if key_point_lower in answer_lower:
                matches.append(True)
            else:
                # 尝试分词匹配
                key_words = key_point_lower.split()
                matched_words = sum(1 for word in key_words if word in answer_lower)
                if matched_words >= len(key_words) * 0.5:  # 50% 词汇匹配即算匹配
                    matches.append(True)
                else:
                    matches.append(False)

        match_rate = sum(matches) / len(matches) if matches else 0.0
        return matches, match_rate

    def _calculate_has_answer_accuracy(
        self,
        sources: List[Dict],
        key_points: List[str]
    ) -> Tuple[bool, float]:
        """计算 has_answer 标记准确率

        Args:
            sources: 检索来源列表，每个包含 has_answer 标记
            key_points: 关键信息点

        Returns:
            (是否正确, 准确率)
        """
        if not sources:
            return False, 0.0

        # 取 top-3 文档
        top_sources = sources[:3]

        # 检查 key_points 是否出现在 top 文档中
        key_points_in_docs = [False] * len(key_points)
        for i, kp in enumerate(key_points):
            kp_lower = kp.lower()
            for source in top_sources:
                content = source.get('content', '').lower()
                if kp_lower in content:
                    key_points_in_docs[i] = True
                    break

        # 判断 top-3 是否有答案（基于 key_points）
        docs_have_answer = any(key_points_in_docs)

        # 检查 has_answer 标记
        has_answer_marks = [s.get('has_answer', 'N') for s in top_sources]
        top_has_y = 'Y' in has_answer_marks

        # 计算准确率
        if docs_have_answer == top_has_y:
            return True, 1.0
        else:
            # 部分准确（如果只有部分 key_points 在 docs 中）
            matched_rate = sum(key_points_in_docs) / len(key_points) if key_points else 0.0
            return False, matched_rate

    def _calculate_answer_targetedness(
        self,
        question: str,
        answer: str,
        key_points_match: List[bool]
    ) -> int:
        """计算回答针对性

        Args:
            question: 问题文本
            answer: 答案文本
            key_points_match: key_points 匹配情况

        Returns:
            针对性分数 (0-4)
        """
        if not answer or not question:
            return 0

        question_lower = question.lower()
        answer_lower = answer.lower()

        # 1. 检查答案是否包含问题关键词
        question_keywords = set(question_lower.split())
        answer_words = set(answer_lower.split())
        keyword_overlap = len(question_keywords & answer_words) / len(question_keywords) if question_keywords else 0

        # 2. 检查是否有明确的"不知道"或"无法找到"表述
        unknown_phrases = ['无法', '不知道', '没有提到', '未找到', '不包含', '未能', '无法从']
        is_unknown = any(phrase in answer_lower for phrase in unknown_phrases)

        # 3. 检查是否有 key_points 匹配
        has_match = any(key_points_match)

        # 综合评分
        if is_unknown and not has_match:
            return 0  # 明确表示不知道且没有匹配
        elif keyword_overlap > 0.5 and has_match:
            return 4  # 高度相关
        elif keyword_overlap > 0.3 and has_match:
            return 3  # 基本相关
        elif keyword_overlap > 0.2:
            return 2  # 部分相关
        else:
            return 1  # 轻度相关

    def _calculate_efficiency(self, answer: str) -> float:
        """计算效率分数

        Args:
            answer: 答案文本

        Returns:
            效率分数 (0-10)
        """
        if not answer:
            return 0.0

        length = len(answer)

        # 理想长度 100-300 字符
        if 100 <= length <= 300:
            return 10.0
        elif length < 100:
            return max(0, length / 100 * 10)
        elif 300 < length <= 500:
            return max(0, 10 - (length - 300) / 200 * 5)
        else:
            return max(0, 5 - (length - 500) / 500 * 5)

    def _build_answer_quality_reason(
        self,
        key_points: List[str],
        key_points_match: List[bool],
        match_rate: float
    ) -> str:
        """构建答案质量理由"""
        if not key_points:
            return "无 key_points 数据"

        matched = sum(key_points_match) if key_points_match else 0
        total = len(key_points)
        matched_kps = [kp for kp, m in zip(key_points, key_points_match) if m]

        reason = f"key_points 匹配率: {matched}/{total} ({match_rate*100:.0f}%)"
        if matched_kps:
            reason += f", 匹配项: {matched_kps[:2]}"
        return reason

    def _build_relevance_reason(self, match_rate: float, answer_targetedness: int) -> str:
        """构建相关性理由"""
        targeted_desc = {0: "不针对", 1: "轻度相关", 2: "部分针对", 3: "基本针对", 4: "完全针对"}
        return f"key_points匹配率 {match_rate*100:.0f}%, 回答针对性: {targeted_desc.get(answer_targetedness, '未知')}"

    def _build_retrieval_quality_reason(
        self,
        has_answer_correct: bool,
        has_answer_accuracy: float,
        sources: List[Dict]
    ) -> str:
        """构建检索质量理由"""
        if not sources:
            return "无检索来源数据"

        top3 = sources[:3]
        has_marks = [s.get('has_answer', 'N') for s in top3]
        y_count = has_marks.count('Y')

        reason = f"top-3 has_answer分布: {has_marks}, 准确率: {has_answer_accuracy*100:.0f}%"
        if has_answer_correct:
            reason += " (正确)"
        else:
            reason += " (错误)"
        return reason


class HybridScorer:
    """混合评分器：结合客观评分和 LLM 辅助评分

    使用 ObjectiveScorer 计算基础分数，
    然后用 LLM 进行质量校验和调整
    """

    def __init__(
        self,
        llm_client: LLMClient = None,
        model: str = "qwen2.5:3b",
        use_llm_validation: bool = True
    ):
        """
        Args:
            llm_client: LLM 客户端
            model: 使用的模型
            use_llm_validation: 是否使用 LLM 进行校验
        """
        self._objective_scorer = ObjectiveScorer(llm_client, model)
        self._llm_client = llm_client or LLMClient()
        self._model = model
        self._use_llm_validation = use_llm_validation

    def score(self, test_results: List[Dict]) -> List[ObjectiveScoreResult]:
        """评分入口"""
        # 1. 先用客观方法计算分数
        scores = self._objective_scorer.score(test_results)

        # 2. 如果启用 LLM 校验，进行校验
        if self._use_llm_validation:
            scores = self._validate_with_llm(test_results, scores)

        return scores

    def _validate_with_llm(
        self,
        test_results: List[Dict],
        scores: List[ObjectiveScoreResult]
    ) -> List[ObjectiveScoreResult]:
        """用 LLM 校验和调整分数

        主要检查：
        1. 是否有幻觉（答案中包含文档没有的信息）
        2. 回答是否完整
        """
        if not test_results or not scores:
            return scores

        # 构建校验 prompt
        ground_truth_context = build_ground_truth_context(test_results)
        questions_context = self._build_questions_context(test_results)
        test_results_str = self._build_test_results_str(test_results)

        prompt = get_scoring_prompt_local(
            questions_context=questions_context,
            test_results=test_results_str,
            question_ids=[r.get('question_id', i+1) for i, r in enumerate(test_results)],
            ground_truth_context=ground_truth_context,
            use_v2=True
        )

        try:
            response = self._llm_client.generate(prompt=prompt, model=self._model)

            # 解析 LLM 反馈
            llm_adjustments = self._parse_llm_adjustments(response, scores)

            # 应用调整
            for score in scores:
                if score.question_id in llm_adjustments:
                    adjustment = llm_adjustments[score.question_id]

                    # 调整答案质量（如果有幻觉嫌疑）
                    if 'hallucination' in adjustment:
                        score.answer_quality *= (1 - adjustment['hallucination'] * 0.3)
                        score.answer_quality_reason += f", LLM校验调整: -{adjustment['hallucination']*30:.0f}%"

                    # 重新计算总分
                    score.total_score = (
                        score.answer_quality * 0.4 +
                        score.relevance * 0.3 +
                        score.retrieval_quality * 0.3
                    )
        except Exception as e:
            # LLM 校验失败，使用客观分数
            pass

        return scores

    def _build_questions_context(self, test_results: List[Dict]) -> str:
        """构建问题上下文"""
        lines = []
        for result in test_results:
            lines.append(f"问题 {result.get('question_id', 'N/A')}: {result.get('question', '')}")
            lines.append(f"  期望答案: {result.get('expected_answer', 'N/A')}")
            lines.append(f"  关键点: {', '.join(result.get('key_points', []))}")
            lines.append("")
        return "\n".join(lines)

    def _build_test_results_str(self, test_results: List[Dict]) -> str:
        """构建测试结果字符串"""
        lines = []
        for result in test_results:
            lines.append(f"问题 {result.get('question_id', 'N/A')}:")
            lines.append(f"  回答: {result.get('answer', '')[:300]}...")
            sources = result.get('sources', [])
            if sources:
                lines.append(f"  Top-1 has_answer: {sources[0].get('has_answer', 'N')}")
                lines.append(f"  Top-1 相关性: {sources[0].get('relevance_score', 0)}")
            lines.append("")
        return "\n".join(lines)

    def _parse_llm_adjustments(
        self,
        response: str,
        scores: List[ObjectiveScoreResult]
    ) -> Dict[int, Dict]:
        """解析 LLM 返回的调整信息"""
        adjustments = {}

        try:
            # 尝试提取 JSON
            json_match = re.search(r'\[[\s\S]*\]', response)
            if json_match:
                data = json.loads(json_match.group())
                for item in data:
                    q_id = item.get('question_id')
                    if q_id:
                        adjustments[q_id] = {
                            'hallucination': item.get('hallucination_rate', 0),
                            'completeness': item.get('completeness', 1.0),
                        }
        except json.JSONDecodeError:
            pass

        return adjustments


def create_scorer(scorer_type: str = "objective", **kwargs) -> Any:
    """创建评分器工厂函数

    Args:
        scorer_type: 评分器类型 ("objective", "hybrid", "llm")
        **kwargs: 传给评分器的参数

    Returns:
        评分器实例
    """
    if scorer_type == "objective":
        return ObjectiveScorer(**kwargs)
    elif scorer_type == "hybrid":
        return HybridScorer(**kwargs)
    elif scorer_type == "llm":
        # 使用现有的 LLM 评分器
        from tests.auto_scorer import ConfigurableScorer
        return ConfigurableScorer(**kwargs)
    else:
        raise ValueError(f"Unknown scorer type: {scorer_type}")

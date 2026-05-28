"""
自动测试引擎
加载测试集，遍历每个问题调用 RAG，收集回答、来源、耗时指标，调用评分器进行评分
"""

import json
import os
import time
import subprocess
import math
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Any, Optional, Callable, Tuple

import numpy as np
from scipy import stats

from tests.auto_scorer import ConfigurableScorer, ScoreResult
from tests.white_box_validator import WhiteBoxValidator
from tests.utils import estimate_tokens
from config import rag_config

# ML训练数据生成相关
try:
    from retrieval.ml_optimizer import FeedbackCollector, get_feedback_collector
    FEEDBACK_AVAILABLE = True
except ImportError:
    FEEDBACK_AVAILABLE = False
    FeedbackCollector = None
    get_feedback_collector = None


# ========== 统计计算辅助函数 ==========

def compute_mean_with_ci(values: List[float], confidence: float = 0.95) -> Tuple[float, float, float]:
    """计算平均值的置信区间

    Args:
        values: 数值列表
        confidence: 置信水平，默认 95%

    Returns:
        (mean, ci_lower, ci_upper) 元组（Python原生float）
    """
    if not values or len(values) < 2:
        return (float(sum(values) / len(values)) if values else 0.0, 0.0, 0.0)

    n = len(values)
    mean = float(np.mean(values))
    se = float(stats.sem(values))  # 标准误差
    # 使用 t 分布（样本量小时更准确）
    t_val = float(stats.t.ppf((1 + confidence) / 2, n - 1))
    ci_lower = mean - t_val * se
    ci_upper = mean + t_val * se

    return (round(mean, 4), round(ci_lower, 4), round(ci_upper, 4))


def compute_paired_ttest(baseline_values: List[float], treatment_values: List[float]) -> Tuple[float, float]:
    """计算配对t检验

    Args:
        baseline_values: 基线组数值列表
        treatment_values: 处理组数值列表（与基线组配对）

    Returns:
        (t_statistic, p_value) 元组（Python原生float）
    """
    if len(baseline_values) != len(treatment_values) or len(baseline_values) < 2:
        return (0.0, 1.0)  # 数据不足时返回不显著

    t_stat, p_value = stats.ttest_rel(treatment_values, baseline_values)
    return (float(round(t_stat, 4)), float(round(p_value, 6)))


def compute_cohens_d_paired(baseline_values: List[float], treatment_values: List[float]) -> float:
    """计算配对样本的 Cohen's d 效应量

    Args:
        baseline_values: 基线组数值列表
        treatment_values: 处理组数值列表

    Returns:
        Cohen's d 值（Python原生float）
        解释: |d| < 0.2: 小效应, 0.2-0.8: 中等效应, > 0.8: 大效应
    """
    if len(baseline_values) != len(treatment_values) or len(baseline_values) < 2:
        return 0.0

    diff = np.array(treatment_values) - np.array(baseline_values)
    mean_diff = float(np.mean(diff))
    std_diff = float(np.std(diff, ddof=1))  # 样本标准差

    if std_diff == 0:
        return 0.0

    d = mean_diff / std_diff
    return float(round(d, 4))


def is_sample_size_reliable(n: int, min_reliable: int = 10) -> Tuple[bool, str]:
    """检查样本量是否足够可靠

    Args:
        n: 样本量
        min_reliable: 最小可靠样本量

    Returns:
        (is_reliable, warning_message) 元组
    """
    if n < min_reliable:
        warning = f"⚠️ 样本量较小 (n={n})，统计结论可能不可靠，建议增加测试样本"
        return (False, warning)
    return (True, "")


def _get_git_commit_sha() -> str:
    """获取当前 git commit SHA"""
    try:
        project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sha = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'],
            cwd=project_dir,
            stderr=subprocess.DEVNULL
        ).decode().strip()
        return sha[:8]  # 返回短 SHA
    except Exception:
        return "unknown"


def _get_rag_config_snapshot() -> Dict:
    """获取 RAG 配置快照"""
    return {
        "CHUNK_SIZE": rag_config.CHUNK_SIZE,
        "CHUNK_OVERLAP": rag_config.CHUNK_OVERLAP,
        "TOP_K_RETRIEVAL": rag_config.TOP_K_RETRIEVAL,
        "COARSE_TOP_K": rag_config.COARSE_TOP_K,
        "FINE_TOP_K": rag_config.FINE_TOP_K,
        "MIN_RELEVANCE_SCORE": rag_config.MIN_RELEVANCE_SCORE,
        "RRF_K": rag_config.RRF_K,
        "AUTO_HYDE_ENABLED": rag_config.AUTO_HYDE_ENABLED,
        "NUM_QUERY_VARIANTS": rag_config.NUM_QUERY_VARIANTS
    }


def _create_rag_pipeline():
    """延迟导入 RAGPipeline 以避免循环导入"""
    from main import RAGPipeline
    return RAGPipeline()


@dataclass
class TestResult:
    """单个测试结果"""
    question_id: int
    question: str
    answer: str
    sources: List
    expected_answer: str
    key_points: List[str]
    metrics: Dict
    score: Optional[Dict] = None
    document_type: str = ""
    error: str = ""
    # 新增字段：保留测试集的元数据
    category: str = ""
    difficulty: str = ""
    question_type: str = ""
    rag_stage: str = ""
    test_rag_aspects: List[str] = field(default_factory=list)
    evaluation_criteria: str = ""
    route_decision: Dict = None  # 路由决策信息，包含doc_type、confidence、reason、matched_keywords

    def to_dict(self) -> Dict:
        """转换为字典"""
        result = asdict(self)
        return result


def _apply_config_overrides(overrides: Dict):
    """临时应用配置覆盖

    Args:
        overrides: 配置覆盖字典，如 {"HYDE_STRATEGY": "v2"}

    Returns:
        恢复原始配置所需的字典列表
    """
    from config import rag_config
    original_values = {}

    for key, new_value in overrides.items():
        if hasattr(rag_config, key):
            original_values[key] = getattr(rag_config, key)
            setattr(rag_config, key, new_value)

    return original_values


def _restore_config(original_values: Dict):
    """恢复配置到原始值

    Args:
        original_values: 原始配置值字典
    """
    from config import rag_config

    for key, value in original_values.items():
        setattr(rag_config, key, value)


class ABTestResult:
    """A/B 测试对比结果"""

    # 显著改善判断阈值配置
    SIGNIFICANCE_THRESHOLDS = {
        # 统计参数
        "statistics": {
            "p_value_threshold": 0.05,        # p值 < 0.05 才算统计显著
            "effect_size_threshold": 0.2,     # Cohen's d > 0.2 才算有实际意义
            "min_sample_size": 5,             # 最小样本量（低于此值给出警告）
            "confidence_level": 0.95,          # 置信水平
        },
        # 评分指标：超过此百分比视为显著提升（相对变化）
        "score_metrics": {
            "total_score": 5.0,      # 总分提升 > 5%
            "relevance": 5.0,       # 相关性提升 > 5%
            "answer_quality": 5.0,   # 答案质量提升 > 5%
            "retrieval_quality": 5.0,  # 检索质量提升 > 5%
            "efficiency": 10.0,      # 效率提升 > 10%（时间减少）
        },
        # 副作用指标：超过此百分比视为"不可接受的恶化"（负值表示增加是恶化）
        "side_effect_metrics": {
            "supplement_triggered_rate": -10.0,   # 补充检索触发率上升 > 10% 不可接受
            "supplement_over_trigger_rate": -10.0,  # 过度触发率上升 > 10% 不可接受
            "total_tokens_estimated": 10.0,          # Token消耗增加 > 10% 不可接受
            "avg_tokens_per_question": 10.0,        # 每问题Token增加 > 10% 不可接受
            "duplicate_doc_ratio": 10.0,            # 重复文档比例上升 > 10% 不可接受
        },
        # 机制指标
        "mechanism_metrics": {
            "hyde_accuracy": 5.0,
            "has_answer_precision": 5.0,
            "has_answer_recall": 5.0,
            "has_answer_f1": 5.0,
            "retrieval_recall_at_3": 5.0,
            "retrieval_recall_at_5": 5.0,
            "retrieval_recall_at_8": 5.0,
        }
    }

    def __init__(
        self,
        baseline_results: Dict,
        treatment_results: Dict,
        baseline_config: Dict,
        treatment_config: Dict,
        repetitions: int
    ):
        self.baseline_results = baseline_results
        self.treatment_results = treatment_results
        self.baseline_config = baseline_config
        self.treatment_config = treatment_config
        self.repetitions = repetitions
        self.comparison = self._compute_comparison()
        self.significance = self._evaluate_significance()

    def _compute_comparison(self) -> Dict:
        """计算基线和优化版本的对比统计（包含统计检验）"""
        comparison = {}

        # === 副作用监控指标对比（不依赖 scores，可以提前计算）===
        side_effect_metrics = [
            "supplement_triggered_count",
            "supplement_triggered_rate",
            "supplement_over_trigger_count",
            "supplement_over_trigger_rate",
            "total_tokens_estimated",
            "avg_tokens_per_question",
            "duplicate_doc_ratio"
        ]

        baseline_summary = self.baseline_results.get("summary", {})
        treatment_summary = self.treatment_results.get("summary", {})

        for metric in side_effect_metrics:
            b_val = baseline_summary.get(metric)
            t_val = treatment_summary.get(metric)
            if b_val is not None and t_val is not None:
                abs_change = t_val - b_val
                rel_change = (abs_change / b_val * 100) if b_val != 0 else 0
                comparison[metric] = {
                    "baseline_mean": round(b_val, 3) if isinstance(b_val, float) else b_val,
                    "treatment_mean": round(t_val, 3) if isinstance(t_val, float) else t_val,
                    "absolute_change": round(abs_change, 3) if isinstance(abs_change, float) else abs_change,
                    "relative_change_pct": round(rel_change, 2),
                }

        # 获取评分数据
        baseline_scores = self.baseline_results.get("scores", {}).get("scores", [])
        treatment_scores = self.treatment_results.get("scores", {}).get("scores", [])

        if not baseline_scores or not treatment_scores:
            return comparison

        # 按 question_id 分组，保持所有重复测试的结果
        from collections import defaultdict
        baseline_by_qid = defaultdict(list)
        for s in baseline_scores:
            baseline_by_qid[s["question_id"]].append(s)

        treatment_by_qid = defaultdict(list)
        for s in treatment_scores:
            treatment_by_qid[s["question_id"]].append(s)

        # 计算各指标的对比
        metrics = ["relevance", "efficiency", "answer_quality", "retrieval_quality", "total_score"]
        mechanism_metrics = ["hyde_accuracy", "has_answer_precision", "has_answer_recall",
                           "has_answer_f1", "retrieval_recall_at_3",
                           "retrieval_recall_at_5", "retrieval_recall_at_8"]

        for metric in metrics:
            baseline_values = []
            treatment_values = []

            # 按 question_id 配对比较（每次重复都参与配对）
            for q_id in baseline_by_qid:
                if q_id in treatment_by_qid:
                    baseline_list = baseline_by_qid[q_id]
                    treatment_list = treatment_by_qid[q_id]
                    # 取相同位置的重复进行配对
                    min_len = min(len(baseline_list), len(treatment_list))
                    for i in range(min_len):
                        b_val = baseline_list[i].get(metric, 0)
                        t_val = treatment_list[i].get(metric, 0)
                        # 包含所有有效配对（包括 0 值），让统计方法处理
                        # 如果某次重复中某个值为 None 或缺失，才跳过
                        if b_val is not None and t_val is not None:
                            baseline_values.append(b_val)
                            treatment_values.append(t_val)

            if baseline_values:
                n = len(baseline_values)
                b_mean, ci_b_low, ci_b_high = compute_mean_with_ci(baseline_values)
                t_mean, ci_t_low, ci_t_high = compute_mean_with_ci(treatment_values)
                abs_change = t_mean - b_mean
                rel_change = (abs_change / b_mean * 100) if b_mean != 0 else 0

                # 统计检验
                t_stat, p_value = compute_paired_ttest(baseline_values, treatment_values)
                effect_size = compute_cohens_d_paired(baseline_values, treatment_values)

                comparison[metric] = {
                    "baseline_mean": round(b_mean, 3),
                    "treatment_mean": round(t_mean, 3),
                    "absolute_change": round(abs_change, 3),
                    "relative_change_pct": round(rel_change, 2),
                    # 置信区间
                    "baseline_ci": (ci_b_low, ci_b_high),
                    "treatment_ci": (ci_t_low, ci_t_high),
                    # 统计检验
                    "p_value": p_value,
                    "effect_size": effect_size,
                    "sample_size": n,
                    "baseline_values": baseline_values,
                    "treatment_values": treatment_values
                }

        # 计算机制指标的对比
        for metric in mechanism_metrics:
            baseline_values = []
            treatment_values = []

            for q_id in baseline_by_qid:
                if q_id in treatment_by_qid:
                    baseline_list = baseline_by_qid[q_id]
                    treatment_list = treatment_by_qid[q_id]
                    min_len = min(len(baseline_list), len(treatment_list))
                    for i in range(min_len):
                        b_val = baseline_list[i].get(metric)
                        t_val = treatment_list[i].get(metric)
                        # 机制指标可能是 None，使用 is not None 检查
                        if b_val is not None and t_val is not None:
                            baseline_values.append(b_val)
                            treatment_values.append(t_val)

            if baseline_values:
                n = len(baseline_values)
                b_mean, ci_b_low, ci_b_high = compute_mean_with_ci(baseline_values)
                t_mean, ci_t_low, ci_t_high = compute_mean_with_ci(treatment_values)
                abs_change = t_mean - b_mean
                rel_change = (abs_change / b_mean * 100) if b_mean != 0 else 0

                # 统计检验
                t_stat, p_value = compute_paired_ttest(baseline_values, treatment_values)
                effect_size = compute_cohens_d_paired(baseline_values, treatment_values)

                comparison[metric] = {
                    "baseline_mean": round(b_mean, 3),
                    "treatment_mean": round(t_mean, 3),
                    "absolute_change": round(abs_change, 3),
                    "relative_change_pct": round(rel_change, 2),
                    # 置信区间
                    "baseline_ci": (ci_b_low, ci_b_high),
                    "treatment_ci": (ci_t_low, ci_t_high),
                    # 统计检验
                    "p_value": p_value,
                    "effect_size": effect_size,
                    "sample_size": n,
                    "treatment_values": treatment_values
                }

        return comparison

    def _evaluate_significance(self) -> Dict:
        """评估指标变化的显著性（使用统计检验）

        使用配对t检验和效应量判断差异是否显著且有实际意义。

        Returns:
            包含显著判断结果的字典
        """
        significance = {
            "score_metrics_significant": {},
            "side_effect_metrics_acceptable": {},
            "mechanism_metrics_significant": {},
            "overall_passed": False,
            "recommendations": [],
            "warnings": []
        }

        # 获取统计参数
        stat_params = self.SIGNIFICANCE_THRESHOLDS.get("statistics", {})
        p_threshold = stat_params.get("p_value_threshold", 0.05)
        effect_threshold = stat_params.get("effect_size_threshold", 0.2)
        min_sample = stat_params.get("min_sample_size", 5)
        confidence_level = stat_params.get("confidence_level", 0.95)

        # 评估评分指标（越高越好）
        for metric, rel_threshold in self.SIGNIFICANCE_THRESHOLDS["score_metrics"].items():
            if metric in self.comparison:
                data = self.comparison[metric]
                rel_change = data.get("relative_change_pct", 0)
                p_value = data.get("p_value", 1.0)
                effect_size = data.get("effect_size", 0.0)
                sample_size = data.get("sample_size", 0)
                baseline_ci = data.get("baseline_ci", (0, 0))
                treatment_ci = data.get("treatment_ci", (0, 0))

                # 检查样本量
                is_reliable, sample_warning = is_sample_size_reliable(sample_size, min_sample)
                if not is_reliable:
                    significance["warnings"].append(f"⚠️ {metric}: {sample_warning}")

                # 综合判断：统计显著(p < p_threshold) + 效应量足够(|d| > threshold) + 相对变化超过阈值
                stat_significant = bool(p_value < p_threshold)
                has_effect = bool(abs(effect_size) >= effect_threshold)
                has_relative_change = bool(abs(rel_change) >= rel_threshold)

                is_significant = stat_significant and has_effect and has_relative_change

                significance["score_metrics_significant"][metric] = {
                    "is_significant": bool(is_significant),
                    "relative_change_pct": float(rel_change),
                    "rel_threshold": float(rel_threshold),
                    "p_value": float(p_value),
                    "effect_size": float(effect_size),
                    "stat_significant": bool(stat_significant),
                    "has_effect": bool(has_effect),
                    "sample_size": int(sample_size),
                    "baseline_ci": tuple(float(x) for x in baseline_ci),
                    "treatment_ci": tuple(float(x) for x in treatment_ci)
                }

        # 评估副作用指标（越低越好，所以相对变化为负表示恶化）
        for metric, abs_threshold in self.SIGNIFICANCE_THRESHOLDS["side_effect_metrics"].items():
            if metric in self.comparison:
                data = self.comparison[metric]
                rel_change = data.get("relative_change_pct", 0)

                # 对于副作用指标，判断是否"可接受"：
                # 相对变化 <= abs_threshold（负值表示增加是恶化）
                is_acceptable = bool(rel_change <= abs_threshold)

                significance["side_effect_metrics_acceptable"][metric] = {
                    "is_acceptable": is_acceptable,
                    "relative_change_pct": float(rel_change),
                    "threshold": float(abs_threshold)
                }

        # 评估机制指标（越高越好）
        for metric, rel_threshold in self.SIGNIFICANCE_THRESHOLDS["mechanism_metrics"].items():
            if metric in self.comparison:
                data = self.comparison[metric]
                rel_change = data.get("relative_change_pct", 0)
                p_value = data.get("p_value", 1.0)
                effect_size = data.get("effect_size", 0.0)
                sample_size = data.get("sample_size", 0)

                stat_significant = bool(p_value < p_threshold)
                has_effect = bool(abs(effect_size) >= effect_threshold)
                has_relative_change = bool(abs(rel_change) >= rel_threshold)

                is_significant = stat_significant and has_effect and has_relative_change

                significance["mechanism_metrics_significant"][metric] = {
                    "is_significant": bool(is_significant),
                    "relative_change_pct": float(rel_change),
                    "rel_threshold": float(rel_threshold),
                    "p_value": float(p_value),
                    "effect_size": float(effect_size),
                    "stat_significant": bool(stat_significant),
                    "has_effect": bool(has_effect),
                    "sample_size": int(sample_size)
                }

        # 生成建议和警告
        recommendations, warnings = self._generate_recommendations(significance)
        significance["recommendations"].extend(recommendations)
        significance["warnings"].extend(warnings)

        # 判断整体是否通过
        # 通过条件：(评分指标有显著改善 OR 机制指标有显著改善) 且 副作用可接受
        score_improved = bool(any(
            v["is_significant"] for v in significance["score_metrics_significant"].values()
        ))
        mechanism_improved = bool(any(
            v["is_significant"] for v in significance["mechanism_metrics_significant"].values()
        ))
        side_effect_acceptable = bool(all(
            v["is_acceptable"] for v in significance["side_effect_metrics_acceptable"].values()
        ))

        significance["overall_passed"] = bool(
            (score_improved or mechanism_improved) and side_effect_acceptable
        )
        significance["score_improved"] = bool(score_improved)
        significance["mechanism_improved"] = bool(mechanism_improved)
        significance["side_effect_acceptable"] = bool(side_effect_acceptable)

        # 添加统计摘要
        significance["statistics_summary"] = {
            "p_value_threshold": p_threshold,
            "effect_size_threshold": effect_threshold,
            "min_sample_size": min_sample,
            "confidence_level": confidence_level
        }

        return significance

    def _generate_recommendations(self, significance: Dict) -> tuple:
        """生成优化建议和警告（包含详细统计信息）

        Args:
            significance: 显著判断结果

        Returns:
            (recommendations, warnings) 元组
        """
        recommendations = []
        warnings = []

        # 检查评分指标
        for metric, result in significance["score_metrics_significant"].items():
            p_val = result.get("p_value", 1.0)
            effect = result.get("effect_size", 0.0)
            sample_size = result.get("sample_size", 0)

            if result["is_significant"]:
                # 解释效应量
                effect_label = ""
                abs_effect = abs(effect)
                if abs_effect < 0.2:
                    effect_label = "小效应"
                elif abs_effect < 0.8:
                    effect_label = "中等效应"
                else:
                    effect_label = "大效应"

                recommendations.append(
                    f"✓ {metric} 显著提升 {result['relative_change_pct']:.1f}% "
                    f"(p={p_val:.4f}, d={effect:.2f}/{effect_label}, n={sample_size})"
                )
            else:
                # 分析未通过的原因
                reasons = []
                if not result.get("stat_significant", False):
                    reasons.append(f"统计不显著(p={p_val:.4f}≥0.05)")
                if not result.get("has_effect", False):
                    reasons.append(f"效应量不足(d={effect:.2f}<0.2)")
                if abs(result['relative_change_pct']) < result.get("rel_threshold", 5.0):
                    reasons.append(f"相对变化不足({result['relative_change_pct']:.1f}%<{result.get('rel_threshold', 5.0):.1f}%)")

                if reasons:
                    warnings.append(
                        f"⚠ {metric} 未通过: {'; '.join(reasons)}"
                    )

        # 检查副作用指标
        for metric, result in significance["side_effect_metrics_acceptable"].items():
            if not result["is_acceptable"]:
                warnings.append(
                    f"⚠ {metric} 恶化 {result['relative_change_pct']:.1f}% "
                    f"(阈值: {result['threshold']:.1f}%)"
                )

        # 检查机制指标
        for metric, result in significance["mechanism_metrics_significant"].items():
            p_val = result.get("p_value", 1.0)
            effect = result.get("effect_size", 0.0)
            sample_size = result.get("sample_size", 0)

            if result["is_significant"]:
                effect_label = ""
                abs_effect = abs(effect)
                if abs_effect < 0.2:
                    effect_label = "小效应"
                elif abs_effect < 0.8:
                    effect_label = "中等效应"
                else:
                    effect_label = "大效应"

                recommendations.append(
                    f"✓ {metric} 机制指标提升 {result['relative_change_pct']:.1f}% "
                    f"(p={p_val:.4f}, d={effect:.2f}/{effect_label}, n={sample_size})"
                )

        return recommendations, warnings

    def get_verdict(self) -> str:
        """获取 A/B 测试结论

        Returns:
            结论字符串：PASS/FAIL/NEEDS_IMPROVEMENT
        """
        sig = self.significance
        if sig["overall_passed"]:
            return "PASS"
        else:
            # 检查是否有任何改善
            if sig.get("score_improved") or sig.get("mechanism_improved"):
                return "NEEDS_IMPROVEMENT"
            else:
                return "FAIL"

    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            "baseline_config": self.baseline_config,
            "treatment_config": self.treatment_config,
            "repetitions": self.repetitions,
            "baseline_results": self.baseline_results,
            "treatment_results": self.treatment_results,
            "comparison": self.comparison,
            "significance": self.significance,
            "verdict": self.get_verdict()
        }


class AutoTestEngine:
    """自动测试引擎"""

    def __init__(
        self,
        rag_system: 'RAGPipeline' = None,
        scorer: ConfigurableScorer = None,
        enable_full_trace: bool = False,
        enable_ml_training: bool = False,
        auto_retrain_ml: bool = False
    ):
        """初始化测试引擎

        Args:
            rag_system: RAG 系统实例，如果为 None 则创建新实例
            scorer: 评分器实例，如果为 None 则创建默认评分器
            enable_full_trace: 是否启用完整决策日志（包含 prompt、raw response、judgments 等）
            enable_ml_training: 是否启用ML训练数据自动生成
            auto_retrain_ml: 是否在生成训练数据后自动重训练ML模型
        """
        self.rag_system = rag_system or _create_rag_pipeline()
        self.scorer = scorer or ConfigurableScorer()
        self.enable_full_trace = enable_full_trace
        self.enable_ml_training = enable_ml_training and FEEDBACK_AVAILABLE
        self.auto_retrain_ml = auto_retrain_ml

        # 测试状态
        self._current_test_dataset = None
        self._current_results = None
        self._feedback_collector = None
        self._last_training_data = []

        if self.enable_ml_training:
            try:
                self._feedback_collector = get_feedback_collector()
            except Exception as e:
                print(f"Warning: Failed to initialize feedback collector: {e}")
                self.enable_ml_training = False

    def run_full_test(
        self,
        test_dataset: Dict,
        test_documents: List[str] = None,
        progress_callback: Callable[[int, int, Dict], None] = None
    ) -> Dict:
        """运行完整测试流程

        Args:
            test_dataset: 测试数据集（包含 metadata 和 questions）
            test_documents: 测试文档路径列表（用于索引）
            progress_callback: 进度回调函数，签名为 (current, total, result)

        Returns:
            包含测试结果、评分和元数据的完整字典
        """
        self._current_test_dataset = test_dataset
        metadata = test_dataset.get("metadata", {})
        questions = test_dataset.get("questions", [])

        if not questions:
            raise ValueError("测试集为空或格式错误")

        # 索引测试文档
        if test_documents:
            for doc_path in test_documents:
                try:
                    self.rag_system.index_document(doc_path)
                except Exception as e:
                    print(f"索引文档失败 {doc_path}: {e}")

        # 运行单个测试
        test_results = []
        total = len(questions)

        for i, question_item in enumerate(questions):
            try:
                result = self._run_single_test(question_item)
                test_results.append(result)

                # ML训练数据收集：记录每个测试的反馈
                if self.enable_ml_training:
                    self._record_test_feedback(result, question_item)

                if progress_callback:
                    progress_callback(i + 1, total, result)

            except Exception as e:
                # 测试失败，记录错误
                error_result = TestResult(
                    question_id=question_item.get("question_id", i + 1),
                    question=question_item.get("question", ""),
                    answer=f"测试执行错误: {e}",
                    sources=[],
                    expected_answer=question_item.get("expected_answer", ""),
                    key_points=question_item.get("key_points", []),
                    metrics={},
                    error=str(e)
                )
                test_results.append(error_result)

                if progress_callback:
                    progress_callback(i + 1, total, error_result)

        # 收集评分
        scores = None
        try:
            # 将 TestResult 对象列表转换为字典列表
            test_results_dict = [r.to_dict() for r in test_results]
            score_results = self.scorer.score(test_results_dict)
            scores = self._convert_scores_to_dict(score_results)
        except Exception as e:
            print(f"评分失败: {e}")
            scores = {"error": str(e), "scores": []}

        # 执行白盒验证
        white_box_validations = self._run_white_box_validation(test_results, test_dataset)

        # 计算机制指标
        mechanism_scores = self._compute_mechanism_metrics(test_results, white_box_validations, test_dataset)

        # 将机制指标合并到评分结果
        if scores and "scores" in scores:
            for score in scores["scores"]:
                q_id = score["question_id"]
                for m in mechanism_scores:
                    if m["question_id"] == q_id:
                        score["hyde_accuracy"] = m["hyde_accuracy"]
                        score["has_answer_precision"] = m["has_answer_precision"]
                        score["has_answer_recall"] = m["has_answer_recall"]
                        score["has_answer_f1"] = m["has_answer_f1"]
                        score["retrieval_recall_at_3"] = m["retrieval_recall_at_3"]
                        score["retrieval_recall_at_5"] = m["retrieval_recall_at_5"]
                        score["retrieval_recall_at_8"] = m["retrieval_recall_at_8"]
                        break

        # 构建完整结果
        full_results = {
            "metadata": metadata,
            "test_documents": test_documents or [],
            "test_results": [r.to_dict() for r in test_results],
            "scores": scores,
            "white_box_validations": white_box_validations,
            "summary": self._generate_summary(test_results, scores)
        }

        # ML训练数据生成
        if self.enable_ml_training:
            training_data = self.generate_ml_training_data()
            ml_stats = self.get_ml_training_stats()
            full_results["ml_training"] = {
                "enabled": True,
                "training_data_count": len(training_data),
                "training_candidates_by_type": ml_stats.get("training_candidates_by_type", {}),
                "total_feedback": ml_stats.get("total_feedback", 0),
            }

            # 自动重训练
            if self.auto_retrain_ml and training_data:
                print(f"\n自动重训练ML模型，训练样本数: {len(training_data)}")
                retrain_success = self.retrain_ml_model(training_data)
                full_results["ml_training"]["auto_retrain_success"] = retrain_success

        self._current_results = full_results

        return full_results

    # ========== ML训练数据生成相关方法 ==========

    def _record_test_feedback(self, test_result: 'TestResult', question_item: Dict) -> None:
        """
        将测试结果记录为ML反馈。

        从测试结果中提取路由决策信息并记录到FeedbackCollector。

        Args:
            test_result: 测试结果
            question_item: 测试问题项（包含期望答案等信息）
        """
        if not self.enable_ml_training or not self._feedback_collector:
            return

        try:
            # 提取pipeline_trace中的路由信息
            pipeline_trace = test_result.metrics.get("pipeline_trace", {})
            route_decision = pipeline_trace.get("route_decision", {})
            ml_route_decision = pipeline_trace.get("ml_route_decision", {})

            llm_predicted = route_decision.get("llm_doc_type") or route_decision.get("doc_type", "unknown")
            ml_predicted = ml_route_decision.get("doc_type") or route_decision.get("doc_type", "unknown")
            final_decision = route_decision.get("doc_type", "unknown")
            was_ml_override = route_decision.get("ml_validated", False)

            # 从问题项获取期望的文档类型
            expected_type = question_item.get("question_type", "")

            # 判断测试是否正确：答案中包含期望的关键词
            is_correct = self._check_answer_correctness(
                test_result.answer,
                question_item.get("expected_answer", ""),
                question_item.get("key_points", [])
            )

            # 检索质量指标
            candidates = test_result.metrics.get("coarse_ranking", [])
            top_score = candidates[0].get("score", 0.0) if candidates else 0.0

            # 提取ML概率
            ml_probs = ml_route_decision.get("ml_probs", {})

            # 获取精排分数
            fine_ranking = test_result.metrics.get("fine_ranking", [])
            fine_score = fine_ranking[0].get("relevance_score", 0.0) if fine_ranking else 0.0

            # 判断是否触发了回退
            fallback_triggered = test_result.metrics.get("fallback_triggered", False)

            # 记录反馈
            self._feedback_collector.record(
                query=test_result.question,
                llm_predicted=llm_predicted,
                ml_predicted=ml_predicted,
                final_decision=final_decision if is_correct else expected_type,
                retrieval_quality=1.0 if is_correct else 0.0,
                was_ml_override=was_ml_override,
                ml_probs=ml_probs,
                top_score=top_score,
                fallback_triggered=fallback_triggered,
                coarse_score=top_score,
                fine_score=fine_score,
                has_answer=is_correct,
                num_candidates=len(candidates),
                routing_confidence=ml_route_decision.get("confidence", "unknown"),
            )
        except Exception as e:
            print(f"记录ML反馈失败: {e}")

    def _check_answer_correctness(
        self,
        answer: str,
        expected_answer: str,
        key_points: List[str]
    ) -> bool:
        """
        检查答案是否正确。

        Args:
            answer: 生成的答案
            expected_answer: 期望答案
            key_points: 关键点列表

        Returns:
            答案是否正确
        """
        if not answer or answer.startswith("测试执行错误"):
            return False

        # 如果有期望答案，检查是否包含
        if expected_answer:
            if expected_answer.lower() in answer.lower():
                return True

        # 检查关键点
        if key_points:
            found_points = sum(1 for point in key_points if point.lower() in answer.lower())
            if found_points >= len(key_points) * 0.5:  # 50%以上关键点匹配视为正确
                return True

        # 如果没有明确的验证方式，返回False
        # 这样只有明确正确的答案才会被用于训练
        return False

    def generate_ml_training_data(self) -> List[Tuple[str, str]]:
        """
        从收集的反馈中生成ML训练数据。

        使用与ml_optimizer.generate_training_data相同的逻辑：
        只有当检索质量高（top_score高、有答案、未触发回退）且
        ML预测与最终类型不符时才生成训练数据。

        Returns:
            训练数据列表 [(query, doc_type), ...]
        """
        if not self.enable_ml_training or not self._feedback_collector:
            return []

        return self._feedback_collector.generate_training_data()

    def get_ml_training_stats(self) -> Dict[str, Any]:
        """
        获取ML训练相关统计信息。

        Returns:
            包含反馈统计和训练数据可用性的字典
        """
        if not self.enable_ml_training or not self._feedback_collector:
            return {
                "ml_training_enabled": False,
                "feedback_available": False,
            }

        stats = self._feedback_collector.get_stats()
        training_data = self.generate_ml_training_data()

        return {
            "ml_training_enabled": True,
            "feedback_available": True,
            "total_feedback": stats.get("total", 0),
            "recent_feedback": stats.get("recent_count", 0),
            "avg_quality": stats.get("avg_quality", 0),
            "ml_override_rate": stats.get("ml_override_rate", 0),
            "training_candidates": len(training_data),
            "training_candidates_by_type": dict(
                __import__("collections").Counter(doc_type for _, doc_type in training_data)
            ),
        }

    def retrain_ml_model(self, training_data: List[Tuple[str, str]] = None) -> bool:
        """
        增量训练ML模型，保留之前学到的知识。

        使用MLClassifier的增量训练机制：
        1. 将新样本添加到缓冲区
        2. 当缓冲区样本数达到阈值（5个）时，执行增量训练
        3. 增量训练会合并原始训练数据和缓冲区样本，然后重训练
        4. 训练成功后清空缓冲区

        Args:
            training_data: 训练数据，如果为None则从反馈生成

        Returns:
            是否训练成功
        """
        if not training_data:
            training_data = self.generate_ml_training_data()

        if not training_data:
            print("没有可用的训练数据")
            return False

        try:
            from retrieval.ml_classifier import TRAINING_DATA, get_ml_classifier

            classifier = get_ml_classifier()

            # 将新样本添加到增量学习缓冲区
            added_count = classifier.add_training_samples(training_data)
            print(f"添加了 {added_count} 个训练样本到缓冲区")
            print(f"当前缓冲区样本数: {classifier.get_buffer_size()}")

            # 当缓冲区有足够样本时执行增量训练
            if classifier.get_buffer_size() >= 5:
                print("缓冲区样本充足，执行增量训练...")
                success, message = classifier.incremental_train()
                if success:
                    print(f"增量训练成功: {message}")
                    self._last_training_data = training_data
                    return True
                else:
                    print(f"增量训练失败: {message}")
                    return False
            else:
                print(f"缓冲区样本不足（需要5个，当前{classifier.get_buffer_size()}个），等待更多样本")
                self._last_training_data = training_data
                return True  # 样本已加入缓冲区，算成功

        except Exception as e:
            print(f"ML模型增量训练失败: {e}")
            return False

    def get_ml_buffer_status(self) -> Dict[str, Any]:
        """
        获取ML模型增量训练缓冲区的状态。

        Returns:
            包含缓冲区状态的字典
        """
        try:
            from retrieval.ml_classifier import get_ml_classifier
            classifier = get_ml_classifier()
            return {
                "buffer_size": classifier.get_buffer_size(),
                "buffer_threshold": classifier._incremental_buffer_size,
                "can_train": classifier.get_buffer_size() >= 5,
            }
        except Exception as e:
            return {
                "error": str(e),
                "buffer_size": 0,
                "buffer_threshold": 20,
                "can_train": False,
            }

    def force_incremental_train(self) -> bool:
        """
        强制执行增量训练，即使缓冲区未满。

        当用户希望立即训练而不想等待缓冲区填满时调用此方法。

        Returns:
            是否训练成功
        """
        try:
            from retrieval.ml_classifier import get_ml_classifier

            classifier = get_ml_classifier()
            buffer_size = classifier.get_buffer_size()

            if buffer_size == 0:
                print("缓冲区为空，没有样本可以训练")
                return False

            print(f"强制执行增量训练（缓冲区有 {buffer_size} 个样本）...")
            success, message = classifier.incremental_train()

            if success:
                print(f"增量训练成功: {message}")
                return True
            else:
                print(f"增量训练失败: {message}")
                return False

        except Exception as e:
            print(f"强制增量训练失败: {e}")
            return False

    def _run_single_test(self, question_item: Dict) -> TestResult:
        """运行单个测试

        Args:
            question_item: 测试问题项

        Returns:
            测试结果
        """
        question_id = question_item.get("question_id", 0)
        question = question_item.get("question", "")
        expected_answer = question_item.get("expected_answer", "")
        key_points = question_item.get("key_points", [])
        question_type = question_item.get("question_type", "")
        category = question_item.get("category", "")
        difficulty = question_item.get("difficulty", "")
        rag_stage = question_item.get("rag_stage", "")
        test_rag_aspects = question_item.get("test_rag_aspects", [])
        evaluation_criteria = question_item.get("evaluation_criteria", "")

        # 记录各阶段耗时
        metrics = {
            "total_start_ms": time.perf_counter() * 1000
        }

        # 调用 RAG 系统
        # 注意：传入 use_hyde=False 以使用自动判断逻辑，与前端 RAGSystem.chat() 行为一致
        # RAGPipeline 内部会根据 AUTO_HYDE_ENABLED 配置自动判断是否触发 HyDE
        try:
            if self.enable_full_trace:
                # 使用带完整 trace 的版本
                rag_result = self.rag_system.query_with_trace(question, use_hyde=False)
            else:
                rag_result = self.rag_system.query(question, use_hyde=False)
        except Exception as e:
            raise RuntimeError(f"RAG 查询失败: {e}")

        metrics["total_end_ms"] = time.perf_counter() * 1000
        metrics["total_ms"] = metrics["total_end_ms"] - metrics["total_start_ms"]

        # 合并 pipeline_trace 到 metrics
        if rag_result.pipeline_trace:
            # 各阶段耗时细项
            if "stages" in rag_result.pipeline_trace:
                for stage_name, stage_ms in rag_result.pipeline_trace["stages"].items():
                    metrics[f"stage_{stage_name}"] = stage_ms

            # 查询重写变体
            metrics["rewrite_queries"] = rag_result.pipeline_trace.get("rewrite_queries", [])

            # HyDE 触发情况
            metrics["hyde_triggered"] = rag_result.pipeline_trace.get("hyde_triggered", False)
            metrics["hyde_query_type"] = rag_result.pipeline_trace.get("hyde_query_type", None)

            # 补充检索触发情况
            metrics["supplement_triggered"] = rag_result.pipeline_trace.get("supplement_triggered", False)
            if rag_result.pipeline_trace.get("supplement_query"):
                metrics["supplement_query"] = rag_result.pipeline_trace["supplement_query"]

            # 候选文档信息
            metrics["candidate_count_before_dedup"] = rag_result.pipeline_trace.get("candidate_count_before_dedup", 0)
            metrics["candidate_count_after_dedup"] = rag_result.pipeline_trace.get("candidate_count_after_dedup", 0)

            # 粗排排名
            metrics["coarse_ranking"] = rag_result.pipeline_trace.get("coarse_ranking", [])

            # 精排排名（含对比粗排的变化）
            metrics["fine_ranking"] = rag_result.pipeline_trace.get("fine_ranking", [])

            # 最终相关文档ID
            metrics["final_relevant_doc_ids"] = rag_result.pipeline_trace.get("final_relevant_doc_ids", [])

            # 完整 pipeline_trace 副本（用于深度分析）
            metrics["pipeline_trace"] = rag_result.pipeline_trace

        # 构建 TestResult
        return TestResult(
            question_id=question_id,
            question=question,
            answer=rag_result.answer,
            sources=rag_result.sources,
            expected_answer=expected_answer,
            key_points=key_points,
            metrics=metrics,
            document_type=question_type,
            category=category,
            difficulty=difficulty,
            question_type=question_type,
            rag_stage=rag_stage,
            test_rag_aspects=test_rag_aspects,
            evaluation_criteria=evaluation_criteria
        )

    def _run_white_box_validation(
        self,
        test_results: List[TestResult],
        test_dataset: Dict
    ) -> Dict:
        """运行白盒验证

        Args:
            test_results: 测试结果列表
            test_dataset: 测试数据集（包含期望值）

        Returns:
            白盒验证结果字典
        """
        validator = WhiteBoxValidator()

        # 构建期望值映射
        expectations_map = {}
        for q in test_dataset.get("questions", []):
            q_id = q.get("question_id")

            # 优先使用 white_box_expectations（完整格式）
            white_box_exp = q.get("white_box_expectations", {})

            # 如果没有 white_box_expectations，则从顶层字段构建
            if not white_box_exp:
                # 从 expected_hyde_trigger 构建 hyde 期望
                expected_hyde_trigger = q.get("expected_hyde_trigger", False)
                expected_query_type = "reasoning" if expected_hyde_trigger else "factual"

                # 从 expected_supplement_trigger 构建 supplement 期望
                expected_supplement_trigger = q.get("expected_supplement_trigger", False)

                # 从 expected_has_answer_content 获取 has_answer 期望内容
                expected_has_answer_content = q.get("expected_has_answer_content", [])

                white_box_exp = {
                    "hyde": {
                        "expected_trigger": expected_hyde_trigger,
                        "expected_query_type": expected_query_type
                    },
                    "supplement": {
                        "expected_trigger": expected_supplement_trigger
                    },
                    "expected_has_answer_content": expected_has_answer_content
                }

            expectations_map[q_id] = white_box_exp

        # 对每个测试结果进行验证
        all_validations = {}
        for result in test_results:
            q_id = result.question_id
            expectations = expectations_map.get(q_id, {})
            validation = validator.validate_all(result.to_dict(), expectations)
            all_validations[q_id] = validation

        # 汇总统计
        module_summary = {}
        for q_id, validations in all_validations.items():
            summary = validator.get_module_summary(validations)
            module_summary[q_id] = summary

        return {
            "individual": all_validations,
            "module_summary": module_summary
        }

    def _compute_mechanism_metrics(
        self,
        test_results: List[TestResult],
        white_box_validations: Dict,
        test_dataset: Dict
    ) -> List[ScoreResult]:
        """从白盒验证结果中提取机制指标，补充到评分结果中

        Args:
            test_results: 测试结果列表
            white_box_validations: 白盒验证结果
            test_dataset: 测试数据集

        Returns:
            包含机制指标的评分结果列表
        """
        # 构建问题ID到期望内容的映射
        q_to_expected_content = {}
        for q in test_dataset.get("questions", []):
            q_id = q.get("question_id")
            expected_content = q.get("expected_has_answer_content", [])
            q_to_expected_content[q_id] = expected_content

        # 构建问题ID到期望 query type 的映射
        q_to_expected_query_type = {}
        for q in test_dataset.get("questions", []):
            q_id = q.get("question_id")
            expected_hyde_trigger = q.get("expected_hyde_trigger", False)
            q_to_expected_query_type[q_id] = "reasoning" if expected_hyde_trigger else "factual"

        mechanism_scores = []

        for result in test_results:
            q_id = result.question_id
            metrics = result.metrics or {}
            fine_ranking = metrics.get("fine_ranking", [])
            actual_query_type = metrics.get("hyde_query_type")
            expected_query_type = q_to_expected_query_type.get(q_id)
            expected_content = q_to_expected_content.get(q_id, [])

            # 1. 计算 hyde_accuracy
            hyde_accuracy = None
            if actual_query_type and expected_query_type:
                hyde_accuracy = 1.0 if actual_query_type == expected_query_type else 0.0

            # 2. 从白盒验证提取 has_answer 指标
            has_answer_precision = None
            has_answer_recall = None
            has_answer_f1 = None

            wbv = white_box_validations.get("individual", {}).get(q_id, {})
            has_answer_result = wbv.get("fine_ranking_has_answer", {})
            if not has_answer_result.get("skipped", True):
                has_answer_precision = has_answer_result.get("precision", 0.0)
                has_answer_recall = has_answer_result.get("recall", 0.0)
                has_answer_f1 = has_answer_result.get("f1", 0.0)

            # 3. 计算 retrieval_recall@k
            retrieval_recall_at_3 = self._compute_retrieval_recall(fine_ranking, expected_content, k=3)
            retrieval_recall_at_5 = self._compute_retrieval_recall(fine_ranking, expected_content, k=5)
            retrieval_recall_at_8 = self._compute_retrieval_recall(fine_ranking, expected_content, k=8)

            mechanism_scores.append({
                "question_id": q_id,
                "hyde_accuracy": hyde_accuracy,
                "has_answer_precision": has_answer_precision,
                "has_answer_recall": has_answer_recall,
                "has_answer_f1": has_answer_f1,
                "retrieval_recall_at_3": retrieval_recall_at_3,
                "retrieval_recall_at_5": retrieval_recall_at_5,
                "retrieval_recall_at_8": retrieval_recall_at_8
            })

        return mechanism_scores

    def _compute_retrieval_recall(
        self,
        fine_ranking: List[Dict],
        expected_content: List[str],
        k: int
    ) -> float:
        """计算答案文档是否在 top-k 中

        Args:
            fine_ranking: 精排结果列表
            expected_content: 期望答案内容的关键词列表
            k: top-k 阈值

        Returns:
            召回率 (1.0 如果 top-k 中有包含期望答案的文档，否则 0.0)
        """
        if not expected_content:
            return None  # 无期望内容，无法计算

        top_k_docs = fine_ranking[:k] if len(fine_ranking) >= k else fine_ranking

        for doc in top_k_docs:
            content = doc.get("content_preview", "").lower()
            # 检查是否包含所有期望关键词
            if all(kw.lower() in content for kw in expected_content):
                return 1.0  # 命中

        return 0.0  # 未命中

    def _convert_scores_to_dict(self, score_results: List[ScoreResult]) -> Dict:
        """将评分结果转换为字典

        Args:
            score_results: 评分结果列表

        Returns:
            评分字典
        """
        scores_list = []
        for sr in score_results:
            scores_list.append({
                "question_id": sr.question_id,
                "relevance": sr.relevance,
                "efficiency": sr.efficiency,
                "answer_quality": sr.answer_quality,
                "retrieval_quality": sr.retrieval_quality,
                "relevance_reason": sr.relevance_reason,
                "efficiency_reason": sr.efficiency_reason,
                "answer_quality_reason": sr.answer_quality_reason,
                "retrieval_quality_reason": sr.retrieval_quality_reason,
                "total_score": sr.total_score
            })

        return {
            "scores": scores_list,
            "batch_info": self.scorer.mode_info
        }

    def _generate_summary(
        self,
        results: List[TestResult],
        scores: Dict = None
    ) -> Dict:
        """生成测试汇总

        Args:
            results: 测试结果列表
            scores: 评分结果

        Returns:
            汇总字典
        """
        summary = {
            "total_questions": len(results),
            "successful": sum(1 for r in results if not r.error),
            "failed": sum(1 for r in results if r.error)
        }

        # 计算平均耗时
        total_times = [r.metrics.get("total_ms", 0) for r in results if r.metrics]
        if total_times:
            summary["avg_time_ms"] = sum(total_times) / len(total_times)
            summary["max_time_ms"] = max(total_times)
            summary["min_time_ms"] = min(total_times)

        # 计算平均得分
        if scores and "scores" in scores:
            score_list = scores["scores"]
            if score_list:
                summary["avg_total_score"] = sum(
                    s.get("total_score", 0) for s in score_list
                ) / len(score_list)
                summary["avg_relevance"] = sum(
                    s.get("relevance", 0) for s in score_list
                ) / len(score_list)
                summary["avg_efficiency"] = sum(
                    s.get("efficiency", 0) for s in score_list
                ) / len(score_list)
                summary["avg_answer_quality"] = sum(
                    s.get("answer_quality", 0) for s in score_list
                ) / len(score_list)
                summary["avg_retrieval_quality"] = sum(
                    s.get("retrieval_quality", 0) for s in score_list
                ) / len(score_list)

                # 汇总机制指标（可选字段）
                hyde_acc_values = [s.get("hyde_accuracy") for s in score_list if s.get("hyde_accuracy") is not None]
                if hyde_acc_values:
                    summary["avg_hyde_accuracy"] = sum(hyde_acc_values) / len(hyde_acc_values)

                has_answer_f1_values = [s.get("has_answer_f1") for s in score_list if s.get("has_answer_f1") is not None]
                if has_answer_f1_values:
                    summary["avg_has_answer_f1"] = sum(has_answer_f1_values) / len(has_answer_f1_values)

                has_answer_precision_values = [s.get("has_answer_precision") for s in score_list if s.get("has_answer_precision") is not None]
                if has_answer_precision_values:
                    summary["avg_has_answer_precision"] = sum(has_answer_precision_values) / len(has_answer_precision_values)

                has_answer_recall_values = [s.get("has_answer_recall") for s in score_list if s.get("has_answer_recall") is not None]
                if has_answer_recall_values:
                    summary["avg_has_answer_recall"] = sum(has_answer_recall_values) / len(has_answer_recall_values)

                recall_at_5_values = [s.get("retrieval_recall_at_5") for s in score_list if s.get("retrieval_recall_at_5") is not None]
                if recall_at_5_values:
                    summary["avg_retrieval_recall_at_5"] = sum(recall_at_5_values) / len(recall_at_5_values)

                recall_at_3_values = [s.get("retrieval_recall_at_3") for s in score_list if s.get("retrieval_recall_at_3") is not None]
                if recall_at_3_values:
                    summary["avg_retrieval_recall_at_3"] = sum(recall_at_3_values) / len(recall_at_3_values)

                recall_at_8_values = [s.get("retrieval_recall_at_8") for s in score_list if s.get("retrieval_recall_at_8") is not None]
                if recall_at_8_values:
                    summary["avg_retrieval_recall_at_8"] = sum(recall_at_8_values) / len(recall_at_8_values)

        def _compute_duplicate_doc_ratio(test_results):
            """计算重复文档比例"""
            total_candidates = 0
            duplicate_count = 0

            for r in test_results:
                pipeline_trace = r.metrics.get("pipeline_trace", {})
                candidates = pipeline_trace.get("candidates", [])
                if not candidates:
                    continue

                # 按 content_preview 分组（取前100字符）
                content_groups = {}
                for doc in candidates:
                    preview = doc.get("content_preview", "")[:100]
                    if preview not in content_groups:
                        content_groups[preview] = []
                    content_groups[preview].append(doc.get("id"))

                total_candidates += len(candidates)
                # 统计重复：同一 content_preview 有多个不同 id 的情况
                for preview, ids in content_groups.items():
                    if len(ids) > 1:
                        duplicate_count += len(ids) - 1

            return duplicate_count / total_candidates if total_candidates > 0 else 0.0

        summary["duplicate_doc_ratio"] = _compute_duplicate_doc_ratio(results)

        # === 补充检索副作用监控 ===
        supplement_triggered_count = 0
        for r in results:
            pipeline_trace = r.metrics.get("pipeline_trace", {})
            if pipeline_trace.get("supplement_triggered"):
                supplement_triggered_count += 1

        summary["supplement_triggered_count"] = supplement_triggered_count
        summary["supplement_triggered_rate"] = supplement_triggered_count / len(results) if results else 0.0

        # === 无答案却触发统计 ===
        supplement_over_trigger_count = 0

        for r in results:
            pipeline_trace = r.metrics.get("pipeline_trace", {})
            if pipeline_trace.get("supplement_triggered"):
                # 检查补充前 fine_ranking 中是否有 has_answer='Y' 的文档
                pre_supplement_ids = pipeline_trace.get("pre_supplement_relevant_doc_ids", [])
                # 通过 final_relevant_doc_ids 与 pre_supplement_ids 对比判断是否真的需要补充检索
                final_ids = pipeline_trace.get("final_relevant_doc_ids", [])
                # 如果补充触发但最终结果和补充前相同，说明补充没有带来新有用文档
                if pre_supplement_ids and set(pre_supplement_ids) == set(final_ids):
                    supplement_over_trigger_count += 1

        summary["supplement_over_trigger_count"] = supplement_over_trigger_count
        summary["supplement_over_trigger_rate"] = supplement_over_trigger_count / len(results) if results else 0.0

        # === Token 消耗估算 ===
        total_tokens = 0
        for r in results:
            pipeline_trace = r.metrics.get("pipeline_trace", {})
            # 统计各阶段文本 tokens
            for q in pipeline_trace.get("rewrite_queries", []):
                total_tokens += estimate_tokens(q)
            hyde_query = pipeline_trace.get("hyde_query")
            if hyde_query:
                total_tokens += estimate_tokens(hyde_query)
            for doc in pipeline_trace.get("fine_ranking", []):
                total_tokens += estimate_tokens(doc.get("content_preview", ""))

        summary["total_tokens_estimated"] = total_tokens
        summary["avg_tokens_per_question"] = total_tokens / len(results) if results else 0

        # === 异常检测 ===
        if hasattr(self, '_baseline_results') and self._baseline_results:
            summary["anomaly_warnings"] = self._detect_anomalies(results, self._baseline_results)
        else:
            summary["anomaly_warnings"] = []

        return summary

    def _detect_anomalies(
        self,
        current_results: List[TestResult],
        baseline_results: List[TestResult] = None,
        threshold_std: float = 2.0
    ) -> List[Dict]:
        """检测异常指标（超过基线 2 个标准差）"""
        if not baseline_results:
            return []

        warnings = []
        time_metrics = ["rewrite_ms", "retrieval_ms", "coarse_ranking_ms",
                        "fine_ranking_ms", "supplement_ms", "generation_ms", "total_ms"]

        for metric in time_metrics:
            current_values = [r.metrics.get(metric, 0) for r in current_results if r.metrics]
            baseline_values = [r.metrics.get(metric, 0) for r in baseline_results if r.metrics]

            if not baseline_values or len(baseline_values) < 2:
                continue

            baseline_mean = sum(baseline_values) / len(baseline_values)
            variance = sum((x - baseline_mean) ** 2 for x in baseline_values) / len(baseline_values)
            baseline_std = variance ** 0.5

            for i, val in enumerate(current_values):
                if baseline_std > 0 and val > baseline_mean + threshold_std * baseline_std:
                    warnings.append({
                        "metric": metric,
                        "value": val,
                        "baseline_mean": baseline_mean,
                        "baseline_std": baseline_std,
                        "threshold": baseline_mean + threshold_std * baseline_std,
                        "question_id": current_results[i].question_id if i < len(current_results) else None
                    })

        return warnings

    def run_ab_test(
        self,
        test_dataset: Dict,
        baseline_config: Dict,
        treatment_config: Dict,
        test_documents: List[str] = None,
        repetitions: int = None,
        progress_callback: Callable[[int, int, Dict, str], None] = None,
        enable_full_trace: bool = False
    ) -> ABTestResult:
        """运行 A/B 对比测试（并行测试 + 顺序评分）

        对同一测试集分别执行基线版本和优化版本，计算各项指标的差异。
        - 测试阶段：基线和优化版本并行执行
        - 评分阶段：顺序执行（避免显存压力）

        Args:
            test_dataset: 测试数据集（包含 metadata 和 questions）
            baseline_config: 基线配置，如 {"HYDE_STRATEGY": "v1", "HAS_ANSWER_MODE": "keyword"}
            treatment_config: 优化版本配置，如 {"HYDE_STRATEGY": "v2", "HAS_ANSWER_MODE": "semantic"}
            test_documents: 测试文档路径列表（用于索引）
            repetitions: 重复测试次数，默认使用 AB_TEST_REPETITIONS 配置
            progress_callback: 进度回调函数，签名为 (current, total, result, phase)
                            phase 为 "baseline" 或 "treatment"
            enable_full_trace: 是否启用完整决策日志（包含 prompt、raw response、judgments 等）

        Returns:
            ABTestResult 对象，包含对比结果
        """
        from config import rag_config as rag_config_module
        from concurrent.futures import ThreadPoolExecutor, as_completed

        # 获取重复次数
        if repetitions is None:
            repetitions = getattr(rag_config_module, 'AB_TEST_REPETITIONS', 3)

        total_phases = 2 * repetitions
        current_phase = 0

        # ========== 阶段1: 并行运行 RAG（测试阶段） ==========
        baseline_rag_results = []
        treatment_rag_results = []

        print("\n" + "="*60)
        print("阶段 1: 并行 RAG 测试")
        print("="*60)

        # 创建两个独立的测试引擎用于并行执行
        engine_baseline = AutoTestEngine(enable_full_trace=enable_full_trace)
        engine_treatment = AutoTestEngine(enable_full_trace=enable_full_trace)

        def run_single_rag(engine, config, phase_name, run_idx):
            """运行单次 RAG 测试（不含评分）"""
            _apply_config_overrides(config)
            try:
                result = engine.run_rag_only(
                    test_dataset=test_dataset,
                    test_documents=test_documents
                )
                return phase_name, run_idx, result
            finally:
                _restore_config(config)

        # 并行提交所有任务
        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = []

            # 提交基线版本任务
            for run_idx in range(repetitions):
                future = executor.submit(run_single_rag, engine_baseline, baseline_config, "baseline", run_idx)
                futures.append(future)

            # 提交优化版本任务
            for run_idx in range(repetitions):
                future = executor.submit(run_single_rag, engine_treatment, treatment_config, "treatment", run_idx)
                futures.append(future)

            # 收集结果
            for future in as_completed(futures):
                phase_name, run_idx, result = future.result()
                if phase_name == "baseline":
                    baseline_rag_results.append(result)
                    print(f"[baseline] 第 {run_idx + 1}/{repetitions} 次完成")
                else:
                    treatment_rag_results.append(result)
                    print(f"[treatment] 第 {run_idx + 1}/{repetitions} 次完成")

        # ========== 阶段2: 顺序评分（避免显存压力） ==========
        print("\n" + "="*60)
        print("阶段 2: 顺序评分")
        print("="*60)

        # 设置测试数据集到当前引擎（用于白盒验证）
        self._current_test_dataset = test_dataset

        baseline_scored = []
        treatment_scored = []

        # 评分基线版本
        for i, rag_result in enumerate(baseline_rag_results):
            print(f"[baseline] 评分第 {i + 1}/{repetitions} 次...")
            scored = self._score_single_result(rag_result)
            baseline_scored.append(scored)

        # 评分优化版本
        for i, rag_result in enumerate(treatment_rag_results):
            print(f"[treatment] 评分第 {i + 1}/{repetitions} 次...")
            scored = self._score_single_result(rag_result)
            treatment_scored.append(scored)

        # ========== 聚合多次测试结果 ==========
        baseline_aggregated = self._aggregate_results(baseline_scored)
        treatment_aggregated = self._aggregate_results(treatment_scored)

        # ========== 构建对比结果 ==========
        ab_result = ABTestResult(
            baseline_results=baseline_aggregated,
            treatment_results=treatment_aggregated,
            baseline_config=baseline_config,
            treatment_config=treatment_config,
            repetitions=repetitions
        )

        return ab_result

    def run_rag_only(
        self,
        test_dataset: Dict,
        test_documents: List[str] = None
    ) -> Dict:
        """只运行 RAG 流程，不进行评分（用于并行测试）

        Args:
            test_dataset: 测试数据集
            test_documents: 测试文档路径列表

        Returns:
            仅包含 RAG 执行结果的字典（不含评分）
        """
        self._current_test_dataset = test_dataset
        metadata = test_dataset.get("metadata", {})
        questions = test_dataset.get("questions", [])

        if not questions:
            raise ValueError("测试集为空或格式错误")

        # 索引测试文档
        if test_documents:
            for doc_path in test_documents:
                try:
                    self.rag_system.index_document(doc_path)
                except Exception as e:
                    print(f"索引文档失败 {doc_path}: {e}")

        # 运行单个测试（不含评分）
        test_results = []

        for i, question_item in enumerate(questions):
            try:
                result = self._run_single_test(question_item)
                test_results.append(result)
            except Exception as e:
                error_result = TestResult(
                    question_id=question_item.get("question_id", i + 1),
                    question=question_item.get("question", ""),
                    answer=f"测试执行错误: {e}",
                    sources=[],
                    expected_answer=question_item.get("expected_answer", ""),
                    key_points=question_item.get("key_points", []),
                    metrics={},
                    error=str(e)
                )
                test_results.append(error_result)

        # 构建结果（不含评分）
        rag_results = {
            "metadata": metadata,
            "test_documents": test_documents or [],
            "test_results": [r.to_dict() for r in test_results],
            "rag_only": True  # 标记为仅 RAG 结果
        }

        return rag_results

    def _score_single_result(self, rag_result: Dict) -> Dict:
        """对单个 RAG 结果进行评分

        Args:
            rag_result: run_rag_only 返回的结果

        Returns:
            包含评分的结果字典
        """
        try:
            test_results = rag_result.get("test_results", [])
            score_results = self.scorer.score(test_results)
            scores = self._convert_scores_to_dict(score_results)
        except Exception as e:
            print(f"评分失败: {e}")
            scores = {"error": str(e), "scores": []}

        # 获取测试数据集用于白盒验证
        test_dataset = self._current_test_dataset

        # 执行白盒验证
        test_result_objs = [TestResult(**r) for r in test_results]
        white_box_validations = self._run_white_box_validation(test_result_objs, test_dataset)

        # 计算机制指标
        mechanism_scores = self._compute_mechanism_metrics(test_result_objs, white_box_validations, test_dataset)

        # 将机制指标合并到评分结果
        if scores and "scores" in scores:
            for score in scores["scores"]:
                q_id = score["question_id"]
                for m in mechanism_scores:
                    if m["question_id"] == q_id:
                        score["hyde_accuracy"] = m["hyde_accuracy"]
                        score["has_answer_precision"] = m["has_answer_precision"]
                        score["has_answer_recall"] = m["has_answer_recall"]
                        score["has_answer_f1"] = m["has_answer_f1"]
                        score["retrieval_recall_at_3"] = m["retrieval_recall_at_3"]
                        score["retrieval_recall_at_5"] = m["retrieval_recall_at_5"]
                        score["retrieval_recall_at_8"] = m["retrieval_recall_at_8"]
                        break

        # 构建完整结果
        full_results = {
            "metadata": rag_result.get("metadata", {}),
            "test_documents": rag_result.get("test_documents", []),
            "test_results": test_results,
            "scores": scores,
            "white_box_validations": white_box_validations,
            "summary": self._generate_summary(test_result_objs, scores)
        }

        return full_results

    def _aggregate_results(self, results_list: List[Dict]) -> Dict:
        """聚合多次测试结果（取平均）

        Args:
            results_list: 多次测试结果列表

        Returns:
            聚合后的结果字典
        """
        if not results_list:
            return {}

        if len(results_list) == 1:
            return results_list[0]

        # 聚合 test_results（按 question_id 合并）
        all_test_results = []
        for results in results_list:
            all_test_results.extend(results.get("test_results", []))

        # 聚合 scores
        all_scores = []
        for results in results_list:
            scores = results.get("scores", {}).get("scores", [])
            all_scores.extend(scores)

        # 聚合 summary
        summaries = [r.get("summary", {}) for r in results_list]
        aggregated_summary = self._aggregate_summaries(summaries)

        # 合并 white_box_validations
        all_validations = {}
        for results in results_list:
            wbv = results.get("white_box_validations", {})
            if wbv:
                for q_id, val in wbv.get("individual", {}).items():
                    if q_id not in all_validations:
                        all_validations[q_id] = val

        return {
            "metadata": results_list[0].get("metadata", {}),
            "test_documents": results_list[0].get("test_documents", []),
            "test_results": all_test_results,
            "scores": {
                "scores": all_scores,
                "batch_info": results_list[0].get("scores", {}).get("batch_info", {})
            },
            "white_box_validations": {
                "individual": all_validations
            },
            "summary": aggregated_summary,
            "aggregation_info": {
                "repetitions": len(results_list),
                "original_results": len(results_list)
            }
        }

    def _aggregate_summaries(self, summaries: List[Dict]) -> Dict:
        """聚合多个 summary 字典

        Args:
            summaries: summary 字典列表

        Returns:
            聚合后的 summary
        """
        if not summaries:
            return {}

        # 计算平均耗时
        total_ms_values = [s.get("avg_time_ms", 0) for s in summaries if s.get("avg_time_ms")]
        aggregated = {
            "total_questions": summaries[0].get("total_questions", 0),
            "repetitions": len(summaries)
        }

        if total_ms_values:
            aggregated["avg_time_ms"] = sum(total_ms_values) / len(total_ms_values)

        # 计算平均得分
        score_keys = ["avg_total_score", "avg_relevance", "avg_efficiency",
                      "avg_answer_quality", "avg_retrieval_quality"]

        for key in score_keys:
            values = [s.get(key, 0) for s in summaries if s.get(key, 0) > 0]
            if values:
                aggregated[key] = sum(values) / len(values)

        # 聚合副作用监控指标（累加计数，计算平均率）
        side_effect_count_keys = [
            "supplement_triggered_count",
            "supplement_over_trigger_count",
            "total_tokens_estimated"
        ]

        for key in side_effect_count_keys:
            values = [s.get(key, 0) for s in summaries if s.get(key, 0) is not None]
            if values:
                aggregated[key] = sum(values) // len(values)  # 使用整除平均（次数和token取整）

        # 聚合比率指标（计算平均）
        rate_keys = [
            "supplement_triggered_rate",
            "supplement_over_trigger_rate",
            "duplicate_doc_ratio",
            "avg_tokens_per_question"
        ]

        for key in rate_keys:
            values = [s.get(key, 0) for s in summaries if s.get(key, 0) is not None]
            if values:
                aggregated[key] = sum(values) / len(values)

        # 聚合 anomaly_warnings
        all_warnings = []
        for s in summaries:
            warnings = s.get("anomaly_warnings", [])
            if warnings:
                all_warnings.extend(warnings)
        aggregated["anomaly_warnings"] = all_warnings

        return aggregated

    def save_results(
        self,
        results: Dict = None,
        output_dir: str = None,
        add_version_snapshot: bool = True
    ) -> str:
        """保存测试结果到 testRAG/results/

        Args:
            results: 测试结果字典，如果为 None 使用当前结果
            output_dir: 输出目录
            add_version_snapshot: 是否添加版本快照（默认 True）

        Returns:
            保存的文件路径
        """
        if results is None:
            results = self._current_results

        if results is None:
            raise ValueError("没有可保存的测试结果")

        if output_dir is None:
            output_dir = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "testRAG",
                "results"
            )

        os.makedirs(output_dir, exist_ok=True)

        # 生成文件名
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(output_dir, f"test_results_{timestamp}.json")

        # 添加版本快照到 metadata（仅当需要时）
        if add_version_snapshot:
            if "metadata" not in results:
                results["metadata"] = {}
            results["metadata"]["version_snapshot"] = {
                "git_commit": _get_git_commit_sha(),
                "test_time": timestamp,
                "rag_config": _get_rag_config_snapshot()
            }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

        return output_path

    def save_scores(
        self,
        scores: Dict = None,
        output_dir: str = None
    ) -> str:
        """保存评分结果到 testRAG/scores/

        Args:
            scores: 评分字典，如果为 None 使用当前结果中的评分
            output_dir: 输出目录

        Returns:
            保存的文件路径
        """
        if scores is None:
            if self._current_results:
                scores = self._current_results.get("scores")
            if scores is None:
                raise ValueError("没有可保存的评分结果")

        if output_dir is None:
            output_dir = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "testRAG",
                "scores"
            )

        os.makedirs(output_dir, exist_ok=True)

        # 生成文件名
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join(output_dir, f"scores_{timestamp}.json")

        # 添加版本快照
        scores["version_snapshot"] = {
            "git_commit": _get_git_commit_sha(),
            "test_time": timestamp,
            "rag_config": _get_rag_config_snapshot()
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(scores, f, ensure_ascii=False, indent=2)

        return output_path


class TestWorkflow:
    """测试工作流管理器

    实现自动化测试循环：
    1. 选择测试集与文档
    2. 运行基线配置V1
    3. 运行优化配置V2
    4. 收集完整trace + 评分
    5. 生成AB对比报告
    6. 判断指标是否显著改善
    7. 分析trace日志，给出修改建议
    8. 循环直到满足条件或达到最大迭代次数
    """

    def __init__(
        self,
        test_engine: AutoTestEngine = None,
        max_iterations: int = 5,
        auto_significance_threshold: bool = True,
        llm_request_dir: str = None
    ):
        """初始化测试工作流

        Args:
            test_engine: 测试引擎实例
            max_iterations: 最大迭代次数
            auto_significance_threshold: 是否使用自动显著性阈值
            llm_request_dir: LLM分析请求文件的输出目录
        """
        self.test_engine = test_engine or AutoTestEngine()
        self.max_iterations = max_iterations
        self.auto_significance_threshold = auto_significance_threshold

        # 迭代历史
        self.iteration_history = []
        self.current_iteration = 0

        # 配置建议器
        self.config_suggester = ConfigSuggester()

        # LLM交互相关
        self.llm_request_dir = llm_request_dir or os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "testRAG",
            "llm_requests"
        )
        os.makedirs(self.llm_request_dir, exist_ok=True)

    def run(
        self,
        test_dataset: Dict,
        baseline_config: Dict,
        treatment_config: Dict,
        test_documents: List[str] = None,
        repetitions: int = None,
        progress_callback: Callable = None
    ) -> Dict:
        """运行测试工作流

        Args:
            test_dataset: 测试数据集
            baseline_config: 基线配置
            treatment_config: 优化配置
            test_documents: 测试文档路径列表
            repetitions: 重复测试次数
            progress_callback: 进度回调函数

        Returns:
            工作流执行结果字典
        """
        print("\n" + "=" * 70)
        print("测试工作流启动")
        print("=" * 70)
        print(f"最大迭代次数: {self.max_iterations}")
        print(f"基线配置: {baseline_config}")
        print(f"优化配置: {treatment_config}")

        workflow_result = {
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "iterations": [],
            "final_verdict": None,
            "final_config": treatment_config,
            "best_result": None
        }

        current_treatment_config = treatment_config.copy()
        best_result = None
        best_score = float('-inf')

        for iteration in range(1, self.max_iterations + 1):
            self.current_iteration = iteration
            print(f"\n{'=' * 70}")
            print(f"迭代 {iteration}/{self.max_iterations}")
            print(f"{'=' * 70}")

            # 运行A/B测试
            ab_result = self.test_engine.run_ab_test(
                test_dataset=test_dataset,
                baseline_config=baseline_config,
                treatment_config=current_treatment_config,
                test_documents=test_documents,
                repetitions=repetitions,
                progress_callback=progress_callback,
                enable_full_trace=True
            )

            # 评估显著性和获取结论
            verdict = ab_result.get_verdict()
            significance = ab_result.significance

            print(f"\n--- 迭代 {iteration} 结果 ---")
            print(f"结论: {verdict}")
            print(f"评分改善: {significance.get('score_improved', False)}")
            print(f"机制改善: {significance.get('mechanism_improved', False)}")
            print(f"副作用可接受: {significance.get('side_effect_acceptable', False)}")

            if significance.get("recommendations"):
                print("\n建议:")
                for rec in significance["recommendations"]:
                    print(f"  {rec}")

            if significance.get("warnings"):
                print("\n警告:")
                for warn in significance["warnings"]:
                    print(f"  {warn}")

            # 记录迭代结果
            iteration_record = {
                "iteration": iteration,
                "treatment_config": current_treatment_config.copy(),
                "verdict": verdict,
                "significance": significance,
                "comparison": ab_result.comparison,
                "anomaly_warnings": ab_result.baseline_results.get("summary", {}).get("anomaly_warnings", [])
            }
            workflow_result["iterations"].append(iteration_record)

            # 检查是否满足通过条件
            if verdict == "PASS":
                print(f"\n✓ 迭代 {iteration}: 测试通过！")
                best_result = ab_result
                workflow_result["final_verdict"] = "PASS"
                break

            # 如果是 FAIL，继续下一次迭代
            # 如果是 NEEDS_IMPROVEMENT，分析trace并生成新的配置建议
            if verdict == "FAIL" or verdict == "NEEDS_IMPROVEMENT":
                # 分析trace日志，生成配置修改建议
                print(f"\n分析trace日志，生成配置修改建议...")
                config_suggestions = self.config_suggester.suggest(
                    ab_result=ab_result,
                    test_dataset=test_dataset
                )

                if not config_suggestions:
                    print("  无法生成进一步的配置修改建议")
                    workflow_result["final_verdict"] = verdict
                    workflow_result["termination_reason"] = "no_further_improvements"
                    break

                print("\n建议的配置修改:")
                for i, suggestion in enumerate(config_suggestions, 1):
                    print(f"  {i}. {suggestion}")

                # 更新配置
                if config_suggestions:
                    # 只应用第一个建议作为下一次迭代的配置
                    suggested_config = self._apply_suggestion(current_treatment_config, config_suggestions[0])
                    if suggested_config != current_treatment_config:
                        current_treatment_config = suggested_config
                        print(f"\n应用新配置: {current_treatment_config}")
                    else:
                        print(f"\n配置无变化，终止迭代")
                        workflow_result["final_verdict"] = verdict
                        workflow_result["termination_reason"] = "config_no_change"
                        break

            # 记录最佳结果
            current_score = ab_result.comparison.get("total_score", {}).get("relative_change_pct", 0)
            if current_score > best_score:
                best_score = current_score
                best_result = ab_result

        # 如果达到最大迭代次数
        if workflow_result["final_verdict"] is None:
            workflow_result["final_verdict"] = "MAX_ITERATIONS_REACHED"
            workflow_result["termination_reason"] = "max_iterations"

        workflow_result["best_result"] = best_result.to_dict() if best_result else None
        workflow_result["completed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        workflow_result["total_iterations"] = len(workflow_result["iterations"])

        self.iteration_history.append(workflow_result)

        print(f"\n{'=' * 70}")
        print("测试工作流完成")
        print(f"{'=' * 70}")
        print(f"总迭代次数: {workflow_result['total_iterations']}")
        print(f"最终结论: {workflow_result['final_verdict']}")
        if "termination_reason" in workflow_result:
            print(f"终止原因: {workflow_result['termination_reason']}")

        return workflow_result

    def generate_llm_analysis_request(
        self,
        ab_result: 'ABTestResult',
        iteration: int,
        problematic_traces: List[Dict] = None,
        output_path: str = None
    ) -> str:
        """生成LLM分析请求文件

        将测试结果提取为结构化数据，供LLM进行人工分析。
        文件中包含详细的响应格式说明。

        Args:
            ab_result: A/B测试结果
            iteration: 当前迭代次数
            problematic_traces: 问题trace列表（从TraceAnalyzer获取）
            output_path: 输出文件路径，如果为None则自动生成

        Returns:
            生成的文件路径
        """
        from datetime import datetime

        if output_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            output_path = os.path.join(
                self.llm_request_dir,
                f"llm_request_iter{iteration}_{timestamp}.json"
            )

        # 提取关键对比数据
        comparison_summary = {}
        for metric, data in ab_result.comparison.items():
            if isinstance(data, dict) and "baseline_mean" in data:
                comparison_summary[metric] = {
                    "baseline": data["baseline_mean"],
                    "treatment": data["treatment_mean"],
                    "absolute_change": data.get("absolute_change"),
                    "relative_change_pct": data.get("relative_change_pct")
                }

        # 构建请求内容
        request_id = f"iter{iteration}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        request = {
            "request_id": request_id,
            "iteration": iteration,
            "baseline_config": ab_result.baseline_config,
            "treatment_config": ab_result.treatment_config,

            "comparison_summary": comparison_summary,

            "significance": {
                "score_improved": ab_result.significance.get("score_improved", False),
                "mechanism_improved": ab_result.significance.get("mechanism_improved", False),
                "side_effect_acceptable": ab_result.significance.get("side_effect_acceptable", False),
                "overall_passed": ab_result.significance.get("overall_passed", False),
                "recommendations": ab_result.significance.get("recommendations", []),
                "warnings": ab_result.significance.get("warnings", [])
            },

            "anomaly_warnings": ab_result.baseline_results.get("summary", {}).get("anomaly_warnings", []),

            "problematic_traces": problematic_traces or [],

            "llm_analysis_required": True,

            "llm_response_format": {
                "description": "请分析以上测试结果，返回以下JSON格式的判断和配置建议：",
                "format": {
                    "verdict": "PASS | FAIL | NEEDS_IMPROVEMENT",
                    "analysis": "详细分析说明，不超过500字",
                    "next_config_suggestions": [
                        {
                            "param": "参数名，如 TOP_K_RETRIEVAL",
                            "action": "increase | decrease | keep | custom",
                            "value": "具体的数值或'keep'表示保持当前值",
                            "reason": "修改原因说明"
                        }
                    ],
                    "additional_notes": "其他备注（如有）"
                },
                "example": {
                    "verdict": "NEEDS_IMPROVEMENT",
                    "analysis": "总分提升了7.1%，但补充检索触发率增加了25%，导致副作用不可接受。建议调整MIN_RELEVANCE_SCORE以降低补充检索频率。",
                    "next_config_suggestions": [
                        {
                            "param": "MIN_RELEVANCE_SCORE",
                            "action": "increase",
                            "value": "0.6",
                            "reason": "提高最低相关性阈值，减少不必要的补充检索触发"
                        }
                    ],
                    "additional_notes": "如果副作用持续恶化，建议回退到基线配置"
                }
            },

            "instructions": [
                "1. 请仔细阅读上面的测试结果数据",
                "2. 分析评分指标、副作用指标和机制指标的对比",
                "3. 根据分析结果，判断是否达到优化目标",
                "4. 如果需要改进，请给出具体的配置调整建议",
                "5. 将你的分析结果按上述JSON格式输出",
                "6. 将完整的JSON结果复制到响应文件中"
            ],

            "output_file_template": {
                "request_id": request_id,
                "iteration": iteration,
                "verdict": "请在此处填写LLM的判断结果",
                "analysis": "请在此处填写LLM的分析说明",
                "next_config_suggestions": [],
                "additional_notes": "请在此处填写其他备注"
            }
        }

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(request, f, ensure_ascii=False, indent=2)

        print(f"\n✓ LLM分析请求文件已生成: {output_path}")
        print(f"  - 请将文件内容复制到LLM（如ChatGPT）进行分析")
        print(f"  - 将LLM返回的JSON结果保存到同目录的响应文件中")
        print(f"  - 响应文件名格式: llm_response_{iteration}_<你的标识>.json")

        return output_path

    def parse_llm_analysis_response(
        self,
        response_file: str
    ) -> Dict:
        """解析LLM分析响应文件

        从LLM返回的JSON文件中提取分析结果。

        Args:
            response_file: LLM响应文件路径

        Returns:
            解析后的结果字典
        """
        if not os.path.exists(response_file):
            raise FileNotFoundError(f"响应文件不存在: {response_file}")

        with open(response_file, 'r', encoding='utf-8') as f:
            response = json.load(f)

        # 验证必需字段
        required_fields = ["verdict", "analysis", "next_config_suggestions"]
        missing_fields = [f for f in required_fields if f not in response]
        if missing_fields:
            raise ValueError(f"响应文件缺少必需字段: {missing_fields}")

        # 验证verdict值
        valid_verdicts = ["PASS", "FAIL", "NEEDS_IMPROVEMENT"]
        if response["verdict"] not in valid_verdicts:
            raise ValueError(f"无效的verdict值: {response['verdict']}，必须是 {valid_verdicts} 之一")

        print(f"\n✓ LLM分析响应已解析:")
        print(f"  - verdict: {response['verdict']}")
        print(f"  - analysis: {response['analysis'][:100]}..." if len(response.get('analysis', '')) > 100 else f"  - analysis: {response.get('analysis', '')}")
        print(f"  - config suggestions: {len(response.get('next_config_suggestions', []))} 条")

        return response

    def run_with_llm_review(
        self,
        test_dataset: Dict,
        baseline_config: Dict,
        treatment_config: Dict,
        test_documents: List[str] = None,
        repetitions: int = None,
        progress_callback: Callable = None,
        llm_response_dir: str = None,
        auto_continue_on_pass: bool = True,
        wait_for_input_callback: Callable = None
    ) -> Dict:
        """运行测试工作流（支持LLM人工审查）

        特点：
        - 每次迭代后生成LLM分析请求文件
        - 暂停等待人工输入（通过LLM响应文件）
        - 自动读取LLM响应，继续执行

        Args:
            test_dataset: 测试数据集
            baseline_config: 基线配置
            treatment_config: 优化配置
            test_documents: 测试文档路径列表
            repetitions: 重复测试次数
            progress_callback: 进度回调函数
            llm_response_dir: LLM响应文件目录，默认与请求文件相同目录
            auto_continue_on_pass: 当verdict=PASS时是否自动继续（True）或终止（False）
            wait_for_input_callback: 等待输入的回调函数，签名为 () -> bool
                                   返回 True 表示继续，False 表示跳过/取消
                                   如果为 None，则使用 input() 从标准输入读取

        Returns:
            工作流执行结果字典
        """
        print("\n" + "=" * 70)
        print("测试工作流启动（LLM人工审查模式）")
        print("=" * 70)
        print(f"最大迭代次数: {self.max_iterations}")
        print(f"基线配置: {baseline_config}")
        print(f"优化配置: {treatment_config}")
        print(f"自动继续(当PASS): {auto_continue_on_pass}")

        workflow_result = {
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "mode": "llm_review",
            "iterations": [],
            "final_verdict": None,
            "final_config": treatment_config,
            "best_result": None,
            "llm_responses": []
        }

        current_treatment_config = treatment_config.copy()
        best_result = None
        best_score = float('-inf')

        for iteration in range(1, self.max_iterations + 1):
            self.current_iteration = iteration
            print(f"\n{'=' * 70}")
            print(f"迭代 {iteration}/{self.max_iterations}")
            print(f"{'=' * 70}")

            # 运行A/B测试
            ab_result = self.test_engine.run_ab_test(
                test_dataset=test_dataset,
                baseline_config=baseline_config,
                treatment_config=current_treatment_config,
                test_documents=test_documents,
                repetitions=repetitions,
                progress_callback=progress_callback,
                enable_full_trace=True
            )

            # 分析trace获取问题案例
            analyzer = TraceAnalyzer()
            test_result_objs = [TestResult(**r) for r in ab_result.baseline_results.get("test_results", [])]
            trace_analysis = analyzer.analyze(test_result_objs)

            # 生成LLM分析请求文件
            request_file = self.generate_llm_analysis_request(
                ab_result=ab_result,
                iteration=iteration,
                problematic_traces=trace_analysis.get("problematic_questions", [])
            )

            # 构建响应文件路径
            llm_response_dir = llm_response_dir or self.llm_request_dir
            expected_response_file = os.path.join(
                llm_response_dir,
                f"llm_response_{iteration}.json"
            )

            print(f"\n{'=' * 70}")
            print("等待LLM分析...")
            print(f"{'=' * 70}")
            print(f"1. 请打开文件: {request_file}")
            print(f"2. 复制内容到LLM（如ChatGPT）进行分析")
            print(f"3. 将LLM返回的JSON保存到: {expected_response_file}")
            print(f"4. 按Enter继续...")

            # 使用回调等待输入（Web UI 环境下 input() 会失败）
            if wait_for_input_callback is not None:
                should_continue = wait_for_input_callback()
                if not should_continue:
                    print("\n用户取消，终止工作流")
                    workflow_result["final_verdict"] = "USER_CANCELLED"
                    workflow_result["termination_reason"] = "user_cancelled"
                    workflow_result["last_iteration"] = iteration
                    workflow_result["pending_request_file"] = request_file
                    workflow_result["pending_response_file"] = expected_response_file
                    break
            else:
                input("按Enter键继续...")

            # 读取LLM响应
            try:
                llm_response = self.parse_llm_analysis_response(expected_response_file)
                workflow_result["llm_responses"].append({
                    "iteration": iteration,
                    "file": expected_response_file,
                    "response": llm_response
                })
            except FileNotFoundError as e:
                print(f"\n✗ 响应文件未找到: {expected_response_file}")
                print("  工作流终止")
                workflow_result["final_verdict"] = "LLM_RESPONSE_MISSING"
                workflow_result["termination_reason"] = f"missing_response_file"
                workflow_result["last_iteration"] = iteration
                break
            except Exception as e:
                print(f"\n✗ 解析响应文件失败: {e}")
                workflow_result["final_verdict"] = "LLM_RESPONSE_PARSE_ERROR"
                workflow_result["termination_reason"] = f"parse_error: {str(e)}"
                workflow_result["last_iteration"] = iteration
                break

            # 解析LLM响应
            verdict = llm_response["verdict"]
            config_suggestions = llm_response.get("next_config_suggestions", [])

            print(f"\n--- 迭代 {iteration} LLM分析结果 ---")
            print(f"结论: {verdict}")
            print(f"分析: {llm_response.get('analysis', '')}")

            # 记录迭代结果
            iteration_record = {
                "iteration": iteration,
                "treatment_config": current_treatment_config.copy(),
                "verdict": verdict,
                "llm_analysis": llm_response.get("analysis", ""),
                "comparison": ab_result.comparison,
                "llm_suggestions": config_suggestions
            }
            workflow_result["iterations"].append(iteration_record)

            # 根据verdict处理
            if verdict == "PASS":
                print(f"\n✓ 迭代 {iteration}: LLM判断为通过！")
                best_result = ab_result
                workflow_result["final_verdict"] = "PASS"
                if auto_continue_on_pass:
                    print("  继续检查是否需要进一步优化...")
                    # 不break，继续迭代看是否有更多优化空间
                else:
                    break

            elif verdict == "FAIL":
                print(f"\n✗ 迭代 {iteration}: LLM判断为失败")
                # 分析原因并尝试调整配置
                if config_suggestions:
                    suggested_config = self._apply_llm_suggestions(current_treatment_config, config_suggestions)
                    if suggested_config != current_treatment_config:
                        current_treatment_config = suggested_config
                        print(f"\n应用新配置: {current_treatment_config}")
                    else:
                        print(f"\n配置无变化，终止迭代")
                        workflow_result["final_verdict"] = "FAIL"
                        workflow_result["termination_reason"] = "config_no_change"
                        break
                else:
                    workflow_result["final_verdict"] = "FAIL"
                    workflow_result["termination_reason"] = "no_suggestions"
                    break

            elif verdict == "NEEDS_IMPROVEMENT":
                print(f"\n△ 迭代 {iteration}: LLM建议继续优化")
                if config_suggestions:
                    suggested_config = self._apply_llm_suggestions(current_treatment_config, config_suggestions)
                    if suggested_config != current_treatment_config:
                        current_treatment_config = suggested_config
                        print(f"\n应用新配置: {current_treatment_config}")
                    else:
                        print(f"\n配置无变化，终止迭代")
                        workflow_result["final_verdict"] = verdict
                        workflow_result["termination_reason"] = "config_no_change"
                        break
                else:
                    print("\n  LLM未提供配置建议，终止迭代")
                    workflow_result["final_verdict"] = verdict
                    workflow_result["termination_reason"] = "no_suggestions"
                    break

            # 记录最佳结果
            current_score = ab_result.comparison.get("total_score", {}).get("relative_change_pct", 0)
            if current_score > best_score:
                best_score = current_score
                best_result = ab_result

        # 如果达到最大迭代次数
        if workflow_result["final_verdict"] is None:
            workflow_result["final_verdict"] = "MAX_ITERATIONS_REACHED"
            workflow_result["termination_reason"] = "max_iterations"

        workflow_result["best_result"] = best_result.to_dict() if best_result else None
        workflow_result["completed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        workflow_result["total_iterations"] = len(workflow_result["iterations"])

        self.iteration_history.append(workflow_result)

        print(f"\n{'=' * 70}")
        print("测试工作流完成（LLM审查模式）")
        print(f"{'=' * 70}")
        print(f"总迭代次数: {workflow_result['total_iterations']}")
        print(f"最终结论: {workflow_result['final_verdict']}")
        if "termination_reason" in workflow_result:
            print(f"终止原因: {workflow_result['termination_reason']}")

        return workflow_result

    def _apply_llm_suggestions(
        self,
        current_config: Dict,
        suggestions: List[Dict]
    ) -> Dict:
        """应用LLM建议的配置修改

        Args:
            current_config: 当前配置
            suggestions: LLM建议的配置修改列表

        Returns:
            更新后的配置
        """
        new_config = current_config.copy()

        for suggestion in suggestions:
            param = suggestion.get("param")
            action = suggestion.get("action", "").lower()
            value = suggestion.get("value")

            if not param:
                continue

            # 检查参数是否在配置中或可识别的参数
            if param not in current_config:
                # 尝试模糊匹配
                for key in current_config.keys():
                    if key.upper() == param.upper() or key.lower() == param.lower():
                        param = key
                        break

            if param not in current_config:
                print(f"  警告: 未知参数 '{param}'，跳过")
                continue

            current_val = current_config[param]

            if action == "keep" or value == "keep":
                print(f"  {param}: 保持 {current_val}")
                continue

            try:
                if action == "increase":
                    if isinstance(current_val, int):
                        new_val = int(float(value))
                    else:
                        new_val = float(value)
                elif action == "decrease":
                    if isinstance(current_val, int):
                        new_val = int(float(value))
                    else:
                        new_val = float(value)
                elif action == "custom":
                    if isinstance(current_val, int):
                        new_val = int(float(value))
                    else:
                        new_val = float(value)
                else:
                    # 尝试直接解析value
                    if isinstance(current_val, int):
                        new_val = int(float(value))
                    else:
                        new_val = float(value)

                new_config[param] = new_val
                reason = suggestion.get("reason", "")
                print(f"  {param}: {current_val} -> {new_val} ({reason})")

            except (ValueError, TypeError) as e:
                print(f"  警告: 无法将 '{value}' 转换为数值类型: {e}")
                continue

        return new_config

    def _apply_suggestion(self, current_config: Dict, suggestion: str) -> Dict:
        """应用配置修改建议

        Args:
            current_config: 当前配置
            suggestion: 建议字符串

        Returns:
            更新后的配置
        """
        import re

        new_config = current_config.copy()

        # 解析建议字符串，提取配置修改
        # 格式: "将 XXX 从 A 调整为 B" 或 "将 XXX 增加/减少 Y"
        patterns = [
            r"将(\w+)从([\d.]+)调整为([\d.]+)",
            r"将(\w+)增加([\d.]+)",
            r"将(\w+)减少([\d.]+)",
            r"(\w+):([\d.]+)->([\d.]+)",
        ]

        for pattern in patterns:
            match = re.search(pattern, suggestion)
            if match:
                groups = match.groups()
                if len(groups) == 3:
                    param_name = groups[0]

                    # 检查参数是否在配置中
                    if param_name in current_config:
                        try:
                            current_val = float(current_config[param_name])
                            if "调整为" in suggestion:
                                new_val = float(groups[2])
                            elif "增加" in suggestion:
                                new_val = current_val + float(groups[1])
                            elif "减少" in suggestion:
                                new_val = current_val - float(groups[1])
                            else:
                                new_val = float(groups[2])

                            new_config[param_name] = int(new_val) if new_val == int(new_val) else new_val
                            return new_config
                        except (ValueError, TypeError):
                            pass

        return current_config


class ConfigSuggester:
    """配置建议生成器

    根据A/B测试结果和trace日志分析，生成配置修改建议。
    注意：此为基于规则的建议生成器，不调用LLM。
    """

    # 配置参数及其合理的调整范围
    PARAMETER_RANGES = {
        "TOP_K_RETRIEVAL": {"min": 5, "max": 50, "default": 20},
        "COARSE_TOP_K": {"min": 20, "max": 200, "default": 100},
        "FINE_TOP_K": {"min": 3, "max": 20, "default": 10},
        "MIN_RELEVANCE_SCORE": {"min": 0.1, "max": 0.9, "default": 0.5},
        "RRF_K": {"min": 20, "max": 100, "default": 60},
        "NUM_QUERY_VARIANTS": {"min": 1, "max": 5, "default": 2},
    }

    def suggest(self, ab_result: ABTestResult, test_dataset: Dict = None) -> List[str]:
        """根据A/B测试结果生成配置修改建议

        Args:
            ab_result: A/B测试结果
            test_dataset: 测试数据集（用于分析问题分布）

        Returns:
            建议列表
        """
        suggestions = []

        significance = ab_result.significance
        comparison = ab_result.comparison

        # 1. 分析副作用问题
        side_effect_issues = self._analyze_side_effect_issues(significance)
        suggestions.extend(side_effect_issues)

        # 2. 分析性能问题
        performance_issues = self._analyze_performance_issues(ab_result)
        suggestions.extend(performance_issues)

        # 3. 分析召回率问题
        recall_issues = self._analyze_recall_issues(comparison)
        suggestions.extend(recall_issues)

        # 4. 分析机制触发问题
        mechanism_issues = self._analyze_mechanism_issues(ab_result)
        suggestions.extend(mechanism_issues)

        return suggestions[:5]  # 最多返回5条建议

    def _analyze_side_effect_issues(self, significance: Dict) -> List[str]:
        """分析副作用问题"""
        suggestions = []

        for metric, result in significance.get("side_effect_metrics_acceptable", {}).items():
            if not result["is_acceptable"]:
                rel_change = result["relative_change_pct"]

                if metric == "supplement_triggered_rate" and rel_change > 20:
                    suggestions.append(
                        "补充检索触发率过高，建议增加 MIN_RELEVANCE_SCORE 或调整 COARSE_TOP_K"
                    )
                elif metric == "total_tokens_estimated" and rel_change > 15:
                    suggestions.append(
                        "Token消耗过高，建议减少 NUM_QUERY_VARIANTS 或优化查询重写策略"
                    )
                elif metric == "duplicate_doc_ratio" and rel_change > 10:
                    suggestions.append(
                        "重复文档比例过高，建议调整 CHUNK_SIZE 或增加去重策略"
                    )

        return suggestions

    def _analyze_performance_issues(self, ab_result: ABTestResult) -> List[str]:
        """分析性能问题"""
        suggestions = []

        # 检查是否有异常警告
        baseline_summary = ab_result.baseline_results.get("summary", {})
        anomaly_warnings = baseline_summary.get("anomaly_warnings", [])

        if anomaly_warnings:
            for warning in anomaly_warnings:
                metric = warning.get("metric")
                if metric == "total_ms":
                    suggestions.append(
                        f"总耗时存在异常值（{warning['value']:.0f}ms），"
                        f"建议检查 FINE_TOP_K 或模型响应速度"
                    )
                elif metric == "retrieval_ms":
                    suggestions.append(
                        "检索耗时过长，建议优化检索策略或减少 TOP_K_RETRIEVAL"
                    )

        return suggestions

    def _analyze_recall_issues(self, comparison: Dict) -> List[str]:
        """分析召回率问题"""
        suggestions = []

        # 检查 retrieval_recall@k
        for k in [3, 5, 8]:
            metric = f"retrieval_recall_at_{k}"
            if metric in comparison:
                rel_change = comparison[metric].get("relative_change_pct", 0)
                if rel_change < 0:  # 召回率下降
                    suggestions.append(
                        f"Top-{k} 召回率下降 {abs(rel_change):.1f}%，"
                        f"建议增加 COARSE_TOP_K 或调整相似度计算方式"
                    )

        return suggestions

    def _analyze_mechanism_issues(self, ab_result: ABTestResult) -> List[str]:
        """分析机制触发问题"""
        suggestions = []

        comparison = ab_result.comparison

        # 检查 has_answer 相关指标
        has_answer_metrics = ["has_answer_precision", "has_answer_recall", "has_answer_f1"]
        for metric in has_answer_metrics:
            if metric in comparison:
                rel_change = comparison[metric].get("relative_change_pct", 0)
                if rel_change < -5:  # 下降超过5%
                    if "precision" in metric:
                        suggestions.append(
                            "Has-answer 精确率下降，建议优化答案判断阈值或prompt"
                        )
                    elif "recall" in metric:
                        suggestions.append(
                            "Has-answer 召回率下降，建议调整 MIN_RELEVANCE_SCORE"
                        )

        return suggestions

    def suggest_parameter_adjustment(
        self,
        param_name: str,
        direction: str,  # "increase" or "decrease"
        current_value: float = None
    ) -> str:
        """建议特定参数的调整方向

        Args:
            param_name: 参数名
            direction: 调整方向
            current_value: 当前值

        Returns:
            调整建议字符串
        """
        if param_name not in self.PARAMETER_RANGES:
            return ""

        param_info = self.PARAMETER_RANGES[param_name]
        default = param_info["default"]

        if direction == "increase":
            suggested = min(current_value * 1.2, param_info["max"]) if current_value else default * 1.2
        else:
            suggested = max(current_value * 0.8, param_info["min"]) if current_value else default * 0.8

        return f"将 {param_name} 从 {current_value} 调整为 {suggested:.1f}"


class TraceAnalyzer:
    """Trace 日志分析器

    分析 pipeline_trace 提取问题诊断信息。
    """

    def __init__(self):
        self.analysis_cache = {}

    def analyze(self, test_results: List[TestResult]) -> Dict:
        """分析测试结果的 trace 日志

        Args:
            test_results: TestResult 对象列表

        Returns:
            分析结果字典
        """
        analysis = {
            "total_questions": len(test_results),
            "hyde_triggered_count": 0,
            "supplement_triggered_count": 0,
            "problematic_questions": [],
            "common_issues": {},
            "recommendations": []
        }

        for result in test_results:
            if not result.metrics:
                continue

            pipeline_trace = result.metrics.get("pipeline_trace", {})

            # 统计触发情况
            if pipeline_trace.get("hyde_triggered"):
                analysis["hyde_triggered_count"] += 1
            if pipeline_trace.get("supplement_triggered"):
                analysis["supplement_triggered_count"] += 1

            # 分析问题
            issues = self._analyze_single_trace(result)
            if issues:
                analysis["problematic_questions"].append({
                    "question_id": result.question_id,
                    "question": result.question,
                    "issues": issues
                })

        # 生成通用建议
        analysis["recommendations"] = self._generate_recommendations(analysis)

        return analysis

    def _analyze_single_trace(self, result: TestResult) -> List[str]:
        """分析单个问题的 trace

        Args:
            result: TestResult 对象

        Returns:
            问题列表
        """
        issues = []
        metrics = result.metrics or {}
        pipeline_trace = metrics.get("pipeline_trace", {})

        # 检查 HyDE 分类准确性
        hyde_query_type = pipeline_trace.get("hyde_query_type")
        if hyde_query_type == "factual" and result.category == "reasoning":
            issues.append("HyDE 错误地将推理问题分类为事实性问题")

        # 检查补充检索是否有效
        if pipeline_trace.get("supplement_triggered"):
            pre_ids = pipeline_trace.get("pre_supplement_relevant_doc_ids", [])
            final_ids = pipeline_trace.get("final_relevant_doc_ids", [])
            if pre_ids and set(pre_ids) == set(final_ids):
                issues.append("补充检索未带来新的相关文档")

        # 检查精排结果
        fine_ranking = pipeline_trace.get("fine_ranking", [])
        if not fine_ranking:
            issues.append("精排结果为空")

        return issues

    def _generate_recommendations(self, analysis: Dict) -> List[str]:
        """生成优化建议

        Args:
            analysis: 分析结果

        Returns:
            建议列表
        """
        recommendations = []

        # 基于问题比例生成建议
        total = analysis["total_questions"]
        if total == 0:
            return recommendations

        supplement_rate = analysis["supplement_triggered_count"] / total
        if supplement_rate > 0.5:
            recommendations.append(
                f"补充检索触发率过高 ({supplement_rate:.1%})，"
                "建议优化初始检索策略或调整 MIN_RELEVANCE_SCORE"
            )

        hyde_rate = analysis["hyde_triggered_count"] / total
        if hyde_rate > 0.8:
            recommendations.append(
                f"HyDE 触发率过高 ({hyde_rate:.1%})，"
                "建议检查 HyDE 分类阈值或优化分类器"
            )

        if len(analysis["problematic_questions"]) / total > 0.3:
            recommendations.append(
                "存在较多问题案例，建议进行深入的 trace 分析"
            )

        return recommendations


# ========== 目标驱动迭代优化工作流 ==========

class TargetMetrics:
    """目标指标配置

    定义迭代优化的目标指标和阈值。
    """

    DEFAULT_TARGETS = {
        # 评分指标目标 (百分比)
        "total_score": 80.0,        # 目标总分 >= 80
        "relevance": 80.0,          # 目标相关性 >= 80
        "answer_quality": 75.0,     # 目标答案质量 >= 75
        "efficiency": 70.0,         # 目标效率 >= 70
    }

    DEFAULT_SIDE_EFFECT_LIMITS = {
        # 副作用上限 (百分比)
        "supplement_triggered_rate": 30.0,     # 补充检索触发率 <= 30%
        "total_tokens_estimated": 150.0,        # Token消耗 <= 150% 基线
        "duplicate_doc_ratio": 10.0,            # 重复文档比例 <= 10%
    }

    def __init__(
        self,
        score_targets: Dict[str, float] = None,
        side_effect_limits: Dict[str, float] = None,
        confidence_level: float = 0.95
    ):
        """初始化目标指标

        Args:
            score_targets: 评分指标目标，如 {"total_score": 80, "relevance": 85}
            side_effect_limits: 副作用上限，如 {"supplement_triggered_rate": 30}
            confidence_level: 置信水平，用于判断是否达标
        """
        self.score_targets = score_targets or self.DEFAULT_TARGETS.copy()
        self.side_effect_limits = side_effect_limits or self.DEFAULT_SIDE_EFFECT_LIMITS.copy()
        self.confidence_level = confidence_level

    def get_target(self, metric: str) -> Optional[float]:
        """获取指标目标值"""
        return self.score_targets.get(metric)

    def get_limit(self, metric: str) -> Optional[float]:
        """获取副作用上限"""
        return self.side_effect_limits.get(metric)

    def to_dict(self) -> Dict:
        return {
            "score_targets": self.score_targets,
            "side_effect_limits": self.side_effect_limits,
            "confidence_level": self.confidence_level
        }


class GapEvaluator:
    """差距评估器

    计算当前指标与目标的差距。
    """

    def __init__(self, targets: TargetMetrics):
        self.targets = targets

    def evaluate(self, metrics: Dict, ci_data: Dict = None) -> Dict:
        """评估当前指标与目标的差距

        Args:
            metrics: 当前指标值字典
            ci_data: 置信区间数据（可选），格式为 {metric: (ci_low, ci_high)}

        Returns:
            差距评估结果（使用置信区间下限进行保守评估）
        """
        result = {
            "achieved": [],      # 已达成的指标
            "close": [],         # 接近目标的指标 (差距 < 10%)
            "far": [],           # 差距较大的指标 (差距 >= 10%)
            "side_effects": [],  # 副作用超标的指标
            "all_achieved": False,
            "any_far": False
        }

        # 评估评分指标（使用置信区间下限进行保守评估）
        for metric, target in self.targets.score_targets.items():
            if metric not in metrics:
                continue

            current = metrics.get(metric, 0)
            gap = target - current
            gap_pct = (gap / target * 100) if target > 0 else 0

            metric_result = {
                "metric": metric,
                "target": target,
                "current": current,
                "gap": gap,
                "gap_pct": gap_pct
            }

            # 添加置信区间信息
            ci_low = None
            ci_high = None
            if ci_data and metric in ci_data:
                ci_low, ci_high = ci_data[metric]
                metric_result["ci"] = ci_data[metric]
                metric_result["ci_low"] = ci_low
                metric_result["ci_high"] = ci_high

            # 使用置信区间下限进行保守评估
            # 如果有CI数据，用ci_low来判断是否达标；否则用current
            effective_value = ci_low if ci_low is not None else current
            effective_gap = target - effective_value
            effective_gap_pct = (effective_gap / target * 100) if target > 0 else 0

            metric_result["effective_value"] = effective_value
            metric_result["effective_gap"] = effective_gap
            metric_result["effective_gap_pct"] = effective_gap_pct

            if effective_value >= target:
                result["achieved"].append(metric_result)
            elif effective_gap_pct < 10:
                result["close"].append(metric_result)
            else:
                result["far"].append(metric_result)

        # 评估副作用指标
        for metric, limit in self.targets.side_effect_limits.items():
            if metric not in metrics:
                continue

            current = metrics.get(metric, 0)
            excess = current - limit
            excess_pct = (excess / limit * 100) if limit > 0 else 0

            if current > limit:
                result["side_effects"].append({
                    "metric": metric,
                    "limit": limit,
                    "current": current,
                    "excess": excess,
                    "excess_pct": excess_pct
                })

        result["all_achieved"] = (
            len(result["far"]) == 0 and
            len(result["side_effects"]) == 0
        )
        result["any_far"] = len(result["far"]) > 0

        return result

    def is_achieved(self, evaluation: Dict) -> bool:
        """判断是否所有指标都已达成"""
        return evaluation.get("all_achieved", False)

    def get_priority_gaps(self, evaluation: Dict) -> List[Dict]:
        """获取需要优先解决的差距（按有效差距大小排序）

        使用 effective_gap 进行排序，这是基于置信区间下限的保守估计。
        对于没有CI数据的指标，effective_gap等于gap。
        """
        gaps = []
        for item in evaluation.get("close", []):
            gaps.append({**item, "priority": "medium"})
        for item in evaluation.get("far", []):
            gaps.append({**item, "priority": "high"})
        # 按 effective_gap 绝对值排序（优先处理不确定性大的指标）
        gaps.sort(key=lambda x: abs(x.get("effective_gap", x["gap"])), reverse=True)
        return gaps


class ConvergenceChecker:
    """收敛判断器

    判断迭代是否已收敛（配置调整幅度很小）。
    """

    def __init__(
        self,
        min_change_threshold: float = 0.05,  # 最小变化阈值（比例）
        consecutive_checks: int = 2           # 连续多少次收敛则判定
    ):
        self.min_change_threshold = min_change_threshold
        self.consecutive_checks = consecutive_checks
        self.consecutive_count = 0
        self.previous_config = None

    def check(self, current_config: Dict, previous_config: Dict = None) -> bool:
        """检查是否收敛

        Args:
            current_config: 当前配置
            previous_config: 上一轮配置

        Returns:
            是否收敛
        """
        if previous_config is None:
            self.previous_config = current_config.copy()
            return False

        # 计算配置变化
        total_change = 0
        change_count = 0

        for key in current_config:
            if key in previous_config:
                curr_val = current_config[key]
                prev_val = previous_config[key]

                if isinstance(curr_val, (int, float)) and isinstance(prev_val, (int, float)):
                    if prev_val != 0:
                        change = abs(curr_val - prev_val) / abs(prev_val)
                        total_change += change
                        change_count += 1

        if change_count == 0:
            avg_change = 0
        else:
            avg_change = total_change / change_count

        # 判断是否收敛
        is_converged = avg_change < self.min_change_threshold

        if is_converged:
            self.consecutive_count += 1
        else:
            self.consecutive_count = 0

        self.previous_config = current_config.copy()

        return self.consecutive_count >= self.consecutive_checks

    def reset(self):
        """重置收敛计数器"""
        self.consecutive_count = 0
        self.previous_config = None


class SingleConfigWorkflow:
    """目标驱动迭代优化工作流

    特点：
    - 不使用 A/B 对比
    - 基于目标指标进行迭代优化
    - 收敛后自动停止

    工作流程：
    1. 使用当前配置运行测试
    2. 计算指标，与目标对比
    3. 评估差距
    4. 生成配置调整建议
    5. 判断是否达标/收敛/继续
    """

    # 可调整的参数及其范围
    PARAMETER_RANGES = {
        "TOP_K_RETRIEVAL": {"min": 5, "max": 50, "step": 5, "default": 20},
        "COARSE_TOP_K": {"min": 20, "max": 200, "step": 10, "default": 100},
        "FINE_TOP_K": {"min": 3, "max": 20, "step": 2, "default": 10},
        "MIN_RELEVANCE_SCORE": {"min": 0.1, "max": 0.9, "step": 0.1, "default": 0.5},
        "RRF_K": {"min": 20, "max": 100, "step": 10, "default": 60},
        "NUM_QUERY_VARIANTS": {"min": 1, "max": 5, "step": 1, "default": 2},
    }

    def __init__(
        self,
        test_engine: AutoTestEngine = None,
        targets: TargetMetrics = None,
        max_iterations: int = 10,
        convergence_checker: ConvergenceChecker = None
    ):
        """初始化工作流

        Args:
            test_engine: 测试引擎
            targets: 目标指标配置
            max_iterations: 最大迭代次数
            convergence_checker: 收敛判断器
        """
        self.test_engine = test_engine or AutoTestEngine()
        self.targets = targets or TargetMetrics()
        self.max_iterations = max_iterations
        self.convergence_checker = convergence_checker or ConvergenceChecker()
        self.gap_evaluator = GapEvaluator(self.targets)

        # 迭代历史
        self.iteration_history = []
        self.current_iteration = 0

    def run(
        self,
        test_dataset: Dict,
        initial_config: Dict,
        test_documents: List[str] = None,
        repetitions: int = None,
        progress_callback: Callable = None
    ) -> Dict:
        """运行目标驱动迭代优化

        Args:
            test_dataset: 测试数据集
            initial_config: 初始配置
            test_documents: 测试文档路径列表
            repetitions: 重复测试次数
            progress_callback: 进度回调函数

        Returns:
            工作流执行结果
        """
        print("\n" + "=" * 70)
        print("目标驱动迭代优化工作流启动")
        print("=" * 70)
        print(f"最大迭代次数: {self.max_iterations}")
        print(f"目标指标: {self.targets.score_targets}")
        print(f"副作用上限: {self.targets.side_effect_limits}")

        workflow_result = {
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "mode": "single_config",
            "iterations": [],
            "final_verdict": None,
            "final_config": initial_config.copy(),
            "best_result": None,
            "target_metrics": self.targets.to_dict()
        }

        current_config = initial_config.copy()
        best_metrics = None
        best_score = float('-inf')
        self.convergence_checker.reset()

        for iteration in range(1, self.max_iterations + 1):
            self.current_iteration = iteration
            print(f"\n{'=' * 70}")
            print(f"迭代 {iteration}/{self.max_iterations}")
            print(f"{'=' * 70}")
            print(f"当前配置: {current_config}")

            # 1. 运行测试
            test_result = self._run_single_test(
                current_config, test_dataset, test_documents, repetitions
            )

            # 2. 计算指标
            metrics, stats_info = self._compute_metrics(test_result)

            # 构建置信区间数据
            ci_data = {}
            for key, info in stats_info.items():
                if "ci_low" in info:
                    ci_data[key] = (info["ci_low"], info["ci_high"])

            print(f"\n当前指标:")
            for metric, value in metrics.items():
                target = self.targets.get_target(metric)
                if target and metric in stats_info:
                    info = stats_info[metric]
                    ci_low = info.get("ci_low", value)
                    ci_high = info.get("ci_high", value)
                    n = info.get("n", 0)

                    # 使用置信区间下限判断是否达标（更保守可靠）
                    ci_lower达标 = ci_low >= target
                    status = "✓" if ci_lower达标 else "✗"

                    print(f"  {metric}: {value:.2f} (目标: {target:.2f}) {status}")
                    print(f"    [95% CI: ({ci_low:.2f}, {ci_high:.2f}), n={n}, std={info.get('std', 0):.2f}]")
                elif target:
                    status = "✓" if value >= target else "✗"
                    print(f"  {metric}: {value:.2f} (目标: {target:.2f}) {status}")

            # 3. 评估差距
            gap_eval = self.gap_evaluator.evaluate(metrics, ci_data)

            if self.gap_evaluator.is_achieved(gap_eval):
                print(f"\n✓ 所有指标已达到目标!")
                workflow_result["final_verdict"] = "ACHIEVED"
                workflow_result["termination_reason"] = "targets_achieved"
                break

            # 4. 检查副作用
            if gap_eval.get("side_effects"):
                print(f"\n⚠ 副作用超标:")
                for se in gap_eval["side_effects"]:
                    print(f"  {se['metric']}: {se['current']:.2f} (上限: {se['limit']:.2f})")

            # 5. 收敛检查
            is_converged = self.convergence_checker.check(current_config)
            if is_converged:
                print(f"\n✓ 配置已收敛，停止迭代")
                workflow_result["final_verdict"] = "CONVERGED"
                workflow_result["termination_reason"] = "converged"
                break

            # 6. 生成配置调整建议
            if gap_eval["far"] or gap_eval["close"]:
                adjustment = self._suggest_adjustment(current_config, gap_eval, metrics)
                if adjustment:
                    print(f"\n配置调整建议: {adjustment}")
                    current_config = adjustment
                else:
                    print(f"\n无法生成进一步调整建议")
                    workflow_result["final_verdict"] = "NO_ADJUSTMENT"
                    workflow_result["termination_reason"] = "no_adjustment"
                    break

            # 记录最佳结果
            total_score = metrics.get("total_score", 0)
            if total_score > best_score:
                best_score = total_score
                best_metrics = metrics.copy()

            # 记录迭代结果（包含完整统计信息）
            iteration_record = {
                "iteration": iteration,
                "config": current_config.copy(),
                "metrics": metrics,
                "stats_info": stats_info,  # 包含CI等统计信息
                "gap_evaluation": {
                    "achieved": [g["metric"] for g in gap_eval["achieved"]],
                    "close": [g["metric"] for g in gap_eval["close"]],
                    "far": [g["metric"] for g in gap_eval["far"]],
                    "side_effects": [s["metric"] for s in gap_eval["side_effects"]]
                }
            }
            workflow_result["iterations"].append(iteration_record)

        # 如果达到最大迭代次数
        if workflow_result["final_verdict"] is None:
            workflow_result["final_verdict"] = "MAX_ITERATIONS"
            workflow_result["termination_reason"] = "max_iterations"

        workflow_result["best_metrics"] = best_metrics
        workflow_result["completed_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        workflow_result["total_iterations"] = len(workflow_result["iterations"])
        workflow_result["final_config"] = current_config

        self.iteration_history.append(workflow_result)

        print(f"\n{'=' * 70}")
        print("目标驱动迭代优化完成")
        print(f"{'=' * 70}")
        print(f"总迭代次数: {workflow_result['total_iterations']}")
        print(f"最终结论: {workflow_result['final_verdict']}")
        print(f"终止原因: {workflow_result.get('termination_reason', 'N/A')}")
        print(f"最终配置: {current_config}")

        return workflow_result

    def _run_single_test(
        self,
        config: Dict,
        test_dataset: Dict,
        test_documents: List[str],
        repetitions: int
    ) -> Dict:
        """运行单配置测试"""
        from config import rag_config as rag_config_module

        # 保存原始配置
        original_values = {}
        for key, value in config.items():
            if hasattr(rag_config_module, key):
                original_values[key] = getattr(rag_config_module, key)
                setattr(rag_config_module, key, value)

        try:
            result = self.test_engine.run_full_test(test_dataset)
            return result
        finally:
            # 恢复原始配置
            for key, value in original_values.items():
                setattr(rag_config_module, key, value)

    def _compute_metrics(self, test_result: Dict) -> Dict:
        """从测试结果计算指标（包含置信区间等统计信息）"""
        summary = test_result.get("summary", {})
        scores = test_result.get("scores", {}).get("scores", [])

        metrics = {}
        stats_info = {}

        if scores:
            for key in ["total_score", "relevance", "efficiency", "answer_quality", "retrieval_quality"]:
                values = [s.get(key, 0) for s in scores if s.get(key, 0) > 0]
                if values:
                    # 计算平均值
                    mean = sum(values) / len(values)
                    metrics[key] = mean

                    # 计算统计信息
                    if len(values) >= 2:
                        mean_val, ci_low, ci_high = compute_mean_with_ci(values)
                        std_val = np.std(values, ddof=1) if len(values) > 1 else 0
                        se_val = stats.sem(values)

                        stats_info[key] = {
                            "mean": round(mean_val, 4),
                            "std": round(std_val, 4),
                            "se": round(se_val, 4),
                            "ci_low": round(ci_low, 4),
                            "ci_high": round(ci_high, 4),
                            "n": len(values),
                            "min": round(min(values), 4),
                            "max": round(max(values), 4)
                        }
                    else:
                        stats_info[key] = {
                            "mean": round(mean, 4),
                            "n": len(values)
                        }

        # 副作用指标
        for key in ["supplement_triggered_rate", "total_tokens_estimated", "duplicate_doc_ratio",
                     "supplement_triggered_count", "avg_tokens_per_question"]:
            if key in summary:
                metrics[key] = summary[key]

        return metrics, stats_info

    def _compute_ci_data(self, test_result: Dict) -> Dict:
        """计算置信区间数据（保持兼容性）"""
        metrics, stats_info = self._compute_metrics(test_result)

        ci_data = {}
        for key, info in stats_info.items():
            if "ci_low" in info:
                ci_data[key] = (info["ci_low"], info["ci_high"])

        return ci_data

    def _suggest_adjustment(
        self,
        current_config: Dict,
        gap_eval: Dict,
        metrics: Dict
    ) -> Optional[Dict]:
        """基于差距生成配置调整建议

        Returns:
            调整后的配置，如果无法调整则返回 None
        """
        new_config = current_config.copy()
        priority_gaps = self.gap_evaluator.get_priority_gaps(gap_eval)

        if not priority_gaps:
            return None

        adjusted = False

        for gap_item in priority_gaps[:2]:  # 每次最多调整2个参数
            metric = gap_item["metric"]
            target = gap_item["target"]
            current = gap_item["current"]
            gap = gap_item["gap"]

            # 根据指标类型选择要调整的参数
            param = self._get_related_param(metric, gap_item["priority"])
            if not param:
                continue

            if param not in new_config:
                continue

            current_val = new_config[param]
            param_range = self.PARAMETER_RANGES.get(param, {})
            min_val = param_range.get("min", 1)
            max_val = param_range.get("max", 100)
            step = param_range.get("step", 1)

            # 根据差距方向决定调整方向
            if gap > 0:  # 需要增加
                new_val = current_val + step
            else:  # 需要减少
                new_val = current_val - step

            # 限制范围
            new_val = max(min_val, min(max_val, new_val))

            if new_val != current_val:
                new_config[param] = new_val
                adjusted = True
                print(f"  建议调整: {param}: {current_val} -> {new_val} (目标: {metric}={target})")

        return new_config if adjusted else None

    def _get_related_param(self, metric: str, priority: str) -> Optional[str]:
        """获取指标相关的可调整参数"""
        # 映射关系：指标 -> 可能相关的参数
        param_mapping = {
            "relevance": ["TOP_K_RETRIEVAL", "COARSE_TOP_K", "MIN_RELEVANCE_SCORE"],
            "total_score": ["TOP_K_RETRIEVAL", "RRF_K", "NUM_QUERY_VARIANTS"],
            "answer_quality": ["NUM_QUERY_VARIANTS", "RRF_K"],
            "efficiency": ["COARSE_TOP_K", "FINE_TOP_K", "TOP_K_RETRIEVAL"],
            "retrieval_quality": ["TOP_K_RETRIEVAL", "COARSE_TOP_K", "MIN_RELEVANCE_SCORE"],
        }

        params = param_mapping.get(metric, [])
        if not params:
            return None

        # 根据优先级选择
        if priority == "high":
            return params[0]  # 选择第一个参数
        else:
            return params[-1] if len(params) > 1 else params[0]

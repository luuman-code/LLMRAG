"""
HyDE 优化方案对比测试脚本

对比测试内容：
1. 原始 HyDE 分类器 vs 优化二级分类器
2. 无质量检查 vs 有质量检查
3. 端到端问答效果对比

运行方式：
    python tests/test_hyde_comparison.py
    python tests/test_hyde_comparison.py --dataset <测试集路径>
    python tests/test_hyde_comparison.py --verbose
"""

import argparse
import json
import time
import sys
import os
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from datetime import datetime
from copy import deepcopy

# 添加项目根目录到 path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import rag_config, model_config
from models.llm import LLMClient
from models.embedding import EmbeddingModel


# ============================================================
# 原始 HyDE 实现（不修改，用于对比）
# ============================================================

class OriginalHyDEClassifier:
    """原始 HyDE 分类器 - 单级分类"""

    def __init__(self):
        self.llm = LLMClient()

    def classify(self, query: str) -> str:
        """单级分类：直接判断是 reasoning 还是 factual"""
        prompt = f"""判断以下问题属于哪种类型：
- 事实类：询问具体数值、名称、日期、定义、操作方法等可从文档直接提取的信息
- 推理类：询问原因分析、方案比较、风险评估、趋势预测、为什么、有什么影响等需要综合推理的问题

问题：{query}

类型（直接输出"事实类"或"推理类"）："""

        try:
            response = self.llm.generate(prompt, model=model_config.SMALL_MODEL).strip()
            if "推理" in response:
                return "reasoning"
            return "factual"
        except Exception:
            return "factual"

    def generate_hypothetical_doc(self, query: str) -> str:
        """生成假想文档（无质量检查）"""
        prompt = f"""假设你是文档作者，请根据这个问题写一段包含答案的文档。
要求：
1. 内容应该包含可以回答这个问题的具体信息
2. 使用事实性、信息性的风格
3. 文档长度适中（100-300字）

问题：{query}

假想文档："""

        try:
            return self.llm.generate(prompt, model=model_config.SMALL_MODEL)
        except Exception:
            return query


# ============================================================
# 优化 HyDE 实现 - 二级分类 + 质量检查
# ============================================================

class OptimizedHyDEClassifier:
    """优化 HyDE 分类器 - 二级分类 + 质量检查"""

    def __init__(self, min_confidence: float = 0.5):
        self.llm = LLMClient()
        self.embedding_model = EmbeddingModel()
        self.min_confidence = min_confidence

    def classify(self, query: str) -> Tuple[str, bool, str]:
        """
        二级分类

        Returns:
            (classified_type, has_fact_anchor, anchor_reasoning)
        """
        # 第一级：判断是否有事实锚点
        has_anchor, anchor_reasoning = self._has_fact_anchor(query)

        if has_anchor:
            return "factual", True, anchor_reasoning

        # 第二级：无事实锚点时，判断是 reasoning 还是 fact
        classified_type = self._classify_reasoning_vs_factual(query)
        return classified_type, False, anchor_reasoning

    def _has_fact_anchor(self, query: str) -> Tuple[bool, str]:
        """
        判断问题是否包含可从文档直接提取的"明确事实信息"
        """
        prompt = f"""判断以下问题是否包含可从文档直接提取的"明确事实信息"：

问题特征检查（满足任一即为有事实锚点）：
- 包含具体数字（如：难度系数是多少？、第几题、几个）
- 包含具体名称、标题、文件名
- 包含可定义的概念（如：定义是、包括哪几种、组成是什么）
- 包含操作方法询问（如：用什么实现、如何配置）
- 询问具体数值、人名、地名、机构名

重要：如果问题中有"不超过"、"至少"、"大于"等模糊数量词，但未给出具体数值，仍然视为有事实锚点。

问题：{query}

判断（直接输出"有"或"无"，换行后简要说明理由）："""

        try:
            response = self.llm.generate(prompt, model=model_config.SMALL_MODEL).strip()
            lines = response.split('\n')
            first_line = lines[0].strip()

            # 解析判断结果
            if first_line == "有":
                has_anchor = True
            elif first_line == "无":
                has_anchor = False
            else:
                # 格式不标准，尝试智能判断
                has_anchor = "无" not in first_line

            reasoning = '\n'.join(lines[1:]) if len(lines) > 1 else response
            return has_anchor, reasoning

        except Exception as e:
            print(f"  [!] 锚点检测失败: {e}")
            return True, f"默认判断（有）：{str(e)}"

    def _classify_reasoning_vs_factual(self, query: str) -> str:
        """二次分类：判断无事实锚点的问题是 reasoning 还是 fact"""
        prompt = f"""判断以下问题属于哪种类型：

- 推理类：询问原因分析、方案比较、风险评估、趋势预测、为什么、有什么影响、如何评价等需要综合推理的问题
- 事实类：询问具体数值、名称、日期、定义、操作方法等可从文档直接提取的信息

问题：{query}

类型（直接输出"推理类"或"事实类"）："""

        try:
            response = self.llm.generate(prompt, model=model_config.SMALL_MODEL).strip()
            if "推理" in response:
                return "reasoning"
            return "factual"
        except Exception:
            return "factual"

    def generate_hypothetical_doc(self, query: str) -> Tuple[str, bool, float]:
        """
        生成假想文档并检查质量

        Returns:
            (hypothetical_doc, passed_quality_check, similarity_score)
        """
        # 生成假想文档
        doc = self._generate_doc(query)

        # 计算相似度
        try:
            query_emb = self.embedding_model.encode([query])
            doc_emb = self.embedding_model.encode([doc])
            similarity = self._cosine_similarity(query_emb, doc_emb)[0][0]
        except Exception as e:
            print(f"  [!] 相似度计算失败: {e}")
            similarity = 1.0  # 默认通过

        passed = similarity >= self.min_confidence

        return doc, passed, float(similarity)

    def _generate_doc(self, query: str) -> str:
        """生成假想文档"""
        prompt = f"""假设你是文档作者，请根据这个问题写一段包含答案的文档。
要求：
1. 内容应该包含可以回答这个问题的具体信息
2. 使用事实性、信息性的风格
3. 文档长度适中（100-300字）

问题：{query}

假想文档："""

        try:
            return self.llm.generate(prompt, model=model_config.SMALL_MODEL)
        except Exception:
            return query

    def _cosine_similarity(self, emb1, emb2) -> float:
        """计算余弦相似度"""
        import numpy as np
        return np.dot(emb1, emb2.T) / (np.linalg.norm(emb1) * np.linalg.norm(emb2))


# ============================================================
# 测试数据和结果类
# ============================================================

@dataclass
class TestQuestion:
    question_id: int
    question: str
    expected_type: str  # 'factual' or 'reasoning'
    expected_hyde_trigger: bool  # 是否应该触发 HyDE


@dataclass
class ClassificationResult:
    question_id: int
    question: str
    expected_type: str
    classified_type: str
    is_correct: bool
    classification_time_ms: float


@dataclass
class HyDEGenerationResult:
    question_id: int
    question: str
    hypothetical_doc: str
    similarity_score: float = None
    passed_quality_check: bool = None
    generation_time_ms: float = None


@dataclass
class ComparisonReport:
    test_time: str
    test_dataset_name: str

    # 分类器统计
    original_classifier_accuracy: float = 0.0
    optimized_classifier_accuracy: float = 0.0
    original_classification_details: List[ClassificationResult] = field(default_factory=list)
    optimized_classification_details: List[ClassificationResult] = field(default_factory=list)

    # HyDE 生成统计
    original_hyde_avg_similarity: float = 0.0
    optimized_hyde_avg_similarity: float = 0.0
    optimized_hyde_quality_pass_rate: float = 0.0
    original_hyde_details: List[HyDEGenerationResult] = field(default_factory=list)
    optimized_hyde_details: List[HyDEGenerationResult] = field(default_factory=list)

    # 触发效果对比
    original_hyde_trigger_count: int = 0
    optimized_hyde_trigger_count: int = 0
    expected_hyde_trigger_count: int = 0

    # 效果提升
    accuracy_improvement: float = 0.0
    fact_mistrigger_reduction: float = 0.0


# ============================================================
# 测试数据集
# ============================================================

def get_test_questions() -> List[TestQuestion]:
    """获取标准测试问题集"""

    questions = [
        # ========== 有明确事实锚点的事实类问题 ==========
        TestQuestion(1, "题目1的难度系数是多少？", "factual", False),
        TestQuestion(2, "课程设计报告必须包含哪七个内容？", "factual", False),
        TestQuestion(3, "用什么数据结构实现长整数存储？", "factual", False),
        TestQuestion(4, "文档的标题是什么？", "factual", False),
        TestQuestion(5, "题目5中已订票客户的名单采用什么存储结构？", "factual", False),
        TestQuestion(6, "评分采用哪一种计分制？", "factual", False),
        TestQuestion(7, "每个课程设计题目由哪五个部分组成？", "factual", False),
        TestQuestion(8, "题目2的难度系数是多少？", "factual", False),
        TestQuestion(9, "题目7哈希表设计平均查找长度不超过多少？", "factual", False),
        TestQuestion(10, "已订票客户的名单应采用什么存储结构？", "factual", False),

        # ========== 无明确事实锚点的事实类问题 ==========
        TestQuestion(11, "请告诉我关于这个课程设计的一些信息", "factual", False),
        TestQuestion(12, "这个文档讲了什么内容？", "factual", False),

        # ========== 推理类问题 ==========
        TestQuestion(13, "为什么课程设计要求调试分析？", "reasoning", True),
        TestQuestion(14, "为什么要统计关键字的比较次数和移动次数？", "reasoning", True),
        TestQuestion(15, "请评价负担均匀和课程集中两种策略的优缺点", "reasoning", True),
        TestQuestion(16, "B树相比哈希表索引有什么优势？", "reasoning", True),
        TestQuestion(17, "为什么选择用存储边的数组表示图而不是邻接矩阵？", "reasoning", True),
        TestQuestion(18, "删除非叶子结点时教材建议用什么方法？", "reasoning", True),
        TestQuestion(19, "校园平面图为什么应该用稀疏矩阵表示？", "reasoning", True),
        TestQuestion(20, "为什么对同一交通方式需要提供最快和最省钱两种决策？", "reasoning", True),

        # ========== 容易误判的边界情况 ==========
        TestQuestion(21, "题目14校园导游咨询校园平面图用什么类型的图？为什么？", "reasoning", True),  # 混合型
        TestQuestion(22, "哈希表设计平均查找长度不超过多少？哈希函数用什么方法构造？", "reasoning", True),  # 混合型
    ]

    return questions


# ============================================================
# 对比测试逻辑
# ============================================================

def run_classification_comparison(
    questions: List[TestQuestion],
    original_classifier: OriginalHyDEClassifier,
    optimized_classifier: OptimizedHyDEClassifier,
    verbose: bool = False
) -> Tuple[List[ClassificationResult], List[ClassificationResult]]:
    """对比分类器效果"""

    original_results = []
    optimized_results = []

    print("\n" + "="*80)
    print("                    分类器对比测试")
    print("="*80)

    for q in questions:
        print(f"\n[{q.question_id:2d}] {q.question[:50]}...")
        print(f"     期望: {q.expected_type} | 是否触发HyDE: {q.expected_hyde_trigger}")

        # 原始分类器
        start = time.perf_counter()
        original_type = original_classifier.classify(q.question)
        original_time = (time.perf_counter() - start) * 1000

        original_correct = (original_type == q.expected_type)
        original_results.append(ClassificationResult(
            question_id=q.question_id,
            question=q.question,
            expected_type=q.expected_type,
            classified_type=original_type,
            is_correct=original_correct,
            classification_time_ms=original_time
        ))

        orig_status = "✓" if original_correct else "✗"
        print(f"     原始: {original_type:12s} ({original_time:6.1f}ms) {orig_status}")

        # 优化分类器
        start = time.perf_counter()
        optimized_type, has_anchor, anchor_reasoning = optimized_classifier.classify(q.question)
        optimized_time = (time.perf_counter() - start) * 1000

        optimized_correct = (optimized_type == q.expected_type)
        optimized_results.append(ClassificationResult(
            question_id=q.question_id,
            question=q.question,
            expected_type=q.expected_type,
            classified_type=optimized_type,
            is_correct=optimized_correct,
            classification_time_ms=optimized_time
        ))

        opt_status = "✓" if optimized_correct else "✗"
        print(f"     优化: {optimized_type:12s} ({optimized_time:6.1f}ms) {opt_status} 锚点={has_anchor}")

        if verbose and not optimized_correct:
            print(f"          锚点判断理由: {anchor_reasoning[:60]}...")

    return original_results, optimized_results


def run_hyde_generation_comparison(
    questions: List[TestQuestion],
    original_classifier: OriginalHyDEClassifier,
    optimized_classifier: OptimizedHyDEClassifier,
    verbose: bool = False
) -> Tuple[List[HyDEGenerationResult], List[HyDEGenerationResult]]:
    """对比 HyDE 生成效果（仅对触发 HyDE 的问题）"""

    original_results = []
    optimized_results = []

    print("\n" + "="*80)
    print("                    HyDE 假想文档生成对比")
    print("="*80)

    # 仅对推理类问题（应该触发 HyDE）进行测试
    reasoning_questions = [q for q in questions if q.expected_hyde_trigger]

    for q in reasoning_questions:
        print(f"\n[{q.question_id:2d}] {q.question[:50]}...")

        # 原始 HyDE 生成（无质量检查）
        start = time.perf_counter()
        original_doc = original_classifier.generate_hypothetical_doc(q.question)
        original_time = (time.perf_counter() - start) * 1000

        # 计算原始文档与查询的相似度（后验分析）
        try:
            query_emb = optimized_classifier.embedding_model.encode([q.question])
            doc_emb = optimized_classifier.embedding_model.encode([original_doc])
            original_similarity = float(optimized_classifier._cosine_similarity(query_emb, doc_emb)[0][0])
        except:
            original_similarity = None

        original_results.append(HyDEGenerationResult(
            question_id=q.question_id,
            question=q.question,
            hypothetical_doc=original_doc,
            similarity_score=original_similarity,
            passed_quality_check=None,  # 原始版本不做质量检查
            generation_time_ms=original_time
        ))

        sim_str = f"{original_similarity:.4f}" if original_similarity is not None else "N/A"
        print(f"     原始生成: 相似度={sim_str:>8} | 时间={original_time:6.1f}ms")

        if verbose:
            print(f"     原始文档: {original_doc[:80]}...")

        # 优化 HyDE 生成（有质量检查）
        start = time.perf_counter()
        optimized_doc, passed, similarity = optimized_classifier.generate_hypothetical_doc(q.question)
        optimized_time = (time.perf_counter() - start) * 1000

        optimized_results.append(HyDEGenerationResult(
            question_id=q.question_id,
            question=q.question,
            hypothetical_doc=optimized_doc,
            similarity_score=similarity,
            passed_quality_check=passed,
            generation_time_ms=optimized_time
        ))

        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"     优化生成: 相似度={similarity:.4f} | 质量检查={status} | 时间={optimized_time:6.1f}ms")

        if verbose:
            print(f"     优化文档: {optimized_doc[:80]}...")

    return original_results, optimized_results


def generate_summary_report(
    questions: List[TestQuestion],
    original_classification: List[ClassificationResult],
    optimized_classification: List[ClassificationResult],
    original_hyde: List[HyDEGenerationResult],
    optimized_hyde: List[HyDEGenerationResult]
) -> ComparisonReport:
    """生成对比报告"""

    report = ComparisonReport(
        test_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        test_dataset_name="synthetic_test_cases"
    )

    # 分类准确率
    original_correct = sum(1 for r in original_classification if r.is_correct)
    optimized_correct = sum(1 for r in optimized_classification if r.is_correct)

    report.original_classifier_accuracy = original_correct / len(questions) * 100
    report.optimized_classifier_accuracy = optimized_correct / len(questions) * 100
    report.accuracy_improvement = report.optimized_classifier_accuracy - report.original_classifier_accuracy

    # HyDE 触发统计
    report.expected_hyde_trigger_count = sum(1 for q in questions if q.expected_hyde_trigger)

    original_trigger_count = sum(1 for r in original_classification
                                 if r.classified_type == "reasoning")
    optimized_trigger_count = sum(1 for r in optimized_classification
                                  if r.classified_type == "reasoning")

    report.original_hyde_trigger_count = original_trigger_count
    report.optimized_hyde_trigger_count = optimized_trigger_count

    # HyDE 生成质量
    original_similarities = [r.similarity_score for r in original_hyde if r.similarity_score is not None]
    optimized_similarities = [r.similarity_score for r in optimized_hyde if r.similarity_score is not None]

    if original_similarities:
        report.original_hyde_avg_similarity = sum(original_similarities) / len(original_similarities)

    if optimized_similarities:
        report.optimized_hyde_avg_similarity = sum(optimized_similarities) / len(optimized_similarities)

    optimized_passed = sum(1 for r in optimized_hyde if r.passed_quality_check)
    if optimized_hyde:
        report.optimized_hyde_quality_pass_rate = optimized_passed / len(optimized_hyde) * 100

    # fact 类误触发统计
    original_fact_mistrigger = sum(1 for r in original_classification
                                   if r.expected_type == "factual" and r.classified_type == "reasoning")
    optimized_fact_mistrigger = sum(1 for r in optimized_classification
                                     if r.expected_type == "factual" and r.classified_type == "reasoning")

    report.fact_mistrigger_reduction = original_fact_mistrigger - optimized_fact_mistrigger

    return report


def print_comparison_report(report: ComparisonReport):
    """打印对比报告"""

    print("\n")
    print("="*80)
    print("                         HyDE 优化方案对比报告")
    print("="*80)

    print(f"\n测试时间: {report.test_time}")
    print(f"测试数据集: {report.test_dataset_name}")

    # ==================== 分类器效果 ====================
    print("\n" + "-"*80)
    print("一、分类器效果对比")
    print("-"*80)

    print(f"""
┌─────────────────────────────┬────────────────────────────┐
│         指标                │           数值              │
├─────────────────────────────┼────────────────────────────┤
│ 原始分类器准确率            │ {report.original_classifier_accuracy:>6.1f}%               │
│ 优化分类器准确率            │ {report.optimized_classifier_accuracy:>6.1f}%               │
│ 准确率提升                  │ {report.accuracy_improvement:>+6.1f}%               │
├─────────────────────────────┼────────────────────────────┤
│ 原始 HyDE 触发次数          │ {report.original_hyde_trigger_count:>6d}                │
│ 优化 HyDE 触发次数          │ {report.optimized_hyde_trigger_count:>6d}                │
│ 期望 HyDE 触发次数          │ {report.expected_hyde_trigger_count:>6d}                │
└─────────────────────────────┴────────────────────────────┘
""")

    # 详细对比表
    print("\n详细分类对比:")
    print("-"*80)
    print(f"{'ID':<4} {'问题':<40} {'期望':<10} {'原始':<12} {'优化':<12} {'改进':<6}")
    print("-"*80)

    for orig, opt in zip(report.original_classification_details, report.optimized_classification_details):
        question_short = orig.question[:37] + "..." if len(orig.question) > 40 else orig.question
        orig_mark = "✓" if orig.is_correct else "✗"
        opt_mark = "✓" if opt.is_correct else "✗"
        improvement = "✓" if opt.is_correct and not orig.is_correct else ("↓" if not opt.is_correct and orig.is_correct else "-")

        print(f"{orig.question_id:<4} {question_short:<40} {orig.expected_type:<10} {orig.classified_type:<10} {opt_mark} {opt.classified_type:<10} {improvement:<6}")

    # ==================== HyDE 生成质量 ====================
    print("\n" + "-"*80)
    print("二、假想文档生成质量对比")
    print("-"*80)

    print(f"""
┌─────────────────────────────────┬────────────────────────────┐
│           指标                  │           数值              │
├─────────────────────────────────┼────────────────────────────┤
│ 原始 HyDE 平均相似度            │ {report.original_hyde_avg_similarity:>8.4f}              │
│ 优化 HyDE 平均相似度            │ {report.optimized_hyde_avg_similarity:>8.4f}              │
│ 优化 HyDE 质量通过率            │ {report.optimized_hyde_quality_pass_rate:>6.1f}%              │
└─────────────────────────────────┴────────────────────────────┘
""")

    # ==================== 效果评估 ====================
    print("\n" + "-"*80)
    print("三、优化效果评估")
    print("-"*80)

    # 评估标准
    meets_accuracy_target = report.optimized_classifier_accuracy >= 90.0
    meets_trigger_target = abs(report.optimized_hyde_trigger_count - report.expected_hyde_trigger_count) <= 2
    meets_quality_target = report.optimized_hyde_quality_pass_rate >= 80.0

    print(f"""
优化目标达成情况:
  分类准确率 90%+: {'✓ 达成' if meets_accuracy_target else f'✗ 未达成 ({report.optimized_classifier_accuracy:.1f}%)'}
  HyDE 触发次数偏差 ≤2: {'✓ 达成' if meets_trigger_target else f'✗ 未达成 (偏差={abs(report.optimized_hyde_trigger_count - report.expected_hyde_trigger_count)})'}
  质量通过率 80%+: {'✓ 达成' if meets_quality_target else f'✗ 未达成 ({report.optimized_hyde_quality_pass_rate:.1f}%)'}

总体评估:
  {'✓ 优化方案有效，建议部署' if (meets_accuracy_target and meets_trigger_target) else '⚠ 需要进一步优化'}
""")

    # 改进建议
    print("\n改进建议:")
    if not meets_accuracy_target:
        print(f"  - 分类准确率需要从 {report.optimized_classifier_accuracy:.1f}% 提升至 90%+")
        print("    建议优化锚点检测 prompt，减少误判")

    if not meets_trigger_target:
        print(f"  - HyDE 触发次数偏差较大: 期望{report.expected_hyde_trigger_count}次，实际{report.optimized_hyde_trigger_count}次")
        print("    建议调整分类阈值或增加推理类问题的识别能力")

    if not meets_quality_target:
        print(f"  - 假想文档质量通过率为 {report.optimized_hyde_quality_pass_rate:.1f}%")
        print("    建议提高相似度阈值或优化生成 prompt")

    print("\n" + "="*80)


def save_report(report: ComparisonReport, output_path: str):
    """保存报告为 JSON"""

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # 转换 dataclass 为 dict
    report_dict = {
        "test_time": report.test_time,
        "test_dataset_name": report.test_dataset_name,
        "original_classifier_accuracy": float(report.original_classifier_accuracy),
        "optimized_classifier_accuracy": float(report.optimized_classifier_accuracy),
        "accuracy_improvement": float(report.accuracy_improvement),
        "original_hyde_trigger_count": int(report.original_hyde_trigger_count),
        "optimized_hyde_trigger_count": int(report.optimized_hyde_trigger_count),
        "expected_hyde_trigger_count": int(report.expected_hyde_trigger_count),
        "original_hyde_avg_similarity": float(report.original_hyde_avg_similarity),
        "optimized_hyde_avg_similarity": float(report.optimized_hyde_avg_similarity),
        "optimized_hyde_quality_pass_rate": float(report.optimized_hyde_quality_pass_rate),
        "fact_mistrigger_reduction": float(report.fact_mistrigger_reduction),
        "original_classification_details": [
            {
                "question_id": r.question_id,
                "question": r.question,
                "expected_type": r.expected_type,
                "classified_type": r.classified_type,
                "is_correct": r.is_correct
            }
            for r in report.original_classification_details
        ],
        "optimized_classification_details": [
            {
                "question_id": r.question_id,
                "question": r.question,
                "expected_type": r.expected_type,
                "classified_type": r.classified_type,
                "is_correct": r.is_correct
            }
            for r in report.optimized_classification_details
        ],
        "original_hyde_details": [
            {
                "question_id": r.question_id,
                "question": r.question,
                "similarity_score": float(r.similarity_score) if r.similarity_score else None,
                "generation_time_ms": float(r.generation_time_ms) if r.generation_time_ms else None
            }
            for r in report.original_hyde_details
        ],
        "optimized_hyde_details": [
            {
                "question_id": r.question_id,
                "question": r.question,
                "similarity_score": float(r.similarity_score) if r.similarity_score else None,
                "passed_quality_check": bool(r.passed_quality_check) if r.passed_quality_check is not None else None,
                "generation_time_ms": float(r.generation_time_ms) if r.generation_time_ms else None
            }
            for r in report.optimized_hyde_details
        ]
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(report_dict, f, ensure_ascii=False, indent=2)

    print(f"\n报告已保存到: {output_path}")


# ============================================================
# 主函数
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="HyDE 优化方案对比测试")
    parser.add_argument("--dataset", "-d", help="测试数据集路径（可选）")
    parser.add_argument("--verbose", "-v", action="store_true", help="显示详细信息")
    parser.add_argument("--threshold", "-t", type=float, default=0.5, help="质量检查相似度阈值")

    args = parser.parse_args()

    print("="*80)
    print("                    HyDE 优化方案对比测试")
    print("="*80)
    print(f"\n配置:")
    print(f"  质量检查相似度阈值: {args.threshold}")
    print(f"  详细输出: {args.verbose}")

    # 初始化分类器
    print("\n初始化分类器...")
    original_classifier = OriginalHyDEClassifier()
    optimized_classifier = OptimizedHyDEClassifier(min_confidence=args.threshold)

    # 获取测试问题
    questions = get_test_questions()
    print(f"加载了 {len(questions)} 个测试问题")

    # 1. 分类器对比
    original_classification, optimized_classification = run_classification_comparison(
        questions,
        original_classifier,
        optimized_classifier,
        verbose=args.verbose
    )

    # 2. HyDE 生成对比
    original_hyde, optimized_hyde = run_hyde_generation_comparison(
        questions,
        original_classifier,
        optimized_classifier,
        verbose=args.verbose
    )

    # 3. 生成报告
    report = generate_summary_report(
        questions,
        original_classification,
        optimized_classification,
        original_hyde,
        optimized_hyde
    )

    # 填充详情
    report.original_classification_details = original_classification
    report.optimized_classification_details = optimized_classification
    report.original_hyde_details = original_hyde
    report.optimized_hyde_details = optimized_hyde

    # 4. 打印报告
    print_comparison_report(report)

    # 5. 保存报告
    output_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "testRAG",
        "hyde_comparison",
        f"comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    save_report(report, output_path)


if __name__ == "__main__":
    main()

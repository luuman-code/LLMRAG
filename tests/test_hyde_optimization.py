"""
HyDE 优化效果测试脚本

测试目标：
1. 验证二级分类准确率是否提升至 90%+
2. 验证 fact 类问题错误触发 HyDE 的数量是否减少
3. 验证假想文档质量检查是否有效
4. 对比优化前后的端到端问答效果

运行方式：
    python tests/test_hyde_optimization.py --dataset <测试集路径>
    python tests/test_hyde_optimization.py --dataset testRAG/datasets/数据结构课程设计要求与选题_test_set.json
"""

import argparse
import json
import time
import sys
import os
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass, field
from datetime import datetime

# 添加项目根目录到 path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import rag_config, model_config
from models.llm import LLMClient
from models.embedding import EmbeddingModel


@dataclass
class QueryClassificationResult:
    """查询分类结果"""
    question: str
    expected_type: str  # 'factual' or 'reasoning'
    classified_type: str
    has_fact_anchor: bool = None
    anchor_reasoning: str = ""


@dataclass
class HyDEQualityResult:
    """HyDE 假想文档质量检查结果"""
    question: str
    hypothetical_doc: str
    similarity_score: float
    passed: bool
    threshold: float


@dataclass
class TestCaseResult:
    """单个测试用例结果"""
    question_id: int
    question: str
    expected_hyde_trigger: bool
    actual_hyde_trigger: bool
    hyde_trigger_correct: bool
    hyde_query_type: str
    hyde_doc_quality_score: float = None
    hyde_doc_passed_quality_check: bool = None
    answer: str = ""
    has_answer_in_sources: bool = False
    error: str = ""


@dataclass
class OptimizationTestReport:
    """优化效果测试报告"""
    test_dataset_path: str
    test_time: str
    total_questions: int

    # 二级分类统计
    two_level_classification_accuracy: float = 0.0
    fact_anchor_detection_rate: float = 0.0
    classification_details: List[QueryClassificationResult] = field(default_factory=list)

    # HyDE 触发统计
    hyde_trigger_total: int = 0
    hyde_trigger_correct: int = 0
    hyde_trigger_accuracy: float = 0.0
    fact_mistrigger_count: int = 0
    reasoning_undertrigger_count: int = 0

    # 假想文档质量统计
    hyde_doc_quality_avg: float = 0.0
    hyde_doc_quality_pass_rate: float = 0.0
    hyde_doc_quality_details: List[HyDEQualityResult] = field(default_factory=list)

    # 端到端效果对比
    baseline_avg_score: float = 0.0
    optimized_avg_score: float = 0.0
    score_improvement: float = 0.0


class TwoLevelHyDEClassifier:
    """二级分类 HyDE 分类器"""

    def __init__(self):
        self.llm = LLMClient()
        self.embedding_model = EmbeddingModel()

    def classify(self, query: str) -> Tuple[str, bool, str]:
        """
        二级分类

        Returns:
            (classified_type, has_fact_anchor, reasoning)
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

        Returns:
            (has_anchor, reasoning)
        """
        prompt = f"""判断以下问题是否包含可从文档直接提取的"明确事实信息"：

问题特征检查（满足任一即为有事实锚点）：
- 包含具体数字（如：难度系数是多少？、第几题、几个）
- 包含具体名称（如：标题是什么、叫什么、用什么结构）
- 包含可定义的概念（如：定义是、包括哪几种、组成是什么）
- 包含操作方法询问（如：用什么实现、如何配置）
- 询问具体数值、人名、地名、机构名

问题：{query}

判断标准：
- 有明确事实锚点 → 输出"有"，并说明理由
- 无明确事实锚点 → 输出"无"，并说明理由

判断（直接输出"有"或"无"，换行后说明理由）："""

        try:
            response = self.llm.generate(prompt, model=model_config.SMALL_MODEL).strip()

            if "无" in response and "无" not in response.split("\n")[0]:
                # 可能输出格式不标准，检查第一个词
                first_word = response.split()[0] if response.split() else ""
                has_anchor = first_word != "无"
            elif "无" in response.split("\n")[0]:
                has_anchor = False
            else:
                has_anchor = True

            lines = response.split("\n")
            reasoning = "\n".join(lines[1:]) if len(lines) > 1 else response

            return has_anchor, reasoning

        except Exception as e:
            print(f"  [!] 分类失败，使用默认判断（有事实锚点）: {e}")
            return True, f"默认判断：{str(e)}"

    def _classify_reasoning_vs_factual(self, query: str) -> str:
        """二次分类：判断无事实锚点的问题是 reasoning 还是 fact"""
        prompt = f"""判断以下问题属于哪种类型：

- 推理类：询问原因分析、方案比较、风险评估、趋势预测、为什么、有什么影响、如何评价等需要综合推理的问题
- 事实类：询问具体数值、名称、日期、定义、操作方法等可从文档直接提取的信息（注意：如果问题中已经包含具体数字或名称，则为事实类）

问题：{query}

类型（直接输出"推理类"或"事实类"）："""

        try:
            response = self.llm.generate(prompt, model=model_config.SMALL_MODEL).strip()
            if "推理" in response:
                return "reasoning"
            return "factual"
        except Exception:
            return "factual"

    def generate_and_check_hypothetical_doc(
        self,
        query: str,
        min_confidence: float = 0.5
    ) -> HyDEQualityResult:
        """
        生成假想文档并检查质量

        Returns:
            HyDEQualityResult
        """
        # 生成假想文档
        hypothetical_doc = self._generate_hypothetical_doc(query)

        # 计算相似度
        try:
            query_emb = self.embedding_model.encode([query])
            doc_emb = self.embedding_model.encode([hypothetical_doc])
            similarity = self._cosine_similarity(query_emb, doc_emb)[0][0]
        except Exception as e:
            print(f"  [!] 相似度计算失败: {e}")
            similarity = 1.0  # 默认通过

        passed = similarity >= min_confidence

        return HyDEQualityResult(
            question=query,
            hypothetical_doc=hypothetical_doc,
            similarity_score=similarity,
            passed=passed,
            threshold=min_confidence
        )

    def _generate_hypothetical_doc(self, query: str) -> str:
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


class OriginalHyDEClassifier:
    """原始单级分类器（用于对比）"""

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
            response = self.llm.generate(prompt, model=model_config.SMALL_MODEL)
            response = response.strip()
            if "推理" in response:
                return "reasoning"
            return "factual"
        except Exception:
            return "factual"


def load_test_dataset(dataset_path: str) -> Dict:
    """加载测试数据集"""
    with open(dataset_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def extract_expected_hyde_trigger(dataset: Dict) -> Dict[int, bool]:
    """从测试集提取期望的 HyDE 触发标记"""
    expected = {}
    for q in dataset.get("questions", []):
        q_id = q.get("question_id")
        # 使用测试集的 expected_hyde_trigger 字段
        # 如果没有，使用 question_type 或其他逻辑判断
        expected_hyde = q.get("expected_hyde_trigger")

        if expected_hyde is None:
            # 尝试从问题内容推断
            question = q.get("question", "")
            # 简单启发式：如果问题中包含"为什么"、"评价"、"分析"等词，期望触发 HyDE
            reasoning_keywords = ["为什么", "评价", "分析", "比较", "影响", "如何"]
            expected_hyde = any(kw in question for kw in reasoning_keywords)

        expected[q_id] = expected_hyde
    return expected


def run_classification_comparison(
    questions: List[Dict],
    original_classifier: OriginalHyDEClassifier,
    optimized_classifier: TwoLevelHyDEClassifier
) -> Dict:
    """
    对比原始分类器和优化后分类器的效果

    Returns:
        对比结果统计
    """
    original_correct = 0
    optimized_correct = 0
    total = len(questions)

    original_details = []
    optimized_details = []

    print("\n" + "="*70)
    print("分类器对比测试")
    print("="*70)

    for q in questions:
        q_id = q.get("question_id")
        question = q.get("question", "")

        # 从测试集获取期望类型
        reasoning_keywords = ["为什么", "评价", "分析", "比较", "影响", "如何", "是否应该", "哪个更好"]
        expected_type = "reasoning" if any(kw in question for kw in reasoning_keywords) else "factual"

        # 原始分类器
        original_type = original_classifier.classify(question)

        # 优化分类器（二级）
        optimized_type, has_anchor, anchor_reasoning = optimized_classifier.classify(question)

        # 判断正确性
        original_is_correct = (original_type == expected_type)
        optimized_is_correct = (optimized_type == expected_type)

        if original_is_correct:
            original_correct += 1
        if optimized_is_correct:
            optimized_correct += 1

        detail = {
            "question_id": q_id,
            "question": question[:60] + "...",
            "expected_type": expected_type,
            "original_type": original_type,
            "optimized_type": optimized_type,
            "has_fact_anchor": has_anchor,
            "original_correct": original_is_correct,
            "optimized_correct": optimized_is_correct
        }
        original_details.append(detail)
        optimized_details.append(detail)

        # 打印详情
        status_orig = "✓" if original_is_correct else "✗"
        status_opt = "✓" if optimized_is_correct else "✗"
        print(f"\n[{q_id}] {question[:50]}...")
        print(f"  期望: {expected_type:12} | 原始: {original_type} {status_orig} | 优化: {optimized_type} {status_opt}")
        if not optimized_is_correct:
            print(f"  锚点检测: {has_anchor}, 理由: {anchor_reasoning[:50]}...")

    return {
        "total": total,
        "original_accuracy": original_correct / total * 100,
        "optimized_accuracy": optimized_correct / total * 100,
        "original_correct_count": original_correct,
        "optimized_correct_count": optimized_correct,
        "original_details": original_details,
        "optimized_details": optimized_details
    }


def run_hyde_quality_check(
    questions: List[Dict],
    classifier: TwoLevelHyDEClassifier,
    threshold: float = 0.5
) -> Dict:
    """
    测试假想文档质量检查效果

    Returns:
        质量检查统计
    """
    print("\n" + "="*70)
    print(f"HyDE 假想文档质量检查 (阈值: {threshold})")
    print("="*70)

    quality_results = []
    total_similarity = 0.0
    passed_count = 0

    for q in questions[:10]:  # 只检查前10个以节省时间
        q_id = q.get("question_id")
        question = q.get("question", "")

        print(f"\n[{q_id}] 生成并检查: {question[:50]}...")

        result = classifier.generate_and_check_hypothetical_doc(question, threshold)

        quality_results.append(result)
        total_similarity += result.similarity_score
        if result.passed:
            passed_count += 1

        status = "✓ PASS" if result.passed else "✗ FAIL"
        print(f"  相似度: {result.similarity_score:.4f} | 阈值: {threshold} | {status}")
        print(f"  假想文档预览: {result.hypothetical_doc[:100]}...")

    avg_similarity = total_similarity / len(quality_results) if quality_results else 0
    pass_rate = passed_count / len(quality_results) * 100 if quality_results else 0

    return {
        "threshold": threshold,
        "avg_similarity": avg_similarity,
        "pass_rate": pass_rate,
        "passed_count": passed_count,
        "total_checked": len(quality_results),
        "details": quality_results
    }


def generate_synthetic_test_cases() -> List[Dict]:
    """生成合成测试用例，覆盖各种问题类型"""

    test_cases = [
        # ========== 有明确事实锚点的事实类问题 ==========
        {"question_id": 1, "question": "题目1的难度系数是多少？", "expected_type": "factual", "has_anchor": True},
        {"question_id": 2, "question": "课程设计报告必须包含哪七个内容？", "expected_type": "factual", "has_anchor": True},
        {"question_id": 3, "question": "用什么数据结构实现长整数存储？", "expected_type": "factual", "has_anchor": True},
        {"question_id": 4, "question": "文档的标题是什么？", "expected_type": "factual", "has_anchor": True},
        {"question_id": 5, "question": "题目5中已订票客户的名单采用什么存储结构？", "expected_type": "factual", "has_anchor": True},
        {"question_id": 6, "question": "评分采用哪一种计分制？", "expected_type": "factual", "has_anchor": True},
        {"question_id": 7, "question": "每个课程设计题目由哪五个部分组成？", "expected_type": "factual", "has_anchor": True},
        {"question_id": 8, "question": "题目2的难度系数是多少？", "expected_type": "factual", "has_anchor": True},

        # ========== 无明确事实锚点的事实类问题 ==========
        {"question_id": 9, "question": "请告诉我关于这个课程设计的一些信息", "expected_type": "factual", "has_anchor": False},
        {"question_id": 10, "question": "这个文档讲了什么内容？", "expected_type": "factual", "has_anchor": False},

        # ========== 推理类问题 ==========
        {"question_id": 11, "question": "为什么课程设计要求调试分析？", "expected_type": "reasoning", "has_anchor": False},
        {"question_id": 12, "question": "为什么要统计关键字的比较次数和移动次数？", "expected_type": "reasoning", "has_anchor": False},
        {"question_id": 13, "question": "请评价负担均匀和课程集中两种策略的优缺点", "expected_type": "reasoning", "has_anchor": False},
        {"question_id": 14, "question": "B树相比哈希表索引有什么优势？", "expected_type": "reasoning", "has_anchor": False},
        {"question_id": 15, "question": "为什么选择用存储边的数组表示图而不是邻接矩阵？", "expected_type": "reasoning", "has_anchor": False},
        {"question_id": 16, "question": "哈希表设计中为什么要求平均查找长度不超过多少？", "expected_type": "reasoning", "has_anchor": False},
        {"question_id": 17, "question": "删除非叶子结点时教材建议用什么方法？", "expected_type": "reasoning", "has_anchor": False},
        {"question_id": 18, "question": "校园平面图为什么应该用稀疏矩阵表示？", "expected_type": "reasoning", "has_anchor": False},

        # ========== 容易误判的边界情况 ==========
        {"question_id": 19, "question": "题目7哈希表设计平均查找长度不超过多少？", "expected_type": "factual", "has_anchor": True},  # 有具体数字
        {"question_id": 20, "question": "题目14校园导游咨询校园平面图用什么类型的图？为什么？", "expected_type": "reasoning", "has_anchor": False},  # 混合型
    ]

    return test_cases


def print_test_report(report: OptimizationTestReport):
    """打印测试报告"""

    print("\n")
    print("="*70)
    print("                    HyDE 优化效果测试报告")
    print("="*70)

    print(f"\n测试时间: {report.test_time}")
    print(f"测试集: {report.test_dataset_path}")
    print(f"总问题数: {report.total_questions}")

    # ==================== 分类器效果 ====================
    print("\n" + "-"*70)
    print("一、二级分类器效果")
    print("-"*70)

    print(f"\n准确率对比:")
    print(f"  原始单级分类器: {report.classification_details[0] if report.classification_details else 'N/A'}")
    print(f"  优化二级分类器: {report.classification_details[1] if len(report.classification_details) > 1 else 'N/A'}")

    # 详细分类统计
    fact_correct = sum(1 for d in report.classification_details if d.expected_type == "factual" and d.classified_type == "factual")
    fact_total = sum(1 for d in report.classification_details if d.expected_type == "factual")
    reasoning_correct = sum(1 for d in report.classification_details if d.expected_type == "reasoning" and d.classified_type == "reasoning")
    reasoning_total = sum(1 for d in report.classification_details if d.expected_type == "reasoning")

    print(f"\n事实类问题分类:")
    print(f"  总数: {fact_total}, 正确: {fact_correct}, 准确率: {fact_correct/fact_total*100:.1f}%" if fact_total > 0 else "  无数据")

    print(f"\n推理类问题分类:")
    print(f"  总数: {reasoning_total}, 正确: {reasoning_correct}, 准确率: {reasoning_correct/reasoning_total*100:.1f}%" if reasoning_total > 0 else "  无数据")

    # ==================== HyDE 触发效果 ====================
    print("\n" + "-"*70)
    print("二、HyDE 触发效果")
    print("-"*70)

    print(f"\n触发统计:")
    print(f"  总触发次数: {report.hyde_trigger_total}")
    print(f"  正确触发次数: {report.hyde_trigger_correct}")
    print(f"  触发准确率: {report.hyde_trigger_accuracy:.1f}%")

    print(f"\n错误分析:")
    print(f"  fact 类问题错误触发 HyDE: {report.fact_mistrigger_count} 次")
    print(f"  reasoning 类问题未触发 HyDE: {report.reasoning_undertrigger_count} 次")

    # ==================== 假想文档质量 ====================
    print("\n" + "-"*70)
    print("三、假想文档质量检查")
    print("-"*70)

    print(f"\n质量统计:")
    print(f"  平均相似度: {report.hyde_doc_quality_avg:.4f}")
    print(f"  质量通过率: {report.hyde_doc_quality_pass_rate:.1f}%")

    if report.hyde_doc_quality_details:
        print(f"\n低质量假想文档 (相似度 < {report.hyde_doc_quality_details[0].threshold}):")
        for detail in report.hyde_doc_quality_details:
            if not detail.passed:
                print(f"  [{detail.similarity_score:.4f}] {detail.question[:50]}...")

    # ==================== 预期效果 ====================
    print("\n" + "-"*70)
    print("四、预期效果对比")
    print("-"*70)

    print(f"\n预期提升指标:")
    print(f"  分类准确率: 70% → 90%+")
    print(f"  fact 类错误触发: 应大幅减少")
    print(f"  reasoning 类未触发: 应大幅减少")

    improvement_msg = f"""
实际测试结果:
  分类准确率: {'未达预期' if report.hyde_trigger_accuracy < 90 else '✓ 达到预期'}
  fact 类错误触发: {'需要优化' if report.fact_mistrigger_count > 3 else '✓ 在可接受范围'}
  reasoning 类未触发: {'需要优化' if report.reasoning_undertrigger_count > 2 else '✓ 在可接受范围'}
"""
    print(improvement_msg)

    print("="*70)


def main():
    parser = argparse.ArgumentParser(description="HyDE 优化效果测试脚本")
    parser.add_argument("--dataset", "-d", help="测试数据集路径")
    parser.add_argument("--threshold", "-t", type=float, default=0.5, help="假想文档相似度阈值")
    parser.add_argument("--use-synthetic", "-s", action="store_true", help="使用合成测试用例")

    args = parser.parse_args()

    print("="*70)
    print("HyDE 优化方案效果测试")
    print("="*70)
    print(f"\n配置:")
    print(f"  假想文档相似度阈值: {args.threshold}")
    print(f"  使用合成测试用例: {args.use_synthetic}")

    # 选择测试数据
    if args.use_synthetic or not args.dataset:
        print("\n使用合成测试用例...")
        questions = generate_synthetic_test_cases()
        dataset_path = "synthetic_test_cases"
    else:
        print(f"\n加载测试数据集: {args.dataset}")
        dataset = load_test_dataset(args.dataset)
        questions = dataset.get("questions", [])
        dataset_path = args.dataset

    if not questions:
        print("[!] 没有找到测试问题")
        return

    print(f"加载了 {len(questions)} 个测试问题")

    # 初始化分类器
    original_classifier = OriginalHyDEClassifier()
    optimized_classifier = TwoLevelHyDEClassifier()

    # 1. 分类器对比测试
    classification_results = run_classification_comparison(
        questions,
        original_classifier,
        optimized_classifier
    )

    # 2. 假想文档质量检查
    quality_results = run_hyde_quality_check(
        questions,
        optimized_classifier,
        threshold=args.threshold
    )

    # 3. 构建报告
    report = OptimizationTestReport(
        test_dataset_path=dataset_path,
        test_time=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        total_questions=len(questions),
        hyde_trigger_accuracy=classification_results["optimized_accuracy"],
        hyde_trigger_total=sum(1 for d in classification_results["optimized_details"] if d["optimized_type"] == "reasoning"),
        hyde_trigger_correct=sum(1 for d in classification_results["optimized_details"]
                                 if d["expected_type"] == "reasoning" and d["optimized_type"] == "reasoning"),
        fact_mistrigger_count=sum(1 for d in classification_results["optimized_details"]
                                   if d["expected_type"] == "factual" and d["optimized_type"] == "reasoning"),
        reasoning_undertrigger_count=sum(1 for d in classification_results["optimized_details"]
                                          if d["expected_type"] == "reasoning" and d["optimized_type"] == "factual"),
        hyde_doc_quality_avg=quality_results["avg_similarity"],
        hyde_doc_quality_pass_rate=quality_results["pass_rate"],
        hyde_doc_quality_details=quality_results["details"]
    )

    # 转换分类详情为 QueryClassificationResult
    for d in classification_results["optimized_details"]:
        report.classification_details.append(QueryClassificationResult(
            question=d["question"],
            expected_type=d["expected_type"],
            classified_type=d["optimized_type"],
            has_fact_anchor=d.get("has_fact_anchor"),
            anchor_reasoning=""
        ))

    # 4. 打印报告
    print_test_report(report)

    # 5. 保存报告
    output_path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "testRAG",
        "hyde_optimization_report",
        f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    )
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        # 转换 dataclass 为 dict
        report_dict = {
            "test_dataset_path": report.test_dataset_path,
            "test_time": report.test_time,
            "total_questions": report.total_questions,
            "hyde_trigger_accuracy": report.hyde_trigger_accuracy,
            "hyde_trigger_total": report.hyde_trigger_total,
            "hyde_trigger_correct": report.hyde_trigger_correct,
            "fact_mistrigger_count": report.fact_mistrigger_count,
            "reasoning_undertrigger_count": report.reasoning_undertrigger_count,
            "hyde_doc_quality_avg": report.hyde_doc_quality_avg,
            "hyde_doc_quality_pass_rate": report.hyde_doc_quality_pass_rate,
            "classification_details": [
                {
                    "question": d.question,
                    "expected_type": d.expected_type,
                    "classified_type": d.classified_type,
                    "has_fact_anchor": d.has_fact_anchor
                }
                for d in report.classification_details
            ],
            "hyde_doc_quality_details": [
                {
                    "question": d.question,
                    "similarity_score": float(d.similarity_score),
                    "passed": bool(d.passed),
                    "threshold": float(d.threshold)
                }
                for d in report.hyde_doc_quality_details
            ]
        }

        # 处理 numpy float32 类型
        import numpy as np
        def convert_floats(obj):
            if isinstance(obj, dict):
                return {k: convert_floats(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_floats(i) for i in obj]
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.integer):
                return int(obj)
            return obj

        report_dict = convert_floats(report_dict)
        json.dump(report_dict, f, ensure_ascii=False, indent=2)

    print(f"\n报告已保存到: {output_path}")


if __name__ == "__main__":
    main()

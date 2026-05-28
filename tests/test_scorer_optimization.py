"""
评分器 Prompt 优化测试脚本

用于测试不同 Prompt 变体对评分器 LLM 执行效果的影响。
测试目标：
1. 提高 JSON 输出格式正确率
2. 确保所有问题都被评分
3. 减少解析失败
"""

import json
import os
import sys
import time
import re
from dataclasses import dataclass
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.llm import LLMClient
from tests.rag_info import get_scoring_prompt_local, RAG_SYSTEM_INFO


@dataclass
class ScoringTestResult:
    """单个测试结果"""
    question_id: int
    relevance: float
    efficiency: float
    answer_quality: float
    retrieval_quality: float
    relevance_reason: str = ""
    efficiency_reason: str = ""
    answer_quality_reason: str = ""
    retrieval_quality_reason: str = ""
    total_score: float = 0.0
    parse_success: bool = False
    raw_output: str = ""


@dataclass
class BatchTestResult:
    """批次测试结果"""
    batch_size: int
    prompt_variant: str
    total_questions: int
    successful_parses: int
    failed_parses: int
    duplicate_ids: List[int]
    missing_ids: List[int]
    raw_responses: List[str]
    parsed_results: List[ScoringTestResult]
    duration_seconds: float


class ScorerPromptOptimizer:
    """评分器 Prompt 优化器"""

    # Prompt 变体
    PROMPT_VARIANTS = {
        "variant_1": """你是一个专业的 RAG 系统评估专家。请对以下测试结果进行评分。

## 评分指标（每项 10 分制）
1. relevance: 回答与问题的相关程度 (0-10)
2. efficiency: 检索和回答效率 (0-10)
3. answer_quality: 答案质量（准确性、完整性） (0-10)
4. retrieval_quality: 检索质量（来源相关性） (0-10)

## 测试问题与期望答案
{questions_context}

## RAG 系统实际输出
{test_results}

## 输出格式要求
【重要】你必须且只能输出一个 JSON 数组，不要包含任何其他文字。
每个问题的评分格式如下：
[
    {{"question_id": 1, "relevance": 8.0, "efficiency": 7.5, "answer_quality": 8.0, "retrieval_quality": 7.5, "relevance_reason": "理由", "efficiency_reason": "理由", "answer_quality_reason": "理由", "retrieval_quality_reason": "理由"}},
    {{"question_id": 2, ...}}
]
请严格按照上述 JSON 格式输出，不要添加任何解释或说明文字。""",

        "variant_2": """请作为 RAG 系统评估专家，对以下测试结果评分。

## 评分标准
- relevance: 回答相关性 (0-10分)
- efficiency: 效率 (0-10分)
- answer_quality: 答案质量 (0-10分)
- retrieval_quality: 检索质量 (0-10分)

## 数据
问题与期望答案：
{questions_context}

RAG 输出：
{test_results}

## 输出规范
你必须输出一个严格的 JSON 数组格式，包含所有问题的评分。
格式：[{{"question_id":N, "relevance":X.X, ...}}, ...]
只输出 JSON，不要有其他内容。""",

        "variant_3": """作为一个严格的 RAG 评估模型，请为每个测试问题给出评分。

需要评分的问题：
{questions_context}

RAG 系统回答：
{test_results}

评分规则：
- 每项指标 0-10 分
- 包含简短的评分理由

【强制要求】
1. 输出必须是一个有效的 JSON 数组
2. 数组必须包含且仅包含上述所有问题的评分
3. 每个元素必须包含: question_id, relevance, efficiency, answer_quality, retrieval_quality 及其 _reason 字段
4. 不要输出任何 JSON 之外的内容

JSON 输出："""
    }

    def __init__(self):
        self.llm_client = LLMClient()
        self.test_data = self._load_sample_test_data()

    def _load_sample_test_data(self) -> List[Dict]:
        """加载样例测试数据"""
        # 使用已有的测试结果文件
        results_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "testRAG",
            "results",
            "test_results_20260509_143409.json"
        )

        if os.path.exists(results_path):
            with open(results_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return data.get("test_results", [])[:5]  # 只取前5个进行测试
        else:
            # 使用默认测试数据
            return self._get_default_test_data()

    def _get_default_test_data(self) -> List[Dict]:
        """获取默认测试数据"""
        return [
            {
                "question_id": 1,
                "question": "课程设计题目共有几个？",
                "answer": "共有16个课程设计题目。",
                "expected_answer": "文档列出了16个课程设计题目",
                "key_points": ["16个题目", "课程设计"],
                "sources": [{"content": "...", "relevance_score": 3.0}]
            },
            {
                "question_id": 2,
                "question": "课程设计报告包含哪些内容？",
                "answer": "报告包含需求分析、概要设计、详细设计等。",
                "expected_answer": "报告必须包含七个内容：需求分析、概要设计等",
                "key_points": ["七个内容", "需求分析", "概要设计"],
                "sources": [{"content": "...", "relevance_score": 3.0}]
            },
            {
                "question_id": 3,
                "question": "考核评分采用什么制度？",
                "answer": "采用五级评分制：优、良、中、及格、不及格。",
                "expected_answer": "五级评分制",
                "key_points": ["五级评分制", "优良中及格不及格"],
                "sources": [{"content": "...", "relevance_score": 3.0}]
            }
        ]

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
            lines.append(f"  回答: {result.get('answer', '')[:200]}...")
            lines.append(f"  来源数量: {len(result.get('sources', []))}")
            lines.append("")
        return "\n".join(lines)

    def _parse_scores(self, response: str, test_results: List[Dict]) -> Tuple[List[ScoringTestResult], List[str]]:
        """解析评分响应，返回(解析结果列表, 原始响应)"""
        results = []
        raw_outputs = [response]

        # 尝试提取 JSON 数组
        json_match = re.search(r'\[[\s\S]*?\]', response)
        if json_match:
            try:
                score_data_list = json.loads(json_match.group())
                if isinstance(score_data_list, list):
                    for score_data in score_data_list:
                        results.append(ScoringTestResult(
                            question_id=score_data.get("question_id", 0),
                            relevance=float(score_data.get("relevance", 0)),
                            efficiency=float(score_data.get("efficiency", 0)),
                            answer_quality=float(score_data.get("answer_quality", 0)),
                            retrieval_quality=float(score_data.get("retrieval_quality", 0)),
                            relevance_reason=score_data.get("relevance_reason", ""),
                            efficiency_reason=score_data.get("efficiency_reason", ""),
                            answer_quality_reason=score_data.get("answer_quality_reason", ""),
                            retrieval_quality_reason=score_data.get("retrieval_quality_reason", ""),
                            total_score=float(score_data.get("total_score", 0)),
                            parse_success=True,
                            raw_output=json.dumps(score_data)
                        ))
                    return results, raw_outputs
            except (json.JSONDecodeError, ValueError, KeyError) as e:
                pass

        # 如果 JSON 解析失败，尝试正则提取
        for result in test_results:
            q_id = result.get("question_id", 0)
            # 尝试匹配各种可能的格式
            patterns = [
                rf'"question_id"\s*:\s*{q_id}[\s\S]*?"relevance"\s*:\s*([0-9.]+)',
                rf'question_id["\s:]+{q_id}[\s\S]*?relevance["\s:]+([0-9.]+)',
            ]

            found = False
            for pattern in patterns:
                match = re.search(pattern, response)
                if match:
                    try:
                        rel = float(match.group(1))
                        # 尝试提取其他分数
                        eff_match = re.search(rf'"efficiency"\s*:\s*([0-9.]+)', response[match.end():match.end()+200])
                        aq_match = re.search(rf'"answer_quality"\s*:\s*([0-9.]+)', response[match.end():match.end()+200])
                        rq_match = re.search(rf'"retrieval_quality"\s*:\s*([0-9.]+)', response[match.end():match.end()+200])

                        results.append(ScoringTestResult(
                            question_id=q_id,
                            relevance=rel,
                            efficiency=float(eff_match.group(1)) if eff_match else 0.0,
                            answer_quality=float(aq_match.group(1)) if aq_match else 0.0,
                            retrieval_quality=float(rq_match.group(1)) if rq_match else 0.0,
                            parse_success=False,
                            raw_output=f"Extracted via regex for question_id {q_id}"
                        ))
                        found = True
                        break
                    except (ValueError, IndexError):
                        continue

            if not found:
                # 返回零分
                results.append(ScoringTestResult(
                    question_id=q_id,
                    relevance=0.0,
                    efficiency=0.0,
                    answer_quality=0.0,
                    retrieval_quality=0.0,
                    relevance_reason="解析失败",
                    parse_success=False,
                    raw_output=""
                ))

        return results, raw_outputs

    def test_prompt_variant(
        self,
        variant_name: str,
        prompt_template: str,
        test_data: List[Dict]
    ) -> BatchTestResult:
        """测试一个 Prompt 变体"""
        start_time = time.time()

        questions_context = self._build_questions_context(test_data)
        test_results_str = self._build_test_results_str(test_data)

        prompt = prompt_template.format(
            questions_context=questions_context,
            test_results=test_results_str
        )

        # 调用 LLM
        try:
            response = self.llm_client.generate(prompt=prompt, model="qwen2.5:3b")
        except Exception as e:
            return BatchTestResult(
                batch_size=len(test_data),
                prompt_variant=variant_name,
                total_questions=len(test_data),
                successful_parses=0,
                failed_parses=len(test_data),
                duplicate_ids=[],
                missing_ids=list(range(1, len(test_data) + 1)),
                raw_responses=[str(e)],
                parsed_results=[],
                duration_seconds=time.time() - start_time
            )

        # 解析响应
        parsed_results, raw_responses = self._parse_scores(response, test_data)

        # 分析结果
        successful = sum(1 for r in parsed_results if r.parse_success)
        failed = len(parsed_results) - successful

        parsed_ids = [r.question_id for r in parsed_results]
        expected_ids = [d.get("question_id", 0) for d in test_data]

        duplicate_ids = [qid for qid in parsed_ids if parsed_ids.count(qid) > 1]
        missing_ids = [qid for qid in expected_ids if qid not in parsed_ids]

        return BatchTestResult(
            batch_size=len(test_data),
            prompt_variant=variant_name,
            total_questions=len(test_data),
            successful_parses=successful,
            failed_parses=failed,
            duplicate_ids=list(set(duplicate_ids)),
            missing_ids=missing_ids,
            raw_responses=raw_responses,
            parsed_results=parsed_results,
            duration_seconds=time.time() - start_time
        )

    def run_optimization_tests(self) -> Dict[str, BatchTestResult]:
        """运行所有 Prompt 变体的测试"""
        results = {}

        for variant_name, prompt_template in self.PROMPT_VARIANTS.items():
            print(f"\n{'='*60}")
            print(f"测试 Prompt 变体: {variant_name}")
            print('='*60)

            result = self.test_prompt_variant(
                variant_name,
                prompt_template,
                self.test_data
            )

            results[variant_name] = result

            # 打印结果摘要
            print(f"问题数量: {result.total_questions}")
            print(f"成功解析: {result.successful_parses}/{result.total_questions}")
            print(f"失败解析: {result.failed_parses}")
            print(f"重复ID: {result.duplicate_ids if result.duplicate_ids else '无'}")
            print(f"缺失ID: {result.missing_ids if result.missing_ids else '无'}")
            print(f"耗时: {result.duration_seconds:.2f}秒")
            print(f"\n原始响应:\n{result.raw_responses[0][:500]}...")

            # 批次间延迟
            time.sleep(1)

        return results

    def generate_report(self, results: Dict[str, BatchTestResult]) -> str:
        """生成测试报告"""
        lines = [
            "# 评分器 Prompt 优化测试报告",
            "",
            f"测试时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            f"测试数据: testRAG/results/test_results_20260509_143409.json (前{len(self.test_data)}条)",
            "",
            "## 测试结果汇总",
            "",
            "| Prompt变体 | 问题数 | 成功解析 | 失败解析 | 重复ID | 缺失ID | 耗时 |",
            "|------------|--------|----------|----------|--------|--------|------|"
        ]

        for variant_name, result in results.items():
            lines.append(
                f"| {variant_name} | {result.total_questions} | "
                f"{result.successful_parses} | {result.failed_parses} | "
                f"{result.duplicate_ids if result.duplicate_ids else '-'} | "
                f"{result.missing_ids if result.missing_ids else '-'} | "
                f"{result.duration_seconds:.2f}s |"
            )

        # 找出最佳变体
        best_variant = max(results.items(), key=lambda x: x[1].successful_parses)

        lines.extend([
            "",
            "## 最佳变体",
            "",
            f"**推荐使用: {best_variant[0]}**",
            f"- 成功解析率: {best_variant[1].successful_parses}/{best_variant[1].total_questions}",
            "",
            "## 详细结果",
            ""
        ])

        for variant_name, result in results.items():
            lines.extend([
                f"### {variant_name}",
                "",
                "**评分结果详情:**",
                ""
            ])
            for pr in result.parsed_results:
                lines.extend([
                    f"- 问题 {pr.question_id}: "
                    f"relevance={pr.relevance}, efficiency={pr.efficiency}, "
                    f"answer_quality={pr.answer_quality}, retrieval_quality={pr.retrieval_quality} "
                    f"{'✓' if pr.parse_success else '✗'}",
                ])

            lines.append("")

        lines.extend([
            "## 建议",
            "",
            "1. 使用更严格的 JSON 输出格式要求",
            "2. 在 Prompt 中明确指定必须输出 JSON 数组",
            "3. 添加错误处理机制，对解析失败的情况进行重试",
            "4. 考虑使用 JSON schema 约束输出格式"
        ])

        return "\n".join(lines)

    def save_report(self, results: Dict[str, BatchTestResult], output_path: str = None):
        """保存测试报告"""
        if output_path is None:
            output_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "testRAG",
                "reports",
                f"scorer_optimization_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
            )

        output_dir = os.path.dirname(output_path)
        if output_dir:  # 只有当有目录路径时才创建目录
            os.makedirs(output_dir, exist_ok=True)

        report = self.generate_report(results)

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report)

        print(f"\n报告已保存到: {output_path}")
        return output_path


def main():
    """主函数"""
    print("="*60)
    print("评分器 Prompt 优化测试")
    print("="*60)

    optimizer = ScorerPromptOptimizer()

    print(f"\n加载测试数据: {len(optimizer.test_data)} 条")
    for i, td in enumerate(optimizer.test_data):
        print(f"  {i+1}. 问题ID={td.get('question_id')}: {td.get('question', '')[:50]}...")

    # 运行测试
    results = optimizer.run_optimization_tests()

    # 生成并保存报告
    report_path = optimizer.save_report(results)

    # 打印报告
    print("\n" + "="*60)
    print("测试报告")
    print("="*60)
    print(optimizer.generate_report(results))

    return results


if __name__ == "__main__":
    results = main()

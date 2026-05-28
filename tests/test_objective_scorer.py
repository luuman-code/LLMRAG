"""
测试客观评分器效果
使用 LLMRAG项目介绍_test_set.json 测试集
对比优化后的评分器与原始评分的差异
"""

import json
import sys
import os
import time
from datetime import datetime

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataclasses import dataclass
from typing import List, Dict, Any, Tuple

# 导入评分器
from tests.objective_scorer import ObjectiveScorer, HybridScorer
from tests.auto_scorer import ConfigurableScorer, ScoreResult

# 导入 RAG Pipeline
from main import RAGPipeline


@dataclass
class TestResult:
    """单个测试结果"""
    question_id: int
    question: str
    answer: str
    sources: List[Dict]
    expected_answer: str
    key_points: List[str]
    metrics: Dict


def load_test_dataset(dataset_path: str) -> Tuple[List[Dict], Dict]:
    """加载测试数据集"""
    with open(dataset_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data['questions'], data['metadata']


def run_rag_queries(
    rag_pipeline: RAGPipeline,
    questions: List[Dict],
    document_path: str = None
) -> List[TestResult]:
    """运行 RAG 查询"""
    results = []

    print(f"\n开始运行 {len(questions)} 个问题的 RAG 查询...")
    print("=" * 60)

    for i, q in enumerate(questions):
        q_id = q['question_id']
        question = q['question']

        print(f"\n[{i+1}/{len(questions)}] Q{q_id}: {question[:50]}...")

        try:
            start_time = time.perf_counter()

            # 执行查询
            rag_result = rag_pipeline.query(question)

            end_time = time.perf_counter()

            # 构建结果
            result = TestResult(
                question_id=q_id,
                question=question,
                answer=rag_result.answer,
                sources=[{
                    'content': s['content'],
                    'relevance_score': s['relevance_score'],
                    'has_answer': s.get('has_answer', 'N'),
                    'source': s.get('source', '')
                } for s in rag_result.sources],
                expected_answer=q.get('expected_answer', ''),
                key_points=q.get('key_points', []),
                metrics={
                    'total_ms': (end_time - start_time) * 1000,
                    'pipeline_trace': rag_result.pipeline_trace
                }
            )

            print(f"  -> 耗时: {result.metrics['total_ms']:.0f}ms")
            print(f"  -> 来源数: {len(result.sources)}")

            results.append(result)

        except Exception as e:
            print(f"  -> 错误: {e}")
            results.append(TestResult(
                question_id=q_id,
                question=question,
                answer=f"Error: {e}",
                sources=[],
                expected_answer=q.get('expected_answer', ''),
                key_points=q.get('key_points', []),
                metrics={'total_ms': 0, 'error': str(e)}
            ))

    print("\n" + "=" * 60)
    print(f"RAG 查询完成，共 {len(results)} 个结果")

    return results


def convert_to_test_results_dict(results: List[TestResult]) -> List[Dict]:
    """将 TestResult 转换为评分器需要的格式"""
    test_results = []

    for r in results:
        test_results.append({
            'question_id': r.question_id,
            'question': r.question,
            'answer': r.answer,
            'sources': r.sources,
            'expected_answer': r.expected_answer,
            'key_points': r.key_points,
            'metrics': r.metrics
        })

    return test_results


def score_with_objective_scorer(
    scorer: ObjectiveScorer,
    test_results: List[Dict]
) -> List[Dict]:
    """使用客观评分器评分"""
    print("\n使用 ObjectiveScorer 进行评分...")

    scores = scorer.score(test_results)

    # 转换为字典格式
    score_dicts = []
    for s in scores:
        score_dicts.append({
            'question_id': s.question_id,
            'relevance': s.relevance,
            'efficiency': s.efficiency,
            'answer_quality': s.answer_quality,
            'retrieval_quality': s.retrieval_quality,
            'total_score': s.total_score,
            'key_points_match': s.key_points_match,
            'key_points_match_rate': s.key_points_match_rate,
            'has_answer_correct': s.has_answer_correct,
            'has_answer_accuracy': s.has_answer_accuracy,
            'answer_targetedness': s.answer_targetedness,
            'answer_quality_reason': s.answer_quality_reason,
            'relevance_reason': s.relevance_reason,
            'retrieval_quality_reason': s.retrieval_quality_reason
        })

    return score_dicts


def score_with_llm_scorer(
    scorer: ConfigurableScorer,
    test_results: List[Dict]
) -> List[Dict]:
    """使用 LLM 评分器评分"""
    print("\n使用 ConfigurableScorer (LLM) 进行评分...")
    print("（这可能需要几分钟时间）...")

    scores = scorer.score(test_results)

    # 转换为字典格式
    score_dicts = []
    for s in scores:
        score_dicts.append({
            'question_id': s.question_id,
            'relevance': s.relevance,
            'efficiency': s.efficiency,
            'answer_quality': s.answer_quality,
            'retrieval_quality': s.retrieval_quality,
            'total_score': s.total_score,
        })

    return score_dicts


def compute_summary(scores: List[Dict]) -> Dict:
    """计算评分汇总"""
    if not scores:
        return {}

    n = len(scores)

    return {
        'total_questions': n,
        'avg_total_score': sum(s['total_score'] for s in scores) / n,
        'avg_relevance': sum(s['relevance'] for s in scores) / n,
        'avg_efficiency': sum(s['efficiency'] for s in scores) / n,
        'avg_answer_quality': sum(s['answer_quality'] for s in scores) / n,
        'avg_retrieval_quality': sum(s['retrieval_quality'] for s in scores) / n,
    }


def load_baseline_results(baseline_path: str) -> Dict:
    """加载基线测试结果"""
    with open(baseline_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def compare_results(
    objective_scores: List[Dict],
    llm_scores: List[Dict],
    baseline_scores: List[Dict]
) -> None:
    """对比评分结果"""
    print("\n" + "=" * 80)
    print("评分对比结果")
    print("=" * 80)

    # 计算汇总
    objective_summary = compute_summary(objective_scores)
    llm_summary = compute_summary(llm_scores)

    print("\n【汇总对比】")
    print("-" * 80)
    print(f"{'指标':<20} {'客观评分器':<15} {'LLM评分器':<15} {'基线(20260522)':<15}")
    print("-" * 80)

    metrics = [
        ('avg_total_score', '总分'),
        ('avg_relevance', '相关性'),
        ('avg_efficiency', '效率'),
        ('avg_answer_quality', '答案质量'),
        ('avg_retrieval_quality', '检索质量')
    ]

    baseline_summary = baseline_scores.get('summary', {})

    for key, name in metrics:
        obj_val = objective_summary.get(key, 0)
        llm_val = llm_summary.get(key, 0)
        base_val = baseline_summary.get(key, 0)

        obj_str = f"{obj_val:.2f}"
        llm_str = f"{llm_val:.2f}"
        base_str = f"{base_val:.2f}"

        # 标记差异
        obj_diff = obj_val - base_val
        llm_diff = llm_val - base_val

        obj_mark = f"(Δ{obj_diff:+.2f})" if obj_diff != 0 else ""
        llm_mark = f"(Δ{llm_diff:+.2f})" if llm_diff != 0 else ""

        print(f"{name:<20} {obj_str:<15} {llm_str:<15} {base_str:<15}")
        print(f"{'':>20} {obj_mark:<15} {llm_mark:<15}")

    print("-" * 80)

    # 详细对比每个问题
    print("\n【详细问题对比 - 答案质量】")
    print("-" * 80)
    print(f"{'QID':<5} {'问题(前30字)':<32} {'客观答案质量':<12} {'LLM答案质量':<12} {'基线答案质量':<12}")
    print("-" * 80)

    for i, (obj, llm) in enumerate(zip(objective_scores, llm_scores)):
        q_text = obj['question_id']
        obj_q = objective_scores[i]['question_id']
        llm_q = llm_scores[i]['question_id']
        base = baseline_scores['test_results'][i] if i < len(baseline_scores.get('test_results', [])) else {}

        # 获取 key_points_match 信息
        obj_aq = objective_scores[i].get('answer_quality', 0)
        obj_kpm = objective_scores[i].get('key_points_match', [])

        llm_aq = llm_scores[i].get('answer_quality', 0)
        base_aq = base.get('score', {}).get('answer_quality', 0) if base.get('score') else 0

        q_short = f"Q{obj_q}: {objective_scores[i]['question'][:25]}..."

        print(f"{obj_q:<5} {q_short:<32} {obj_aq:<12.2f} {llm_aq:<12.2f} {base_aq:<12.2f}")

        # 显示 key_points 匹配情况
        if obj_kpm:
            match_info = f"    key_points匹配: {[str(m) for m in obj_kpm]}"
            print(match_info)

    print("-" * 80)

    # 检索质量对比
    print("\n【详细问题对比 - 检索质量】")
    print("-" * 80)
    print(f"{'QID':<5} {'客观检索质量':<12} {'has_answer准确':<12} {'LLM检索质量':<12} {'基线检索质量':<12}")
    print("-" * 80)

    for i, obj in enumerate(objective_scores):
        obj_q = obj['question_id']
        obj_rq = obj.get('retrieval_quality', 0)
        obj_ha_acc = obj.get('has_answer_accuracy', 0)

        llm_rq = llm_scores[i].get('retrieval_quality', 0) if i < len(llm_scores) else 0
        base = baseline_scores['test_results'][i] if i < len(baseline_scores.get('test_results', [])) else {}
        base_rq = base.get('score', {}).get('retrieval_quality', 0) if base.get('score') else 0

        print(f"{obj_q:<5} {obj_rq:<12.2f} {obj_ha_acc:<12.2f} {llm_rq:<12.2f} {base_rq:<12.2f}")

    print("-" * 80)

    # 分析差异原因
    print("\n【差异分析】")
    print("-" * 80)

    # 计算客观评分器认为检索错误的比例
    has_answer_wrong = sum(1 for s in objective_scores if not s.get('has_answer_correct', True))
    retrieval_low = sum(1 for s in objective_scores if s.get('retrieval_quality', 10) < 5)

    print(f"has_answer 判断错误数量: {has_answer_wrong}/{len(objective_scores)}")
    print(f"检索质量 < 5 分的问题数: {retrieval_low}/{len(objective_scores)}")

    # 计算基线中 has_answer_f1
    baseline_f1 = baseline_summary.get('avg_has_answer_f1', 0)
    baseline_recall = baseline_summary.get('avg_retrieval_recall_at_5', 0)
    print(f"\n基线测试的 has_answer_f1: {baseline_f1:.4f}")
    print(f"基线测试的 retrieval_recall_at_5: {baseline_recall:.4f}")


def main():
    """主函数"""
    print("=" * 80)
    print("客观评分器测试")
    print("=" * 80)

    # 路径配置
    base_dir = r"C:\Users\LWB\Desktop\LLMRAG"
    dataset_path = os.path.join(base_dir, "testRAG", "datasets", "LLMRAG项目介绍_test_set.json")
    baseline_path = os.path.join(base_dir, "testRAG", "results", "test_results_20260522_101449.json")
    output_path = os.path.join(base_dir, "testRAG", "results", f"objective_scorer_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")

    # 检查文件是否存在
    if not os.path.exists(dataset_path):
        print(f"错误: 测试数据集不存在: {dataset_path}")
        return

    if not os.path.exists(baseline_path):
        print(f"警告: 基线测试结果不存在: {baseline_path}")
        print("将只显示客观评分器和LLM评分器的对比")
        baseline_data = {'test_results': [], 'summary': {}}
    else:
        baseline_data = load_baseline_results(baseline_path)
        print(f"已加载基线测试结果: {baseline_path}")

    # 加载测试数据集
    print(f"\n加载测试数据集: {dataset_path}")
    questions, metadata = load_test_dataset(dataset_path)
    print(f"共 {len(questions)} 个问题")

    # 初始化 RAG Pipeline
    print("\n初始化 RAG Pipeline...")
    try:
        rag_pipeline = RAGPipeline()
        print("RAG Pipeline 初始化成功")
    except Exception as e:
        print(f"RAG Pipeline 初始化失败: {e}")
        print("请确保 Ollama 服务正在运行")
        return

    # 运行 RAG 查询
    test_results = run_rag_queries(rag_pipeline, questions)

    # 转换为评分器需要的格式
    test_results_dict = convert_to_test_results_dict(test_results)

    # 使用两种评分器评分
    objective_scorer = ObjectiveScorer()
    objective_scores = score_with_objective_scorer(objective_scorer, test_results_dict)

    # LLM 评分器（可能需要较长时间）
    llm_scorer = ConfigurableScorer()
    llm_scores = score_with_llm_scorer(llm_scorer, test_results_dict)

    # 对比结果
    compare_results(objective_scores, llm_scores, baseline_data)

    # 保存结果
    output_data = {
        'metadata': {
            'test_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'dataset': dataset_path,
            'baseline': baseline_path if os.path.exists(baseline_path) else None,
            'scorer_type': 'objective_vs_llm'
        },
        'test_results': test_results_dict,
        'objective_scores': objective_scores,
        'llm_scores': llm_scores,
        'objective_summary': compute_summary(objective_scores),
        'llm_summary': compute_summary(llm_scores)
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"\n结果已保存到: {output_path}")

    return output_data


if __name__ == "__main__":
    main()

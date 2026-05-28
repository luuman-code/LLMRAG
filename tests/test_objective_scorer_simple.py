"""
简化的客观评分器测试
只使用客观评分器进行评分和对比
"""

import json
import sys
import os
from datetime import datetime

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataclasses import dataclass
from typing import List, Dict, Any, Tuple

# 导入评分器
from tests.objective_scorer import ObjectiveScorer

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
    questions: List[Dict]
) -> List[TestResult]:
    """运行 RAG 查询"""
    results = []

    print(f"\n开始运行 {len(questions)} 个问题的 RAG 查询...")

    for i, q in enumerate(questions):
        q_id = q['question_id']
        question = q['question']

        print(f"\n[{i+1}/{len(questions)}] Q{q_id}: {question[:40]}...")

        try:
            import time
            start_time = time.perf_counter()
            rag_result = rag_pipeline.query(question)
            end_time = time.perf_counter()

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

            # 显示答案摘要
            answer_preview = rag_result.answer[:80].replace('\n', ' ')
            print(f"  答案: {answer_preview}...")
            print(f"  耗时: {result.metrics['total_ms']:.0f}ms")

            results.append(result)

        except Exception as e:
            print(f"  错误: {e}")
            results.append(TestResult(
                question_id=q_id,
                question=question,
                answer=f"Error: {e}",
                sources=[],
                expected_answer=q.get('expected_answer', ''),
                key_points=q.get('key_points', []),
                metrics={'total_ms': 0, 'error': str(e)}
            ))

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
            'question': test_results[s.question_id - 1]['question'] if s.question_id <= len(test_results) else '',
            'relevance': s.relevance,
            'efficiency': s.efficiency,
            'answer_quality': s.answer_quality,
            'retrieval_quality': s.retrieval_quality,
            'total_score': s.total_score,
            'total_score_weighted': s.total_score_weighted,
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


def compute_summary(scores: List[Dict]) -> Dict:
    """计算评分汇总"""
    if not scores:
        return {}

    n = len(scores)

    return {
        'total_questions': n,
        'avg_total_score': sum(s['total_score'] for s in scores) / n,
        'avg_total_score_weighted': sum(s['total_score_weighted'] for s in scores) / n,
        'avg_relevance': sum(s['relevance'] for s in scores) / n,
        'avg_efficiency': sum(s['efficiency'] for s in scores) / n,
        'avg_answer_quality': sum(s['answer_quality'] for s in scores) / n,
        'avg_retrieval_quality': sum(s['retrieval_quality'] for s in scores) / n,
        'avg_key_points_match_rate': sum(s['key_points_match_rate'] for s in scores) / n,
        'avg_has_answer_accuracy': sum(s['has_answer_accuracy'] for s in scores) / n,
    }


def load_baseline_results(baseline_path: str) -> Dict:
    """加载基线测试结果"""
    with open(baseline_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def main():
    """主函数"""
    print("=" * 80)
    print("客观评分器测试（简化版）")
    print("=" * 80)

    # 路径配置
    base_dir = r"C:\Users\LWB\Desktop\LLMRAG"
    dataset_path = os.path.join(base_dir, "testRAG", "datasets", "LLMRAG项目介绍_test_set.json")
    baseline_path = os.path.join(base_dir, "testRAG", "results", "test_results_20260522_101449.json")
    output_path = os.path.join(base_dir, "testRAG", "results", f"objective_scorer_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")

    # 加载测试数据集
    print(f"\n加载测试数据集: {dataset_path}")
    questions, metadata = load_test_dataset(dataset_path)
    print(f"共 {len(questions)} 个问题")

    # 加载基线结果
    print(f"\n加载基线测试结果: {baseline_path}")
    baseline_data = load_baseline_results(baseline_path)
    baseline_summary = baseline_data.get('summary', {})

    # 初始化 RAG Pipeline
    print("\n初始化 RAG Pipeline...")
    try:
        rag_pipeline = RAGPipeline()
        print("RAG Pipeline 初始化成功")
    except Exception as e:
        print(f"RAG Pipeline 初始化失败: {e}")
        return

    # 运行 RAG 查询
    test_results = run_rag_queries(rag_pipeline, questions)
    test_results_dict = convert_to_test_results_dict(test_results)

    # 使用客观评分器评分
    objective_scorer = ObjectiveScorer()
    objective_scores = score_with_objective_scorer(objective_scorer, test_results_dict)
    objective_summary = compute_summary(objective_scores)

    # 对比结果
    print("\n" + "=" * 80)
    print("评分对比结果")
    print("=" * 80)

    print("\n【汇总对比】")
    print("-" * 80)
    print(f"{'指标':<25} {'客观评分器':<15} {'基线(20260522)':<15} {'差异':<15}")
    print("-" * 80)

    metrics = [
        ('avg_total_score', '总分(原始权重)'),
        ('avg_total_score_weighted', '总分(新权重)'),
        ('avg_relevance', '相关性'),
        ('avg_efficiency', '效率'),
        ('avg_answer_quality', '答案质量'),
        ('avg_retrieval_quality', '检索质量'),
        ('avg_key_points_match_rate', 'key_points匹配率'),
        ('avg_has_answer_accuracy', 'has_answer准确率'),
    ]

    for key, name in metrics:
        obj_val = objective_summary.get(key, 0)
        base_val = baseline_summary.get(key, 0)
        diff = obj_val - base_val

        print(f"{name:<25} {obj_val:<15.2f} {base_val:<15.2f} {diff:<+15.2f}")

    print("-" * 80)

    # 详细问题对比
    print("\n【详细问题对比】")
    print("-" * 100)
    print(f"{'QID':<5} {'问题(前35字)':<37} {'答案质量':<8} {'KP匹配':<8} {'检索质量':<8} {'has_ans':<8}")
    print("-" * 100)

    for score in objective_scores:
        q_short = score['question'][:35] if score['question'] else ''
        kp_rate = score['key_points_match_rate']
        has_acc = score['has_answer_accuracy']

        print(f"{score['question_id']:<5} {q_short:<37} {score['answer_quality']:<8.2f} {kp_rate:<8.2f} {score['retrieval_quality']:<8.2f} {has_acc:<8.2f}")

    print("-" * 100)

    # key_points 匹配详情
    print("\n【key_points 匹配详情】")
    print("-" * 80)
    for i, score in enumerate(objective_scores):
        if i >= 5:  # 只显示前5个
            print("... (更多问题省略)")
            break
        q_id = score['question_id']
        kp_match = score['key_points_match']
        answer_preview = test_results_dict[i]['answer'][:60].replace('\n', ' ')
        print(f"\nQ{q_id}: {score['question'][:50]}...")
        print(f"  答案: {answer_preview}...")
        print(f"  key_points匹配: {kp_match}")

    print("-" * 80)

    # 保存结果
    output_data = {
        'metadata': {
            'test_time': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'dataset': dataset_path,
            'baseline': baseline_path,
            'scorer_type': 'objective'
        },
        'test_results': test_results_dict,
        'objective_scores': objective_scores,
        'objective_summary': objective_summary,
        'baseline_summary': baseline_summary
    }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"\n结果已保存到: {output_path}")

    return output_data


if __name__ == "__main__":
    main()

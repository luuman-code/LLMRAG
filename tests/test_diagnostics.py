"""
测试脚本：验证 PipelineDiagnostics 诊断功能

运行方式:
    python tests/test_diagnostics.py
"""

import json
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.auto_report_generator import PipelineDiagnostics


def test_diagnostics():
    """测试诊断功能"""
    print("=" * 60)
    print("PipelineDiagnostics 诊断功能测试")
    print("=" * 60)

    # 创建测试数据
    test_results = [
        {
            "question_id": 1,
            "question": "检索失败测试问题",
            "metrics": {
                "total_ms": 1000,
                "pipeline_trace": {
                    "hyde_triggered": False,
                    "supplement_triggered": False,
                    "fine_ranking": [
                        {"id": "doc_1", "content_preview": "...", "has_answer": "N", "relevance_score": 1.0, "coarse_rank": 1, "fine_rank": 1, "rank_change": 0},
                        {"id": "doc_2", "content_preview": "...", "has_answer": "N", "relevance_score": 0.5, "coarse_rank": 2, "fine_rank": 2, "rank_change": 0},
                    ],
                    "coarse_ranking": [
                        {"id": "doc_1", "content_preview": "...", "has_answer": "N", "coarse_rank": 1},
                        {"id": "doc_2", "content_preview": "...", "has_answer": "N", "coarse_rank": 2},
                    ]
                }
            }
        },
        {
            "question_id": 2,
            "question": "粗排错误测试问题",
            "metrics": {
                "total_ms": 1500,
                "pipeline_trace": {
                    "hyde_triggered": False,
                    "supplement_triggered": False,
                    "fine_ranking": [
                        {"id": "doc_3", "content_preview": "...", "has_answer": "N", "relevance_score": 2.5, "coarse_rank": 3, "fine_rank": 1, "rank_change": 2},
                    ],
                    "coarse_ranking": [
                        {"id": "doc_1", "content_preview": "...", "has_answer": "Y", "coarse_rank": 1},  # 被淘汰的有答案文档
                        {"id": "doc_2", "content_preview": "...", "has_answer": "Y", "coarse_rank": 2},  # 被淘汰的有答案文档
                        {"id": "doc_3", "content_preview": "...", "has_answer": "N", "coarse_rank": 3},
                    ]
                }
            }
        },
        {
            "question_id": 3,
            "question": "精排错误测试问题",
            "metrics": {
                "total_ms": 1200,
                "pipeline_trace": {
                    "hyde_triggered": False,
                    "supplement_triggered": False,
                    "fine_ranking": [
                        {"id": "doc_1", "content_preview": "...", "has_answer": "Y", "relevance_score": 3.0, "coarse_rank": 1, "fine_rank": 5, "rank_change": -4},  # 下降4位
                        {"id": "doc_2", "content_preview": "...", "has_answer": "Y", "relevance_score": 2.5, "coarse_rank": 2, "fine_rank": 6, "rank_change": -4},  # 下降4位
                    ],
                    "coarse_ranking": [
                        {"id": "doc_1", "content_preview": "...", "has_answer": "Y", "coarse_rank": 1},
                        {"id": "doc_2", "content_preview": "...", "has_answer": "Y", "coarse_rank": 2},
                    ]
                }
            }
        },
        {
            "question_id": 4,
            "question": "HyDE负面影响测试",
            "metrics": {
                "total_ms": 2000,
                "pipeline_trace": {
                    "hyde_triggered": True,
                    "hyde_query_type": "reasoning",
                    "supplement_triggered": False,
                    "fine_ranking": [
                        {"id": "doc_1", "content_preview": "...", "has_answer": "Y", "relevance_score": 2.0, "coarse_rank": 1, "fine_rank": 1, "rank_change": 0},
                    ],
                    "coarse_ranking": [
                        {"id": "doc_1", "content_preview": "...", "has_answer": "Y", "coarse_rank": 1},
                    ]
                }
            }
        },
        {
            "question_id": 5,
            "question": "成功案例测试",
            "metrics": {
                "total_ms": 800,
                "pipeline_trace": {
                    "hyde_triggered": False,
                    "supplement_triggered": False,
                    "fine_ranking": [
                        {"id": "doc_1", "content_preview": "...", "has_answer": "Y", "relevance_score": 3.0, "coarse_rank": 1, "fine_rank": 1, "rank_change": 0},
                        {"id": "doc_2", "content_preview": "...", "has_answer": "Y", "relevance_score": 2.5, "coarse_rank": 2, "fine_rank": 2, "rank_change": 0},
                    ],
                    "coarse_ranking": [
                        {"id": "doc_1", "content_preview": "...", "has_answer": "Y", "coarse_rank": 1},
                        {"id": "doc_2", "content_preview": "...", "has_answer": "Y", "coarse_rank": 2},
                    ]
                }
            }
        }
    ]

    # 模拟评分数据
    scores = {
        "scores": [
            {"question_id": 1, "relevance": 2.0, "efficiency": 7.0, "answer_quality": 3.0, "retrieval_quality": 2.0, "total_score": 3.5},
            {"question_id": 2, "relevance": 5.0, "efficiency": 6.0, "answer_quality": 4.0, "retrieval_quality": 7.0, "total_score": 5.5},
            {"question_id": 3, "relevance": 6.0, "efficiency": 7.0, "answer_quality": 7.0, "retrieval_quality": 8.0, "total_score": 7.0},
            {"question_id": 4, "relevance": 5.0, "efficiency": 6.0, "answer_quality": 5.0, "retrieval_quality": 4.0, "total_score": 5.0},
            {"question_id": 5, "relevance": 9.0, "efficiency": 8.0, "answer_quality": 9.0, "retrieval_quality": 9.0, "total_score": 8.75},
        ]
    }

    print("\n[1] 运行诊断...")
    diagnostics = PipelineDiagnostics()
    result = diagnostics.diagnose(test_results, scores)

    print(f"\n[2] 诊断汇总:")
    summary = result["summary"]
    print(f"  总问题数: {summary['total']}")
    print(f"  诊断类型分布:")
    for cause, count in summary["by_type"].items():
        print(f"    - {cause}: {count}")

    print(f"\n[3] 详细诊断结果:")
    for d in result["diagnoses"]:
        print(f"\n  问题 {d['question_id']}: {d['primary_cause']}")
        print(f"    置信度: {d['confidence']:.0%}")
        print(f"    原因: {d['cause_details']}")
        if d.get("fine_ranking_has_answer"):
            print(f"    精排有答案文档: {len(d['fine_ranking_has_answer'])}个")
        if d.get("coarse_ranking_dropped"):
            print(f"    粗排淘汰: {len(d['coarse_ranking_dropped'])}个有答案文档")

    print(f"\n[4] 生成诊断报告...")
    lines = []
    lines.extend(diagnostics.build_diagnosis_table(result["diagnoses"]))
    lines.extend(diagnostics.build_diagnosis_details(result["diagnoses"]))
    lines.extend(diagnostics.build_optimization_suggestions(summary))

    print("\n--- Markdown 报告预览 ---")
    for line in lines[:30]:
        print(line)

    # 保存测试结果
    output_dir = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "testRAG",
        "results"
    )
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"diagnostics_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(f"\n详细诊断结果已保存到: {output_path}")

    print("\n" + "=" * 60)
    print("测试完成")
    print("=" * 60)


if __name__ == "__main__":
    test_diagnostics()

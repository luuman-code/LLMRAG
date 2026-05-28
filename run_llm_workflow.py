"""
LLM辅助的自动化测试工作流入口

使用方式:
    # 目标驱动模式（单配置迭代优化，效率更高）
    python run_llm_workflow.py --mode target

    # A/B对比模式（自动规则判断）
    python run_llm_workflow.py --mode auto

    # A/B对比模式（LLM人工审查）
    python run_llm_workflow.py --mode llm

    # 查看帮助
    python run_llm_workflow.py --help
"""

import argparse
import json
import os
import sys

# 添加项目根目录到 path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tests.auto_test_engine import (
    TestWorkflow, AutoTestEngine, SingleConfigWorkflow, TargetMetrics
)
from config import rag_config


def load_test_dataset(dataset_path: str) -> dict:
    """加载测试数据集"""
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"测试数据集不存在: {dataset_path}")

    with open(dataset_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def main():
    parser = argparse.ArgumentParser(
        description="LLM辅助的自动化测试工作流",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 目标驱动模式（单配置迭代优化，推荐）
  python run_llm_workflow.py --mode target --dataset testRAG/golden_dataset.json

  # A/B对比模式（自动规则判断）
  python run_llm_workflow.py --mode auto --dataset testRAG/golden_dataset.json

  # A/B对比模式（LLM人工审查）
  python run_llm_workflow.py --mode llm --dataset testRAG/golden_dataset.json

  # 自定义目标指标
  python run_llm_workflow.py --mode target --target '{"total_score": 85, "relevance": 80}'
        """
    )

    parser.add_argument(
        "--mode",
        choices=["auto", "llm", "target"],
        default="target",
        help="运行模式: target=目标驱动(推荐), auto=AB自动规则判断, llm=LLM人工审查 (默认: target)"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="testRAG/golden_dataset.json",
        help="测试数据集文件路径 (默认: testRAG/golden_dataset.json)"
    )
    parser.add_argument(
        "--documents",
        type=str,
        nargs="+",
        default=None,
        help="测试文档路径列表"
    )
    parser.add_argument(
        "--iterations",
        type=int,
        default=5,
        help="最大迭代次数 (默认: 5)"
    )
    parser.add_argument(
        "--baseline-config",
        type=str,
        default=None,
        help="基线配置 (JSON格式)，如: '{\"HYDE_STRATEGY\":\"v1\"}'"
    )
    parser.add_argument(
        "--treatment-config",
        type=str,
        default=None,
        help="优化配置 (JSON格式)，如: '{\"HYDE_STRATEGY\":\"v2\"}'"
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=1,
        help="每轮测试重复次数 (默认: 1)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="结果输出目录 (默认: testRAG/llm_requests)"
    )
    parser.add_argument(
        "--target",
        type=str,
        default=None,
        help="目标指标 (JSON格式)，如: '{\"total_score\":85,\"relevance\":80}' (仅用于target模式)"
    )

    args = parser.parse_args()

    # 加载测试数据集
    print(f"加载测试数据集: {args.dataset}")
    try:
        test_dataset = load_test_dataset(args.dataset)
    except Exception as e:
        print(f"✗ 加载测试数据集失败: {e}")
        return 1

    # 解析配置
    baseline_config = json.loads(args.baseline_config) if args.baseline_config else {}
    treatment_config = json.loads(args.treatment_config) if args.treatment_config else {}
    target_metrics = json.loads(args.target) if args.target else None

    # 如果没有指定配置，使用当前rag_config中的值
    if not baseline_config:
        # 获取当前配置作为基线
        baseline_config = {
            "HYDE_STRATEGY": getattr(rag_config, "HYDE_STRATEGY", "v1"),
            "HAS_ANSWER_MODE": getattr(rag_config, "HAS_ANSWER_MODE", "keyword"),
            "TOP_K_RETRIEVAL": getattr(rag_config, "TOP_K_RETRIEVAL", 20),
            "COARSE_TOP_K": getattr(rag_config, "COARSE_TOP_K", 100),
            "FINE_TOP_K": getattr(rag_config, "FINE_TOP_K", 10),
            "NUM_QUERY_VARIANTS": getattr(rag_config, "NUM_QUERY_VARIANTS", 2),
            "RRF_K": getattr(rag_config, "RRF_K", 60),
            "MIN_RELEVANCE_SCORE": getattr(rag_config, "MIN_RELEVANCE_SCORE", 0.5),
        }
        print(f"使用默认基线配置: {baseline_config}")

    if not treatment_config:
        # 优化配置默认在基线上做一些调整
        treatment_config = baseline_config.copy()
        print(f"使用默认优化配置: {treatment_config}")

    # 根据模式创建工作流并运行
    if args.mode == "target":
        # 目标驱动模式：单配置迭代优化
        print(f"\n启动目标驱动迭代优化工作流")
        print(f"初始配置: {baseline_config}")

        # 创建目标指标配置
        targets = TargetMetrics(score_targets=target_metrics) if target_metrics else TargetMetrics()
        print(f"目标指标: {targets.score_targets}")

        workflow = SingleConfigWorkflow(
            max_iterations=args.iterations,
            targets=targets
        )

        result = workflow.run(
            test_dataset=test_dataset,
            initial_config=baseline_config,
            test_documents=args.documents,
            repetitions=args.repetitions
        )

    elif args.mode == "auto":
        # A/B对比模式：自动规则判断
        print(f"\n启动A/B对比工作流 (自动规则)")
        print(f"基线配置: {baseline_config}")
        print(f"优化配置: {treatment_config}")

        workflow = TestWorkflow(
            max_iterations=args.iterations,
            llm_request_dir=args.output_dir
        )

        result = workflow.run(
            test_dataset=test_dataset,
            baseline_config=baseline_config,
            treatment_config=treatment_config,
            test_documents=args.documents,
            repetitions=args.repetitions
        )

    else:  # llm mode
        # A/B对比模式：LLM人工审查
        print(f"\n启动A/B对比工作流 (LLM审查)")
        print(f"基线配置: {baseline_config}")
        print(f"优化配置: {treatment_config}")

        workflow = TestWorkflow(
            max_iterations=args.iterations,
            llm_request_dir=args.output_dir
        )

        result = workflow.run_with_llm_review(
            test_dataset=test_dataset,
            baseline_config=baseline_config,
            treatment_config=treatment_config,
            test_documents=args.documents,
            repetitions=args.repetitions,
            llm_response_dir=args.output_dir
        )

        # 输出结果摘要
        print("\n" + "=" * 70)
        print("工作流执行完成")
        print("=" * 70)
        print(f"总迭代次数: {result.get('total_iterations', 0)}")
        print(f"最终结论: {result.get('final_verdict', 'UNKNOWN')}")
        if result.get('termination_reason'):
            print(f"终止原因: {result.get('termination_reason')}")

        return 0

    except KeyboardInterrupt:
        print("\n\n✗ 用户中断执行")
        return 130
    except Exception as e:
        print(f"\n✗ 执行出错: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())

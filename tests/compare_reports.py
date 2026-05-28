"""
对比报告脚本
比较两次测试运行的所有指标差值，突出退化点。

运行方式:
    python tests/compare_reports.py --baseline <基线结果路径> --current <当前结果路径> --output <输出路径>
    python tests/compare_reports.py --baseline results/test_results_20260509.json --current results/test_results_20260510.json
"""

import argparse
import json
import os
from datetime import datetime
from typing import Dict, List, Any, Optional, Tuple


def load_results(file_path: str) -> Dict:
    """加载测试结果文件"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def extract_summary_metrics(results: Dict) -> Dict:
    """提取汇总指标"""
    summary = results.get("summary", {})
    metadata = results.get("metadata", {})
    version = metadata.get("version_snapshot", {})

    metrics = {
        # 基本统计
        "total_questions": summary.get("total_questions", 0),
        "successful": summary.get("successful", 0),
        "failed": summary.get("failed", 0),

        # 平均分指标
        "avg_total_score": summary.get("avg_total_score", 0),
        "avg_relevance": summary.get("avg_relevance", 0),
        "avg_efficiency": summary.get("avg_efficiency", 0),
        "avg_answer_quality": summary.get("avg_answer_quality", 0),
        "avg_retrieval_quality": summary.get("avg_retrieval_quality", 0),

        # 耗时指标
        "avg_time_ms": summary.get("avg_time_ms", 0),
        "max_time_ms": summary.get("max_time_ms", 0),
        "min_time_ms": summary.get("min_time_ms", 0),

        # 版本信息
        "git_commit": version.get("git_commit", "unknown"),
        "test_time": version.get("test_time", metadata.get("test_time", "unknown")),
    }

    return metrics


def calculate_diff(baseline: Dict, current: Dict) -> Dict:
    """计算两个指标字典的差值"""
    diff = {}
    all_keys = set(baseline.keys()) | set(current.keys())

    for key in all_keys:
        baseline_val = baseline.get(key, 0)
        current_val = current.get(key, 0)

        if isinstance(baseline_val, (int, float)) and isinstance(current_val, (int, float)):
            diff[key] = {
                "baseline": baseline_val,
                "current": current_val,
                "diff": current_val - baseline_val,
                "diff_pct": ((current_val - baseline_val) / baseline_val * 100) if baseline_val != 0 else 0
            }
        else:
            diff[key] = {
                "baseline": str(baseline_val),
                "current": str(current_val),
                "diff": None,
                "diff_pct": None
            }

    return diff


def identify_regressions(diff: Dict, score_threshold: float = -0.5, time_threshold: float = 0.1) -> List[Dict]:
    """识别退化点

    Args:
        diff: 差值字典
        score_threshold: 分数下降阈值（负值表示下降）
        time_threshold: 时间增加阈值（百分比）

    Returns:
        退化项列表
    """
    regressions = []

    # 分数指标（下降为退化）
    score_metrics = [
        "avg_total_score", "avg_relevance", "avg_efficiency",
        "avg_answer_quality", "avg_retrieval_quality"
    ]

    for metric in score_metrics:
        if metric in diff and diff[metric]["diff"] is not None:
            if diff[metric]["diff"] < score_threshold:
                regressions.append({
                    "type": "score_degradation",
                    "metric": metric,
                    "baseline": diff[metric]["baseline"],
                    "current": diff[metric]["current"],
                    "diff": diff[metric]["diff"],
                    "diff_pct": diff[metric]["diff_pct"],
                    "severity": "high" if diff[metric]["diff"] < -1.0 else "medium"
                })

    # 耗时指标（增加为退化）
    time_metrics = ["avg_time_ms", "max_time_ms"]

    for metric in time_metrics:
        if metric in diff and diff[metric]["diff"] is not None:
            if diff[metric]["diff_pct"] > time_threshold * 100:
                regressions.append({
                    "type": "time_increase",
                    "metric": metric,
                    "baseline": diff[metric]["baseline"],
                    "current": diff[metric]["current"],
                    "diff": diff[metric]["diff"],
                    "diff_pct": diff[metric]["diff_pct"],
                    "severity": "high" if diff[metric]["diff_pct"] > 30 else "medium"
                })

    # 成功率下降
    if "successful" in diff and "total_questions" in diff:
        baseline_rate = diff["successful"]["baseline"] / max(diff["total_questions"]["baseline"], 1) * 100
        current_rate = diff["successful"]["current"] / max(diff["total_questions"]["current"], 1) * 100
        if current_rate < baseline_rate - 5:  # 成功率下降超过5%
            regressions.append({
                "type": "success_rate_degradation",
                "metric": "success_rate",
                "baseline": f"{baseline_rate:.1f}%",
                "current": f"{current_rate:.1f}%",
                "diff": current_rate - baseline_rate,
                "diff_pct": ((current_rate - baseline_rate) / baseline_rate * 100) if baseline_rate != 0 else 0,
                "severity": "high"
            })

    return regressions


def compare_reports(
    baseline_path: str,
    current_results_or_path,
    output_path: str = None
) -> Dict:
    """对比两份测试报告

    Args:
        baseline_path: 基线测试结果路径
        current_results_or_path: 当前测试结果（dict）或路径（str）
        output_path: 输出报告路径（可选）

    Returns:
        对比结果字典
    """
    # 加载基线数据
    baseline_results = load_results(baseline_path)

    # 加载当前数据（可能是dict或path）
    if isinstance(current_results_or_path, dict):
        current_results = current_results_or_path
    elif current_results_or_path is None:
        raise ValueError("current_results_or_path 不能为 None")
    else:
        current_results = load_results(current_results_or_path)

    # 提取指标
    baseline_metrics = extract_summary_metrics(baseline_results)
    current_metrics = extract_summary_metrics(current_results)

    # 计算差值
    diff = calculate_diff(baseline_metrics, current_metrics)

    # 识别退化点
    regressions = identify_regressions(diff)

    # 构建对比结果
    current_file = os.path.basename(current_results_or_path) if isinstance(current_results_or_path, str) else "current_results"
    comparison = {
        "baseline_file": os.path.basename(baseline_path),
        "current_file": current_file,
        "baseline_time": baseline_metrics["test_time"],
        "current_time": current_metrics["test_time"],
        "baseline_commit": baseline_metrics["git_commit"],
        "current_commit": current_metrics["git_commit"],
        "baseline_metrics": baseline_metrics,
        "current_metrics": current_metrics,
        "diff": diff,
        "regressions": regressions,
        "regression_count": len(regressions),
        "comparison_time": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    }

    # 保存或输出报告
    if output_path:
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(comparison, f, ensure_ascii=False, indent=2)
        print(f"对比报告已保存到: {output_path}")

    return comparison


def generate_markdown_report(comparison: Dict, output_path: str = None) -> str:
    """生成 Markdown 格式的对比报告

    Args:
        comparison: 对比结果字典
        output_path: 可选的输出文件路径，如果提供则保存报告到文件

    Returns:
        Markdown 格式的对比报告字符串
    """
    lines = []

    # 头部
    lines.append("# RAG 测试对比报告")
    lines.append("")
    lines.append(f"**对比时间**: {comparison['comparison_time']}")
    lines.append("")

    # 版本信息
    lines.append("## 版本信息")
    lines.append("")
    lines.append("| 版本 | Git Commit | 测试时间 |")
    lines.append("|------|------------|----------|")
    lines.append(f"| 基线 | `{comparison['baseline_commit']}` | {comparison['baseline_time']} |")
    lines.append(f"| 当前 | `{comparison['current_commit']}` | {comparison['current_time']} |")
    lines.append("")

    # 汇总
    lines.append("## 测试汇总对比")
    lines.append("")
    lines.append("| 指标 | 基线 | 当前 | 差值 | 变化率 |")
    lines.append("|------|------|------|------|--------|")

    diff = comparison["diff"]

    # 基本统计
    for metric in ["total_questions", "successful", "failed"]:
        if metric in diff:
            d = diff[metric]
            lines.append(f"| {metric} | {d['baseline']} | {d['current']} | {d['diff']} | - |")

    lines.append("")

    # 分数指标对比
    lines.append("## 分数指标对比")
    lines.append("")

    score_metrics = [
        ("avg_total_score", "整体平均分"),
        ("avg_relevance", "相关性"),
        ("avg_efficiency", "效率"),
        ("avg_answer_quality", "答案质量"),
        ("avg_retrieval_quality", "检索质量")
    ]

    lines.append("| 指标 | 基线 | 当前 | 差值 | 变化率 | 趋势 |")
    lines.append("|------|------|------|------|--------|------|")

    for metric, name in score_metrics:
        if metric in diff and diff[metric]["diff"] is not None:
            d = diff[metric]
            trend = "📈" if d["diff"] > 0 else "📉" if d["diff"] < 0 else "➡️"
            diff_str = f"{d['diff']:+.2f}"
            pct_str = f"{d['diff_pct']:+.1f}%"
            lines.append(f"| {name} | {d['baseline']:.2f} | {d['current']:.2f} | {diff_str} | {pct_str} | {trend} |")

    lines.append("")

    # 耗时指标对比
    lines.append("## 耗时指标对比")
    lines.append("")

    time_metrics = [
        ("avg_time_ms", "平均耗时"),
        ("max_time_ms", "最大耗时"),
        ("min_time_ms", "最小耗时")
    ]

    lines.append("| 指标 | 基线(ms) | 当前(ms) | 差值(ms) | 变化率 | 趋势 |")
    lines.append("|------|----------|----------|----------|--------|------|")

    for metric, name in time_metrics:
        if metric in diff and diff[metric]["diff"] is not None:
            d = diff[metric]
            trend = "📈" if d["diff"] > 0 else "📉" if d["diff"] < 0 else "➡️"
            diff_str = f"{d['diff']:+.2f}"
            pct_str = f"{d['diff_pct']:+.1f}%"
            lines.append(f"| {name} | {d['baseline']:.2f} | {d['current']:.2f} | {diff_str} | {pct_str} | {trend} |")

    lines.append("")

    # 退化点分析
    lines.append("## 退化点分析")
    lines.append("")

    regressions = comparison["regressions"]
    if regressions:
        lines.append(f"**发现 {len(regressions)} 个退化点**")
        lines.append("")

        lines.append("| 退化类型 | 指标 | 基线 | 当前 | 变化 | 严重程度 |")
        lines.append("|----------|------|------|------|------|----------|")

        for reg in regressions:
            if reg["type"] == "score_degradation":
                type_name = "分数下降"
            elif reg["type"] == "time_increase":
                type_name = "耗时增加"
            elif reg["type"] == "success_rate_degradation":
                type_name = "成功率下降"
            else:
                type_name = reg["type"]

            severity = "🔴高" if reg["severity"] == "high" else "🟡中"
            lines.append(f"| {type_name} | {reg['metric']} | {reg['baseline']:.2f} | {reg['current']:.2f} | {reg['diff']:+.2f} | {severity} |")

        lines.append("")
        lines.append("### 退化详情")
        lines.append("")

        for i, reg in enumerate(regressions, 1):
            lines.append(f"**{i}. {reg['metric']}**")
            lines.append(f"- 类型: {reg['type']}")
            lines.append(f"- 基线: {reg['baseline']:.2f}")
            lines.append(f"- 当前: {reg['current']:.2f}")
            lines.append(f"- 变化: {reg['diff']:+.2f} ({reg['diff_pct']:+.1f}%)")
            lines.append("")
    else:
        lines.append("✅ **未发现明显退化点**")
        lines.append("")

    # 结论
    lines.append("## 结论")
    lines.append("")

    if regressions:
        high_severity = sum(1 for r in regressions if r["severity"] == "high")
        if high_severity > 0:
            lines.append(f"⚠️ **检测到 {high_severity} 个高严重度退化，建议尽快处理**")
        else:
            lines.append(f"⚠️ **检测到 {len(regressions)} 个退化点，建议关注**")
    else:
        lines.append("✅ **测试结果优于或等于基线，系统运行正常**")

    lines.append("")
    lines.append(f"*对比报告生成时间: {comparison['comparison_time']}*")

    report_content = "\n".join(lines)

    # 保存到文件
    if output_path:
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(report_content)
        print(f"对比报告已保存到: {output_path}")

    return report_content


def main():
    parser = argparse.ArgumentParser(description="对比两份 RAG 测试报告")
    parser.add_argument("--baseline", "-b", required=True, help="基线测试结果路径")
    parser.add_argument("--current", "-c", required=True, help="当前测试结果路径")
    parser.add_argument("--output", "-o", help="输出报告路径（可选）")
    parser.add_argument("--format", "-f", choices=["json", "markdown"], default="markdown",
                        help="输出格式（默认 markdown）")

    args = parser.parse_args()

    # 执行对比
    comparison = compare_reports(args.baseline, args.current, args.output)

    # 生成报告
    if args.format == "markdown":
        report = generate_markdown_report(comparison)
        print(report)
    else:
        print(json.dumps(comparison, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

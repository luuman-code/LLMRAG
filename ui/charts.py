# ui/charts.py
import plotly.graph_objects as go
from typing import List, Dict, Any, Optional


def create_multi_result_line_chart(
    results_list: List[Dict[str, Any]],
    labels: List[str],
    group_by_doc_type: bool = False
) -> go.Figure:
    """
    创建多文件折线图，用于对比多个测试结果

    Args:
        results_list: 测试结果字典列表，每个包含 summary 字段
        labels: 每个结果的标签名称列表
        group_by_doc_type: 是否按文档类型分组显示指标

    Returns:
        plotly.graph_objects.Figure 对象
    """
    # 指标配置
    metrics = [
        ("relevance", "相关性"),
        ("efficiency", "效率"),
        ("answer_quality", "答案质量"),
        ("retrieval_quality", "检索质量"),
        ("total_score", "总分"),
    ]

    # X轴标签
    x_labels = [m[1] for m in metrics]

    # 创建图形
    fig = go.Figure()

    # 检查是否按文档类型分组
    if group_by_doc_type:
        # 尝试从结果中提取按文档类型分组的数据
        for i, (result, label) in enumerate(zip(results_list, labels)):
            by_doc_type = result.get("by_doc_type", {})
            if by_doc_type:
                for doc_type, doc_summary in by_doc_type.items():
                    y_values = []
                    for metric_key, _ in metrics:
                        value = doc_summary.get(f"avg_{metric_key}" if metric_key != "total_score" else "avg_total_score", 0)
                        y_values.append(value)
                    trace_name = f"{label} - {doc_type}"
                    fig.add_trace(go.Scatter(
                        x=x_labels,
                        y=y_values,
                        mode='lines+markers',
                        name=trace_name,
                        line=dict(width=2),
                        marker=dict(size=8),
                        text=[f"{v:.2f}" for v in y_values],
                        hovertemplate='%{x}: %{text}<extra>%{fullData.name}</extra>'
                    ))
            else:
                # Fallback to summary if no doc_type data
                summary = result.get("summary", {})
                y_values = []
                for metric_key, _ in metrics:
                    value = summary.get(f"avg_{metric_key}" if metric_key != "total_score" else "avg_total_score", 0)
                    y_values.append(value)
                fig.add_trace(go.Scatter(
                    x=x_labels,
                    y=y_values,
                    mode='lines+markers',
                    name=label,
                    line=dict(width=2),
                    marker=dict(size=8),
                    text=[f"{v:.2f}" for v in y_values],
                    hovertemplate='%{x}: %{text}<extra>%{fullData.name}</extra>'
                ))
    else:
        # 为每个结果添加一条线
        for i, (result, label) in enumerate(zip(results_list, labels)):
            summary = result.get("summary", {})

            # 提取各指标的值
            y_values = []
            for metric_key, _ in metrics:
                value = summary.get(f"avg_{metric_key}" if metric_key != "total_score" else "avg_total_score", 0)
                y_values.append(value)

            fig.add_trace(go.Scatter(
                x=x_labels,
                y=y_values,
                mode='lines+markers',
                name=label,
                line=dict(width=2),
                marker=dict(size=8),
                text=[f"{v:.2f}" for v in y_values],
                hovertemplate='%{x}: %{text}<extra>%{fullData.name}</extra>'
            ))

    # 更新布局
    fig.update_layout(
        title=dict(
            text="历史测试结果对比",
            font=dict(size=18)
        ),
        xaxis=dict(
            title="指标",
            tickfont=dict(size=12),
            gridcolor='lightgray',
        ),
        yaxis=dict(
            title="分数",
            range=[0, 10],
            tickfont=dict(size=12),
            gridcolor='lightgray',
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=12)
        ),
        plot_bgcolor='white',
        hovermode='x unified',
        margin=dict(l=60, r=30, t=60, b=60),
        height=400,
    )

    return fig


def create_ab_line_chart(
    baseline_result: Dict[str, Any],
    treatment_result: Dict[str, Any],
    baseline_label: str = "Baseline",
    treatment_label: str = "Treatment",
    group_by_doc_type: bool = False
) -> go.Figure:
    """
    创建 A/B 对比折线图

    Args:
        baseline_result: Baseline 测试结果，包含 summary 字段
        treatment_result: Treatment 测试结果，包含 summary 字段
        baseline_label: Baseline 标签
        treatment_label: Treatment 标签
        group_by_doc_type: 是否按文档类型分组显示指标

    Returns:
        plotly.graph_objects.Figure 对象
    """
    # 指标配置
    metrics = [
        ("relevance", "相关性"),
        ("efficiency", "效率"),
        ("answer_quality", "答案质量"),
        ("retrieval_quality", "检索质量"),
        ("total_score", "总分"),
    ]

    x_labels = [m[1] for m in metrics]

    baseline_summary = baseline_result.get("summary", {})
    treatment_summary = treatment_result.get("summary", {})

    # 创建图形
    fig = go.Figure()

    if group_by_doc_type:
        # 按文档类型分组显示
        baseline_by_doc = baseline_result.get("by_doc_type", {})
        treatment_by_doc = treatment_result.get("by_doc_type", {})

        # Get all doc types from both results
        all_doc_types = set(baseline_by_doc.keys()) | set(treatment_by_doc.keys())

        for doc_type in sorted(all_doc_types):
            baseline_doc_summary = baseline_by_doc.get(doc_type, {})
            treatment_doc_summary = treatment_by_doc.get(doc_type, {})

            # 提取 Baseline 数据
            baseline_values = []
            for metric_key, _ in metrics:
                value = baseline_doc_summary.get(f"avg_{metric_key}" if metric_key != "total_score" else "avg_total_score", 0)
                baseline_values.append(value)

            # 提取 Treatment 数据
            treatment_values = []
            for metric_key, _ in metrics:
                value = treatment_doc_summary.get(f"avg_{metric_key}" if metric_key != "total_score" else "avg_total_score", 0)
                treatment_values.append(value)

            baseline_trace_name = f"{baseline_label} - {doc_type}"
            treatment_trace_name = f"{treatment_label} - {doc_type}"

            fig.add_trace(go.Scatter(
                x=x_labels,
                y=baseline_values,
                mode='lines+markers',
                name=baseline_trace_name,
                line=dict(color='#2E86AB', width=2),
                marker=dict(size=8),
                text=[f"{v:.2f}" for v in baseline_values],
                hovertemplate='%{x}: %{text}<extra>Baseline</extra>'
            ))

            fig.add_trace(go.Scatter(
                x=x_labels,
                y=treatment_values,
                mode='lines+markers',
                name=treatment_trace_name,
                line=dict(color='#A23B72', width=2),
                marker=dict(size=8),
                text=[f"{v:.2f}" for v in treatment_values],
                hovertemplate='%{x}: %{text}<extra>Treatment</extra>'
            ))
    else:
        # 提取 Baseline 数据
        baseline_values = []
        for metric_key, _ in metrics:
            value = baseline_summary.get(f"avg_{metric_key}" if metric_key != "total_score" else "avg_total_score", 0)
            baseline_values.append(value)

        # 提取 Treatment 数据
        treatment_values = []
        for metric_key, _ in metrics:
            value = treatment_summary.get(f"avg_{metric_key}" if metric_key != "total_score" else "avg_total_score", 0)
            treatment_values.append(value)

        # Baseline 线
        fig.add_trace(go.Scatter(
            x=x_labels,
            y=baseline_values,
            mode='lines+markers',
            name=baseline_label,
            line=dict(color='#2E86AB', width=2),
            marker=dict(size=8),
            text=[f"{v:.2f}" for v in baseline_values],
            hovertemplate='%{x}: %{text}<extra>Baseline</extra>'
        ))

        # Treatment 线
        fig.add_trace(go.Scatter(
            x=x_labels,
            y=treatment_values,
            mode='lines+markers',
            name=treatment_label,
            line=dict(color='#A23B72', width=2),
            marker=dict(size=8),
            text=[f"{v:.2f}" for v in treatment_values],
            hovertemplate='%{x}: %{text}<extra>Treatment</extra>'
        ))

    # 更新布局
    fig.update_layout(
        title=dict(
            text="A/B 测试结果对比",
            font=dict(size=18)
        ),
        xaxis=dict(
            title="指标",
            tickfont=dict(size=12),
            gridcolor='lightgray',
        ),
        yaxis=dict(
            title="分数",
            range=[0, 10],
            tickfont=dict(size=12),
            gridcolor='lightgray',
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=12)
        ),
        plot_bgcolor='white',
        hovermode='x unified',
        margin=dict(l=60, r=30, t=60, b=60),
        height=400,
    )

    return fig


def create_empty_chart(message: str = "请上传测试结果文件以查看对比图") -> go.Figure:
    """
    创建空图表占位图

    Args:
        message: 显示的消息

    Returns:
        plotly.graph_objects.Figure 对象
    """
    fig = go.Figure()

    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=14, color="gray")
    )

    fig.update_layout(
        title=dict(text="历史对比趋势图", font=dict(size=18)),
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        plot_bgcolor='white',
        height=400,
    )

    return fig


def plot_routing_accuracy_by_type(
    routing_results: Dict[str, Any],
    save_path: str = None
) -> go.Figure:
    """
    Plot routing accuracy for each document type

    Args:
        routing_results: Dictionary containing routing results with doc_type accuracy data.
                        Expected structure: {
                            "doc_types": ["type1", "type2", ...],
                            "accuracy": [0.85, 0.92, ...],
                            "total_routed": [...],
                            "correctly_routed": [...]
                        }
        save_path: Optional path to save the chart as HTML file

    Returns:
        plotly.graph_objects.Figure object
    """
    doc_types = routing_results.get("doc_types", [])
    accuracy = routing_results.get("accuracy", [])

    if not doc_types or not accuracy:
        fig = go.Figure()
        fig.add_annotation(
            text="No routing data available",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=14, color="gray")
        )
        fig.update_layout(
            title=dict(text="Routing Accuracy by Document Type", font=dict(size=18)),
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            plot_bgcolor='white',
            height=400,
        )
        return fig

    # Create bar chart for routing accuracy
    fig = go.Figure()

    # Add bars with color gradient based on accuracy
    colors = []
    for acc in accuracy:
        if acc >= 0.9:
            colors.append('#28a745')  # Green for high accuracy
        elif acc >= 0.7:
            colors.append('#ffc107')  # Yellow for medium
        else:
            colors.append('#dc3545')  # Red for low

    fig.add_trace(go.Bar(
        x=doc_types,
        y=accuracy,
        marker_color=colors,
        text=[f"{a:.1%}" for a in accuracy],
        textposition='outside',
        hovertemplate='<b>%{x}</b><br>Accuracy: %{text}<extra></extra>'
    ))

    # Update layout
    fig.update_layout(
        title=dict(
            text="Routing Accuracy by Document Type",
            font=dict(size=18)
        ),
        xaxis=dict(
            title="Document Type",
            tickfont=dict(size=12),
            gridcolor='lightgray',
        ),
        yaxis=dict(
            title="Accuracy",
            range=[0, 1.1],
            tickformat='.0%',
            tickfont=dict(size=12),
            gridcolor='lightgray',
        ),
        plot_bgcolor='white',
        hovermode='x unified',
        margin=dict(l=60, r=30, t=60, b=60),
        height=400,
    )

    if save_path:
        fig.write_html(save_path)

    return fig


def plot_cross_type_comparison(
    metrics_by_type: Dict[str, Dict[str, float]],
    save_path: str = None
) -> go.Figure:
    """
    Plot comparison of metrics across document types using grouped bar chart

    Args:
        metrics_by_type: Dictionary mapping document types to their metrics.
                        Example: {
                            "type1": {"relevance": 0.85, "efficiency": 0.90, ...},
                            "type2": {"relevance": 0.78, "efficiency": 0.82, ...},
                        }
        save_path: Optional path to save the chart as HTML file

    Returns:
        plotly.graph_objects.Figure object
    """
    if not metrics_by_type:
        fig = go.Figure()
        fig.add_annotation(
            text="No metrics data available for comparison",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=14, color="gray")
        )
        fig.update_layout(
            title=dict(text="Cross-Type Metrics Comparison", font=dict(size=18)),
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            plot_bgcolor='white',
            height=400,
        )
        return fig

    doc_types = list(metrics_by_type.keys())

    # Get all unique metrics from all doc types
    all_metrics = set()
    for type_metrics in metrics_by_type.values():
        all_metrics.update(type_metrics.keys())

    # Define metric display names (in Chinese)
    metric_names = {
        "relevance": "相关性",
        "efficiency": "效率",
        "answer_quality": "答案质量",
        "retrieval_quality": "检索质量",
        "total_score": "总分",
    }

    # Filter to only known metrics and sort
    metrics_list = [m for m in metric_names.keys() if m in all_metrics]
    metrics_labels = [metric_names.get(m, m) for m in metrics_list]

    # Define colors for each document type
    type_colors = [
        '#2E86AB', '#A23B72', '#28a745', '#ffc107', '#dc3545',
        '#6f42c1', '#17a2b8', '#fd7e14', '#20c997', '#e83e8c'
    ]

    # Create grouped bar chart
    fig = go.Figure()

    for i, doc_type in enumerate(doc_types):
        type_metrics = metrics_by_type[doc_type]
        values = [type_metrics.get(m, 0) for m in metrics_list]

        fig.add_trace(go.Bar(
            x=metrics_labels,
            y=values,
            name=doc_type,
            marker_color=type_colors[i % len(type_colors)],
            text=[f"{v:.2f}" for v in values],
            textposition='outside',
            hovertemplate=f'<b>{{doc_type}}</b><br>%{{x}}: %{{text}}<extra></extra>'.format(doc_type=doc_type)
        ))

    # Update layout
    fig.update_layout(
        title=dict(
            text="Cross-Type Metrics Comparison",
            font=dict(size=18)
        ),
        xaxis=dict(
            title="Metrics",
            tickfont=dict(size=12),
            gridcolor='lightgray',
        ),
        yaxis=dict(
            title="Score",
            range=[0, 10],
            tickfont=dict(size=12),
            gridcolor='lightgray',
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            font=dict(size=12)
        ),
        plot_bgcolor='white',
        barmode='group',
        hovermode='x unified',
        margin=dict(l=60, r=30, t=60, b=60),
        height=400,
    )

    if save_path:
        fig.write_html(save_path)

    return fig

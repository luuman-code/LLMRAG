# ui/web_ui.py
import gradio as gr
import os
import time
import json
from typing import List, Tuple, Dict, Any, Optional
from dataclasses import dataclass, field

from ui.charts import create_multi_result_line_chart, create_ab_line_chart, create_empty_chart
from storage.document_loader import DocumentLoader
from storage.text_splitter import TextSplitter
from storage.vector_store import VectorStore
from retrieval.query_rewrite import QueryRewrite
from retrieval.multi_retriever import MultiRetriever
from retrieval.coarse_ranker import CoarseRanker
from retrieval.fine_ranker import FineRanker
from retrieval.supplement import SupplementRetriever
from retrieval.hyde import HyDE
from generation.answer_gen import AnswerGenerator
from config import rag_config

# 导入测试模块
from tests.test_dataset_generator import TestDatasetGenerator
from tests.auto_scorer import ConfigurableScorer
from tests.auto_test_engine import AutoTestEngine
from tests.auto_report_generator import AutoReportGenerator
from tests.golden_dataset_manager import get_golden_manager


def _get_rag_pipeline():
    """延迟导入 RAGPipeline 以避免循环导入"""
    from main import RAGPipeline
    return RAGPipeline()


@dataclass
class RetrievalMetrics:
    """检索流程各环节耗时指标"""
    total_ms: float = 0.0
    hyde_decision_ms: float = 0.0
    query_rewrite_ms: float = 0.0
    multi_retrieve_ms: float = 0.0
    coarse_rank_ms: float = 0.0
    fine_rank_ms: float = 0.0
    supplement_ms: float = 0.0
    answer_gen_ms: float = 0.0
    # HyDE 相关状态
    hyde_triggered: bool = False
    hyde_query_type: str = ""
    hyde_document: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "总耗时": f"{self.total_ms:.0f}ms",
            "HyDE决策": f"{self.hyde_decision_ms:.0f}ms",
            "查询改写": f"{self.query_rewrite_ms:.0f}ms",
            "混合检索": f"{self.multi_retrieve_ms:.0f}ms",
            "粗排": f"{self.coarse_rank_ms:.0f}ms",
            "精排": f"{self.fine_rank_ms:.0f}ms",
            "补充检索": f"{self.supplement_ms:.0f}ms",
            "答案生成": f"{self.answer_gen_ms:.0f}ms",
            "HyDE触发": self.hyde_triggered,
            "HyDE查询类型": self.hyde_query_type,
        }

    def to_display_string(self) -> str:
        """转换为显示字符串"""
        lines = [
            f"总耗时: {self.total_ms:.0f}ms",
            f"  - HyDE决策: {self.hyde_decision_ms:.0f}ms (触发: {self.hyde_triggered}, 类型: {self.hyde_query_type})",
            f"  - 查询改写: {self.query_rewrite_ms:.0f}ms",
            f"  - 混合检索: {self.multi_retrieve_ms:.0f}ms",
            f"  - 粗排: {self.coarse_rank_ms:.0f}ms",
            f"  - 精排: {self.fine_rank_ms:.0f}ms",
            f"  - 补充检索: {self.supplement_ms:.0f}ms",
            f"  - 答案生成: {self.answer_gen_ms:.0f}ms",
        ]
        return "\n".join(lines)


@dataclass
class ChatResult:
    """聊天结果，包含答案、来源和耗时指标"""
    answer: str
    sources: List
    metrics: RetrievalMetrics = field(default_factory=RetrievalMetrics)


class RAGSystem:
    """RAG system for document question answering."""

    def __init__(self):
        self.vector_store = VectorStore()
        self.document_loader = DocumentLoader()
        self.text_splitter = TextSplitter()
        self.query_rewrite = QueryRewrite()
        self.multi_retriever = MultiRetriever(self.vector_store)
        self.coarse_ranker = CoarseRanker(self.vector_store)
        self.fine_ranker = FineRanker()
        self.supplement = SupplementRetriever()
        self.hyde = HyDE()
        self.answer_generator = AnswerGenerator()
        self.chat_history: List[Tuple[str, str]] = []

    def upload_file(self, file_path: str, progress_callback=None) -> str:
        """Load and index a document with progress tracking.

        Args:
            file_path: Path to the file to upload
            progress_callback: Optional callback function to report progress (progress_text, percentage)
        """
        try:
            start_time = time.time()
            file_name = os.path.basename(file_path)

            def update_progress(desc: str, percent: float):
                if progress_callback:
                    progress_callback(f"{desc} ({percent*100:.0f}%)", percent)

            # 阶段1: 加载文件
            update_progress("正在加载文件", 0.1)
            docs = self.document_loader.load(file_path)
            if not docs:
                return "文件中未找到内容。"

            # 阶段2: 文本分块
            update_progress("正在分块", 0.3)
            all_chunks = []
            all_metadatas = []
            total_docs = len(docs)

            for i, doc in enumerate(docs):
                chunk_dicts = self.text_splitter.split_text(doc.content, doc.metadata)
                chunks = [c['content'] for c in chunk_dicts]
                metadatas = [{
                    **doc.metadata,
                    "chunk_id": c.get('chunk_id', f"chunk_{j}"),
                    "heading": c.get('heading', ''),
                    "pre_context": c.get('pre_context', '')
                } for j, c in enumerate(chunk_dicts)]
                all_chunks.extend(chunks)
                all_metadatas.extend(metadatas)
                update_progress(f"正在分块 ({i+1}/{total_docs})", 0.3 + 0.3 * (i / max(total_docs, 1)))

            # 阶段3: 添加到向量库
            update_progress("正在生成向量", 0.7)
            self.vector_store.add_documents(all_chunks, all_metadatas)

            # 阶段4: 完成
            elapsed = time.time() - start_time
            update_progress("索引完成", 1.0)
            return f"成功索引 {len(all_chunks)} 个文本块：{file_name}\n耗时: {elapsed:.1f}秒"
        except Exception as e:
            return f"上传文件出错：{e}"

    def chat(self, query: str) -> ChatResult:
        """Process a query and return answer with sources and metrics."""
        metrics = RetrievalMetrics()
        overall_start = time.perf_counter()

        try:
            # 0. HyDE 查询类型判断 & 决策
            hyde_start = time.perf_counter()
            should_use_hyde = False
            hyde_query_type = None
            hyde_doc = None

            if rag_config.AUTO_HYDE_ENABLED:
                hyde_query_type = self.hyde.classify_query_type(query)
                should_use_hyde = (hyde_query_type == "reasoning")

            metrics.hyde_decision_ms = (time.perf_counter() - hyde_start) * 1000
            metrics.hyde_triggered = should_use_hyde
            metrics.hyde_query_type = hyde_query_type

            # 1. 查询改写
            rewrite_start = time.perf_counter()
            if should_use_hyde:
                hyde_doc = self.hyde.generate_hypothetical_doc(query)
                queries = [query, hyde_doc]
            else:
                queries = self.query_rewrite.rewrite(query)
            metrics.query_rewrite_ms = (time.perf_counter() - rewrite_start) * 1000
            metrics.hyde_document = hyde_doc if should_use_hyde else None

            # 2. 混合检索
            retrieve_start = time.perf_counter()
            candidates = self.multi_retriever.retrieve(queries, top_k=rag_config.TOP_K_RETRIEVAL)
            metrics.multi_retrieve_ms = (time.perf_counter() - retrieve_start) * 1000

            # 3. 粗排
            coarse_start = time.perf_counter()
            coarse_ranked = self.coarse_ranker.rank(query, candidates, top_k=rag_config.COARSE_TOP_K)
            coarse_docs = [doc for doc, _ in coarse_ranked]
            metrics.coarse_rank_ms = (time.perf_counter() - coarse_start) * 1000

            # 4. 精排
            fine_start = time.perf_counter()
            fine_ranked = self.fine_ranker.rank(query, coarse_docs)
            metrics.fine_rank_ms = (time.perf_counter() - fine_start) * 1000

            relevant_docs = [doc for doc in fine_ranked if doc['relevance_score'] >= rag_config.MIN_RELEVANCE_SCORE]

            # 5. 补充检索（可选）
            supplement_start = time.perf_counter()
            if self.supplement.should_retrieve(relevant_docs):
                expanded_query = self.supplement.expand_query(query, relevant_docs)
                if expanded_query != query:
                    additional = self.multi_retriever.retrieve([expanded_query], top_k=rag_config.TOP_K_RETRIEVAL)
                    additional_coarse = self.coarse_ranker.rank(query, additional, top_k=rag_config.COARSE_TOP_K)
                    additional_fine = self.fine_ranker.rank(query, [doc for doc, _ in additional_coarse])
                    relevant_docs.extend([doc for doc in additional_fine if doc['relevance_score'] >= rag_config.MIN_RELEVANCE_SCORE])
                    relevant_docs = relevant_docs[:rag_config.FINE_TOP_K * 2]
            metrics.supplement_ms = (time.perf_counter() - supplement_start) * 1000

            relevant_docs = sorted(relevant_docs, key=lambda x: x['relevance_score'], reverse=True)
            relevant_docs = relevant_docs[:rag_config.FINE_TOP_K]

            # 6. 答案生成
            gen_start = time.perf_counter()
            answer = self.answer_generator.generate(query, relevant_docs)
            metrics.answer_gen_ms = (time.perf_counter() - gen_start) * 1000

            # 计算总耗时
            metrics.total_ms = (time.perf_counter() - overall_start) * 1000

            sources = [(doc['content'][:100] + "...", doc['relevance_score'])
                       for doc in relevant_docs]

            self.chat_history.append((query, answer))

            return ChatResult(answer=answer, sources=sources, metrics=metrics)
        except Exception as e:
            metrics.total_ms = (time.perf_counter() - overall_start) * 1000
            return ChatResult(
                answer=f"处理查询出错：{e}",
                sources=[],
                metrics=metrics
            )

    def show_history(self) -> List:
        """Return chat history for display."""
        return self.chat_history

    def clear_history(self):
        """Clear chat history."""
        self.chat_history = []
        return "对话历史已清除。"

    def clear_knowledge_base(self):
        """Clear the vector store."""
        try:
            self.vector_store.delete_collection()
            return "知识库已清空。"
        except Exception as e:
            return f"清空知识库出错：{e}"


def create_web_ui():
    """Create the Gradio web interface."""
    rag = RAGSystem()
    rag_pipeline = _get_rag_pipeline()  # 使用完整的 RAG Pipeline 支持多索引和路由

    # 测试相关组件状态 - 使用 Python 变量存储
    _test_doc_path = {"path": ""}  # 闭包变量存储文件路径
    _test_doc_type = {"type": "policy"}  # 闭包变量存储文档类型
    _test_dataset = {"data": None}  # 闭包变量存储测试集
    _test_results = {"data": None}  # 闭包变量存储测试结果
    _ab_result = {"data": None}  # 闭包变量存储 A/B 测试结果
    _loaded_result_files = {"files": []}  # 闭包变量存储已加载的测试结果文件
    _golden_dataset = {"data": None, "pending": [], "approved": [], "rejected": []}  # 闭包变量存储黄金测试集

    def _get_existing_datasets():
        """获取 testRAG/datasets 目录下已有的测试集文件列表"""
        datasets_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "testRAG",
            "datasets"
        )
        if not os.path.exists(datasets_dir):
            return []
        files = [f for f in os.listdir(datasets_dir) if f.endswith('.json')]
        return files

    def _get_golden_dataset_choices():
        """获取黄金测试集目录下已有的测试集文件列表"""
        golden_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "testRAG",
            "golden_datasets"
        )
        choices = []
        if os.path.exists(golden_dir):
            for subdir in ["hyde_specialized", "supplement_specialized", "robustness_specialized"]:
                subdir_path = os.path.join(golden_dir, subdir)
                if os.path.exists(subdir_path):
                    for f in os.listdir(subdir_path):
                        if f.endswith('.json') and f != 'metadata.json':
                            choices.append(f"{subdir}/{f}")
        return choices

    def _get_existing_results():
        """获取 testRAG/results 目录下已有的测试结果文件列表"""
        results_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "testRAG",
            "results"
        )
        if not os.path.exists(results_dir):
            return []
        files = [f for f in os.listdir(results_dir) if f.startswith('test_results_') and f.endswith('.json')]
        # 按时间倒序排列
        files.sort(reverse=True)
        return files

    def _get_ab_results():
        """获取 testRAG/results 目录下已有的 A/B 测试结果文件列表"""
        results_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "testRAG",
            "results"
        )
        if not os.path.exists(results_dir):
            return []
        files = [f for f in os.listdir(results_dir) if f.startswith('ab_results_') and f.endswith('.json')]
        # 按时间倒序排列
        files.sort(reverse=True)
        return files

    def _get_test_results():
        """获取 testRAG/results 目录下已有的普通测试结果文件列表"""
        results_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "testRAG",
            "results"
        )
        if not os.path.exists(results_dir):
            return []
        files = [f for f in os.listdir(results_dir) if f.startswith('test_results_') and f.endswith('.json')]
        # 按时间倒序排列
        files.sort(reverse=True)
        return files

    def handle_load_testset(dataset_filename):
        """加载已有的测试集"""
        if not dataset_filename:
            return "请选择测试集文件"

        datasets_dir = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "testRAG",
            "datasets"
        )
        dataset_path = os.path.join(datasets_dir, dataset_filename)

        if not os.path.exists(dataset_path):
            return f"文件不存在: {dataset_filename}"

        try:
            with open(dataset_path, 'r', encoding='utf-8') as f:
                dataset = json.load(f)
            _test_dataset["data"] = dataset
            question_count = len(dataset.get('questions', []))
            return f"成功加载测试集: {dataset_filename}\n共 {question_count} 个问题"
        except Exception as e:
            return f"加载失败: {e}"

    def handle_testset_mode_change(mode):
        """切换测试集模式（生成新/使用已有/黄金测试集）"""
        if mode == "生成新测试集":
            return (
                gr.update(visible=True),   # new_testset_row
                gr.update(visible=True),   # generate_testset_btn
                gr.update(visible=False),  # existing_datasets
                gr.update(visible=False),  # load_testset_btn
                gr.update(visible=False),  # golden_focus_selector
                gr.update(visible=False)   # load_golden_btn
            )
        elif mode == "黄金测试集":
            return (
                gr.update(visible=False),  # new_testset_row
                gr.update(visible=False),  # generate_testset_btn
                gr.update(visible=False),  # existing_datasets
                gr.update(visible=False),  # load_testset_btn
                gr.update(visible=True),   # golden_focus_selector
                gr.update(visible=True)    # load_golden_btn
            )
        else:
            return (
                gr.update(visible=False),  # new_testset_row
                gr.update(visible=False),  # generate_testset_btn
                gr.update(visible=True),   # existing_datasets
                gr.update(visible=True),   # load_testset_btn
                gr.update(visible=False),  # golden_focus_selector
                gr.update(visible=False)   # load_golden_btn
            )

    with gr.Blocks(title="LLMRAG - 文档问答系统") as demo:
        gr.Markdown("# LLMRAG - 文档问答系统")

        with gr.Tabs():
            # Tab 1: 基础问答
            with gr.TabItem("基础问答"):
                with gr.Row():
                    with gr.Column(scale=1, min_width=250):
                        gr.Markdown("## 知识库管理")
                        file_input = gr.File(label="上传文档", file_types=[".pdf", ".txt", ".md", ".docx"])
                        doc_type_mode = gr.Radio(
                            ["手动设置", "自动设置"],
                            label="文档类型设置",
                            value="手动设置",
                            info="选择手动指定文档类型或由云端 LLM 自动识别"
                        )
                        doc_type_selector = gr.Dropdown(
                            label="文档类型",
                            choices=["policy", "faq", "manual", "report", "legal"],
                            value="policy",
                            info="选择要索引的文档类型",
                            interactive=True
                        )
                        upload_btn = gr.Button("索引文档", variant="primary")
                        upload_progress = gr.Textbox(label="索进进度", lines=3, interactive=False)
                        upload_status = gr.Textbox(label="状态", lines=2, interactive=False)

                        clear_btn = gr.Button("清空知识库", variant="stop")
                        clear_status = gr.Textbox(label="状态", lines=2, interactive=False)

                        gr.Markdown("## 对话历史")
                        history_btn = gr.Button("刷新历史")
                        clear_history_btn = gr.Button("清除历史")
                        history_output = gr.Chatbot(label="历史记录", height=300)

                    with gr.Column(scale=2):
                        gr.Markdown("## 问答交互")
                        query_input = gr.Textbox(label="输入问题", placeholder="请输入您的问题...", lines=3)
                        with gr.Row():
                            submit_btn = gr.Button("提交问题", variant="primary")
                            clear_chat_btn = gr.Button("清空当前", variant="secondary")

                        gr.Markdown("### 回答")
                        answer_output = gr.Textbox(label="答案", lines=8, interactive=False)

                        gr.Markdown("### 参考来源")
                        sources_output = gr.Dataframe(
                            headers=["序号", "内容预览", "相关性评分", "来源"],
                            datatype=["number", "str", "number", "str"],
                            interactive=False
                        )

                        # 存储完整来源数据的隐藏state
                        full_sources_state = gr.State(value=[])

                        # 选择查看完整文档内容
                        gr.Markdown("#### 文档详情")
                        with gr.Row():
                            source_selector = gr.Dropdown(
                                label="选择文档序号",
                                choices=[],
                                value=None,
                                interactive=True
                            )
                        source_detail_output = gr.JSON(
                            label="完整文档内容",
                            visible=True
                        )

                        # 来源选择器变化时更新详情显示
                        def update_source_detail(selected_idx, full_sources):
                            if selected_idx is None or not full_sources:
                                return {}
                            for src in full_sources:
                                if src.get("序号") == selected_idx:
                                    return src
                            return {}

                        gr.Markdown("### 耗时指标")
                        metrics_output = gr.Textbox(label="各环节耗时", lines=4, interactive=False)

                        gr.Markdown("### 路由决策")
                        routing_output = gr.Textbox(label="路由信息", lines=3, interactive=False)

                        gr.Markdown("### 反馈")
                        with gr.Row():
                            helpful_btn = gr.Button("👍 有帮助", variant="secondary")
                            not_helpful_btn = gr.Button("👎 没帮助", variant="secondary")
                        feedback_status = gr.Textbox(label="反馈状态", lines=1, interactive=False)

                        # Hidden state to store last pipeline trace for feedback
                        last_trace_state = gr.State(value=None)

            # Tab 2: 自动化测试
            with gr.TabItem("自动化测试"):
                gr.Markdown("## 自动化测试")

                with gr.Row():
                    # 左侧：配置面板
                    with gr.Column(scale=1, min_width=300):
                        gr.Markdown("### 1. 上传测试文档")
                        test_file_input = gr.File(
                            label="上传 .docx/.pdf/.md 文件",
                            file_types=[".docx", ".pdf", ".md"]
                        )
                        test_doc_name = gr.Textbox(
                            label="当前文档",
                            lines=1,
                            interactive=False,
                            placeholder="未选择文档"
                        )
                        test_doc_type_mode = gr.Radio(
                            ["手动设置", "自动设置"],
                            label="文档类型设置",
                            value="手动设置",
                            info="选择手动指定文档类型或由云端 LLM 自动识别"
                        )
                        test_doc_type_selector = gr.Dropdown(
                            label="文档类型",
                            choices=["policy", "faq", "manual", "report", "legal"],
                            value="policy",
                            info="选择测试文档的类型",
                            interactive=True
                        )

                        gr.Markdown("### 2. 生成/选择测试集")
                        testset_mode = gr.Radio(
                            ["生成新测试集", "使用已有测试集", "黄金测试集"],
                            label="测试集来源",
                            value="使用已有测试集"
                        )

                        # 生成新测试集选项
                        with gr.Row(visible=False) as new_testset_row:
                            num_questions = gr.Number(
                                label="问题数量",
                                value=20,
                                precision=0
                            )
                            gr.Markdown("**模型**: DeepSeek-v4-flash (云端)")
                        generate_testset_btn = gr.Button("生成测试集", variant="primary", visible=False)

                        # 使用已有测试集选项
                        existing_datasets = gr.Dropdown(
                            label="选择已有测试集",
                            choices=_get_existing_datasets(),
                            allow_custom_value=False,
                            visible=True
                        )
                        load_testset_btn = gr.Button("加载测试集", variant="primary", visible=True)

                        # 黄金测试集选项
                        golden_focus_selector = gr.Dropdown(
                            label="选择黄金测试集",
                            choices=["hyde_specialized", "supplement_specialized", "robustness_specialized"],
                            value="hyde_specialized",
                            visible=False
                        )
                        load_golden_btn = gr.Button("加载黄金测试集", variant="primary", visible=False)

                        testset_status = gr.Textbox(
                            label="状态",
                            lines=2,
                            interactive=False,
                            placeholder="等待操作..."
                        )

                        gr.Markdown("### 3. 评分器配置")
                        scoring_mode = gr.Radio(
                            ["本地LLM (qwen2.5:3b)", "云端LLM"],
                            label="评分模式",
                            value="本地LLM (qwen2.5:3b)",
                            interactive=True
                        )

                        # 本地模式配置
                        with gr.Group(visible=True) as local_config:
                            batch_size = gr.Number(
                                label="批次大小",
                                value=5,
                                precision=0,
                                interactive=True
                            )

                        # 云端模式配置
                        with gr.Group(visible=False) as cloud_config:
                            cloud_provider = gr.Dropdown(
                                label="云端提供商",
                                choices=["DeepSeek", "OpenAI", "Anthropic", "Gemini", "自定义"],
                                value="DeepSeek",
                                interactive=True
                            )
                            cloud_base_url = gr.Textbox(
                                label="API Base URL",
                                placeholder="https://api.deepseek.com/anthropic",
                                value="https://api.deepseek.com/anthropic",
                                lines=1,
                                interactive=True
                            )
                            cloud_api_key = gr.Textbox(
                                label="API Key",
                                placeholder="sk-...",
                                value="sk-4ae354108bc04a97bc3dd197f0e6cc00",
                                lines=1,
                                type="password",
                                interactive=True
                            )
                            cloud_model = gr.Textbox(
                                label="模型名称",
                                placeholder="deepseek-v4-flash",
                                value="deepseek-v4-flash",
                                lines=1,
                                interactive=True
                            )

                        gr.Markdown("### 4. 测试模式")
                        test_mode = gr.Radio(
                            ["普通测试", "A/B 对比测试", "目标驱动"],
                            label="测试模式",
                            value="普通测试",
                            info="普通测试: 单次测试 | A/B对比: 双配置对比 | 目标驱动: 单配置迭代优化"
                        )

                        # 普通测试配置
                        with gr.Group(visible=True) as regular_config_group:
                            gr.Markdown("**RAG 配置**")
                            regular_hyde = gr.Dropdown(
                                label="HYDE_STRATEGY",
                                choices=["v1", "v2"],
                                value="v2",
                                interactive=True
                            )
                            regular_has_answer = gr.Dropdown(
                                label="HAS_ANSWER_MODE",
                                choices=["keyword", "semantic", "hybrid"],
                                value="hybrid",
                                interactive=True
                            )
                            regular_num_variants = gr.Number(
                                label="NUM_QUERY_VARIANTS",
                                value=4,
                                precision=0,
                                interactive=True
                            )
                            regular_rrf_k = gr.Number(
                                label="RRF_K",
                                value=70,
                                precision=0,
                                interactive=True
                            )
                            regular_coarse_top_k = gr.Number(
                                label="COARSE_TOP_K",
                                value=12,
                                precision=0,
                                interactive=True
                            )
                            regular_fine_top_k = gr.Number(
                                label="FINE_TOP_K",
                                value=15,
                                precision=0,
                                interactive=True
                            )
                            regular_top_k_retrieval = gr.Number(
                                label="TOP_K_RETRIEVAL",
                                value=15,
                                precision=0,
                                info="每路检索返回数量，建议15-20",
                                interactive=True
                            )
                            regular_min_relevance_score = gr.Number(
                                label="MIN_RELEVANCE_SCORE",
                                value=0.5,
                                precision=2,
                                info="相关性阈值，建议0.5",
                                interactive=True
                            )
                            regular_auto_hyde = gr.Checkbox(
                                label="AUTO_HYDE_ENABLED (自动判断是否触发HyDE)",
                                value=True,
                                info="启用后，系统会根据查询类型自动判断是否触发HyDE（仅reasoning类型触发）；关闭后，将完全按照HYDE_STRATEGY配置执行",
                                interactive=True
                            )

                        # A/B 测试配置（默认隐藏）
                        with gr.Group(visible=False) as ab_config_group:
                            gr.Markdown("**配置**")
                            baseline_hyde = gr.Dropdown(
                                label="HYDE_STRATEGY",
                                choices=["v1", "v2"],
                                value="v1",
                                interactive=True
                            )
                            baseline_has_answer = gr.Dropdown(
                                label="HAS_ANSWER_MODE",
                                choices=["keyword", "semantic", "hybrid"],
                                value="hybrid",
                                interactive=True
                            )
                            baseline_num_variants = gr.Number(
                                label="NUM_QUERY_VARIANTS",
                                value=2,
                                precision=0,
                                interactive=True
                            )
                            baseline_rrf_k = gr.Number(
                                label="RRF_K",
                                value=60,
                                precision=0,
                                interactive=True
                            )
                            baseline_coarse_top_k = gr.Number(
                                label="COARSE_TOP_K",
                                value=8,
                                precision=0,
                                interactive=True
                            )
                            baseline_fine_top_k = gr.Number(
                                label="FINE_TOP_K",
                                value=8,
                                precision=0,
                                interactive=True
                            )
                            baseline_top_k_retrieval = gr.Number(
                                label="TOP_K_RETRIEVAL",
                                value=8,
                                precision=0,
                                interactive=True
                            )
                            baseline_min_relevance_score = gr.Number(
                                label="MIN_RELEVANCE_SCORE",
                                value=1.0,
                                precision=2,
                                interactive=True
                            )

                            with gr.Group(visible=True) as treatment_config_group:
                                gr.Markdown("---")
                                gr.Markdown("**Treatment 配置 (优化版本)**")
                                treatment_hyde = gr.Dropdown(
                                    label="HYDE_STRATEGY",
                                    choices=["v1", "v2"],
                                    value="v2",
                                    interactive=True
                                )
                                treatment_has_answer = gr.Dropdown(
                                    label="HAS_ANSWER_MODE",
                                    choices=["keyword", "semantic", "hybrid"],
                                    value="hybrid",
                                    interactive=True
                                )
                                treatment_num_variants = gr.Number(
                                    label="NUM_QUERY_VARIANTS",
                                    value=4,
                                    precision=0,
                                    interactive=True
                                )
                                treatment_rrf_k = gr.Number(
                                    label="RRF_K",
                                    value=70,
                                    precision=0,
                                    interactive=True
                                )
                                treatment_coarse_top_k = gr.Number(
                                    label="COARSE_TOP_K",
                                    value=12,
                                    precision=0,
                                    interactive=True
                                )
                                treatment_fine_top_k = gr.Number(
                                    label="FINE_TOP_K",
                                    value=15,
                                    precision=0,
                                    interactive=True
                                )
                                treatment_top_k_retrieval = gr.Number(
                                    label="TOP_K_RETRIEVAL",
                                    value=15,
                                    precision=0,
                                    interactive=True
                                )
                                treatment_min_relevance_score = gr.Number(
                                    label="MIN_RELEVANCE_SCORE",
                                    value=0.5,
                                    precision=2,
                                    interactive=True
                                )

                            ab_repetitions = gr.Number(
                                label="重复测试次数",
                                value=1,
                                precision=0,
                                interactive=True
                            )

                        gr.Markdown("### 6. 运行测试")
                        enable_full_trace = gr.Checkbox(
                            label="启用完整决策日志（包含 prompt、raw response、judgments 等调试信息）",
                            value=False,
                            info="启用后会记录更多调试信息，方便分析 LLM 决策过程"
                        )
                        enable_ml_training = gr.Checkbox(
                            label="启用ML训练数据自动生成",
                            value=False,
                            info="根据测试结果自动收集ML路由反馈并生成训练数据"
                        )
                        auto_retrain_ml = gr.Checkbox(
                            label="自动重训练ML模型",
                            value=False,
                            info="生成训练数据后自动重训练ML模型"
                        )
                        run_tests_btn = gr.Button("运行全部测试", variant="primary")
                        test_progress = gr.Textbox(
                            label="进度",
                            lines=3,
                            interactive=False,
                            placeholder="等待运行..."
                        )

                        gr.Markdown("### 7. 报告")
                        with gr.Row():
                            generate_report_btn = gr.Button("生成普通报告", variant="primary")
                            generate_ab_report_btn = gr.Button("生成 A/B 报告", variant="secondary")
                        # 从历史文件生成报告
                        gr.Markdown("**从历史文件生成报告**")
                        with gr.Row():
                            ab_result_dropdown = gr.Dropdown(
                                label="选择A/B测试结果文件",
                                choices=_get_ab_results(),
                                interactive=True,
                                info="选择已保存的A/B测试结果文件"
                            )
                            refresh_ab_results_btn = gr.Button("刷新列表", size="sm")
                            generate_report_from_file_btn = gr.Button("生成报告", variant="secondary")
                        view_report_btn = gr.Button("查看报告")
                        report_output = gr.Markdown(
                            value="*暂无报告*",
                            visible=True
                        )

                        gr.Markdown("### 8. 历史对比")
                        # 文件上传区域
                        file_upload = gr.File(
                            label="上传测试结果文件",
                            file_count="multiple",
                            type="filepath"
                        )
                        # 已加载文件列表
                        loaded_files_display = gr.JSON(
                            label="已加载文件",
                            value={}
                        )
                        # 图表展示
                        trend_plot = gr.Plot(label="趋势对比图")
                        # 清除所有文件按钮
                        clear_files_btn = gr.Button("清除所有已加载文件", variant="secondary")

                    # 右侧：测试结果
                    with gr.Column(scale=2):
                        gr.Markdown("### 测试结果详情")
                        test_results_output = gr.Dataframe(
                            headers=["ID", "问题", "回答", "评分"],
                            datatype=["number", "str", "str", "number"]
                        )
                        test_summary = gr.JSON(
                            label="测试汇总",
                            visible=True
                        )

            # Tab 3: 黄金测试集审核
            with gr.TabItem("黄金测试集审核"):
                gr.Markdown("## 黄金测试集审核")
                gr.Markdown("管理和审核经过人工标注的黄金测试问题")

                with gr.Row():
                    # 左侧：工具栏和筛选
                    with gr.Column(scale=1, min_width=300):
                        gr.Markdown("### 工具栏")
                        with gr.Row():
                            generate_golden_btn = gr.Button("生成测试集", variant="primary")
                            export_approved_btn = gr.Button("导出已审核", variant="secondary")

                        gr.Markdown("#### 导入已有测试集")
                        golden_dataset_selector = gr.Dropdown(
                            label="选择黄金测试集",
                            choices=_get_golden_dataset_choices(),
                            allow_custom_value=False
                        )
                        import_golden_btn = gr.Button("加载", variant="secondary")

                        gr.Markdown("#### 生成参数")
                        golden_focus_filter = gr.Dropdown(
                            label="Focus 类型",
                            choices=["HyDE", "Supplement", "Robustness"],  # 移除 "All"，生成时必须指定
                            value="HyDE"
                        )
                        golden_status_filter = gr.Dropdown(
                            label="状态",
                            choices=["All", "待审核", "已通过", "已拒绝"],
                            value="待审核"
                        )
                        golden_category_filter = gr.Dropdown(
                            label="类别",
                            choices=["All", "basic_info", "topic_related", "comprehensive", "advanced"],
                            value="All",
                            multiselect=True
                        )
                        golden_difficulty_filter = gr.Dropdown(
                            label="难度",
                            choices=["All", "easy", "medium", "hard"],
                            value="All",
                            multiselect=True
                        )

                        golden_status = gr.Textbox(
                            label="状态",
                            lines=2,
                            interactive=False,
                            placeholder="等待操作..."
                        )

                    # 右侧：数据表格
                    with gr.Column(scale=2):
                        gr.Markdown("### 问题列表")
                        golden_questions_table = gr.Dataframe(
                            headers=["ID", "问题", "Category", "Difficulty", "HyDE Trigger", "Supplement Trigger", "Status"],
                            datatype=["number", "str", "str", "str", "bool", "bool", "str"],
                            interactive=True
                        )

                        # 批量操作
                        with gr.Row():
                            batch_approve_btn = gr.Button("批量通过", variant="primary")
                            batch_reject_btn = gr.Button("批量拒绝", variant="stop")
                            select_all_btn = gr.Button("全选")

                        # 详情编辑面板
                        gr.Markdown("### 详情编辑")
                        edit_question_id = gr.Textbox(label="问题ID", interactive=False)
                        edit_question = gr.Textbox(label="问题内容", lines=2)
                        edit_hyde_trigger = gr.Checkbox(label="期望 HyDE 触发")
                        edit_supplement_trigger = gr.Checkbox(label="期望 Supplement 触发")
                        edit_notes = gr.Textbox(label="审核备注", lines=2)
                        edit_status = gr.Radio(
                            ["pending", "approved", "rejected"],
                            label="状态",
                            value="pending"
                        )
                        with gr.Row():
                            save_edit_btn = gr.Button("保存修改", variant="primary")
                            clear_edit_btn = gr.Button("清空编辑", variant="secondary")

        # 基础问答 Tab 事件处理
        def handle_upload(file, doc_type_mode, doc_type):
            if not file:
                yield "", "未提供文件"
                return

            file_name = file.name
            try:
                # 根据模式决定 doc_type：自动设置时传 None 以触发云端 LLM 分类
                effective_doc_type = None if doc_type_mode == "自动设置" else doc_type

                yield "正在索引文档... (10%)", ""
                result = rag_pipeline.index_document(file_name, doc_type=effective_doc_type)

                if result.get("success"):
                    chunk_count = result.get("chunk_count", 0)
                    indexed_doc_type = result.get("doc_type", doc_type if doc_type_mode == "手动设置" else "自动识别")
                    classification_reason = result.get("classification_reason", "")
                    mode_str = "手动设置" if doc_type_mode == "手动设置" else "云端 LLM 自动识别"

                    # 构建状态消息，包含分类理由
                    status_msg = f"成功索引 {chunk_count} 个文本块（类型：{mode_str} → '{indexed_doc_type}'）"
                    if classification_reason:
                        status_msg += f"\n分类理由：{classification_reason}"
                    status_msg += f"\n文件：{os.path.basename(file_name)}"

                    yield "索引完成 (100%)", status_msg
                else:
                    yield "", f"索引失败：{result.get('message', '未知错误')}"
            except Exception as e:
                yield "", f"上传文件出错：{e}"

        def handle_chat(query):
            if not query or not query.strip():
                return "请输入问题。", [], "", "", None
            result = rag_pipeline.query(query)

            # 格式化路由决策信息
            routing_info = ""
            route_decision = result.pipeline_trace.get("route_decision")
            if route_decision:
                routing_info = (
                    f"文档类型: {route_decision.get('doc_type', 'unknown')}\n"
                    f"置信度: {route_decision.get('confidence', 'unknown')}\n"
                    f"原因: {route_decision.get('reason', 'N/A')}"
                )
            else:
                routing_info = "未进行路由决策（单索引模式）"

            # 转换 sources 格式以适应 Dataframe (序号, 内容预览, 相关性评分, 来源)
            sources = []
            full_sources = []
            for i, src in enumerate(result.sources, 1):
                content_preview = src.get('content', '')[:100] + "..."
                sources.append((i, content_preview, src.get('relevance_score', 0), src.get('source', 'Unknown')))
                # 保存完整数据供点击查看
                full_sources.append({
                    "序号": i,
                    "内容": src.get('content', ''),
                    "相关性评分": src.get('relevance_score', 0),
                    "来源": src.get('source', 'Unknown'),
                    "has_answer": src.get('has_answer', 'N')
                })

            # 格式化耗时指标
            stages = result.pipeline_trace.get("stages", {})
            metrics_str = f"总耗时: {stages.get('total_ms', 0):.0f}ms"
            if 'hyde_ms' in stages:
                metrics_str += f"\nHyDE决策: {stages.get('hyde_ms', 0):.0f}ms"
            if 'rewrite_ms' in stages:
                metrics_str += f"\n查询改写: {stages.get('rewrite_ms', 0):.0f}ms"
            if 'retrieval_ms' in stages:
                metrics_str += f"\n混合检索: {stages.get('retrieval_ms', 0):.0f}ms"
            if 'coarse_rank_ms' in stages:
                metrics_str += f"\n粗排: {stages.get('coarse_rank_ms', 0):.0f}ms"
            if 'fine_rank_ms' in stages:
                metrics_str += f"\n精排: {stages.get('fine_rank_ms', 0):.0f}ms"
            if 'supplement_ms' in stages:
                metrics_str += f"\n补充检索: {stages.get('supplement_ms', 0):.0f}ms"
            if 'generation_ms' in stages:
                metrics_str += f"\n答案生成: {stages.get('generation_ms', 0):.0f}ms"

            # 返回 trace 用于反馈, source_detail_output 显示第一个文档的完整内容供快速查看
            first_source_detail = full_sources[0] if full_sources else {}
            selector_choices = [src["序号"] for src in full_sources]
            return result.answer, sources, full_sources, metrics_str, routing_info, result.pipeline_trace, first_source_detail, gr.update(choices=selector_choices, value=selector_choices[0] if selector_choices else None)

        def handle_helpful(query, pipeline_trace):
            """处理用户点击"有帮助"按钮"""
            if not pipeline_trace:
                return "请先提交问题后再反馈"
            result = rag_pipeline.record_explicit_feedback(query, is_helpful=True, pipeline_trace=pipeline_trace)
            if result.get("success"):
                return "感谢您的反馈！"
            return f"反馈失败: {result.get('message', '未知错误')}"

        def handle_not_helpful(query, pipeline_trace):
            """处理用户点击"没帮助"按钮"""
            if not pipeline_trace:
                return "请先提交问题后再反馈"
            result = rag_pipeline.record_explicit_feedback(query, is_helpful=False, pipeline_trace=pipeline_trace)
            if result.get("success"):
                return "感谢您的反馈，我们会改进！"
            return f"反馈失败: {result.get('message', '未知错误')}"

        def handle_history():
            return rag.show_history()

        def handle_clear_history():
            rag.clear_history()
            return []

        def handle_clear_chat():
            return "", "", [], "", "", None, {}, gr.update(choices=[], value=None)

        upload_btn.click(handle_upload, inputs=[file_input, doc_type_mode, doc_type_selector], outputs=[upload_progress, upload_status])

        # 根据文档类型设置模式启用/禁用下拉框
        def handle_doc_type_mode_change(mode):
            return gr.Dropdown(interactive=(mode == "手动设置"))

        doc_type_mode.change(
            fn=handle_doc_type_mode_change,
            inputs=[doc_type_mode],
            outputs=[doc_type_selector]
        )

        clear_btn.click(lambda: rag_pipeline.clear_index(), outputs=[clear_status])
        history_btn.click(handle_history, outputs=[history_output])
        clear_history_btn.click(handle_clear_history, outputs=[history_output])
        submit_btn.click(handle_chat, inputs=[query_input], outputs=[answer_output, sources_output, full_sources_state, metrics_output, routing_output, last_trace_state, source_detail_output, source_selector])
        clear_chat_btn.click(handle_clear_chat, outputs=[query_input, answer_output, sources_output, metrics_output, routing_output, last_trace_state])

        query_input.submit(handle_chat, inputs=[query_input], outputs=[answer_output, sources_output, full_sources_state, metrics_output, routing_output, last_trace_state, source_detail_output, source_selector])

        # 来源选择器变化时更新详情显示
        source_selector.change(
            fn=update_source_detail,
            inputs=[source_selector, full_sources_state],
            outputs=[source_detail_output]
        )

        # 反馈按钮事件
        helpful_btn.click(
            fn=handle_helpful,
            inputs=[query_input, last_trace_state],
            outputs=[feedback_status]
        )
        not_helpful_btn.click(
            fn=handle_not_helpful,
            inputs=[query_input, last_trace_state],
            outputs=[feedback_status]
        )

        # 自动化测试 Tab 事件处理
        def handle_test_file_upload(file):
            if not file:
                _test_doc_path["path"] = ""
                return "未选择文档"
            try:
                # 处理 Gradio File 对象
                if hasattr(file, 'name'):
                    file_path = file.name
                elif isinstance(file, dict) and 'name' in file:
                    file_path = file['name']
                else:
                    file_path = str(file)
                _test_doc_path["path"] = file_path
                return os.path.basename(file_path)
            except Exception as e:
                _test_doc_path["path"] = ""
                return f"错误: {str(e)}"

        def handle_generate_testset(num_q):
            doc_path = _test_doc_path["path"]
            if not doc_path:
                return "未选择文档"

            try:
                # 使用云端 LLM (deepseek-v4-flash) 生成测试集
                generator = TestDatasetGenerator(use_cloud=True)
                dataset = generator.generate(
                    document_path=doc_path,
                    num_questions=int(num_q),
                    model="deepseek-v4-flash"
                )
                _test_dataset["data"] = dataset
                return f"成功生成 {len(dataset.get('questions', []))} 个测试问题"
            except Exception as e:
                import traceback
                return f"生成失败: {e}\n\n详情: {traceback.format_exc()[-500:]}"

        def handle_run_tests(
                test_mode, scoring_mode, batch_size,
                cloud_provider, cloud_base_url, cloud_api_key, cloud_model,
                regular_hyde, regular_has_answer, regular_num_variants,
                regular_rrf_k, regular_coarse_top_k, regular_fine_top_k,
                regular_top_k_retrieval, regular_min_relevance_score, regular_auto_hyde,
                baseline_hyde, baseline_has_answer, baseline_num_variants,
                baseline_rrf_k, baseline_coarse_top_k, baseline_fine_top_k,
                baseline_top_k_retrieval, baseline_min_relevance_score,
                treatment_hyde, treatment_has_answer, treatment_num_variants,
                treatment_rrf_k, treatment_coarse_top_k, treatment_fine_top_k,
                treatment_top_k_retrieval, treatment_min_relevance_score,
                ab_repetitions, enable_full_trace,
                test_doc_type_mode, test_doc_type
            ):
            """运行测试（支持普通测试、A/B对比测试和目标驱动工作流）

            通过 inputs 参数接收组件值，确保 Gradio 正确同步客户端状态
            """
            # 调试日志：显示接收到的参数
            import logging
            debug_logger = logging.getLogger("debug")
            debug_logger.info(f"[DEBUG] handle_run_tests 接收到的普通测试配置:")
            debug_logger.info(f"[DEBUG]   regular_hyde={regular_hyde}, regular_has_answer={regular_has_answer}")
            debug_logger.info(f"[DEBUG]   regular_num_variants={regular_num_variants}, regular_rrf_k={regular_rrf_k}")
            debug_logger.info(f"[DEBUG]   regular_coarse_top_k={regular_coarse_top_k}, regular_fine_top_k={regular_fine_top_k}")
            debug_logger.info(f"[DEBUG]   regular_top_k_retrieval={regular_top_k_retrieval}, regular_min_relevance_score={regular_min_relevance_score}")
            debug_logger.info(f"[DEBUG]   regular_auto_hyde={regular_auto_hyde}")

            # 直接使用传入的参数值
            test_mode_val = test_mode
            mode = scoring_mode
            batch = batch_size
            cloud_provider_val = cloud_provider
            cloud_url = cloud_base_url
            cloud_key = cloud_api_key
            cloud_model_val = cloud_model

            regular_hyde_val = regular_hyde
            regular_has_answer_val = regular_has_answer
            regular_num_variants_val = int(regular_num_variants)
            regular_rrf_k_val = int(regular_rrf_k)
            regular_coarse_top_k_val = int(regular_coarse_top_k)
            regular_fine_top_k_val = int(regular_fine_top_k)
            regular_top_k_retrieval_val = int(regular_top_k_retrieval)
            regular_min_relevance_score_val = float(regular_min_relevance_score)
            regular_auto_hyde_val = regular_auto_hyde

            baseline_hyde_val = baseline_hyde
            baseline_has_answer_val = baseline_has_answer
            baseline_num_variants_val = int(baseline_num_variants)
            baseline_rrf_k_val = int(baseline_rrf_k)
            baseline_coarse_top_k_val = int(baseline_coarse_top_k)
            baseline_fine_top_k_val = int(baseline_fine_top_k)
            baseline_top_k_retrieval_val = int(baseline_top_k_retrieval)
            baseline_min_relevance_score_val = float(baseline_min_relevance_score)

            treatment_hyde_val = treatment_hyde
            treatment_has_answer_val = treatment_has_answer
            treatment_num_variants_val = int(treatment_num_variants)
            treatment_rrf_k_val = int(treatment_rrf_k)
            treatment_coarse_top_k_val = int(treatment_coarse_top_k)
            treatment_fine_top_k_val = int(treatment_fine_top_k)
            treatment_top_k_retrieval_val = int(treatment_top_k_retrieval)
            treatment_min_relevance_score_val = float(treatment_min_relevance_score)

            ab_repetitions_val = int(ab_repetitions)
            enable_full_trace_val = enable_full_trace
            enable_ml_training_val = enable_ml_training
            auto_retrain_ml_val = auto_retrain_ml

            doc_path = _test_doc_path["path"]
            test_doc_type_val = test_doc_type if test_doc_type_mode == "手动设置" else None
            dataset = _test_dataset["data"]
            if not dataset:
                return "请先加载或生成测试集"

            try:
                # 创建 RAG pipeline 和评分器
                rag_pipeline = _get_rag_pipeline()
                scorer = ConfigurableScorer()

                if "本地" in mode:
                    scorer.set_local_mode(batch_size=int(batch))
                else:
                    # 云端模式配置
                    if not cloud_url or not cloud_key or not cloud_model_val:
                        return "请填写完整的云端API配置信息"

                    # 根据提供商设置合适的 base_url
                    if cloud_provider_val == "OpenAI" and not cloud_url:
                        base_url = "https://api.openai.com/v1"
                    elif cloud_provider_val == "Anthropic" and not cloud_url:
                        base_url = "https://api.anthropic.com"
                    elif cloud_provider_val == "Gemini" and not cloud_url:
                        base_url = "https://generativelanguage.googleapis.com/v1"
                    else:
                        base_url = cloud_url

                    scorer.set_cloud_mode(
                        provider=cloud_provider_val,
                        base_url=base_url,
                        api_key=cloud_key,
                        model=cloud_model_val
                    )

                # 索引测试文档
                if doc_path:
                    rag_pipeline.index_document(doc_path, doc_type=test_doc_type_val)

                # 创建测试引擎
                engine = AutoTestEngine(
                    rag_system=rag_pipeline,
                    scorer=scorer,
                    enable_full_trace=enable_full_trace_val,
                    enable_ml_training=enable_ml_training_val,
                    auto_retrain_ml=auto_retrain_ml_val
                )

                if "A/B" in test_mode_val:
                    # ========== A/B 对比测试 ==========
                    # 构建 baseline 配置
                    baseline_config = {
                        "HYDE_STRATEGY": baseline_hyde_val,
                        "HAS_ANSWER_MODE": baseline_has_answer_val,
                        "NUM_QUERY_VARIANTS": baseline_num_variants_val,
                        "RRF_K": baseline_rrf_k_val,
                        "COARSE_TOP_K": baseline_coarse_top_k_val,
                        "FINE_TOP_K": baseline_fine_top_k_val,
                        "TOP_K_RETRIEVAL": baseline_top_k_retrieval_val,
                        "MIN_RELEVANCE_SCORE": baseline_min_relevance_score_val
                    }

                    # 构建 treatment 配置
                    treatment_config = {
                        "HYDE_STRATEGY": treatment_hyde_val,
                        "HAS_ANSWER_MODE": treatment_has_answer_val,
                        "NUM_QUERY_VARIANTS": treatment_num_variants_val,
                        "RRF_K": treatment_rrf_k_val,
                        "COARSE_TOP_K": treatment_coarse_top_k_val,
                        "FINE_TOP_K": treatment_fine_top_k_val,
                        "TOP_K_RETRIEVAL": treatment_top_k_retrieval_val,
                        "MIN_RELEVANCE_SCORE": treatment_min_relevance_score_val
                    }

                    # 运行 A/B 测试
                    ab_result = engine.run_ab_test(
                        test_dataset=dataset,
                        baseline_config=baseline_config,
                        treatment_config=treatment_config,
                        test_documents=[doc_path] if doc_path else None,
                        repetitions=ab_repetitions_val,
                        enable_full_trace=enable_full_trace_val
                    )

                    # 保存 A/B 结果
                    _ab_result["data"] = ab_result
                    _test_results["data"] = None  # 清除普通测试结果

                    # 保存 A/B 测试结果到文件
                    base_dir = os.path.dirname(os.path.dirname(__file__))
                    results_dir = os.path.join(base_dir, "testRAG", "results")
                    scores_dir = os.path.join(base_dir, "testRAG", "scores")
                    os.makedirs(results_dir, exist_ok=True)
                    os.makedirs(scores_dir, exist_ok=True)
                    from datetime import datetime
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

                    # 保存完整 A/B 结果
                    ab_results_path = os.path.join(results_dir, f"ab_results_{timestamp}.json")
                    with open(ab_results_path, 'w', encoding='utf-8') as f:
                        json.dump(ab_result.to_dict(), f, ensure_ascii=False, indent=2)

                    # 保存 A/B 评分结果（分别保存 baseline 和 treatment）
                    baseline_scores = ab_result.baseline_results.get("scores", {})
                    treatment_scores = ab_result.treatment_results.get("scores", {})

                    baseline_scores_path = os.path.join(scores_dir, f"ab_baseline_scores_{timestamp}.json")
                    with open(baseline_scores_path, 'w', encoding='utf-8') as f:
                        json.dump(baseline_scores, f, ensure_ascii=False, indent=2)

                    treatment_scores_path = os.path.join(scores_dir, f"ab_treatment_scores_{timestamp}.json")
                    with open(treatment_scores_path, 'w', encoding='utf-8') as f:
                        json.dump(treatment_scores, f, ensure_ascii=False, indent=2)

                    return (f"A/B 对比测试完成!\n\n"
                            f"Baseline 配置: {baseline_config}\n\n"
                            f"Treatment 配置: {treatment_config}\n\n"
                            f"结果文件:\n- {ab_results_path}\n"
                            f"- {baseline_scores_path}\n"
                            f"- {treatment_scores_path}\n\n"
                            f"请点击「生成 A/B 报告」查看对比结果。")

                elif "目标驱动" in test_mode_val:
                    # ========== 目标驱动工作流测试 ==========
                    from tests.auto_test_engine import SingleConfigWorkflow, TargetMetrics

                    # 构建初始配置（使用 Baseline 配置）
                    initial_config = {
                        "HYDE_STRATEGY": baseline_hyde_val,
                        "HAS_ANSWER_MODE": baseline_has_answer_val,
                        "NUM_QUERY_VARIANTS": baseline_num_variants_val,
                        "RRF_K": baseline_rrf_k_val,
                        "COARSE_TOP_K": baseline_coarse_top_k_val,
                        "FINE_TOP_K": baseline_fine_top_k_val,
                        "MIN_RELEVANCE_SCORE": baseline_min_relevance_score_val,
                    }

                    # 创建目标指标配置
                    targets = TargetMetrics()

                    # 创建目标驱动工作流
                    workflow = SingleConfigWorkflow(
                        test_engine=engine,
                        targets=targets,
                        max_iterations=5  # 目标驱动模式默认迭代次数
                    )

                    # 运行工作流
                    result = workflow.run(
                        test_dataset=dataset,
                        initial_config=initial_config,
                        test_documents=[doc_path] if doc_path else None,
                        repetitions=ab_repetitions_val if ab_repetitions_val else 1
                    )

                    # 保存工作流结果
                    from datetime import datetime
                    base_dir = os.path.dirname(os.path.dirname(__file__))
                    workflow_result_path = os.path.join(
                        os.path.join(base_dir, "testRAG", "results"),
                        f"target_workflow_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
                    )
                    with open(workflow_result_path, 'w', encoding='utf-8') as f:
                        json.dump(result, f, ensure_ascii=False, indent=2)

                    # 汇总信息
                    summary_lines = [
                        f"目标驱动工作流测试完成!",
                        f"",
                        f"模式: 目标驱动迭代优化",
                        f"总迭代次数: {result.get('total_iterations', 0)}",
                        f"最终结论: {result.get('final_verdict', 'UNKNOWN')}",
                        f"终止原因: {result.get('termination_reason', 'N/A')}",
                        f"",
                        f"初始配置: {initial_config}",
                        f"最终配置: {result.get('final_config', {})}",
                        f"最佳指标: {result.get('best_metrics', {})}",
                    ]

                    # 添加每次迭代的指标
                    for iter_info in result.get("iterations", []):
                        gap_eval = iter_info.get("gap_evaluation", {})
                        achieved = gap_eval.get("achieved", [])
                        far = gap_eval.get("far", [])
                        summary_lines.append(
                            f"  迭代{iter_info['iteration']}: "
                            f"达成={achieved if achieved else '无'}, "
                            f"未达成={far if far else '无'}"
                        )

                    summary_lines.extend([
                        f"",
                        f"完整结果已保存到:",
                        f"{workflow_result_path}",
                        f"",
                        f"提示: 目标驱动模式使用单配置迭代优化，效率更高。",
                        f"如需A/B对比测试，请使用命令行: python run_llm_workflow.py --mode auto"
                    ])

                    return "\n".join(summary_lines)

                else:
                    # ========== 普通测试 ==========
                    # 构建普通测试配置
                    regular_config = {
                        "HYDE_STRATEGY": regular_hyde_val,
                        "HAS_ANSWER_MODE": regular_has_answer_val,
                        "NUM_QUERY_VARIANTS": regular_num_variants_val,
                        "RRF_K": regular_rrf_k_val,
                        "COARSE_TOP_K": regular_coarse_top_k_val,
                        "FINE_TOP_K": regular_fine_top_k_val,
                        "TOP_K_RETRIEVAL": regular_top_k_retrieval_val,
                        "MIN_RELEVANCE_SCORE": regular_min_relevance_score_val,
                        "AUTO_HYDE_ENABLED": regular_auto_hyde_val
                    }

                    # 调试日志：显示构建的 regular_config
                    debug_logger.info(f"[DEBUG] 构建的 regular_config: {regular_config}")

                    # 应用配置覆盖
                    from tests.auto_test_engine import _apply_config_overrides, _restore_config, _get_rag_config_snapshot, _get_git_commit_sha
                    original_config = _apply_config_overrides(regular_config)
                    debug_logger.info(f"[DEBUG] _apply_config_overrides 后的 rag_config 快照: {_get_rag_config_snapshot()}")
                    try:
                        # 运行测试
                        results = engine.run_full_test(dataset)

                        # 在配置覆盖期间获取快照（此时配置是正确的）
                        from datetime import datetime
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        if "metadata" not in results:
                            results["metadata"] = {}
                        results["metadata"]["version_snapshot"] = {
                            "git_commit": _get_git_commit_sha(),
                            "test_time": timestamp,
                            "rag_config": _get_rag_config_snapshot()
                        }
                    finally:
                        # 恢复原始配置
                        _restore_config(original_config)

                    # 保存结果（不再重复添加 version_snapshot）
                    results_path = engine.save_results(results, add_version_snapshot=False)
                    scores_path = engine.save_scores()

                    # 存储结果到闭包变量
                    _test_results["data"] = results
                    _ab_result["data"] = None  # 清除 A/B 测试结果

                    return f"完成! 测试结果已保存到:\n{results_path}"

            except Exception as e:
                import traceback
                return f"测试失败: {e}\n\n详情: {traceback.format_exc()[-500:]}"

        def handle_generate_report():
            results = _test_results["data"]
            dataset = _test_dataset["data"]
            if not results:
                return "*请先运行测试*"

            try:
                # 确定路径
                base_dir = os.path.dirname(os.path.dirname(__file__))
                results_dir = os.path.join(base_dir, "testRAG", "results")
                scores_dir = os.path.join(base_dir, "testRAG", "scores")
                reports_dir = os.path.join(base_dir, "testRAG", "reports")

                # 获取元数据：优先从results获取，其次从dataset获取
                metadata = results.get("metadata", {}) if results else {}
                if not metadata and dataset:
                    metadata = dataset.get("metadata", {})

                # 添加questions到metadata（报告生成器需要）
                if dataset and "questions" in dataset:
                    metadata["questions"] = dataset["questions"]
                elif results and "test_results" in results:
                    # 从test_results中提取问题信息用于统计
                    metadata["questions"] = [
                        {
                            "question_id": r.get("question_id"),
                            "category": r.get("category", ""),
                            "difficulty": r.get("difficulty", ""),
                            "question_type": r.get("question_type", ""),
                            "rag_stage": r.get("rag_stage", "")
                        }
                        for r in results["test_results"]
                    ]

                metadata["scoring_mode"] = "local"
                metadata["document_types"] = {}

                # 构建报告
                generator = AutoReportGenerator()

                # 创建临时文件用于报告生成
                import tempfile
                from datetime import datetime
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

                with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
                    json.dump(metadata, f, ensure_ascii=False)
                    temp_metadata_path = f.name

                with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
                    json.dump(results, f, ensure_ascii=False)
                    temp_results_path = f.name

                temp_scores_path = None
                temp_dataset_path = None
                report_output_path = os.path.join(reports_dir, f"report_{timestamp}.md")
                try:
                    # 尝试从结果中提取 scores
                    if "scores" in results:
                        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
                            json.dump(results["scores"], f, ensure_ascii=False)
                            temp_scores_path = f.name

                    # 保存完整dataset用于增强分析
                    if dataset and "questions" in dataset:
                        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
                            json.dump(dataset, f, ensure_ascii=False)
                            temp_dataset_path = f.name

                    report = generator.generate(
                        metadata_path=temp_metadata_path,
                        results_path=temp_results_path,
                        scores_path=temp_scores_path,
                        dataset_path=temp_dataset_path,
                        output_path=report_output_path
                    )
                finally:
                    import tempfile
                    os.unlink(temp_metadata_path)
                    os.unlink(temp_results_path)
                    if temp_scores_path:
                        os.unlink(temp_scores_path)
                    if temp_dataset_path:
                        os.unlink(temp_dataset_path)

                return report + f"\n\n*报告已保存到: `{report_output_path}`*"
            except Exception as e:
                return f"*报告生成失败: {e}*"

        def handle_generate_ab_report():
            """生成 A/B 对比测试报告"""
            ab_result = _ab_result["data"]
            if not ab_result:
                return "*请先运行 A/B 对比测试*"

            try:
                from datetime import datetime
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

                base_dir = os.path.dirname(os.path.dirname(__file__))
                reports_dir = os.path.join(base_dir, "testRAG", "reports")
                os.makedirs(reports_dir, exist_ok=True)
                report_output_path = os.path.join(reports_dir, f"ab_test_report_{timestamp}.md")

                generator = AutoReportGenerator()
                report = generator.generate_ab_report(ab_result, report_output_path)

                return report + f"\n\n*报告已保存到: `{report_output_path}`*"
            except Exception as e:
                import traceback
                return f"*A/B 报告生成失败: {e}*\n\n详情: {traceback.format_exc()[-500:]}"

        def handle_generate_report_from_file(filename):
            """从历史A/B测试结果文件生成报告

            Args:
                filename: 选择的文件名
            """
            if not filename:
                return "*请选择A/B测试结果文件*"

            try:
                base_dir = os.path.dirname(os.path.dirname(__file__))
                results_dir = os.path.join(base_dir, "testRAG", "results")
                reports_dir = os.path.join(base_dir, "testRAG", "reports")
                os.makedirs(reports_dir, exist_ok=True)

                file_path = os.path.join(results_dir, filename)
                if not os.path.exists(file_path):
                    return f"*文件不存在: {filename}*"

                # 加载测试结果
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)

                # 检查是否是有效的A/B测试结果
                if "comparison" not in data:
                    return f"*文件格式错误: 不是有效的A/B测试结果文件*"

                # 构建ABTestResult对象（会重新计算comparison）
                from tests.auto_test_engine import ABTestResult
                baseline_results = data.get("baseline_results", {})
                treatment_results = data.get("treatment_results", {})
                baseline_config = data.get("baseline_config", {})
                treatment_config = data.get("treatment_config", {})
                repetitions = data.get("repetitions", 1)

                ab_result = ABTestResult(
                    baseline_results=baseline_results,
                    treatment_results=treatment_results,
                    baseline_config=baseline_config,
                    treatment_config=treatment_config,
                    repetitions=repetitions
                )

                # 生成报告
                from datetime import datetime
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                report_output_path = os.path.join(reports_dir, f"ab_test_report_{timestamp}.md")

                generator = AutoReportGenerator()
                report = generator.generate_ab_report(ab_result, report_output_path)

                return report + f"\n\n*报告已保存到: `{report_output_path}`*"
            except Exception as e:
                import traceback
                return f"*报告生成失败: {e}*\n\n详情: {traceback.format_exc()[-500:]}"

        def handle_compare_two_results(comparison_mode, baseline_filename, current_filename):
            """对比两个历史测试结果

            Args:
                comparison_mode: 对比模式 ("普通测试对比" 或 "A/B 测试对比")
                baseline_filename: 基线结果文件名
                current_filename: 对比结果文件名
            """
            if not baseline_filename:
                return "*请选择基线结果文件*"
            if not current_filename:
                return "*请选择对比结果文件*"

            try:
                results_dir = os.path.join(
                    os.path.dirname(os.path.dirname(__file__)),
                    "testRAG",
                    "results"
                )

                # 加载基线结果
                baseline_path = os.path.join(results_dir, baseline_filename)
                if not os.path.exists(baseline_path):
                    return f"*基线文件不存在: {baseline_filename}*"
                with open(baseline_path, 'r', encoding='utf-8') as f:
                    baseline_data = json.load(f)

                # 加载对比结果
                current_path = os.path.join(results_dir, current_filename)
                if not os.path.exists(current_path):
                    return f"*对比文件不存在: {current_filename}*"
                with open(current_path, 'r', encoding='utf-8') as f:
                    current_data = json.load(f)

                # 生成报告保存路径
                from datetime import datetime
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                compare_output_dir = os.path.join(
                    os.path.dirname(os.path.dirname(__file__)),
                    "testRAG",
                    "reports"
                )
                os.makedirs(compare_output_dir, exist_ok=True)

                if "A/B" in comparison_mode:
                    # ========== A/B 测试对比 ==========
                    # baseline_data 和 current_data 应该是 ABTestResult 格式
                    # 即包含 baseline_results, treatment_results, comparison 等字段

                    from tests.auto_report_generator import AutoReportGenerator
                    from tests.auto_test_engine import ABTestResult

                    # 如果是 A/B 测试，需要构建 ABTestResult 对象
                    # 尝试直接使用数据中的 comparison（如果已计算）
                    if "comparison" in baseline_data and "comparison" in current_data:
                        # 数据已经是 ABTestResult 格式
                        baseline_results = baseline_data.get("baseline_results", {})
                        treatment_results = baseline_data.get("treatment_results", {})
                        baseline_config = baseline_data.get("baseline_config", {})
                        treatment_config = baseline_data.get("treatment_config", {})
                        repetitions = baseline_data.get("repetitions", 1)

                        ab_result = ABTestResult(
                            baseline_results=baseline_results,
                            treatment_results=treatment_results,
                            baseline_config=baseline_config,
                            treatment_config=treatment_config,
                            repetitions=repetitions
                        )

                        generator = AutoReportGenerator()
                        compare_output_path = os.path.join(compare_output_dir, f"ab_compare_{timestamp}.md")
                        report = generator.generate_ab_report(ab_result, compare_output_path)

                        return report + f"\n\n*报告已保存到: `{compare_output_path}`*"
                    else:
                        return f"*文件格式错误: 选择的文件不是有效的 A/B 测试结果*\n\n文件应包含 'comparison' 字段"

                else:
                    # ========== 普通测试对比 ==========
                    from tests.compare_reports import compare_reports, generate_markdown_report

                    compare_output_path = os.path.join(compare_output_dir, f"compare_{timestamp}.md")

                    comparison = compare_reports(baseline_path, current_path, None)

                    # 生成对比报告并保存
                    report = generate_markdown_report(comparison, compare_output_path)

                    return report + f"\n\n*报告已保存到: `{compare_output_path}`*"

            except Exception as e:
                import traceback
                return f"*对比失败: {e}*\n\n详情: {traceback.format_exc()[-500:]}"

        def update_results_table(results):
            if not results or "test_results" not in results:
                return [], {}

            rows = []
            test_results = results.get("test_results", [])
            scores_map = {}
            if "scores" in results and "scores" in results["scores"]:
                for s in results["scores"]["scores"]:
                    scores_map[s["question_id"]] = s.get("total_score", 0)

            for r in test_results:
                q_id = r.get("question_id", 0)
                rows.append([
                    q_id,
                    r.get("question", "")[:50] + "..." if len(r.get("question", "")) > 50 else r.get("question", ""),
                    r.get("answer", "")[:50] + "..." if len(r.get("answer", "")) > 50 else r.get("answer", ""),
                    scores_map.get(q_id, "N/A")
                ])

            summary = results.get("summary", {})
            return rows, summary

        def handle_scoring_mode_change(mode):
            """切换评分模式时更新配置面板可见性"""
            if "本地" in mode:
                return gr.update(visible=True), gr.update(visible=False)
            else:
                return gr.update(visible=False), gr.update(visible=True)

        def handle_test_mode_change(mode):
            """切换测试模式时更新配置面板可见性"""
            if "A/B" in mode:
                # A/B 对比模式：显示 A/B 配置和 Treatment 配置，隐藏普通配置
                return gr.update(visible=False), gr.update(visible=True), gr.update(visible=True)
            elif "目标驱动" in mode:
                # 目标驱动模式：显示 A/B 配置，隐藏 Treatment 配置，隐藏普通配置
                return gr.update(visible=False), gr.update(visible=True), gr.update(visible=False)
            else:
                # 普通模式：显示普通配置，隐藏 A/B 配置
                return gr.update(visible=True), gr.update(visible=False), gr.update(visible=False)

        def handle_file_load(files):
            """处理文件加载，更新已加载文件列表和图表"""
            if not files:
                return {}, create_empty_chart("请上传测试结果文件以查看对比图")

            results_dir = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "testRAG",
                "results"
            )

            loaded_files = []
            results_list = []
            labels = []

            for file_path in files:
                # 获取文件名
                file_name = os.path.basename(file_path)

                # 构建完整路径
                if not os.path.isabs(file_path):
                    full_path = os.path.join(results_dir, file_name)
                else:
                    full_path = file_path
                    file_name = os.path.basename(file_path)

                if not os.path.exists(full_path):
                    continue

                try:
                    with open(full_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)

                    # 检查是否是有效的测试结果文件
                    if "summary" in data or "baseline_results" in data:
                        loaded_files.append({
                            "name": file_name,
                            "path": full_path
                        })

                        # 处理 A/B 测试结果：同时提取 baseline 和 treatment
                        if "baseline_results" in data and "summary" not in data:
                            # A/B 测试结果，提取 baseline 和 treatment 的 summary
                            base_label = file_name.replace("ab_results_", "").replace(".json", "")

                            baseline_summary = {
                                "summary": data["baseline_results"].get("summary", {})
                            }
                            results_list.append(baseline_summary)
                            labels.append(f"Baseline ({base_label})")

                            treatment_summary = {
                                "summary": data["treatment_results"].get("summary", {})
                            }
                            results_list.append(treatment_summary)
                            labels.append(f"Treatment ({base_label})")
                        elif "summary" in data:
                            # 普通测试结果
                            results_list.append(data)
                            if file_name.startswith("test_results_"):
                                label = file_name.replace("test_results_", "").replace(".json", "")
                            else:
                                label = file_name.replace(".json", "")
                            labels.append(label)
                except Exception:
                    continue

            # 更新闭包变量
            _loaded_result_files["files"] = loaded_files

            # 构建显示数据
            display_data = {f"file_{i+1}": f["name"] for i, f in enumerate(loaded_files)}

            # 生成图表
            if not results_list:
                return display_data, create_empty_chart("未找到有效的测试结果文件")

            fig = create_multi_result_line_chart(results_list, labels)

            return display_data, fig

        def handle_clear_files():
            """清除所有已加载文件"""
            _loaded_result_files["files"] = []
            return {}, create_empty_chart("请上传测试结果文件以查看对比图")

        def handle_remove_file(file_index: int):
            """移除指定索引的文件"""
            files = _loaded_result_files["files"]
            if 0 <= file_index < len(files):
                files.pop(file_index)

            results_dir = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "testRAG",
                "results"
            )

            loaded_files = []
            results_list = []
            labels = []

            for f in files:
                full_path = f["path"]
                if not os.path.exists(full_path):
                    continue

                try:
                    with open(full_path, 'r', encoding='utf-8') as fp:
                        data = json.load(fp)

                    if "summary" in data or "baseline_results" in data:
                        loaded_files.append(f)
                        results_list.append(data)
                        file_name = f["name"]
                        if file_name.startswith("test_results_"):
                            label = file_name.replace("test_results_", "").replace(".json", "")
                        elif file_name.startswith("ab_results_"):
                            label = file_name.replace("ab_results_", "").replace(".json", "")
                        else:
                            label = file_name.replace(".json", "")
                        labels.append(label)
                except Exception:
                    continue

            _loaded_result_files["files"] = loaded_files

            display_data = {f"file_{i+1}": f["name"] for i, f in enumerate(loaded_files)}

            if not results_list:
                return display_data, create_empty_chart("请上传测试结果文件以查看对比图")

            fig = create_multi_result_line_chart(results_list, labels)
            return display_data, fig

        # 测试文档上传
        test_file_input.change(
            handle_test_file_upload,
            inputs=[test_file_input],
            outputs=[test_doc_name]
        )

        # 测试文档类型设置模式切换
        def handle_test_doc_type_mode_change(mode):
            return gr.Dropdown(interactive=(mode == "手动设置"))

        test_doc_type_mode.change(
            fn=handle_test_doc_type_mode_change,
            inputs=[test_doc_type_mode],
            outputs=[test_doc_type_selector]
        )

        # 评分模式切换
        scoring_mode.change(
            handle_scoring_mode_change,
            inputs=[scoring_mode],
            outputs=[local_config, cloud_config]
        )

        # 测试模式切换（普通测试 / A/B 对比测试 / LLM工作流）
        test_mode.change(
            handle_test_mode_change,
            inputs=[test_mode],
            outputs=[regular_config_group, ab_config_group, treatment_config_group]
        )

        # 测试集模式切换
        testset_mode.change(
            handle_testset_mode_change,
            inputs=[testset_mode],
            outputs=[new_testset_row, generate_testset_btn, existing_datasets, load_testset_btn, golden_focus_selector, load_golden_btn]
        )

        # 加载已有测试集
        load_testset_btn.click(
            handle_load_testset,
            inputs=[existing_datasets],
            outputs=[testset_status]
        )

        # 加载黄金测试集（Tab 2）
        def handle_load_golden_testset(focus):
            """从 Tab 2 加载黄金测试集"""
            try:
                focus_map = {
                    "hyde_specialized": "hyde",
                    "supplement_specialized": "supplement",
                    "robustness_specialized": "robustness"
                }
                focus_param = focus_map.get(focus, "hyde")

                manager = get_golden_manager()
                dataset = manager.get_golden_dataset(focus_param)

                questions = dataset.get("questions", [])
                if not questions:
                    return f"黄金测试集（{focus}）为空，请先在 Tab 3 生成"

                _test_dataset["data"] = dataset
                return f"成功加载黄金测试集（{focus}）: {len(questions)} 个问题"

            except Exception as e:
                return f"加载失败: {e}"

        # Tab 2 黄金测试集加载按钮
        load_golden_btn.click(
            handle_load_golden_testset,
            inputs=[golden_focus_selector],
            outputs=[testset_status]
        )

        # 生成测试集
        generate_testset_btn.click(
            handle_generate_testset,
            inputs=[num_questions],
            outputs=[testset_status]
        )

        # 运行测试 - 通过 inputs 传递所有组件值，确保 Gradio 正确同步
        run_tests_btn.click(
            handle_run_tests,
            inputs=[
                test_mode, scoring_mode, batch_size,
                cloud_provider, cloud_base_url, cloud_api_key, cloud_model,
                regular_hyde, regular_has_answer, regular_num_variants,
                regular_rrf_k, regular_coarse_top_k, regular_fine_top_k,
                regular_top_k_retrieval, regular_min_relevance_score, regular_auto_hyde,
                baseline_hyde, baseline_has_answer, baseline_num_variants,
                baseline_rrf_k, baseline_coarse_top_k, baseline_fine_top_k,
                baseline_top_k_retrieval, baseline_min_relevance_score,
                treatment_hyde, treatment_has_answer, treatment_num_variants,
                treatment_rrf_k, treatment_coarse_top_k, treatment_fine_top_k,
                treatment_top_k_retrieval, treatment_min_relevance_score,
                ab_repetitions, enable_full_trace,
                test_doc_type_mode, test_doc_type_selector
            ],
            outputs=[test_progress]
        )

        # 生成 A/B 报告
        generate_ab_report_btn.click(
            handle_generate_ab_report,
            inputs=[],
            outputs=[report_output]
        )

        # 生成普通报告
        generate_report_btn.click(
            handle_generate_report,
            inputs=[],
            outputs=[report_output]
        )

        # 从历史文件生成A/B报告
        generate_report_from_file_btn.click(
            handle_generate_report_from_file,
            inputs=[ab_result_dropdown],
            outputs=[report_output]
        )

        # 刷新A/B结果文件列表
        refresh_ab_results_btn.click(
            lambda: {"choices": _get_ab_results()},
            outputs=[ab_result_dropdown]
        )

        # 动态文件加载 - 历史对比趋势图
        file_upload.upload(
            handle_file_load,
            inputs=[file_upload],
            outputs=[loaded_files_display, trend_plot]
        )

        # 清除所有文件
        clear_files_btn.click(
            handle_clear_files,
            inputs=[],
            outputs=[loaded_files_display, trend_plot]
        )

        # ========== Tab 3: 黄金测试集审核 ==========

        def handle_generate_golden_dataset(focus):
            """生成黄金测试集"""
            doc_path = _test_doc_path["path"]
            if not doc_path:
                return "请先在「自动化测试」Tab 中上传测试文档", []

            try:
                # 转换 focus 格式
                focus_map = {
                    "HyDE": "hyde",
                    "Supplement": "supplement",
                    "Robustness": "robustness"
                }
                focus_param = focus_map.get(focus, "hyde")

                # 使用云端 LLM 生成测试集
                generator = TestDatasetGenerator(use_cloud=True)
                dataset = generator.generate(
                    document_path=doc_path,
                    num_questions=20,
                    model="deepseek-v4-flash",
                    focus=focus_param
                )

                # 存储到闭包变量
                questions = dataset.get("questions", [])
                _golden_dataset["data"] = dataset
                _golden_dataset["focus"] = focus_param  # 保存 focus 类型
                _golden_dataset["pending"] = [q.copy() for q in questions]
                _golden_dataset["approved"] = []
                _golden_dataset["rejected"] = []

                # 更新表格数据
                table_data = _build_golden_table_data(_golden_dataset["pending"])

                return f"成功生成 {len(questions)} 个测试问题（待审核）", table_data

            except Exception as e:
                import traceback
                return f"生成失败: {e}\n\n详情: {traceback.format_exc()[-500:]}", []

        def handle_load_golden_dataset(focus):
            """加载已有黄金测试集"""
            try:
                focus_map = {
                    "hyde_specialized": "hyde",
                    "supplement_specialized": "supplement",
                    "robustness_specialized": "robustness"
                }
                focus_param = focus_map.get(focus, "hyde")

                manager = get_golden_manager()
                dataset = manager.get_golden_dataset(focus_param)

                questions = dataset.get("questions", [])
                if not questions:
                    return "该黄金测试集为空", []

                # 按状态分类
                pending = [q for q in questions if q.get("status") != "approved"]
                approved = [q for q in questions if q.get("status") == "approved"]
                rejected = [q for q in questions if q.get("status") == "rejected"]

                _golden_dataset["data"] = dataset
                _golden_dataset["focus"] = focus_param  # 保存 focus 类型
                _golden_dataset["pending"] = pending
                _golden_dataset["approved"] = approved
                _golden_dataset["rejected"] = rejected

                table_data = _build_golden_table_data(pending)

                return f"加载 {len(questions)} 个问题（待审核: {len(pending)}, 已通过: {len(approved)}, 已拒绝: {len(rejected)}）", table_data

            except Exception as e:
                return f"加载失败: {e}", []

        def _build_golden_table_data(questions):
            """构建黄金测试集表格数据"""
            table_data = []
            for q in questions:
                table_data.append([
                    q.get("question_id", 0),
                    q.get("question", "")[:50] + "..." if len(q.get("question", "")) > 50 else q.get("question", ""),
                    q.get("category", ""),
                    q.get("difficulty", ""),
                    q.get("expected_hyde_trigger", False),
                    q.get("expected_supplement_trigger", False),
                    q.get("status", "pending")
                ])
            return table_data

        def handle_filter_golden(focus, status, categories, difficulties):
            """筛选黄金测试集"""
            if not _golden_dataset["data"]:
                return []

            all_questions = _golden_dataset["data"].get("questions", [])

            # 按 focus 筛选
            if focus != "All":
                focus_map = {"HyDE": "hyde", "Supplement": "supplement", "Robustness": "robustness"}
                focus_param = focus_map.get(focus, None)
                if focus_param:
                    all_questions = [q for q in all_questions if q.get("focus") == focus_param]

            # 按状态筛选
            status_map = {"待审核": "pending", "已通过": "approved", "已拒绝": "rejected"}
            if status != "All":
                status_param = status_map.get(status, "pending")
                all_questions = [q for q in all_questions if q.get("status") == status_param]

            # 按类别筛选
            if categories and "All" not in categories:
                all_questions = [q for q in all_questions if q.get("category") in categories]

            # 按难度筛选
            if difficulties and "All" not in difficulties:
                all_questions = [q for q in all_questions if q.get("difficulty") in difficulties]

            return _build_golden_table_data(all_questions)

        def handle_batch_approve(selected_indices):
            """批量通过"""
            if not selected_indices:
                return "请先选择要通过的问题", _golden_dataset.get("pending", [])

            pending = _golden_dataset.get("pending", [])
            approved = _golden_dataset.get("approved", [])

            approved_questions = []
            remaining_pending = []

            for i, q in enumerate(pending):
                if i in selected_indices:
                    q_copy = q.copy()
                    q_copy["status"] = "approved"
                    q_copy["audit_info"] = {
                        "audited_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "notes": "批量审核通过"
                    }
                    approved_questions.append(q_copy)
                else:
                    remaining_pending.append(q)

            _golden_dataset["pending"] = remaining_pending
            _golden_dataset["approved"].extend(approved_questions)

            table_data = _build_golden_table_data(remaining_pending)

            return f"已通过 {len(approved_questions)} 个问题", table_data

        def handle_batch_reject(selected_indices):
            """批量拒绝"""
            if not selected_indices:
                return "请先选择要拒绝的问题", _golden_dataset.get("pending", [])

            pending = _golden_dataset.get("pending", [])
            rejected = _golden_dataset.get("rejected", [])

            rejected_questions = []
            remaining_pending = []

            for i, q in enumerate(pending):
                if i in selected_indices:
                    q_copy = q.copy()
                    q_copy["status"] = "rejected"
                    q_copy["audit_info"] = {
                        "audited_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                        "notes": "批量审核拒绝"
                    }
                    rejected_questions.append(q_copy)
                else:
                    remaining_pending.append(q)

            _golden_dataset["pending"] = remaining_pending
            _golden_dataset["rejected"].extend(rejected_questions)

            table_data = _build_golden_table_data(remaining_pending)

            return f"已拒绝 {len(rejected_questions)} 个问题", table_data

        def handle_select_all():
            """全选所有待审核问题"""
            pending = _golden_dataset.get("pending", [])
            return list(range(len(pending)))

        def handle_export_golden():
            """导出已审核的黄金测试集"""
            try:
                manager = get_golden_manager()

                # 收集所有已通过的问题
                all_questions = []
                all_questions.extend(_golden_dataset.get("approved", []))
                all_questions.extend(_golden_dataset.get("pending", []))  # 也导出待审核的

                if not all_questions:
                    return "没有可导出的问题"

                # 获取 focus 类型（优先从数据集获取，否则使用存储的值）
                focus = _golden_dataset.get("data", {}).get("metadata", {}).get("focus")
                if not focus:
                    focus = _golden_dataset.get("focus", "hyde")

                # 直接使用单一 focus 保存所有问题
                path = manager.save_approved(all_questions, focus)

                return f"已导出到:\n{path}"

            except Exception as e:
                import traceback
                return f"导出失败: {e}\n\n详情: {traceback.format_exc()[-500:]}"

        def handle_import_golden(selection):
            """从下拉框选择加载黄金测试集"""
            try:
                if not selection:
                    return "请先选择一个黄金测试集", []

                # 解析选择，格式为 "subdir/filename.json"
                parts = selection.split("/")
                if len(parts) != 2:
                    return f"无效的选择: {selection}", []

                subdir, filename = parts
                focus_map = {
                    "hyde_specialized": "hyde",
                    "supplement_specialized": "supplement",
                    "robustness_specialized": "robustness"
                }
                focus_param = focus_map.get(subdir, "hyde")

                # 构建完整路径
                golden_dir = os.path.join(
                    os.path.dirname(os.path.dirname(__file__)),
                    "testRAG",
                    "golden_datasets",
                    subdir,
                    filename
                )

                manager = get_golden_manager()
                dataset = manager.import_golden_dataset(golden_dir)

                # 加载到当前会话
                questions = []
                if dataset.get("questions"):
                    questions = dataset["questions"]
                elif dataset.get("imported"):
                    # 重新获取以获取完整数据
                    dataset = manager.get_golden_dataset(focus_param)
                    questions = dataset.get("questions", [])

                if not questions:
                    return f"导入的测试集为空", []

                # 按状态分类
                pending = [q for q in questions if q.get("status") != "approved"]
                approved = [q for q in questions if q.get("status") == "approved"]
                rejected = [q for q in questions if q.get("status") == "rejected"]

                _golden_dataset["data"] = dataset
                _golden_dataset["focus"] = focus_param
                _golden_dataset["pending"] = pending
                _golden_dataset["approved"] = approved
                _golden_dataset["rejected"] = rejected

                table_data = _build_golden_table_data(pending)

                return f"成功加载 {len(questions)} 个问题（待审核: {len(pending)}, 已通过: {len(approved)}, 已拒绝: {len(rejected)}）", table_data

            except Exception as e:
                import traceback
                return f"加载失败: {e}\n\n详情: {traceback.format_exc()[-500:]}", []

        def handle_row_select(evt: gr.SelectData):
            """处理表格行选择"""
            row_idx = evt.index[0]
            selected_question = None

            if _golden_dataset.get("pending"):
                if row_idx < len(_golden_dataset["pending"]):
                    selected_question = _golden_dataset["pending"][row_idx]
            elif _golden_dataset.get("data"):
                questions = _golden_dataset["data"].get("questions", [])
                if row_idx < len(questions):
                    selected_question = questions[row_idx]

            if selected_question:
                return (
                    str(selected_question.get("question_id", "")),
                    str(selected_question.get("question", "")),
                    bool(selected_question.get("expected_hyde_trigger", False)),
                    bool(selected_question.get("expected_supplement_trigger", False)),
                    str(selected_question.get("audit_info", {}).get("notes", "")),
                    str(selected_question.get("status", "pending"))
                )
            return "", "", False, False, "", "pending"

        def handle_save_edit(question_id, question, hyde_trigger, supplement_trigger, notes, status):
            """保存问题编辑"""
            # question_id 可能是字符串（如 'HYDE_001'）或整数

            # 查找并更新问题
            for q_list in [_golden_dataset.get("pending", []),
                          _golden_dataset.get("approved", []),
                          _golden_dataset.get("rejected", [])]:
                for i, q in enumerate(q_list):
                    # 使用 == 比较，支持字符串和整数比较
                    if str(q.get("question_id")) == str(question_id):
                        q["question"] = question
                        q["expected_hyde_trigger"] = hyde_trigger
                        q["expected_supplement_trigger"] = supplement_trigger
                        q["status"] = status
                        q["audit_info"] = {
                            "audited_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "notes": notes
                        }

                        # 更新表格
                        table_data = _build_golden_table_data(_golden_dataset.get("pending", []))
                        return f"问题 {question_id} 已保存", table_data

            return f"问题 {question_id} 未找到", []

        def handle_clear_edit():
            """清空编辑面板"""
            return 0, "", False, False, "", "pending"

        # Tab 3 事件绑定
        generate_golden_btn.click(
            handle_generate_golden_dataset,
            inputs=[golden_focus_filter],
            outputs=[golden_status, golden_questions_table]
        )

        import_golden_btn.click(
            handle_import_golden,
            inputs=[golden_dataset_selector],
            outputs=[golden_status, golden_questions_table]
        )

        golden_focus_filter.change(
            handle_filter_golden,
            inputs=[golden_focus_filter, golden_status_filter, golden_category_filter, golden_difficulty_filter],
            outputs=[golden_questions_table]
        )

        golden_status_filter.change(
            handle_filter_golden,
            inputs=[golden_focus_filter, golden_status_filter, golden_category_filter, golden_difficulty_filter],
            outputs=[golden_questions_table]
        )

        golden_category_filter.change(
            handle_filter_golden,
            inputs=[golden_focus_filter, golden_status_filter, golden_category_filter, golden_difficulty_filter],
            outputs=[golden_questions_table]
        )

        golden_difficulty_filter.change(
            handle_filter_golden,
            inputs=[golden_focus_filter, golden_status_filter, golden_category_filter, golden_difficulty_filter],
            outputs=[golden_questions_table]
        )

        batch_approve_btn.click(
            handle_batch_approve,
            inputs=[],
            outputs=[golden_status, golden_questions_table]
        )

        batch_reject_btn.click(
            handle_batch_reject,
            inputs=[],
            outputs=[golden_status, golden_questions_table]
        )

        select_all_btn.click(
            handle_select_all,
            outputs=[]
        )

        export_approved_btn.click(
            handle_export_golden,
            outputs=[golden_status]
        )

        import_golden_btn.click(
            handle_import_golden,
            inputs=[golden_dataset_selector],
            outputs=[golden_status]
        )

        golden_questions_table.select(
            handle_row_select,
            outputs=[edit_question_id, edit_question, edit_hyde_trigger, edit_supplement_trigger, edit_notes, edit_status]
        )

        save_edit_btn.click(
            handle_save_edit,
            inputs=[edit_question_id, edit_question, edit_hyde_trigger, edit_supplement_trigger, edit_notes, edit_status],
            outputs=[golden_status, golden_questions_table]
        )

        clear_edit_btn.click(
            handle_clear_edit,
            outputs=[edit_question_id, edit_question, edit_hyde_trigger, edit_supplement_trigger, edit_notes, edit_status]
        )

    return demo


if __name__ == "__main__":
    demo = create_web_ui()
    demo.launch()

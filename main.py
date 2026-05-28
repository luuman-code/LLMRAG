# main.py
import sys
import os
import time
import hashlib
import uuid

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dataclasses import dataclass, field
from typing import List, Dict, Optional

from storage.document_loader import DocumentLoader, Document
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
from utils.helpers import setup_logging
from ui.web_ui import create_web_ui

# 多索引和路由相关导入
from storage.multi_vector_store import MultiVectorStore
from storage.multi_bm25_index import MultiBM25Indexer
from retrieval.query_router import QueryRouter
from retrieval.route_registry import RouteRegistry
from retrieval.routed_retrieval import RoutedRetrievalStrategy
from retrieval.llm_router import LLMRouter
from config.multi_index_config import MultiIndexConfig
from storage.document_classifier import DocumentClassifier
from models.llm import LLMClient

# ML增强路由
try:
    from retrieval.ml_router import MLRouter
    ML_ROUTING_AVAILABLE = True
except ImportError:
    ML_ROUTING_AVAILABLE = False
    MLRouter = None

# 反馈收集
try:
    from retrieval.ml_optimizer import FeedbackCollector, get_feedback_collector
    FEEDBACK_AVAILABLE = True
except ImportError:
    FEEDBACK_AVAILABLE = False
    FeedbackCollector = None
    get_feedback_collector = None


@dataclass
class RAGResult:
    """Result from RAG pipeline."""
    answer: str
    sources: List[Dict]
    queries_used: List[str]
    pipeline_trace: Dict = field(default_factory=dict)


class RAGPipeline:
    """Complete RAG pipeline integrating all retrieval and generation modules."""

    def __init__(self):
        # 基础组件初始化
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
        self.logger = setup_logging()

        # 多索引和路由组件（当启用时）
        self.multi_index_enabled = rag_config.MULTI_INDEX_ENABLED
        self.router_type = getattr(rag_config, 'ROUTER_TYPE', 'keyword')
        if self.multi_index_enabled:
            self.multi_vector_store = MultiVectorStore()
            self.multi_bm25_indexer = MultiBM25Indexer()
            self.route_registry = RouteRegistry()

            # 根据配置选择路由类型
            if self.router_type == 'llm':
                self.llm_router = LLMRouter()
                self.query_router = None  # LLM路由模式不使用关键词路由
                self.logger.info("LLM-based routing mode enabled")
            else:
                self.llm_router = None
                self.query_router = QueryRouter(self.route_registry)
                self.logger.info("Keyword-based routing mode enabled")

            # ML增强路由初始化
            self.ml_routing_enabled = getattr(rag_config, 'ML_ROUTING_ENABLED', False) and ML_ROUTING_AVAILABLE
            if self.ml_routing_enabled:
                self.ml_router = MLRouter(
                    enable_validation=getattr(rag_config, 'ML_VALIDATION_ENABLED', True),
                    enable_dynamic_threshold=getattr(rag_config, 'ML_DYNAMIC_THRESHOLD_ENABLED', True),
                )
                self.logger.info("ML-enhanced routing enabled")
            else:
                self.ml_router = None

            self.routed_retrieval_strategy = RoutedRetrievalStrategy(
                self.multi_vector_store,
                self.multi_bm25_indexer,
                self.query_router if self.router_type == 'keyword' else None,
                self.route_registry
            )
            self.logger.info(f"Multi-index mode enabled with {self.router_type} router")
        else:
            self.multi_vector_store = None
            self.multi_bm25_indexer = None
            self.route_registry = None
            self.query_router = None
            self.llm_router = None
            self.routed_retrieval_strategy = None

        # 文档类型自动分类器
        self.document_classifier = DocumentClassifier(enabled=True)

        # 本地 LLM 客户端（用于 Chunk 级分类）
        self.llm_client = LLMClient()
        self.chunk_classify_model = rag_config.ROUTER_LLM_MODEL  # "qwen2.5:1.5b"

    def _generate_document_id(self, file_path: str, content_preview: str = "") -> str:
        """
        生成文档唯一标识

        使用 文件路径 + 内容预览前100字符 的 hash
        避免用户上传同名文件时的冲突
        """
        unique_str = f"{file_path}:{content_preview[:100]}"
        return hashlib.md5(unique_str.encode()).hexdigest()[:12]

    def index_document(self, file_path: str, doc_type: Optional[str] = None) -> Dict:
        """Index a document into the vector store.

        Implements chunk-level multi-type classification:
        - Single-type documents: all chunks stored in single type index
        - Multi-type documents: each chunk classified by type and distributed

        Args:
            file_path: Path to the document file.
            doc_type: Optional document type for multi-index routing.
                     If provided, the document will be indexed as single-type
                     using the specified doc_type.

        Returns:
            Dict with indexing status and chunk count.
        """
        try:
            docs = self.document_loader.load(file_path)
            if not docs:
                return {"success": False, "message": "No content found in file."}

            # 生成文档唯一标识
            content_preview = "\n".join([doc.content[:100] for doc in docs])
            document_id = self._generate_document_id(file_path, content_preview)

            all_chunks = []
            all_metadatas = []
            for doc in docs:
                chunk_dicts = self.text_splitter.split_text(doc.content, doc.metadata)
                # 提取content作为向量检索用
                chunks = [c['content'] for c in chunk_dicts]
                # metadata中包含heading和pre_context信息
                metadatas = [{
                    **doc.metadata,
                    "document_id": document_id,
                    "chunk_id": c.get('chunk_id', f"chunk_{i}"),
                    "heading": c.get('heading', ''),
                    "pre_context": c.get('pre_context', '')
                } for i, c in enumerate(chunk_dicts)]
                all_chunks.extend(chunks)
                all_metadatas.extend(metadatas)

            # 文档级预判：单类型还是多类型
            full_content = "\n".join([doc.content for doc in docs])

            if doc_type is not None:
                # 人工指定类型：强制单类型模式
                is_single_type = True
                effective_doc_type = doc_type
                structure_classification = None
                classification_method = "人工指定"
                self.logger.info(f"人工指定文档类型: '{effective_doc_type}' (单类型模式)")
            else:
                # 自动判定：一次性云端 LLM 调用，同时分析文件名和文档内容
                structure_classification = self.document_classifier.classify_document_full(file_path, full_content)
                is_single_type = structure_classification.is_single_type
                effective_doc_type = structure_classification.primary_type
                classification_method = "云端LLM-一次调用"

                self.logger.info(
                    f"文档类型分析(文件名+内容): '{effective_doc_type}', "
                    f"结构: {'单类型' if is_single_type else '多类型'}, "
                    f"置信度: {structure_classification.confidence}, "
                    f"原因: {structure_classification.reason}, "
                    f"耗时: {structure_classification.generation_time_ms:.0f}ms)"
                )

            # 多索引模式下索引到多索引存储
            if self.multi_index_enabled and self.multi_vector_store:
                if is_single_type:
                    # ========== 单类型文档 ==========
                    # 所有 Chunk 存入同一类型索引
                    self._index_single_type_chunks(
                        all_chunks, all_metadatas, effective_doc_type, document_id
                    )
                else:
                    # ========== 多类型文档 ==========
                    # 对每个 Chunk 进行多类型分类，然后按类型分发
                    self._index_multi_type_chunks(
                        all_chunks, all_metadatas, document_id
                    )

            # 仍然添加到原始vector_store以保持向后兼容
            self.vector_store.add_documents(all_chunks, all_metadatas)

            self.logger.info(f"Indexed {len(all_chunks)} chunks from {file_path}")

            return {
                "success": True,
                "message": f"Successfully indexed {len(all_chunks)} chunks",
                "chunk_count": len(all_chunks),
                "doc_type": effective_doc_type,
                "is_single_type": is_single_type,
                "document_id": document_id,
                "classification_method": classification_method,
                "classification_reason": structure_classification.reason if structure_classification else ""
            }
        except Exception as e:
            self.logger.error(f"Error indexing document: {e}")
            return {"success": False, "message": str(e)}

    def _index_single_type_chunks(
        self,
        chunks: List[str],
        metadatas: List[dict],
        doc_type: str,
        document_id: str
    ) -> None:
        """索引单类型文档的所有 Chunk 到同一类型索引

        Args:
            chunks: Chunk 文本列表
            metadatas: Chunk 元数据列表
            doc_type: 文档类型
            document_id: 文档唯一标识
        """
        for i, (chunk_content, metadata) in enumerate(zip(chunks, metadatas)):
            # 构建 chunk 字典
            chunk = {
                "content": chunk_content,
                "metadata": metadata,
                "types": {doc_type: True}  # 标记所属类型
            }

            # 使用 add_chunk 方法存储
            self.multi_vector_store.add_chunk(chunk, doc_type)

            # 添加到 BM25 索引
            chunk_id = metadata.get('chunk_id', f"chunk_{i}")
            self.multi_bm25_indexer.add_documents(
                texts=[chunk_content],
                doc_ids=[f"{document_id}_{chunk_id}"],
                doc_type=doc_type
            )

        self.logger.info(
            f"Indexed {len(chunks)} chunks into multi-index collection '{doc_type}' (single-type mode)"
        )

    def _index_multi_type_chunks(
        self,
        chunks: List[str],
        metadatas: List[dict],
        document_id: str
    ) -> None:
        """索引多类型文档：对每个 Chunk 进行多类型分类，按类型分发

        Args:
            chunks: Chunk 文本列表
            metadatas: Chunk 元数据列表
            document_id: 文档唯一标识
        """
        from config.multi_index_config import DocumentType

        indexed_count = 0
        type_distribution = {dt.value: 0 for dt in DocumentType}

        for i, (chunk_content, metadata) in enumerate(zip(chunks, metadatas)):
            # 对每个 Chunk 进行多类型分类（使用本地 LLM）
            chunk_classification = self.document_classifier.classify_chunk(
                chunk_content,
                llm_client=self.llm_client,
                model=self.chunk_classify_model
            )

            chunk_types = chunk_classification.types
            chunk_id = metadata.get('chunk_id', f"chunk_{i}")

            # 构建 chunk 字典
            chunk = {
                "content": chunk_content,
                "metadata": metadata,
                "types": chunk_types
            }

            # 按类型分发到各索引
            for dtype, is_member in chunk_types.items():
                if is_member:
                    self.multi_vector_store.add_chunk(chunk, dtype)

                    # 添加到 BM25 索引
                    self.multi_bm25_indexer.add_documents(
                        texts=[chunk_content],
                        doc_ids=[f"{document_id}_{chunk_id}"],
                        doc_type=dtype
                    )

                    type_distribution[dtype] += 1
                    indexed_count += 1

            self.logger.debug(
                f"Chunk {i} classified: {chunk_types} "
                f"(耗时: {chunk_classification.generation_time_ms:.0f}ms)"
            )

        self.logger.info(
            f"Indexed {len(chunks)} chunks into multi-index (multi-type mode). "
            f"Type distribution: {type_distribution}, Total index operations: {indexed_count}"
        )

    def query(self, question: str, use_hyde: bool = False) -> RAGResult:
        """Process a query through the complete RAG pipeline.

        Args:
            question: User's question.
            use_hyde: Whether to use HyDE for query expansion.

        Returns:
            RAGResult with answer and sources.
        """
        # 初始化 pipeline trace
        pipeline_trace = {
            "stages": {},
            "hyde_triggered": False,
            "supplement_triggered": False,
            "rewrite_queries": [],
            "hyde_query": None,
            "supplement_query": None,
            "coarse_ranking": [],
            "fine_ranking": [],
            "candidate_ids_before_dedup": [],
            "final_relevant_doc_ids": [],
            "route_decision": None
        }

        def _get_doc_id(doc: Dict, idx: int) -> str:
            """获取文档ID，优先使用chunk_id，否则使用索引"""
            return doc.get('metadata', {}).get('chunk_id', f"doc_{idx}")

        try:
            total_start = time.perf_counter()

            # === 阶段1: 查询类型判断 & HyDE决策 ===
            stage_hyde_start = time.perf_counter()
            should_use_hyde = use_hyde
            hyde_query_type = None

            # 总是进行分类以便记录到 pipeline_trace
            # 分类结果用于：1) 自动判断是否触发 HyDE；2) 白盒测试验证
            if rag_config.AUTO_HYDE_ENABLED:
                hyde_query_type = self.hyde.classify_query_type(question)
                if not should_use_hyde:
                    # 只有当用户没有显式指定时，才根据分类结果决定是否使用 HyDE
                    should_use_hyde = (hyde_query_type == "reasoning")
                    if should_use_hyde:
                        self.logger.info(f"Auto HyDE triggered for reasoning-type query: {question[:30]}...")
            pipeline_trace["hyde_triggered"] = should_use_hyde
            pipeline_trace["hyde_query_type"] = hyde_query_type
            stage_hyde_end = time.perf_counter()
            pipeline_trace["stages"]["hyde_decision_ms"] = (stage_hyde_end - stage_hyde_start) * 1000

            # === 阶段2: 查询重写 ===
            stage_rewrite_start = time.perf_counter()
            if should_use_hyde:
                hyde_doc = self.hyde.generate_hypothetical_doc(question)
                queries = [question, hyde_doc]
                pipeline_trace["hyde_query"] = hyde_doc
            else:
                queries = self.query_rewrite.rewrite(question)
            pipeline_trace["rewrite_queries"] = queries
            stage_rewrite_end = time.perf_counter()
            pipeline_trace["stages"]["rewrite_ms"] = (stage_rewrite_end - stage_rewrite_start) * 1000

            # === 阶段3: 混合检索 (Multi-retrieval with RRF fusion) ===
            stage_retrieval_start = time.perf_counter()

            # 根据是否启用多索引选择检索策略
            if self.multi_index_enabled and self.routed_retrieval_strategy:
                # 使用路由检索策略
                if self.router_type == 'llm' and self.llm_router:
                    # LLM 路由模式
                    llm_route_decision = self.llm_router.route(question)

                    # ML验证/增强路由
                    if self.ml_router:
                        ml_route_decision = self.ml_router.route(question, llm_decision=llm_route_decision)
                        pipeline_trace["ml_route_decision"] = ml_route_decision.to_dict()
                        pipeline_trace["route_decision"] = {
                            "doc_type": ml_route_decision.doc_type,
                            "confidence": ml_route_decision.confidence,
                            "reason": ml_route_decision.reason,
                            "router": "llm+ml",
                            "ml_validated": ml_route_decision.ml_validated,
                            "threshold_override": ml_route_decision.threshold_override,
                            "llm_doc_type": llm_route_decision.doc_type,
                            "llm_confidence": llm_route_decision.confidence,
                        }
                        # 使用ML验证后的决策
                        from retrieval.query_router import RouteDecision
                        route_decision = RouteDecision(
                            doc_type=ml_route_decision.doc_type,
                            confidence=ml_route_decision.confidence,
                            reason=ml_route_decision.reason
                        )
                    else:
                        pipeline_trace["route_decision"] = {
                            "doc_type": llm_route_decision.doc_type,
                            "confidence": llm_route_decision.confidence,
                            "reason": llm_route_decision.reason,
                            "router": "llm",
                            "generation_time_ms": llm_route_decision.generation_time_ms
                        }
                        # 将 LLM 决策转换为 QueryRouter 格式
                        from retrieval.query_router import RouteDecision
                        route_decision = RouteDecision(
                            doc_type=llm_route_decision.doc_type,
                            confidence=llm_route_decision.confidence,
                            reason=f"[LLM] {llm_route_decision.reason}"
                        )

                    retrieval_result = self.routed_retrieval_strategy.retrieve(
                        question, top_k=rag_config.TOP_K_RETRIEVAL, route_decision=route_decision
                    )
                    candidates = retrieval_result.results
                else:
                    # 关键词路由模式（默认）
                    retrieval_result = self.routed_retrieval_strategy.retrieve(
                        question, top_k=rag_config.TOP_K_RETRIEVAL
                    )
                    candidates = retrieval_result.results
                    pipeline_trace["route_decision"] = retrieval_result.route_decision.to_dict() if retrieval_result.route_decision else {}
            else:
                # 使用传统多检索器（向后兼容）
                candidates = self.multi_retriever.retrieve(queries, top_k=rag_config.TOP_K_RETRIEVAL)

            # 记录融合前的候选文档数量（RRF去重前通过queries累加）
            total_before_dedup = len(queries) * rag_config.TOP_K_RETRIEVAL * 2  # dense + sparse
            pipeline_trace["candidate_count_before_dedup"] = total_before_dedup
            pipeline_trace["candidate_count_after_dedup"] = len(candidates)
            pipeline_trace["candidate_ids_before_dedup"] = [_get_doc_id(doc, i) for i, doc in enumerate(candidates)]
            pipeline_trace["candidates"] = [
                {
                    "id": _get_doc_id(doc, i),
                    "content_preview": doc['content'][:100],
                    "rrf_score": doc.get('rrf_score', 0),
                    "retrieval_types": doc.get('retrieval_types', []),
                    "queries": doc.get('queries', [])
                }
                for i, doc in enumerate(candidates)
            ]
            stage_retrieval_end = time.perf_counter()
            pipeline_trace["stages"]["retrieval_ms"] = (stage_retrieval_end - stage_retrieval_start) * 1000

            # === 阶段4: 粗排 (Coarse Ranking) ===
            stage_coarse_start = time.perf_counter()
            coarse_ranked = self.coarse_ranker.rank(question, candidates, top_k=rag_config.COARSE_TOP_K)
            coarse_docs = [doc for doc, _ in coarse_ranked]

            # 构建粗排结果（初始无 has_answer 信息）
            pipeline_trace["coarse_ranking"] = [
                {
                    "id": _get_doc_id(doc, i),
                    "content_preview": doc['content'][:100],
                    "coarse_score": score,
                    "has_answer": None  # 待精排后回填
                }
                for i, (doc, score) in enumerate(coarse_ranked)
            ]
            stage_coarse_end = time.perf_counter()
            pipeline_trace["stages"]["coarse_ranking_ms"] = (stage_coarse_end - stage_coarse_start) * 1000

            # === 阶段5: 精排 (Fine Ranking) ===
            stage_fine_start = time.perf_counter()
            fine_ranked = self.fine_ranker.rank(question, coarse_docs)
            stage_fine_end = time.perf_counter()
            pipeline_trace["stages"]["fine_ranking_ms"] = (stage_fine_end - stage_fine_start) * 1000

            # 构建粗排ID到排名的映射，用于对比排名变化
            coarse_id_to_rank = {
                pipeline_trace["coarse_ranking"][i]["id"]: i + 1
                for i in range(len(pipeline_trace["coarse_ranking"]))
            }

            # 构建精排ID到 has_answer 的映射，用于回填粗排
            fine_id_to_has_answer = {
                _get_doc_id(doc, i): doc.get('has_answer', 'N')
                for i, doc in enumerate(fine_ranked)
            }

            # 回填粗排的 has_answer 信息
            for coarse_item in pipeline_trace["coarse_ranking"]:
                doc_id = coarse_item["id"]
                if doc_id in fine_id_to_has_answer:
                    coarse_item["has_answer"] = fine_id_to_has_answer[doc_id]

            pipeline_trace["fine_ranking"] = []
            for i, doc in enumerate(fine_ranked):
                doc_id = _get_doc_id(doc, i)
                coarse_rank = coarse_id_to_rank.get(doc_id, None)
                pipeline_trace["fine_ranking"].append({
                    "id": doc_id,
                    "content_preview": doc['content'][:100],
                    "relevance_score": doc.get('relevance_score', 0),
                    "has_answer": doc.get('has_answer', 'N'),
                    "coarse_rank": coarse_rank,
                    "fine_rank": i + 1,
                    "rank_change": coarse_rank - (i + 1) if coarse_rank else None  # 正数表示排名提升
                })

            relevant_docs = [doc for doc in fine_ranked if doc['relevance_score'] >= rag_config.MIN_RELEVANCE_SCORE]

            # === 阶段6: 补充检索 (Supplement Retrieval) ===
            stage_supplement_start = time.perf_counter()
            supplement_triggered = self.supplement.should_retrieve(relevant_docs)
            pipeline_trace["supplement_triggered"] = supplement_triggered

            # 记录补充检索前的状态
            pre_supplement_relevant_doc_ids = [doc.get("id") for doc in relevant_docs] if supplement_triggered else None
            pipeline_trace["pre_supplement_relevant_doc_ids"] = pre_supplement_relevant_doc_ids

            if supplement_triggered:
                expanded_query = self.supplement.expand_query(question, relevant_docs)
                if expanded_query != question:
                    pipeline_trace["supplement_query"] = expanded_query
                    additional = self.multi_retriever.retrieve([expanded_query], top_k=rag_config.TOP_K_RETRIEVAL)
                    additional_coarse = self.coarse_ranker.rank(question, additional, top_k=rag_config.COARSE_TOP_K)
                    additional_fine = self.fine_ranker.rank(question, [doc for doc, _ in additional_coarse])

                    # 构建补充检索精排ID到has_answer的映射
                    supplemental_fine_id_to_has_answer = {
                        _get_doc_id(doc, i): doc.get('has_answer', 'N')
                        for i, doc in enumerate(additional_fine)
                    }

                    # 记录补充检索的文档（含粗排分和has_answer）
                    pipeline_trace["supplement_candidates"] = [
                        {
                            "id": _get_doc_id(doc, i),
                            "content_preview": doc['content'][:100],
                            "coarse_score": score,
                            "has_answer": supplemental_fine_id_to_has_answer.get(_get_doc_id(doc, i))
                        }
                        for i, (doc, score) in enumerate(additional_coarse)
                    ]

                    # === 增量 Listwise 重排序 ===
                    # 将原始精排结果与补充文档合并，用 LLM 重新判断全局顺序
                    merged_docs = list(fine_ranked)  # 原始精排结果
                    merged_docs.extend([
                        doc for doc in additional_fine
                        if doc['relevance_score'] >= rag_config.MIN_RELEVANCE_SCORE
                    ])

                    # 去重：基于 content 哈希去除重复文档
                    seen_content = set()
                    unique_docs = []
                    for doc in merged_docs:
                        content_hash = hash(doc['content'][:200])
                        if content_hash not in seen_content:
                            seen_content.add(content_hash)
                            unique_docs.append(doc)

                    # 如果合并后文档数量大于原始精排数量，进行增量 Listwise 重排
                    if len(unique_docs) > len(fine_ranked):
                        # 用 LLM 对合并后的文档进行全局 Listwise 重排
                        reranked = self.fine_ranker.rank(question, unique_docs)
                        relevant_docs = reranked
                    else:
                        relevant_docs = merged_docs

                    relevant_docs = relevant_docs[:rag_config.FINE_TOP_K * 2]

                    # 更新精排结果（因为补充检索引入了新文档）
                    for i, doc in enumerate(additional_fine):
                        doc_id = _get_doc_id(doc, i)
                        coarse_rank = None
                        for j, (adoc, score) in enumerate(additional_coarse):
                            if _get_doc_id(adoc, j) == doc_id:
                                coarse_rank = j + 1
                                break
                        pipeline_trace["fine_ranking"].append({
                            "id": doc_id,
                            "content_preview": doc['content'][:100],
                            "relevance_score": doc.get('relevance_score', 0),
                            "has_answer": doc.get('has_answer', 'N'),
                            "coarse_rank": coarse_rank,
                            "fine_rank": len(pipeline_trace["fine_ranking"]) + 1,
                            "rank_change": None,
                            "from_supplement": True
                        })

            stage_supplement_end = time.perf_counter()
            pipeline_trace["stages"]["supplement_ms"] = (stage_supplement_end - stage_supplement_start) * 1000

            # === 最终处理 ===
            relevant_docs = sorted(relevant_docs, key=lambda x: x['relevance_score'], reverse=True)
            relevant_docs = relevant_docs[:rag_config.FINE_TOP_K]

            pipeline_trace["final_relevant_doc_ids"] = [_get_doc_id(doc, i) for i, doc in enumerate(relevant_docs)]

            # === 阶段7: 答案生成 ===
            stage_generation_start = time.perf_counter()
            answer = self.answer_generator.generate(question, relevant_docs)
            stage_generation_end = time.perf_counter()
            pipeline_trace["stages"]["generation_ms"] = (stage_generation_end - stage_generation_start) * 1000

            total_end = time.perf_counter()
            pipeline_trace["stages"]["total_ms"] = (total_end - total_start) * 1000

            sources = [{
                "content": doc['content'],  # 传递完整内容，不再截断
                "relevance_score": doc['relevance_score'],
                "has_answer": doc.get('has_answer', 'N'),
                "source": doc.get('metadata', {}).get('source', 'Unknown')
            } for doc in relevant_docs]

            self.logger.info(f"Query processed: {question[:50]}... -> {len(sources)} sources used")

            # Record implicit feedback (automatic, based on retrieval quality)
            self.record_implicit_feedback(question, pipeline_trace)

            # Store last query trace for explicit feedback association
            self._last_query_trace = pipeline_trace

            return RAGResult(
                answer=answer,
                sources=sources,
                queries_used=queries,
                pipeline_trace=pipeline_trace
            )
        except Exception as e:
            self.logger.error(f"Error processing query: {e}")
            return RAGResult(
                answer=f"Error processing query: {e}",
                sources=[],
                queries_used=[question],
                pipeline_trace=pipeline_trace
            )

    def query_with_trace(self, question: str, use_hyde: bool = False) -> RAGResult:
        """Process a query with full trace logging for debugging.

        This method is identical to query() but captures detailed decision logs
        including prompts, raw LLM responses, and per-document judgments.

        Args:
            question: User's question.
            use_hyde: Whether to use HyDE for query expansion.

        Returns:
            RAGResult with answer, sources, and comprehensive pipeline_trace containing:
            - hyde_classification_trace: Full trace from HyDE classification
            - query_rewrite_trace: Full trace from QueryRewrite
            - fine_ranker_trace: Full trace from FineRanker answer presence analysis
        """
        # 初始化 pipeline trace
        pipeline_trace = {
            "stages": {},
            "hyde_triggered": False,
            "supplement_triggered": False,
            "rewrite_queries": [],
            "hyde_query": None,
            "supplement_query": None,
            "coarse_ranking": [],
            "fine_ranking": [],
            "candidate_ids_before_dedup": [],
            "final_relevant_doc_ids": [],
            "route_decision": None,
            # 新增：完整决策日志
            "hyde_classification_trace": None,
            "query_rewrite_trace": None,
            "fine_ranker_trace": None
        }

        def _get_doc_id(doc: Dict, idx: int) -> str:
            """获取文档ID，优先使用chunk_id，否则使用索引"""
            return doc.get('metadata', {}).get('chunk_id', f"doc_{idx}")

        try:
            total_start = time.perf_counter()

            # === 阶段1: 查询类型判断 & HyDE决策（带 trace）===
            stage_hyde_start = time.perf_counter()
            should_use_hyde = use_hyde
            hyde_query_type = None
            hyde_classification_trace = None

            # 总是进行分类以便记录到 pipeline_trace
            # 分类结果用于：1) 自动判断是否触发 HyDE；2) 白盒测试验证
            if rag_config.AUTO_HYDE_ENABLED:
                # 使用带 trace 的版本
                hyde_result = self.hyde.classify_query_type_with_trace(question)
                hyde_classification_trace = hyde_result["trace"]
                hyde_query_type = hyde_result["classification"]

                if not should_use_hyde:
                    # 只有当用户没有显式指定时，才根据分类结果决定是否使用 HyDE
                    should_use_hyde = (hyde_query_type == "reasoning")
                    if should_use_hyde:
                        self.logger.info(f"Auto HyDE triggered for reasoning-type query: {question[:30]}...")

            pipeline_trace["hyde_triggered"] = should_use_hyde
            pipeline_trace["hyde_query_type"] = hyde_query_type
            pipeline_trace["hyde_classification_trace"] = hyde_classification_trace
            stage_hyde_end = time.perf_counter()
            pipeline_trace["stages"]["hyde_decision_ms"] = (stage_hyde_end - stage_hyde_start) * 1000

            # === 阶段2: 查询重写（带 trace）===
            stage_rewrite_start = time.perf_counter()
            query_rewrite_trace = None
            if should_use_hyde:
                hyde_doc = self.hyde.generate_hypothetical_doc(question)
                queries = [question, hyde_doc]
                pipeline_trace["hyde_query"] = hyde_doc
            else:
                # 使用带 trace 的版本
                rewrite_result = self.query_rewrite.rewrite_with_trace(question)
                queries = rewrite_result["variants"]
                query_rewrite_trace = rewrite_result["trace"]

            pipeline_trace["rewrite_queries"] = queries
            pipeline_trace["query_rewrite_trace"] = query_rewrite_trace
            stage_rewrite_end = time.perf_counter()
            pipeline_trace["stages"]["rewrite_ms"] = (stage_rewrite_end - stage_rewrite_start) * 1000

            # === 阶段3: 混合检索 (Multi-retrieval with RRF fusion) ===
            stage_retrieval_start = time.perf_counter()

            # 根据是否启用多索引选择检索策略
            if self.multi_index_enabled and self.routed_retrieval_strategy:
                # 使用路由检索策略
                if self.router_type == 'llm' and self.llm_router:
                    # LLM 路由模式
                    llm_route_decision = self.llm_router.route(question)

                    # ML验证/增强路由
                    if self.ml_router:
                        ml_route_decision = self.ml_router.route(question, llm_decision=llm_route_decision)
                        pipeline_trace["ml_route_decision"] = ml_route_decision.to_dict()
                        pipeline_trace["route_decision"] = {
                            "doc_type": ml_route_decision.doc_type,
                            "confidence": ml_route_decision.confidence,
                            "reason": ml_route_decision.reason,
                            "router": "llm+ml",
                            "ml_validated": ml_route_decision.ml_validated,
                            "threshold_override": ml_route_decision.threshold_override,
                            "llm_doc_type": llm_route_decision.doc_type,
                            "llm_confidence": llm_route_decision.confidence,
                        }
                        # 使用ML验证后的决策
                        from retrieval.query_router import RouteDecision
                        route_decision = RouteDecision(
                            doc_type=ml_route_decision.doc_type,
                            confidence=ml_route_decision.confidence,
                            reason=ml_route_decision.reason
                        )
                    else:
                        pipeline_trace["route_decision"] = {
                            "doc_type": llm_route_decision.doc_type,
                            "confidence": llm_route_decision.confidence,
                            "reason": llm_route_decision.reason,
                            "router": "llm",
                            "generation_time_ms": llm_route_decision.generation_time_ms
                        }
                        # 将 LLM 决策转换为 QueryRouter 格式
                        from retrieval.query_router import RouteDecision
                        route_decision = RouteDecision(
                            doc_type=llm_route_decision.doc_type,
                            confidence=llm_route_decision.confidence,
                            reason=f"[LLM] {llm_route_decision.reason}"
                        )

                    retrieval_result = self.routed_retrieval_strategy.retrieve(
                        question, top_k=rag_config.TOP_K_RETRIEVAL, route_decision=route_decision
                    )
                    candidates = retrieval_result.results
                else:
                    # 关键词路由模式（默认）
                    retrieval_result = self.routed_retrieval_strategy.retrieve(
                        question, top_k=rag_config.TOP_K_RETRIEVAL
                    )
                    candidates = retrieval_result.results
                    pipeline_trace["route_decision"] = retrieval_result.route_decision.to_dict() if retrieval_result.route_decision else {}
            else:
                # 使用传统多检索器（向后兼容）
                candidates = self.multi_retriever.retrieve(queries, top_k=rag_config.TOP_K_RETRIEVAL)

            # 记录融合前的候选文档数量（RRF去重前通过queries累加）
            total_before_dedup = len(queries) * rag_config.TOP_K_RETRIEVAL * 2  # dense + sparse
            pipeline_trace["candidate_count_before_dedup"] = total_before_dedup
            pipeline_trace["candidate_count_after_dedup"] = len(candidates)
            pipeline_trace["candidate_ids_before_dedup"] = [_get_doc_id(doc, i) for i, doc in enumerate(candidates)]
            pipeline_trace["candidates"] = [
                {
                    "id": _get_doc_id(doc, i),
                    "content_preview": doc['content'][:100],
                    "rrf_score": doc.get('rrf_score', 0),
                    "retrieval_types": doc.get('retrieval_types', []),
                    "queries": doc.get('queries', [])
                }
                for i, doc in enumerate(candidates)
            ]
            stage_retrieval_end = time.perf_counter()
            pipeline_trace["stages"]["retrieval_ms"] = (stage_retrieval_end - stage_retrieval_start) * 1000

            # === 阶段4: 粗排 (Coarse Ranking) ===
            stage_coarse_start = time.perf_counter()
            coarse_ranked = self.coarse_ranker.rank(question, candidates, top_k=rag_config.COARSE_TOP_K)
            coarse_docs = [doc for doc, _ in coarse_ranked]

            # 构建粗排结果（初始无 has_answer 信息）
            pipeline_trace["coarse_ranking"] = [
                {
                    "id": _get_doc_id(doc, i),
                    "content_preview": doc['content'][:100],
                    "coarse_score": score,
                    "has_answer": None  # 待精排后回填
                }
                for i, (doc, score) in enumerate(coarse_ranked)
            ]
            stage_coarse_end = time.perf_counter()
            pipeline_trace["stages"]["coarse_ranking_ms"] = (stage_coarse_end - stage_coarse_start) * 1000

            # === 阶段5: 精排 (Fine Ranking)（带 trace）===
            stage_fine_start = time.perf_counter()
            # 使用带 trace 的版本
            fine_ranker_result = self.fine_ranker.rank_with_trace(question, coarse_docs)
            fine_ranked = fine_ranker_result["ranked_docs"]
            pipeline_trace["fine_ranker_trace"] = fine_ranker_result["trace"]
            stage_fine_end = time.perf_counter()
            pipeline_trace["stages"]["fine_ranking_ms"] = (stage_fine_end - stage_fine_start) * 1000

            # 构建粗排ID到排名的映射，用于对比排名变化
            coarse_id_to_rank = {
                pipeline_trace["coarse_ranking"][i]["id"]: i + 1
                for i in range(len(pipeline_trace["coarse_ranking"]))
            }

            # 构建精排ID到 has_answer 的映射，用于回填粗排
            fine_id_to_has_answer = {
                _get_doc_id(doc, i): doc.get('has_answer', 'N')
                for i, doc in enumerate(fine_ranked)
            }

            # 回填粗排的 has_answer 信息
            for coarse_item in pipeline_trace["coarse_ranking"]:
                doc_id = coarse_item["id"]
                if doc_id in fine_id_to_has_answer:
                    coarse_item["has_answer"] = fine_id_to_has_answer[doc_id]

            pipeline_trace["fine_ranking"] = []
            for i, doc in enumerate(fine_ranked):
                doc_id = _get_doc_id(doc, i)
                coarse_rank = coarse_id_to_rank.get(doc_id, None)
                pipeline_trace["fine_ranking"].append({
                    "id": doc_id,
                    "content_preview": doc['content'][:100],
                    "relevance_score": doc.get('relevance_score', 0),
                    "has_answer": doc.get('has_answer', 'N'),
                    "coarse_rank": coarse_rank,
                    "fine_rank": i + 1,
                    "rank_change": coarse_rank - (i + 1) if coarse_rank else None  # 正数表示排名提升
                })

            relevant_docs = [doc for doc in fine_ranked if doc['relevance_score'] >= rag_config.MIN_RELEVANCE_SCORE]

            # === 阶段6: 补充检索 (Supplement Retrieval) ===
            stage_supplement_start = time.perf_counter()
            supplement_triggered = self.supplement.should_retrieve(relevant_docs)
            pipeline_trace["supplement_triggered"] = supplement_triggered

            if supplement_triggered:
                expanded_query = self.supplement.expand_query(question, relevant_docs)
                if expanded_query != question:
                    pipeline_trace["supplement_query"] = expanded_query
                    additional = self.multi_retriever.retrieve([expanded_query], top_k=rag_config.TOP_K_RETRIEVAL)
                    additional_coarse = self.coarse_ranker.rank(question, additional, top_k=rag_config.COARSE_TOP_K)
                    additional_fine = self.fine_ranker.rank(question, [doc for doc, _ in additional_coarse])

                    # 构建补充检索精排ID到has_answer的映射
                    supplemental_fine_id_to_has_answer = {
                        _get_doc_id(doc, i): doc.get('has_answer', 'N')
                        for i, doc in enumerate(additional_fine)
                    }

                    # 记录补充检索的文档（含粗排分和has_answer）
                    pipeline_trace["supplement_candidates"] = [
                        {
                            "id": _get_doc_id(doc, i),
                            "content_preview": doc['content'][:100],
                            "coarse_score": score,
                            "has_answer": supplemental_fine_id_to_has_answer.get(_get_doc_id(doc, i))
                        }
                        for i, (doc, score) in enumerate(additional_coarse)
                    ]

                    # === 增量 Listwise 重排序 ===
                    # 将原始精排结果与补充文档合并，用 LLM 重新判断全局顺序
                    merged_docs = list(fine_ranked)  # 原始精排结果
                    merged_docs.extend([
                        doc for doc in additional_fine
                        if doc['relevance_score'] >= rag_config.MIN_RELEVANCE_SCORE
                    ])

                    # 去重：基于 content 哈希去除重复文档
                    seen_content = set()
                    unique_docs = []
                    for doc in merged_docs:
                        content_hash = hash(doc['content'][:200])
                        if content_hash not in seen_content:
                            seen_content.add(content_hash)
                            unique_docs.append(doc)

                    # 如果合并后文档数量大于原始精排数量，进行增量 Listwise 重排
                    if len(unique_docs) > len(fine_ranked):
                        # 用 LLM 对合并后的文档进行全局 Listwise 重排
                        reranked = self.fine_ranker.rank(question, unique_docs)
                        relevant_docs = reranked
                    else:
                        relevant_docs = merged_docs

                    relevant_docs = relevant_docs[:rag_config.FINE_TOP_K * 2]

                    # 更新精排结果（因为补充检索引入了新文档）
                    for i, doc in enumerate(additional_fine):
                        doc_id = _get_doc_id(doc, i)
                        coarse_rank = None
                        for j, (adoc, score) in enumerate(additional_coarse):
                            if _get_doc_id(adoc, j) == doc_id:
                                coarse_rank = j + 1
                                break
                        pipeline_trace["fine_ranking"].append({
                            "id": doc_id,
                            "content_preview": doc['content'][:100],
                            "relevance_score": doc.get('relevance_score', 0),
                            "has_answer": doc.get('has_answer', 'N'),
                            "coarse_rank": coarse_rank,
                            "fine_rank": len(pipeline_trace["fine_ranking"]) + 1,
                            "rank_change": None,
                            "from_supplement": True
                        })

            stage_supplement_end = time.perf_counter()
            pipeline_trace["stages"]["supplement_ms"] = (stage_supplement_end - stage_supplement_start) * 1000

            # === 最终处理 ===
            relevant_docs = sorted(relevant_docs, key=lambda x: x['relevance_score'], reverse=True)
            relevant_docs = relevant_docs[:rag_config.FINE_TOP_K]

            pipeline_trace["final_relevant_doc_ids"] = [_get_doc_id(doc, i) for i, doc in enumerate(relevant_docs)]

            # === 阶段7: 答案生成 ===
            stage_generation_start = time.perf_counter()
            answer = self.answer_generator.generate(question, relevant_docs)
            stage_generation_end = time.perf_counter()
            pipeline_trace["stages"]["generation_ms"] = (stage_generation_end - stage_generation_start) * 1000

            total_end = time.perf_counter()
            pipeline_trace["stages"]["total_ms"] = (total_end - total_start) * 1000

            sources = [{
                "content": doc['content'],  # 传递完整内容，不再截断
                "relevance_score": doc['relevance_score'],
                "has_answer": doc.get('has_answer', 'N'),
                "source": doc.get('metadata', {}).get('source', 'Unknown')
            } for doc in relevant_docs]

            self.logger.info(f"Query processed (with trace): {question[:50]}... -> {len(sources)} sources used")

            # Record implicit feedback (automatic, based on retrieval quality)
            self.record_implicit_feedback(question, pipeline_trace)

            # Store last query trace for explicit feedback association
            self._last_query_trace = pipeline_trace

            return RAGResult(
                answer=answer,
                sources=sources,
                queries_used=queries,
                pipeline_trace=pipeline_trace
            )
        except Exception as e:
            self.logger.error(f"Error processing query with trace: {e}")
            return RAGResult(
                answer=f"Error processing query: {e}",
                sources=[],
                queries_used=[question],
                pipeline_trace=pipeline_trace
            )

    def clear_index(self) -> Dict:
        """Clear all vector store indexes including multi-index stores.

        This method completely resets all vector stores and indexes.

        Returns:
            Dict with clearing status.
        """
        try:
            # Clear the basic vector store
            self.vector_store.delete_collection()
            self.logger.info("Basic vector store cleared")

            # Clear all multi-index data completely
            if self.multi_index_enabled and self.multi_vector_store:
                try:
                    self.multi_vector_store.delete_all_data()
                    self.logger.info("Multi-index data completely cleared")
                except Exception as e:
                    self.logger.warning(f"Failed to clear multi-index data: {e}")

                # Clear all BM25 indexes
                if self.multi_bm25_indexer:
                    try:
                        self.multi_bm25_indexer.clear_all_indexes()
                        self.logger.info("All BM25 indexes cleared")
                    except Exception as e:
                        self.logger.warning(f"Failed to clear BM25 indexes: {e}")

            self.logger.info("Knowledge base (all indexes) cleared")
            return {"success": True, "message": "Knowledge base cleared (all indexes)"}
        except Exception as e:
            self.logger.error(f"Error clearing knowledge base: {e}")
            return {"success": False, "message": str(e)}

    # =============================================================================
    # Feedback Collection Methods
    # =============================================================================

    def _get_feedback_collector(self):
        """Get the feedback collector instance."""
        if not FEEDBACK_AVAILABLE or get_feedback_collector is None:
            return None
        return get_feedback_collector()

    def _infer_quality_score(self, pipeline_trace: Dict) -> float:
        """
        Infer quality score from retrieval results (implicit feedback).

        Args:
            pipeline_trace: The pipeline trace dictionary

        Returns:
            Quality score between 0.0 and 1.0
        """
        try:
            # Check if routing happened
            route_decision = pipeline_trace.get("route_decision", {})
            ml_route_decision = pipeline_trace.get("ml_route_decision", {})

            # Check fusion info for quality metrics
            # This would come from retrieval_result if we had access to it

            # Check if fallback was triggered
            fallback_triggered = route_decision.get("fallback_triggered", False)

            # Get top candidate score
            candidates = pipeline_trace.get("candidates", [])
            top_score = candidates[0].get("rrf_score", 0) if candidates else 0

            # Get coarse rank info
            coarse_ranking = pipeline_trace.get("coarse_ranking", [])
            top_coarse_score = coarse_ranking[0].get("coarse_score", 0) if coarse_ranking else 0

            # Infer quality based on multiple signals
            if fallback_triggered:
                # Fallback triggered suggests routing wasn't confident
                return 0.4

            if top_score < 0.1:
                return 0.3  # Very low retrieval score

            if top_score > 0.3 and top_coarse_score > 0.5:
                return 0.9  # High confidence retrieval

            if top_score > 0.2:
                return 0.7  # Good retrieval

            return 0.5  # Default middle
        except Exception:
            return 0.5  # Default on error

    def record_implicit_feedback(self, question: str, pipeline_trace: Dict) -> None:
        """
        Record implicit feedback based on retrieval quality signals.

        This is called automatically after query processing.
        The system infers user satisfaction from retrieval metrics.

        Args:
            question: The user query
            pipeline_trace: The pipeline trace dictionary
        """
        if not FEEDBACK_AVAILABLE:
            return

        collector = self._get_feedback_collector()
        if collector is None:
            return

        try:
            route_decision = pipeline_trace.get("route_decision", {})
            ml_route_decision = pipeline_trace.get("ml_route_decision", {})

            llm_predicted = route_decision.get("llm_doc_type") or route_decision.get("doc_type", "unknown")
            ml_predicted = ml_route_decision.get("doc_type") or route_decision.get("doc_type", "unknown")
            final_decision = route_decision.get("doc_type", "unknown")
            was_ml_override = route_decision.get("ml_validated", False)

            # Infer quality from retrieval metrics
            quality_score = self._infer_quality_score(pipeline_trace)

            # Extract extended feedback fields
            # ML type probabilities
            ml_probs = ml_route_decision.get("ml_probs", {})

            # Retrieval scores
            candidates = pipeline_trace.get("candidates", [])
            top_score = candidates[0].get("rrf_score", 0) if candidates else 0.0

            # Coarse and fine ranking scores
            coarse_ranking = pipeline_trace.get("coarse_ranking", [])
            coarse_score = coarse_ranking[0].get("coarse_score", 0.0) if coarse_ranking else 0.0

            fine_ranking = pipeline_trace.get("fine_ranking", [])
            fine_score = fine_ranking[0].get("relevance_score", 0.0) if fine_ranking else 0.0

            # Fallback and answer presence
            fallback_triggered = pipeline_trace.get("fallback_triggered", False)
            has_answer = any(c.get("has_answer") == "Y" for c in candidates) if candidates else False

            # Number of candidates returned
            num_candidates = pipeline_trace.get("candidate_count_after_dedup", len(candidates))

            # Routing confidence
            routing_confidence = ml_route_decision.get("confidence", "unknown")

            collector.record(
                query=question,
                llm_predicted=llm_predicted,
                ml_predicted=ml_predicted,
                final_decision=final_decision,
                retrieval_quality=quality_score,
                was_ml_override=was_ml_override,
                ml_probs=ml_probs,
                top_score=top_score,
                fallback_triggered=fallback_triggered,
                coarse_score=coarse_score,
                fine_score=fine_score,
                has_answer=has_answer,
                num_candidates=num_candidates,
                routing_confidence=routing_confidence,
            )
        except Exception as e:
            self.logger.warning(f"Failed to record implicit feedback: {e}")

    def record_explicit_feedback(
        self,
        question: str,
        is_helpful: bool,
        pipeline_trace: Dict,
    ) -> None:
        """
        Record explicit user feedback (helpful/not helpful button clicks).

        Args:
            question: The user query
            is_helpful: True if user clicked helpful, False if not helpful
            pipeline_trace: The pipeline trace dictionary

        Returns:
            Dict with confirmation message
        """
        if not FEEDBACK_AVAILABLE:
            return {"success": False, "message": "Feedback system not available"}

        collector = self._get_feedback_collector()
        if collector is None:
            return {"success": False, "message": "Feedback collector not initialized"}

        try:
            route_decision = pipeline_trace.get("route_decision", {})
            ml_route_decision = pipeline_trace.get("ml_route_decision", {})

            llm_predicted = route_decision.get("llm_doc_type") or route_decision.get("doc_type", "unknown")
            ml_predicted = ml_route_decision.get("doc_type") or route_decision.get("doc_type", "unknown")
            final_decision = route_decision.get("doc_type", "unknown")
            was_ml_override = route_decision.get("ml_validated", False)

            # User feedback directly sets quality score
            quality_score = 1.0 if is_helpful else 0.0

            # Extract extended feedback fields (same as implicit feedback)
            ml_probs = ml_route_decision.get("ml_probs", {})
            candidates = pipeline_trace.get("candidates", [])
            top_score = candidates[0].get("rrf_score", 0) if candidates else 0.0
            coarse_ranking = pipeline_trace.get("coarse_ranking", [])
            coarse_score = coarse_ranking[0].get("coarse_score", 0.0) if coarse_ranking else 0.0
            fine_ranking = pipeline_trace.get("fine_ranking", [])
            fine_score = fine_ranking[0].get("relevance_score", 0.0) if fine_ranking else 0.0
            fallback_triggered = pipeline_trace.get("fallback_triggered", False)
            has_answer = any(c.get("has_answer") == "Y" for c in candidates) if candidates else False
            num_candidates = pipeline_trace.get("candidate_count_after_dedup", len(candidates))
            routing_confidence = ml_route_decision.get("confidence", "unknown")

            collector.record(
                query=question,
                llm_predicted=llm_predicted,
                ml_predicted=ml_predicted,
                final_decision=final_decision,
                retrieval_quality=quality_score,
                was_ml_override=was_ml_override,
                ml_probs=ml_probs,
                top_score=top_score,
                fallback_triggered=fallback_triggered,
                coarse_score=coarse_score,
                fine_score=fine_score,
                has_answer=has_answer,
                num_candidates=num_candidates,
                routing_confidence=routing_confidence,
            )

            self.logger.info(f"Explicit feedback recorded: helpful={is_helpful}, query={question[:30]}...")
            return {"success": True, "message": "Feedback recorded"}

        except Exception as e:
            self.logger.error(f"Failed to record explicit feedback: {e}")
            return {"success": False, "message": str(e)}

    def get_feedback_stats(self) -> Dict:
        """Get feedback statistics."""
        if not FEEDBACK_AVAILABLE:
            return {"success": False, "message": "Feedback system not available"}

        collector = self._get_feedback_collector()
        if collector is None:
            return {"success": False, "message": "Feedback collector not initialized"}

        return collector.get_stats()

    def get_last_query_trace(self) -> Optional[Dict]:
        """Get the trace of the last query for feedback association."""
        return getattr(self, '_last_query_trace', None)


def main():
    """Main entry point for the LLMRAG application."""
    logger = setup_logging()
    logger.info("Starting LLMRAG application")

    print("=" * 60)
    print("LLMRAG - Document Q&A System")
    print("=" * 60)
    print("\nPrerequisites:")
    print("  1. Ollama must be running (ollama serve)")
    print("  2. Required models loaded:")
    print("     - ollama pull qwen2:1.5b")
    print("     - ollama pull qwen2:7b")
    print("     - sentence-transformers (bge-m3)")
    print("     - sentence-transformers (bge-reranker-base)")
    print()

    demo = create_web_ui()
    demo.launch(server_name="127.0.0.1", server_port=7861, show_error=True, share=False)


if __name__ == "__main__":
    main()

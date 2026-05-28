# retrieval/multi_retriever.py
from typing import List, Dict
from storage.vector_store import VectorStore
from config import rag_config


class MultiRetriever:
    """Multi-query retrieval with hybrid Dense + Sparse (BM25) RRF fusion."""

    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store

    @property
    def rrf_k(self) -> int:
        """每次使用时从配置读取，支持 A/B 测试动态切换"""
        return getattr(rag_config, 'RRF_K', 60)

    def _get_format_config(self, file_format: str) -> Dict[str, float]:
        """
        Get retrieval configuration for a file format.

        Args:
            file_format: The file format (e.g., '.pdf', '.docx', '.md', '.txt')

        Returns:
            Dictionary with rrf_k, dense_weight, sparse_weight for the format
        """
        format_config = getattr(rag_config, 'FILE_FORMAT_RETRIEVAL_CONFIG', {})
        default_config = {
            "rrf_k": self.rrf_k,
            "dense_weight": 0.5,
            "sparse_weight": 0.5
        }
        return format_config.get(file_format, default_config)

    def retrieve(self, queries: List[str], top_k: int = None) -> List[dict]:
        """Retrieve documents for multiple queries using hybrid Dense+BM25 and fuse with RRF.

        Args:
            queries: List of query strings.
            top_k: Number of results to return.

        Returns:
            List of unique documents with RRF scores.
        """
        if top_k is None:
            top_k = rag_config.TOP_K_RETRIEVAL

        all_results = []

        for query in queries:
            # 1. Dense检索（向量语义检索）
            dense_results = self.vector_store.search(query, top_k=top_k * 2)
            for rank, result in enumerate(dense_results, 1):
                metadata = result.get('metadata', {})
                file_format = metadata.get('format', '.txt')
                fmt_cfg = self._get_format_config(file_format)
                rrf_score = 1 / (fmt_cfg['rrf_k'] + rank)
                result['rrf_score'] = rrf_score
                result['query'] = query
                result['retrieval_type'] = 'dense'
                result['dense_weight'] = fmt_cfg['dense_weight']
                result['sparse_weight'] = fmt_cfg['sparse_weight']
                all_results.append(result)

            # 2. Sparse检索（BM25关键词检索）
            bm25_results = self.vector_store.search_bm25(query, top_k=top_k * 2)
            for rank, result in enumerate(bm25_results, 1):
                metadata = result.get('metadata', {})
                file_format = metadata.get('format', '.txt')
                fmt_cfg = self._get_format_config(file_format)
                rrf_score = 1 / (fmt_cfg['rrf_k'] + rank)
                result['rrf_score'] = rrf_score
                result['query'] = query
                result['retrieval_type'] = 'sparse'
                result['dense_weight'] = fmt_cfg['dense_weight']
                result['sparse_weight'] = fmt_cfg['sparse_weight']
                if not result.get('metadata'):
                    result['metadata'] = {}
                all_results.append(result)

        # 合并相同内容的文档，累加加权RRF分数
        doc_scores = {}
        for result in all_results:
            content = result['content']
            file_format = result.get('metadata', {}).get('format', '.txt')
            fmt_cfg = self._get_format_config(file_format)
            weight = fmt_cfg['dense_weight'] if result['retrieval_type'] == 'dense' else fmt_cfg['sparse_weight']
            weighted_score = result['rrf_score'] * weight

            if content not in doc_scores:
                doc_scores[content] = {
                    'content': content,
                    'metadata': result.get('metadata', {}),
                    'weighted_score': 0,
                    'queries': [],
                    'retrieval_types': set(),
                    'format': file_format
                }
            doc_scores[content]['weighted_score'] += weighted_score
            if result['query'] not in doc_scores[content]['queries']:
                doc_scores[content]['queries'].append(result['query'])
            doc_scores[content]['retrieval_types'].add(result.get('retrieval_type', 'unknown'))

        # 转换为可序列化的格式
        fused_results = []
        for content, data in doc_scores.items():
            fused_results.append({
                'content': content,
                'metadata': data['metadata'],
                'rrf_score': data['weighted_score'],
                'queries': data['queries'],
                'retrieval_types': list(data['retrieval_types'])
            })

        fused_results.sort(key=lambda x: x['rrf_score'], reverse=True)
        return fused_results[:top_k]

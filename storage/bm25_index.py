# storage/bm25_index.py
from typing import List, Optional, Tuple
import json
import os

try:
    from rank_bm25 import BM25Okapi
    BM25_AVAILABLE = True
except ImportError:
    BM25_AVAILABLE = False


class BM25Indexer:
    """BM25 sparse retrieval index for keyword-based search."""

    def __init__(self, persist_path: str = "data/bm25_index"):
        self.persist_path = persist_path
        os.makedirs(persist_path, exist_ok=True)
        self.documents = []  # List[str] - 存储原始文档内容
        self.doc_ids = []    # List[str] - 存储文档ID（用于关联metadata）
        self.bm25 = None
        self._load_index()

    def _load_index(self):
        """从磁盘加载已保存的索引"""
        index_file = os.path.join(self.persist_path, "bm25_index.json")
        docs_file = os.path.join(self.persist_path, "bm25_documents.json")

        if os.path.exists(index_file) and os.path.exists(docs_file):
            try:
                with open(docs_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.documents = data.get('documents', [])
                    self.doc_ids = data.get('doc_ids', [])

                if self.documents and BM25_AVAILABLE:
                    # 使用jieba分词
                    tokenized_docs = [self._tokenize(doc) for doc in self.documents]
                    self.bm25 = BM25Okapi(tokenized_docs)
            except Exception:
                self.documents = []
                self.doc_ids = []
                self.bm25 = None

    def _save_index(self):
        """保存索引到磁盘"""
        docs_file = os.path.join(self.persist_path, "bm25_documents.json")
        try:
            with open(docs_file, 'w', encoding='utf-8') as f:
                json.dump({
                    'documents': self.documents,
                    'doc_ids': self.doc_ids
                }, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def _tokenize(self, text: str) -> List[str]:
        """中文分词（使用jieba）+ 英文单词分离

        使用jieba分词器进行更准确的中文分词
        """
        import re
        import jieba

        text = text.lower()
        # 使用jieba分词
        tokens = list(jieba.cut(text))
        # 过滤空白token
        return [t for t in tokens if t.strip()]

    def add_documents(self, texts: List[str], doc_ids: List[str]):
        """添加文档到BM25索引

        Args:
            texts: 文档内容列表
            doc_ids: 文档ID列表（与vector_store中的ID对应）
        """
        if not texts or not BM25_AVAILABLE:
            return

        self.documents.extend(texts)
        self.doc_ids.extend(doc_ids)

        # 重新构建BM25索引
        tokenized_docs = [self._tokenize(doc) for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized_docs)

        self._save_index()

    def search(self, query: str, top_k: int = 8) -> List[dict]:
        """搜索BM25相关文档

        Args:
            query: 查询文本
            top_k: 返回结果数量

        Returns:
            List of dicts with 'content', 'doc_id', 'score'
        """
        if not self.bm25 or not self.documents or not BM25_AVAILABLE:
            return []

        query_tokens = self._tokenize(query)
        scores = self.bm25.get_scores(query_tokens)

        # 获取top_k个结果
        doc_scores = list(enumerate(scores))
        doc_scores.sort(key=lambda x: x[1], reverse=True)

        results = []
        for idx, score in doc_scores[:top_k]:
            results.append({
                'content': self.documents[idx],
                'doc_id': self.doc_ids[idx] if idx < len(self.doc_ids) else None,
                'score': float(score)
            })

        return results

    def delete_all(self):
        """清空所有索引"""
        self.documents = []
        self.doc_ids = []
        self.bm25 = None

        # 删除持久化文件
        try:
            index_file = os.path.join(self.persist_path, "bm25_index.json")
            docs_file = os.path.join(self.persist_path, "bm25_documents.json")
            if os.path.exists(index_file):
                os.remove(index_file)
            if os.path.exists(docs_file):
                os.remove(docs_file)
        except Exception:
            pass

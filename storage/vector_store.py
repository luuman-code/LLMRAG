# storage/vector_store.py
import chromadb
from chromadb.config import Settings
from typing import List, Optional
import os
import uuid
import time

from models.embedding import EmbeddingModel
from storage.bm25_index import BM25Indexer


class VectorStore:
    """Vector store using ChromaDB for similarity search with BM25 hybrid retrieval."""

    def __init__(self, persist_directory: str = "data/chroma_db"):
        # Resolve to absolute path relative to this file's directory to avoid
        # issues with working directory changes. This ensures ChromaDB data
        # is always stored at a consistent location.
        _base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if not os.path.isabs(persist_directory):
            persist_directory = os.path.join(_base_dir, persist_directory)
        self.persist_directory = persist_directory
        os.makedirs(persist_directory, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )
        self.embedding_model = EmbeddingModel()
        self.collection = None
        # BM25索引 - 用于稀疏检索（关键词匹配）
        self.bm25_indexer = BM25Indexer(persist_path=persist_directory)

    def add_documents(self, texts: List[str], metadatas: Optional[List[dict]] = None,
                      collection_name: str = "documents"):
        """Add documents to the vector store.

        Args:
            texts: List of text chunks to add.
            metadatas: Optional list of metadata dicts for each text.
            collection_name: Name of the collection.
        """
        if not texts:
            return

        self.collection = self.client.get_or_create_collection(name=collection_name)

        if metadatas is None:
            metadatas = [{}] * len(texts)

        # 获取现有文档数量，生成不重复的ID
        existing_count = self.collection.count() if hasattr(self.collection, 'count') else 0

        embeddings = self.embedding_model.encode(texts)

        # 使用 UUID + 时间戳 确保唯一性
        ids = [f"doc_{existing_count + i}_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}"
               for i in range(len(texts))]

        self.collection.add(
            embeddings=embeddings.tolist(),
            documents=texts,
            metadatas=metadatas,
            ids=ids
        )

        # 同时添加到BM25索引（用于稀疏检索）
        self.bm25_indexer.add_documents(texts, ids)

    def search(self, query: str, top_k: int = 8, collection_name: str = "documents") -> List[dict]:
        """Search for similar documents.

        Args:
            query: Query text.
            top_k: Number of results to return.
            collection_name: Name of the collection to search.

        Returns:
            List of result dicts with 'content', 'metadata', and 'distance'.
        """
        self.collection = self.client.get_or_create_collection(name=collection_name)

        query_embedding = self.embedding_model.encode(query)

        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=top_k
        )

        formatted_results = []
        if results['documents'] and len(results['documents']) > 0:
            for i, doc in enumerate(results['documents'][0]):
                formatted_results.append({
                    "content": doc,
                    "metadata": results['metadatas'][0][i] if results['metadatas'] else {},
                    "distance": results['distances'][0][i] if results['distances'] else 0.0
                })

        return formatted_results

    def search_with_filter(
        self,
        query: str,
        where: dict,
        top_k: int = 8,
        collection_name: str = "documents"
    ) -> List[dict]:
        """Search for similar documents with metadata filtering.

        Args:
            query: Query text.
            where: ChromaDB where filter dictionary.
            top_k: Number of results to return.
            collection_name: Name of the collection to search.

        Returns:
            List of result dicts with 'content', 'metadata', and 'distance'.
        """
        self.collection = self.client.get_or_create_collection(name=collection_name)
        query_embedding = self.embedding_model.encode(query)

        results = self.collection.query(
            query_embeddings=query_embedding.tolist(),
            n_results=top_k,
            where=where
        )

        formatted_results = []
        if results['documents'] and len(results['documents']) > 0:
            for i, doc in enumerate(results['documents'][0]):
                formatted_results.append({
                    "content": doc,
                    "metadata": results['metadatas'][0][i] if results['metadatas'] else {},
                    "distance": results['distances'][0][i] if results['distances'] else 0.0
                })

        return formatted_results

    def search_bm25(self, query: str, top_k: int = 8) -> List[dict]:
        """Search using BM25 sparse retrieval (keyword matching).

        Args:
            query: Query text.
            top_k: Number of results to return.

        Returns:
            List of result dicts with 'content', 'doc_id', and 'score'.
        """
        return self.bm25_indexer.search(query, top_k)

    def delete_collection(self, collection_name: str = "documents"):
        """Delete a collection and its persisted data.

        Args:
            collection_name: Name of the collection to delete.
        """
        try:
            self.client.delete_collection(name=collection_name)
        except Exception:
            pass

        # 清理持久化目录中的数据文件
        try:
            import shutil
            persist_path = self.persist_directory
            if os.path.exists(persist_path):
                for item in os.listdir(persist_path):
                    item_path = os.path.join(persist_path, item)
                    if item.startswith('collection-') or item.endswith('.sqlite') or item.endswith('.duckdb'):
                        if os.path.isfile(item_path):
                            os.remove(item_path)
                        elif os.path.isdir(item_path):
                            shutil.rmtree(item_path)
        except Exception:
            pass

        # 清空BM25索引
        self.bm25_indexer.delete_all()

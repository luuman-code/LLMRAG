# storage/multi_vector_store.py
"""
Multi-Vector Store - Manages multiple vector collections for different document types.

This module provides a thread-safe interface for managing separate ChromaDB collections
and BM25 indexes for different document types (policy, faq, manual, report, legal).

Author: LLM RAG Team
"""

import chromadb
from chromadb.config import Settings
from typing import List, Optional, Dict, Union
import os
import uuid
import time
import threading
from contextlib import contextmanager

from models.embedding import EmbeddingModel
from storage.bm25_index import BM25Indexer
from config.multi_index_config import MultiIndexConfig, DocumentType
from config import rag_config


class MultiVectorStore:
    """
    Multi-Vector Store managing separate collections for different document types.

    This class provides thread-safe management of multiple ChromaDB collections,
    one for each supported document type, while maintaining backward compatibility
    with the existing VectorStore interface.

    Attributes:
        persist_directory: Base directory for persisting ChromaDB data
        config: MultiIndexConfig instance for document type configurations

    Example:
        >>> store = MultiVectorStore("data/chroma_db")
        >>> store.add_documents("policy", ["政策文件内容..."], [{"source": "policy.pdf"}])
        >>> results = store.search("policy", "查找相关政策规定", top_k=5)
    """

    # Default collection name for backward compatibility
    DEFAULT_COLLECTION_NAME = "documents"

    def __init__(self, persist_directory: str = "data/chroma_db"):
        """
        Initialize the MultiVectorStore.

        Args:
            persist_directory: Base directory for ChromaDB persistence
        """
        # Resolve to absolute path relative to this file's directory to avoid
        # issues with working directory changes. This ensures ChromaDB data
        # is always stored at a consistent location.
        _base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        if not os.path.isabs(persist_directory):
            persist_directory = os.path.join(_base_dir, persist_directory)
        self.persist_directory = persist_directory
        os.makedirs(persist_directory, exist_ok=True)

        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )

        # Initialize embedding model
        self.embedding_model = EmbeddingModel()

        # Load multi-index configuration
        self.config = MultiIndexConfig.get_default_config()

        # Cache for ChromaDB collections by doc_type
        self._collections: Dict[str, chromadb.Collection] = {}

        # Locks for thread-safe collection access
        self._locks: Dict[str, threading.Lock] = {}
        self._global_lock = threading.RLock()

        # Cache for BM25 indexers by doc_type
        self._bm25_indexers: Dict[str, BM25Indexer] = {}

        # Initialize BM25 indexer for default collection
        self._default_bm25_indexer = BM25Indexer(persist_path=persist_directory)

    def _get_lock(self, key: str) -> threading.Lock:
        """
        Get or create a lock for the specified key.

        Args:
            key: The key to get a lock for (typically doc_type or collection name)

        Returns:
            A threading.Lock instance
        """
        with self._global_lock:
            if key not in self._locks:
                self._locks[key] = threading.Lock()
            return self._locks[key]

    @contextmanager
    def _collection_lock(self, doc_type: Optional[str] = None):
        """
        Context manager for thread-safe collection operations.

        Args:
            doc_type: Optional document type for type-specific locking
        """
        lock_key = doc_type if doc_type else self.DEFAULT_COLLECTION_NAME
        lock = self._get_lock(lock_key)
        lock.acquire()
        try:
            yield
        finally:
            lock.release()

    def _get_collection_name(self, doc_type: Optional[str] = None) -> str:
        """
        Get the collection name for a document type.

        Args:
            doc_type: The document type identifier

        Returns:
            The ChromaDB collection name
        """
        if doc_type is None:
            return self.DEFAULT_COLLECTION_NAME

        # Use config to get collection name if available
        index_config = self.config.get_index_config(doc_type)
        if index_config and index_config.vector_collection:
            return index_config.vector_collection

        # Fallback to default naming convention
        return f"{doc_type}_vectors"

    def _get_bm25_index_path(self, doc_type: Optional[str] = None) -> str:
        """
        Get the BM25 index path for a document type.

        Args:
            doc_type: The document type identifier

        Returns:
            The BM25 index persistence path
        """
        if doc_type is None:
            return self.persist_directory

        # Use config to get BM25 index path if available
        index_config = self.config.get_index_config(doc_type)
        if index_config and index_config.bm25_index:
            return os.path.join(self.persist_directory, index_config.bm25_index)

        # Fallback to default naming convention
        return os.path.join(self.persist_directory, f"{doc_type}_bm25")

    def _get_or_create_collection(self, doc_type: Optional[str] = None) -> chromadb.Collection:
        """
        Get or create a ChromaDB collection for the specified document type.

        Args:
            doc_type: The document type identifier

        Returns:
            The ChromaDB collection instance
        """
        collection_name = self._get_collection_name(doc_type)

        with self._global_lock:
            if collection_name not in self._collections:
                self._collections[collection_name] = self.client.get_or_create_collection(
                    name=collection_name
                )
            return self._collections[collection_name]

    def _get_bm25_indexer(self, doc_type: Optional[str] = None) -> BM25Indexer:
        """
        Get or create a BM25 indexer for the specified document type.

        Args:
            doc_type: The document type identifier

        Returns:
            The BM25Indexer instance
        """
        index_key = doc_type if doc_type else "default"

        with self._global_lock:
            if index_key not in self._bm25_indexers:
                bm25_path = self._get_bm25_index_path(doc_type)
                self._bm25_indexers[index_key] = BM25Indexer(persist_path=bm25_path)
            return self._bm25_indexers[index_key]

    def add_documents(
        self,
        texts: List[str],
        metadatas: Optional[List[dict]] = None,
        collection_name: str = "documents",
        doc_type: Optional[str] = None
    ) -> None:
        """
        Add documents to the vector store.

        This method supports two modes of operation:
        1. Backward compatible mode: When doc_type is None, uses collection_name
           for the collection (defaults to "documents")
        2. Document type mode: When doc_type is provided, uses the document type's
           configured collection name

        Args:
            texts: List of text chunks to add
            metadatas: Optional list of metadata dicts for each text
            collection_name: Name of the collection (used only when doc_type is None)
            doc_type: Optional document type for routing to type-specific collection

        Example:
            # Backward compatible usage
            store.add_documents(texts, metadatas)

            # Document type specific usage
            store.add_documents(texts, metadatas, doc_type="policy")
        """
        if not texts:
            return

        # Determine which collection to use
        if doc_type is not None:
            target_collection_name = self._get_collection_name(doc_type)
        else:
            target_collection_name = collection_name

        # Get collection and BM25 indexer
        collection = self._get_or_create_collection(doc_type)
        bm25_indexer = self._get_bm25_indexer(doc_type)

        with self._collection_lock(doc_type):
            if metadatas is None:
                metadatas = [{}] * len(texts)

            # Get existing document count for ID generation
            existing_count = collection.count() if hasattr(collection, 'count') else 0

            # Generate embeddings
            embeddings = self.embedding_model.encode(texts)

            # Generate unique document IDs
            ids = [
                f"doc_{existing_count + i}_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}"
                for i in range(len(texts))
            ]

            # Add to ChromaDB collection
            collection.add(
                embeddings=embeddings.tolist(),
                documents=texts,
                metadatas=metadatas,
                ids=ids
            )

            # Add to BM25 index for sparse retrieval
            bm25_indexer.add_documents(texts, ids)

    def add_chunk(
        self,
        chunk: dict,
        doc_type: str
    ) -> None:
        """
        Add a single chunk to the vector store with type routing.

        This method is used for chunk-level multi-type classification,
        where a single chunk may belong to multiple types and needs
        to be stored in multiple type-specific collections.

        Args:
            chunk: Chunk dictionary containing:
                - content: str - The chunk text content
                - metadata: dict - Metadata including types, source, etc.
            doc_type: The document type for routing to type-specific collection

        Example:
            >>> store.add_chunk(
            ...     chunk={
            ...         "content": "政策规定第一条...",
            ...         "metadata": {"source": "policy.pdf", "types": {"policy": True}}
            ...     },
            ...     doc_type="policy"
            ... )
        """
        text = chunk.get("content", "")
        if not text:
            return

        # Merge chunk types with metadata
        metadata = chunk.get("metadata", {}).copy()
        chunk_types = chunk.get("types", {})

        # Convert types dict to JSON string for ChromaDB compatibility
        import json
        metadata["types"] = json.dumps(chunk_types) if chunk_types else "{}"

        # Add to the type-specific collection
        collection = self._get_or_create_collection(doc_type)
        bm25_indexer = self._get_bm25_indexer(doc_type)

        with self._collection_lock(doc_type):
            # Get existing document count for ID generation
            existing_count = collection.count() if hasattr(collection, 'count') else 0

            # Generate embedding
            embedding = self.embedding_model.encode([text])[0]

            # Generate unique document ID
            chunk_id = chunk.get("chunk_id", f"chunk_{existing_count}")
            doc_id = f"doc_{existing_count}_{int(time.time() * 1000)}_{uuid.uuid4().hex[:8]}"

            # Add to ChromaDB collection
            collection.add(
                embeddings=[embedding.tolist()],
                documents=[text],
                metadatas=[metadata],
                ids=[doc_id]
            )

            # Add to BM25 index
            bm25_indexer.add_documents([text], [doc_id])

    def search(
        self,
        query: str,
        top_k: int = 8,
        collection_name: str = "documents",
        doc_type: Optional[str] = None
    ) -> List[dict]:
        """
        Search for similar documents.

        This method supports two modes of operation:
        1. Backward compatible mode: When doc_type is None, searches in collection_name
           (defaults to "documents")
        2. Document type mode: When doc_type is provided, searches in the document type's
           configured collection

        Args:
            query: Query text
            top_k: Number of results to return
            collection_name: Name of the collection (used only when doc_type is None)
            doc_type: Optional document type for routing to type-specific collection

        Returns:
            List of result dicts with 'content', 'metadata', and 'distance'

        Example:
            # Backward compatible usage
            results = store.search("政策规定", top_k=5)

            # Document type specific usage
            results = store.search("政策规定", top_k=5, doc_type="policy")
        """
        # Determine which collection to search
        if doc_type is not None:
            target_collection_name = self._get_collection_name(doc_type)
        else:
            target_collection_name = collection_name

        collection = self._get_or_create_collection(doc_type)

        with self._collection_lock(doc_type):
            # Generate query embedding
            query_embedding = self.embedding_model.encode(query)

            # Execute similarity search
            results = collection.query(
                query_embeddings=query_embedding.tolist(),
                n_results=top_k
            )

            # Format results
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
        doc_type: Optional[str] = None
    ) -> List[dict]:
        """
        Search for similar documents with metadata filtering.

        This method supports two modes of operation:
        1. Backward compatible mode: When doc_type is None, searches in default collection
        2. Document type mode: When doc_type is provided, searches in the document type's
           configured collection

        Args:
            query: Query text
            where: ChromaDB where filter dictionary
            top_k: Number of results to return
            doc_type: Optional document type for routing to type-specific collection

        Returns:
            List of result dicts with 'content', 'metadata', and 'distance'
        """
        # Determine which collection to search
        if doc_type is not None:
            target_collection_name = self._get_collection_name(doc_type)
        else:
            target_collection_name = self.DEFAULT_COLLECTION_NAME

        collection = self._get_or_create_collection(doc_type)

        with self._collection_lock(doc_type):
            # Generate query embedding
            query_embedding = self.embedding_model.encode(query)

            # Execute similarity search with filter
            results = collection.query(
                query_embeddings=query_embedding.tolist(),
                n_results=top_k,
                where=where
            )

            # Format results
            formatted_results = []
            if results['documents'] and len(results['documents']) > 0:
                for i, doc in enumerate(results['documents'][0]):
                    formatted_results.append({
                        "content": doc,
                        "metadata": results['metadatas'][0][i] if results['metadatas'] else {},
                        "distance": results['distances'][0][i] if results['distances'] else 0.0
                    })

            return formatted_results

    def search_bm25(
        self,
        query: str,
        top_k: int = 8,
        doc_type: Optional[str] = None
    ) -> List[dict]:
        """
        Search using BM25 sparse retrieval (keyword matching).

        Args:
            query: Query text
            top_k: Number of results to return
            doc_type: Optional document type for type-specific BM25 search

        Returns:
            List of result dicts with 'content', 'doc_id', and 'score'
        """
        bm25_indexer = self._get_bm25_indexer(doc_type)
        return bm25_indexer.search(query, top_k)

    def delete_collection(self, doc_type: Optional[str] = None, collection_name: Optional[str] = None) -> None:
        """
        Delete a collection and its persisted data.

        Either doc_type or collection_name must be provided. If both are provided,
        doc_type takes precedence.

        Args:
            doc_type: Document type whose collection should be deleted
            collection_name: Name of the collection to delete (used when doc_type is None)

        Example:
            # Delete by document type
            store.delete_collection(doc_type="policy")

            # Delete by collection name (backward compatible)
            store.delete_collection(collection_name="documents")
        """
        if doc_type is not None:
            target_collection_name = self._get_collection_name(doc_type)
        elif collection_name is not None:
            target_collection_name = collection_name
        else:
            raise ValueError("Either doc_type or collection_name must be provided")

        with self._collection_lock(doc_type):
            # Delete from ChromaDB
            try:
                self.client.delete_collection(name=target_collection_name)
            except Exception:
                pass

            # Remove from cache
            with self._global_lock:
                if target_collection_name in self._collections:
                    del self._collections[target_collection_name]

            # Clear BM25 index for the collection
            if doc_type:
                index_key = doc_type
            else:
                index_key = "default"

            with self._global_lock:
                if index_key in self._bm25_indexers:
                    self._bm25_indexers[index_key].delete_all()

    def delete_all_data(self) -> None:
        """
        Delete ALL data and reset the vector store to clean state.

        This method completely removes all ChromaDB data and resets all internal state.
        Use this for a complete reset of the knowledge base.

        Note: After calling this method, you should create a new instance of MultiVectorStore
        to avoid stale state issues.
        """
        import shutil

        # Delete all collections from ChromaDB
        try:
            for coll in self.client.list_collections():
                self.client.delete_collection(name=coll.name)
        except Exception:
            pass

        # Clear internal cache
        with self._global_lock:
            self._collections.clear()
            self._bm25_indexers.clear()

        # Delete all persisted data files
        if os.path.exists(self.persist_directory):
            for item in os.listdir(self.persist_directory):
                item_path = os.path.join(self.persist_directory, item)
                try:
                    if os.path.isfile(item_path):
                        os.remove(item_path)
                    elif os.path.isdir(item_path):
                        shutil.rmtree(item_path)
                except Exception:
                    pass

    def list_collections(self) -> List[str]:
        """
        List all managed collections.

        Returns:
            List of collection names
        """
        all_collections = []

        # Get collections from cache
        with self._global_lock:
            all_collections.extend(self._collections.keys())

        # Also get all collections from ChromaDB client
        try:
            chroma_collections = self.client.list_collections()
            for coll in chroma_collections:
                if coll.name not in all_collections:
                    all_collections.append(coll.name)
        except Exception:
            pass

        # Get configured document type collections
        for doc_type in DocumentType.values():
            collection_name = self._get_collection_name(doc_type)
            if collection_name not in all_collections:
                all_collections.append(collection_name)

        return sorted(list(set(all_collections)))

    def get_collection_name(self, doc_type: str) -> str:
        """
        Get the collection name for a document type.

        Args:
            doc_type: The document type identifier

        Returns:
            The ChromaDB collection name for the document type

        Example:
            >>> store.get_collection_name("policy")
            'policy_vectors'
        """
        return self._get_collection_name(doc_type)

    def get_retrieval_config(self, doc_type: str) -> Optional[dict]:
        """
        Get retrieval configuration for a document type.

        Args:
            doc_type: The document type identifier

        Returns:
            Dictionary with retrieval configuration (rrf_k, dense_weight, sparse_weight)
            or None if document type not found
        """
        retrieval_config = self.config.get_retrieval_config(doc_type)
        if retrieval_config:
            return retrieval_config.to_dict()
        return None

    def get_collection_count(self, doc_type: Optional[str] = None) -> int:
        """
        Get the number of documents in a collection.

        Args:
            doc_type: Document type (uses default collection if None)

        Returns:
            Number of documents in the collection
        """
        collection = self._get_or_create_collection(doc_type)
        return collection.count()

    def clear_cache(self) -> None:
        """
        Clear the internal collection cache.
        """
        with self._global_lock:
            self._collections.clear()
            self._locks.clear()
            self._bm25_indexers.clear()
            # Re-initialize default BM25 indexer
            self._default_bm25_indexer = BM25Indexer(persist_path=self.persist_directory)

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
            "rrf_k": 60,
            "dense_weight": 0.5,
            "sparse_weight": 0.5
        }
        return format_config.get(file_format, default_config)

    def hybrid_search(
        self,
        query: str,
        top_k: int = 8,
        doc_type: Optional[str] = None,
        alpha: float = 0.5
    ) -> List[dict]:
        """
        Perform hybrid search combining dense and sparse retrieval.

        Uses RRF (Reciprocal Rank Fusion) to combine vector similarity
        and BM25 keyword matching results.

        Args:
            query: Query text
            top_k: Number of results to return
            doc_type: Optional document type for type-specific search
            alpha: Weight for dense retrieval (1 - alpha for sparse)
                   Only used if no retrieval config exists for doc_type

        Returns:
            List of result dicts with 'content', 'metadata', 'distance', and 'score'
        """
        # Get retrieval config
        retrieval_config = self.config.get_retrieval_config(doc_type) if doc_type else None

        if retrieval_config:
            dense_weight = retrieval_config.get('dense_weight', 0.5)
            sparse_weight = retrieval_config.get('sparse_weight', 0.5)
            rrf_k = retrieval_config.get('rrf_k', 60)
        else:
            dense_weight = 1 - alpha
            sparse_weight = alpha
            rrf_k = 60

        # Get dense and sparse results
        dense_results = self.search(query=query, top_k=top_k * 2, doc_type=doc_type)
        sparse_results = self.search_bm25(query=query, top_k=top_k * 2, doc_type=doc_type)

        # Create result map with RRF scoring
        result_map = {}

        # Add dense results with dense weight
        for i, result in enumerate(dense_results):
            doc_id = result.get('metadata', {}).get('id', result.get('content', ''))
            metadata = result.get('metadata', {})
            file_format = metadata.get('format', '.txt')
            fmt_cfg = self._get_format_config(file_format)

            if doc_id not in result_map:
                rrf_score = 1.0 / (fmt_cfg['rrf_k'] + i + 1)
                result_map[doc_id] = {
                    'content': result['content'],
                    'metadata': metadata,
                    'dense_rank': i + 1,
                    'sparse_rank': None,
                    'dense_score': rrf_score,
                    'sparse_score': 0.0,
                    'combined_score': rrf_score * fmt_cfg['dense_weight']
                }

        # Add sparse results with sparse weight
        for i, result in enumerate(sparse_results):
            doc_id = result.get('doc_id', result.get('content', ''))
            metadata = result.get('metadata', {})
            file_format = metadata.get('format', '.txt')
            fmt_cfg = self._get_format_config(file_format)
            rrf_score = 1.0 / (fmt_cfg['rrf_k'] + i + 1)

            if doc_id in result_map:
                # Recalculate combined score with format-specific weights
                existing_metadata = result_map[doc_id]['metadata']
                existing_format = existing_metadata.get('format', '.txt')
                existing_fmt_cfg = self._get_format_config(existing_format)

                result_map[doc_id]['combined_score'] = (
                    result_map[doc_id]['dense_score'] * fmt_cfg['dense_weight'] +
                    rrf_score * fmt_cfg['sparse_weight']
                )
                result_map[doc_id]['sparse_rank'] = i + 1
                result_map[doc_id]['sparse_score'] = rrf_score
            else:
                result_map[doc_id] = {
                    'content': result['content'],
                    'metadata': metadata,
                    'dense_rank': None,
                    'sparse_rank': i + 1,
                    'dense_score': 0.0,
                    'sparse_score': rrf_score,
                    'combined_score': rrf_score * fmt_cfg['sparse_weight']
                }

        # Calculate combined RRF scores using format-specific weights
        for doc_id, result in result_map.items():
            metadata = result.get('metadata', {})
            file_format = metadata.get('format', '.txt')
            fmt_cfg = self._get_format_config(file_format)

            combined_score = (
                fmt_cfg['dense_weight'] * result['dense_score'] +
                fmt_cfg['sparse_weight'] * result['sparse_score']
            )
            result['score'] = combined_score
            result['distance'] = 1.0 - combined_score  # For backward compatibility

        # Sort by combined score and return top_k
        sorted_results = sorted(
            result_map.values(),
            key=lambda x: x['score'],
            reverse=True
        )[:top_k]

        return sorted_results

    def __repr__(self) -> str:
        """String representation of the MultiVectorStore."""
        collections = self.list_collections()
        return f"MultiVectorStore(persist_directory='{self.persist_directory}', collections={collections})"

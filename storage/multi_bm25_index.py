# storage/multi_bm25_index.py
"""
Multi-BM25 Indexer for managing multiple document type-specific BM25 indexes.

This module provides the MultiBM25Indexer class that manages separate BM25
indexes for different document types (policy, faq, manual, report, legal),
integrating with the MultiIndexConfig system for configuration management.

Author: LLM RAG Team
"""

from typing import Dict, List, Optional, Union
import os
from pathlib import Path

from .bm25_index import BM25Indexer
from config.multi_index_config import (
    MultiIndexConfig,
    DocumentType,
    IndexConfig,
)


class MultiBM25Indexer:
    """
    Manages multiple BM25 indexes for different document types.

    This class provides a unified interface for managing document-type-specific
    BM25 indexes, using the MultiIndexConfig system for configuration. It wraps
    individual BM25Indexer instances for each document type.

    Example:
        >>> indexer = MultiBM25Indexer(persist_path="data/bm25_indexes")
        >>> # Add documents to specific type
        >>> indexer.add_documents(["政策内容..."], ["doc1"], doc_type="policy")
        >>> # Search in specific type
        >>> results = indexer.search("政策查询", top_k=5, doc_type="policy")
        >>> # List all indexes
        >>> print(indexer.list_indexes())
    """

    # Default persist path for backward compatibility
    DEFAULT_PERSIST_PATH = "data/bm25_index"

    # Default document type for backward compatibility
    DEFAULT_DOC_TYPE = "default"

    def __init__(
        self,
        persist_path: str = "data/bm25_index",
        config: Optional[MultiIndexConfig] = None,
        base_path: Optional[str] = None,
    ):
        """
        Initialize the MultiBM25Indexer.

        Args:
            persist_path: Base path for index storage (used if config is None)
            config: Optional MultiIndexConfig instance for document type configs
            base_path: Optional base directory for index paths (appended to index names)

        Note:
            When config is provided, index paths are determined by the config's
            IndexConfig.bm25_index for each document type. The base_path is
            prepended to these paths if provided.
        """
        self.persist_path = persist_path
        self._config = config
        self._base_path = base_path
        self._indexes: Dict[str, BM25Indexer] = {}
        self._index_paths: Dict[str, str] = {}

        # Initialize default index for backward compatibility
        self._default_index_path = self._resolve_index_path(self.DEFAULT_DOC_TYPE)
        self._default_index = BM25Indexer(self._default_index_path)

    @property
    def config(self) -> Optional[MultiIndexConfig]:
        """Get the MultiIndexConfig instance if provided."""
        return self._config

    def _resolve_index_path(self, doc_type: str) -> str:
        """
        Resolve the index path for a document type.

        Args:
            doc_type: The document type identifier

        Returns:
            The resolved index path string
        """
        if self._config is not None:
            index_config = self._config.get_index_config(doc_type)
            if index_config is not None:
                path = index_config.bm25_index
                if self._base_path:
                    return os.path.join(self._base_path, path)
                return path

        # Fallback to default path structure
        return os.path.join(self.persist_path, doc_type)

    def _get_or_create_index(self, doc_type: str) -> BM25Indexer:
        """
        Get or create a BM25Indexer for the specified document type.

        Args:
            doc_type: The document type identifier

        Returns:
            The BM25Indexer instance for the document type
        """
        if doc_type not in self._indexes:
            index_path = self._resolve_index_path(doc_type)
            self._index_paths[doc_type] = index_path
            self._indexes[doc_type] = BM25Indexer(index_path)

        return self._indexes[doc_type]

    def add_documents(
        self,
        texts: List[str],
        doc_ids: Optional[List[str]] = None,
        doc_type: Optional[str] = None,
    ) -> None:
        """
        Add documents to the index.

        This method supports both type-specific indexing and backward-compatible
        default index usage.

        Args:
            texts: List of document text contents
            doc_ids: Optional list of document IDs (defaults to sequential indices)
            doc_type: Optional document type for type-specific indexing.
                     If None, uses the default index for backward compatibility.

        Note:
            When doc_type is provided, documents are added to the type-specific
            index. When doc_type is None, documents are added to the default
            index for backward compatibility with existing BM25Indexer usage.
        """
        if doc_type is not None:
            # Use type-specific index
            indexer = self._get_or_create_index(doc_type)
            indexer.add_documents(texts, doc_ids or [f"{doc_type}_{i}" for i in range(len(texts))])
        else:
            # Backward compatibility: use default index
            self._default_index.add_documents(texts, doc_ids or [f"doc_{i}" for i in range(len(texts))])

    def search(
        self,
        query: str,
        top_k: int = 8,
        doc_type: Optional[str] = None,
    ) -> List[dict]:
        """
        Search for relevant documents.

        This method supports both type-specific search and backward-compatible
        default index search.

        Args:
            query: The search query text
            top_k: Number of results to return (default: 8)
            doc_type: Optional document type to search within.
                     If None, searches the default index for backward compatibility.

        Returns:
            List of dicts with 'content', 'doc_id', and 'score' keys
        """
        if doc_type is not None:
            # Search in type-specific index
            if doc_type in self._indexes:
                return self._indexes[doc_type].search(query, top_k)
            # If index doesn't exist yet, return empty results
            return []
        else:
            # Backward compatibility: search in default index
            return self._default_index.search(query, top_k)

    def delete_index(self, doc_type: str) -> bool:
        """
        Delete the index for a specific document type.

        Args:
            doc_type: The document type whose index should be deleted

        Returns:
            True if the index was deleted, False if it didn't exist
        """
        if doc_type == self.DEFAULT_DOC_TYPE:
            # Clear the default index
            self._default_index.delete_all()
            return True

        if doc_type in self._indexes:
            # Delete the index
            self._indexes[doc_type].delete_all()
            del self._indexes[doc_type]

            # Clean up path tracking
            if doc_type in self._index_paths:
                del self._index_paths[doc_type]

            return True

        return False

    def list_indexes(self) -> List[str]:
        """
        List all managed index types.

        Returns:
            List of document type identifiers that have indexes
        """
        indexes = list(self._indexes.keys())

        # Include default index if it has documents
        if self._default_index.documents:
            indexes = [self.DEFAULT_DOC_TYPE] + indexes

        return indexes

    def get_index_path(self, doc_type: str) -> str:
        """
        Get the index path for a document type.

        Args:
            doc_type: The document type identifier

        Returns:
            The file system path to the index directory
        """
        if doc_type == self.DEFAULT_DOC_TYPE:
            return self._default_index_path

        if doc_type not in self._index_paths:
            self._resolve_index_path(doc_type)

        return self._index_paths.get(doc_type, self._resolve_index_path(doc_type))

    def get_index(self, doc_type: str) -> Optional[BM25Indexer]:
        """
        Get the BM25Indexer for a specific document type.

        Args:
            doc_type: The document type identifier

        Returns:
            The BM25Indexer instance if the index exists, None otherwise
        """
        if doc_type == self.DEFAULT_DOC_TYPE:
            return self._default_index
        return self._indexes.get(doc_type)

    def get_stats(self, doc_type: str) -> Optional[Dict[str, any]]:
        """
        Get statistics for a specific index.

        Args:
            doc_type: The document type identifier

        Returns:
            Dictionary with index statistics or None if index doesn't exist
        """
        indexer = self.get_index(doc_type)
        if indexer is None:
            return None

        return {
            "doc_type": doc_type,
            "doc_count": len(indexer.documents),
            "index_path": self.get_index_path(doc_type),
            "has_index": indexer.bm25 is not None,
        }

    def get_all_stats(self) -> Dict[str, Dict[str, any]]:
        """
        Get statistics for all indexes.

        Returns:
            Dictionary mapping doc_type to its statistics
        """
        stats = {}

        # Include default index
        stats[self.DEFAULT_DOC_TYPE] = self.get_stats(self.DEFAULT_DOC_TYPE)

        # Include all type-specific indexes
        for doc_type in self._indexes:
            if doc_type != self.DEFAULT_DOC_TYPE:
                stats[doc_type] = self.get_stats(doc_type)

        return stats

    def clear_all_indexes(self) -> None:
        """
        Clear all indexes managed by this indexer.

        This removes all documents from all indexes but does not delete
        the index files from disk.
        """
        # Clear default index
        self._default_index.delete_all()

        # Clear all type-specific indexes
        for indexer in self._indexes.values():
            indexer.delete_all()

    def document_count(self, doc_type: Optional[str] = None) -> int:
        """
        Get the number of documents in an index.

        Args:
            doc_type: Optional document type. If None, returns total across all indexes.

        Returns:
            Number of documents in the specified index or total count
        """
        if doc_type is not None:
            indexer = self.get_index(doc_type)
            if indexer is None:
                return 0
            return len(indexer.documents)

        # Sum all documents across all indexes
        total = len(self._default_index.documents)
        for indexer in self._indexes.values():
            total += len(indexer.documents)
        return total

    def __contains__(self, doc_type: str) -> bool:
        """
        Check if an index exists for the given document type.

        Args:
            doc_type: The document type to check

        Returns:
            True if an index exists for the document type
        """
        if doc_type == self.DEFAULT_DOC_TYPE:
            return True
        return doc_type in self._indexes

    def __len__(self) -> int:
        """
        Get the number of indexes managed by this indexer.

        Returns:
            Number of indexes (including default)
        """
        return 1 + len(self._indexes)  # 1 for default

    def __repr__(self) -> str:
        """Return a string representation of the MultiBM25Indexer."""
        return (
            f"MultiBM25Indexer("
            f"persist_path={self.persist_path!r}, "
            f"indexes={list(self._indexes.keys())}, "
            f"default_doc_count={len(self._default_index.documents)})"
        )

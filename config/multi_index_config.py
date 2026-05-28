"""
Multi-Index Configuration System for LLM RAG

This module provides a type-safe configuration system for managing multiple
document type indices, retrieval settings, and routing rules.

Author: LLM RAG Team
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict, Union

import yaml


# =============================================================================
# Enums and Constants
# =============================================================================

class DocumentType(str, Enum):
    """Supported document types in the RAG system."""
    POLICY = "policy"
    FAQ = "faq"
    MANUAL = "manual"
    REPORT = "report"
    LEGAL = "legal"

    @classmethod
    def values(cls) -> List[str]:
        """Return all document type values as strings."""
        return [e.value for e in cls]


# =============================================================================
# TypedDict Definitions
# =============================================================================

class IndexConfigDict(TypedDict, total=False):
    """Typed dictionary for index configuration."""
    vector_collection: str
    bm25_index: str
    chunk_size: int


class RetrievalConfigDict(TypedDict, total=False):
    """Typed dictionary for retrieval configuration."""
    rrf_k: int
    dense_weight: float
    sparse_weight: float


class DocumentTypeConfigDict(TypedDict, total=False):
    """Typed dictionary for document type configuration."""
    description: str
    index: IndexConfigDict
    retrieval: RetrievalConfigDict


class RouteRuleDict(TypedDict, total=False):
    """Typed dictionary for a single route rule."""
    keywords: List[str]
    target: str


class RoutesConfigDict(TypedDict, total=False):
    """Typed dictionary for routes configuration."""
    rules: List[RouteRuleDict]


class GlobalConfigDict(TypedDict, total=False):
    """Typed dictionary for global configuration."""
    default_chunk_size: int
    default_rrf_k: int
    default_dense_weight: float
    default_sparse_weight: float


class MultiIndexConfigDict(TypedDict, total=False):
    """Typed dictionary for the complete multi-index configuration."""
    global_config: GlobalConfigDict
    document_types: Dict[str, DocumentTypeConfigDict]
    routes: RoutesConfigDict


# =============================================================================
# Dataclass Definitions
# =============================================================================

@dataclass(frozen=True)
class IndexConfig:
    """
    Configuration for index storage and parameters.

    Attributes:
        vector_collection: Name of the ChromaDB collection for vector storage
        bm25_index: Name/path for BM25 index file
        chunk_size: Recommended chunk size for this document type
    """
    vector_collection: str
    bm25_index: str
    chunk_size: int

    def to_dict(self) -> IndexConfigDict:
        """Convert to dictionary representation."""
        return {
            "vector_collection": self.vector_collection,
            "bm25_index": self.bm25_index,
            "chunk_size": self.chunk_size,
        }

    @classmethod
    def from_dict(cls, data: IndexConfigDict) -> IndexConfig:
        """Create IndexConfig from dictionary."""
        return cls(
            vector_collection=data.get("vector_collection", ""),
            bm25_index=data.get("bm25_index", ""),
            chunk_size=data.get("chunk_size", 500),
        )


@dataclass(frozen=True)
class RetrievalConfig:
    """
    Configuration for retrieval fusion and weighting.

    Attributes:
        rrf_k: K parameter for Reciprocal Rank Fusion (RRF)
        dense_weight: Weight for dense retrieval results (0.0 to 1.0)
        sparse_weight: Weight for sparse retrieval results (0.0 to 1.0)
    """
    rrf_k: int
    dense_weight: float
    sparse_weight: float

    def __post_init__(self) -> None:
        """Validate weights sum to approximately 1.0."""
        # Allow some tolerance for floating point
        total = self.dense_weight + self.sparse_weight
        if not (0.99 <= total <= 1.01):
            # Auto-normalize if weights don't sum to 1
            if total > 0:
                object.__setattr__(self, 'dense_weight', self.dense_weight / total)
                object.__setattr__(self, 'sparse_weight', self.sparse_weight / total)

    def to_dict(self) -> RetrievalConfigDict:
        """Convert to dictionary representation."""
        return {
            "rrf_k": self.rrf_k,
            "dense_weight": self.dense_weight,
            "sparse_weight": self.sparse_weight,
        }

    @classmethod
    def from_dict(cls, data: RetrievalConfigDict) -> RetrievalConfig:
        """Create RetrievalConfig from dictionary."""
        return cls(
            rrf_k=data.get("rrf_k", 60),
            dense_weight=data.get("dense_weight", 0.5),
            sparse_weight=data.get("sparse_weight", 0.5),
        )


@dataclass(frozen=True)
class DocumentTypeConfig:
    """
    Complete configuration for a specific document type.

    Attributes:
        doc_type: The document type identifier
        description: Human-readable description of the document type
        index: Index storage configuration
        retrieval: Retrieval fusion configuration
    """
    doc_type: str
    description: str
    index: IndexConfig
    retrieval: RetrievalConfig

    def to_dict(self) -> DocumentTypeConfigDict:
        """Convert to dictionary representation."""
        return {
            "description": self.description,
            "index": self.index.to_dict(),
            "retrieval": self.retrieval.to_dict(),
        }

    @classmethod
    def from_dict(cls, doc_type: str, data: DocumentTypeConfigDict) -> DocumentTypeConfig:
        """Create DocumentTypeConfig from dictionary."""
        index_data = data.get("index", {})
        retrieval_data = data.get("retrieval", {})

        return cls(
            doc_type=doc_type,
            description=data.get("description", ""),
            index=IndexConfig.from_dict(index_data),
            retrieval=RetrievalConfig.from_dict(retrieval_data),
        )


@dataclass(frozen=True)
class RouteRule:
    """
    A routing rule that maps keywords to a target document type.

    Attributes:
        keywords: List of keywords that trigger this route
        target: The target document type to route to
    """
    keywords: List[str]
    target: str

    def matches(self, query: str) -> bool:
        """
        Check if any keyword matches the query.

        Args:
            query: The query string to check

        Returns:
            True if any keyword is found in the query
        """
        query_lower = query.lower()
        return any(keyword.lower() in query_lower for keyword in self.keywords)

    def to_dict(self) -> RouteRuleDict:
        """Convert to dictionary representation."""
        return {
            "keywords": self.keywords,
            "target": self.target,
        }

    @classmethod
    def from_dict(cls, data: RouteRuleDict) -> RouteRule:
        """Create RouteRule from dictionary."""
        return cls(
            keywords=data.get("keywords", []),
            target=data.get("target", ""),
        )


@dataclass(frozen=True)
class GlobalConfig:
    """
    Global default configuration applied across all document types.

    Attributes:
        default_chunk_size: Default chunk size for text splitting
        default_rrf_k: Default RRF K parameter for fusion
        default_dense_weight: Default weight for dense retrieval
        default_sparse_weight: Default weight for sparse retrieval
    """
    default_chunk_size: int = 500
    default_rrf_k: int = 60
    default_dense_weight: float = 0.5
    default_sparse_weight: float = 0.5

    def to_dict(self) -> GlobalConfigDict:
        """Convert to dictionary representation."""
        return {
            "default_chunk_size": self.default_chunk_size,
            "default_rrf_k": self.default_rrf_k,
            "default_dense_weight": self.default_dense_weight,
            "default_sparse_weight": self.default_sparse_weight,
        }

    @classmethod
    def from_dict(cls, data: Optional[GlobalConfigDict] = None) -> GlobalConfig:
        """Create GlobalConfig from dictionary."""
        if not data:
            return cls()
        return cls(
            default_chunk_size=data.get("default_chunk_size", 500),
            default_rrf_k=data.get("default_rrf_k", 60),
            default_dense_weight=data.get("default_dense_weight", 0.5),
            default_sparse_weight=data.get("default_sparse_weight", 0.5),
        )


@dataclass
class RoutesConfig:
    """
    Configuration for document type routing.

    Attributes:
        rules: List of routing rules in priority order
    """
    rules: List[RouteRule] = field(default_factory=list)

    def route(self, query: str) -> Optional[str]:
        """
        Route a query to the appropriate document type.

        Args:
            query: The query string to route

        Returns:
            The target document type if a rule matches, None otherwise
        """
        for rule in self.rules:
            if rule.matches(query):
                return rule.target
        return None

    def to_dict(self) -> RoutesConfigDict:
        """Convert to dictionary representation."""
        return {
            "rules": [rule.to_dict() for rule in self.rules],
        }

    @classmethod
    def from_dict(cls, data: Optional[RoutesConfigDict] = None) -> RoutesConfig:
        """Create RoutesConfig from dictionary."""
        if not data:
            return cls()
        rules_data = data.get("rules", [])
        return cls(
            rules=[RouteRule.from_dict(r) for r in rules_data],
        )


# =============================================================================
# Main Configuration Class
# =============================================================================

class MultiIndexConfig:
    """
    Complete multi-index configuration manager.

    This class manages the configuration for multiple document type indices,
    including index storage, retrieval settings, and routing rules.

    Example:
        >>> config = MultiIndexConfig.load_from_file("config.json")
        >>> doc_type = config.routes.route("如何办理社保？")
        >>> if doc_type:
        ...     doc_config = config.get_document_type_config(doc_type)
        ...     print(f"Routing to: {doc_config.description}")
    """

    def __init__(
        self,
        global_config: GlobalConfig,
        document_types: Dict[str, DocumentTypeConfig],
        routes: RoutesConfig,
    ):
        """
        Initialize the multi-index configuration.

        Args:
            global_config: Global default configuration
            document_types: Dictionary mapping document type names to configs
            routes: Routing rules configuration
        """
        self._global = global_config
        self._document_types = document_types
        self._routes = routes

    @property
    def global_config(self) -> GlobalConfig:
        """Get the global configuration."""
        return self._global

    @property
    def document_types(self) -> Dict[str, DocumentTypeConfig]:
        """Get all document type configurations."""
        return self._document_types.copy()

    @property
    def routes(self) -> RoutesConfig:
        """Get the routes configuration."""
        return self._routes

    def get_document_type_config(self, doc_type: str) -> Optional[DocumentTypeConfig]:
        """
        Get configuration for a specific document type.

        Args:
            doc_type: The document type identifier

        Returns:
            The document type configuration if found, None otherwise
        """
        return self._document_types.get(doc_type)

    def get_index_config(self, doc_type: str) -> Optional[IndexConfig]:
        """
        Get index configuration for a specific document type.

        Args:
            doc_type: The document type identifier

        Returns:
            The index configuration if found, None otherwise
        """
        doc_config = self.get_document_type_config(doc_type)
        return doc_config.index if doc_config else None

    def get_retrieval_config(self, doc_type: str) -> Optional[RetrievalConfig]:
        """
        Get retrieval configuration for a specific document type.

        Args:
            doc_type: The document type identifier

        Returns:
            The retrieval configuration if found, None otherwise
        """
        doc_config = self.get_document_type_config(doc_type)
        return doc_config.retrieval if doc_config else None

    def route_query(self, query: str) -> Optional[str]:
        """
        Route a query to the appropriate document type.

        Args:
            query: The query string to route

        Returns:
            The target document type if a rule matches, None otherwise
        """
        return self._routes.route(query)

    def to_dict(self) -> MultiIndexConfigDict:
        """Convert to dictionary representation."""
        return {
            "global": self._global.to_dict(),
            "document_types": {
                doc_type: config.to_dict()
                for doc_type, config in self._document_types.items()
            },
            "routes": self._routes.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: MultiIndexConfigDict) -> MultiIndexConfig:
        """Create MultiIndexConfig from dictionary."""
        global_config = GlobalConfig.from_dict(data.get("global", {}))
        document_types_data = data.get("document_types", {})
        routes_data = data.get("routes", {})

        # Parse document types
        document_types = {}
        for doc_type, doc_config_data in document_types_data.items():
            document_types[doc_type] = DocumentTypeConfig.from_dict(doc_type, doc_config_data)

        routes = RoutesConfig.from_dict(routes_data)

        return cls(
            global_config=global_config,
            document_types=document_types,
            routes=routes,
        )

    @classmethod
    def load_from_file(
        cls,
        file_path: Union[str, Path],
        merge_with_defaults: bool = True,
    ) -> MultiIndexConfig:
        """
        Load configuration from a JSON or YAML file.

        Args:
            file_path: Path to the configuration file
            merge_with_defaults: If True, merge with default values

        Returns:
            The loaded MultiIndexConfig instance

        Raises:
            FileNotFoundError: If the configuration file doesn't exist
            ValueError: If the file format is not supported
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {file_path}")

        # Read file content
        content = file_path.read_text(encoding="utf-8")

        # Parse based on file extension
        suffix = file_path.suffix.lower()
        if suffix in (".yaml", ".yml"):
            data = yaml.safe_load(content)
        elif suffix == ".json":
            data = json.loads(content)
        else:
            raise ValueError(f"Unsupported file format: {suffix}. Use .json or .yaml")

        # Handle root-level config with "multi_index_config" key
        if "multi_index_config" in data:
            data = data["multi_index_config"]

        if merge_with_defaults:
            data = cls._merge_with_defaults(data)

        return cls.from_dict(data)

    @classmethod
    def load_from_dict(
        cls,
        data: Dict[str, Any],
        merge_with_defaults: bool = True,
    ) -> MultiIndexConfig:
        """
        Load configuration from a dictionary.

        Args:
            data: Configuration dictionary
            merge_with_defaults: If True, merge with default values

        Returns:
            The loaded MultiIndexConfig instance
        """
        if merge_with_defaults:
            data = cls._merge_with_defaults(data)
        return cls.from_dict(data)

    def save_to_file(
        self,
        file_path: Union[str, Path],
        include_multi_index_key: bool = True,
    ) -> None:
        """
        Save configuration to a JSON or YAML file.

        Args:
            file_path: Path to the output file
            include_multi_index_key: If True, wrap config in "multi_index_config" key

        Raises:
            ValueError: If the file format is not supported
        """
        file_path = Path(file_path)

        # Ensure parent directory exists
        file_path.parent.mkdir(parents=True, exist_ok=True)

        data = self.to_dict()
        if include_multi_index_key:
            data = {"multi_index_config": data}

        suffix = file_path.suffix.lower()
        if suffix in (".yaml", ".yml"):
            content = yaml.dump(data, allow_unicode=True, sort_keys=False)
        elif suffix == ".json":
            content = json.dumps(data, indent=2, ensure_ascii=False)
        else:
            raise ValueError(f"Unsupported file format: {suffix}. Use .json or .yaml")

        file_path.write_text(content, encoding="utf-8")

    @staticmethod
    def _merge_with_defaults(data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Merge configuration data with default values.

        Args:
            data: Input configuration dictionary

        Returns:
            Merged configuration with defaults applied
        """
        defaults = MultiIndexConfig._get_default_config()

        # Deep merge document types
        default_doc_types = defaults.get("document_types", {})
        input_doc_types = data.get("document_types", {})

        for doc_type, default_doc_config in default_doc_types.items():
            if doc_type not in input_doc_types:
                input_doc_types[doc_type] = default_doc_config
            else:
                # Merge with defaults for each document type
                input_doc_types[doc_type] = _deep_merge(
                    default_doc_config,
                    input_doc_types[doc_type]
                )

        data["document_types"] = input_doc_types

        # Merge global config
        if "global" in defaults:
            data["global"] = _deep_merge(defaults["global"], data.get("global", {}))

        # Merge routes (input takes precedence)
        if "routes" not in data and "routes" in defaults:
            data["routes"] = defaults["routes"]

        return data

    @staticmethod
    def _get_default_config() -> Dict[str, Any]:
        """
        Get the default configuration for all document types.

        Returns:
            Dictionary containing default configuration
        """
        return {
            "global": {
                "default_chunk_size": 500,
                "default_rrf_k": 60,
                "default_dense_weight": 0.5,
                "default_sparse_weight": 0.5,
            },
            "document_types": {
                "policy": {
                    "description": "政策文档",
                    "index": {
                        "vector_collection": "policy_vectors",
                        "bm25_index": "policy_bm25",
                        "chunk_size": 300,
                    },
                    "retrieval": {
                        "rrf_k": 40,
                        "dense_weight": 0.3,
                        "sparse_weight": 0.7,
                    },
                },
                "faq": {
                    "description": "问答文档",
                    "index": {
                        "vector_collection": "faq_vectors",
                        "bm25_index": "faq_bm25",
                        "chunk_size": 200,
                    },
                    "retrieval": {
                        "rrf_k": 50,
                        "dense_weight": 0.6,
                        "sparse_weight": 0.4,
                    },
                },
                "manual": {
                    "description": "操作手册",
                    "index": {
                        "vector_collection": "manual_vectors",
                        "bm25_index": "manual_bm25",
                        "chunk_size": 500,
                    },
                    "retrieval": {
                        "rrf_k": 60,
                        "dense_weight": 0.4,
                        "sparse_weight": 0.6,
                    },
                },
                "report": {
                    "description": "报告文档",
                    "index": {
                        "vector_collection": "report_vectors",
                        "bm25_index": "report_bm25",
                        "chunk_size": 800,
                    },
                    "retrieval": {
                        "rrf_k": 70,
                        "dense_weight": 0.5,
                        "sparse_weight": 0.5,
                    },
                },
                "legal": {
                    "description": "法律文档",
                    "index": {
                        "vector_collection": "legal_vectors",
                        "bm25_index": "legal_bm25",
                        "chunk_size": 400,
                    },
                    "retrieval": {
                        "rrf_k": 45,
                        "dense_weight": 0.2,
                        "sparse_weight": 0.8,
                    },
                },
            },
            "routes": {
                "rules": [
                    {"keywords": ["规定", "政策", "办法", "条例"], "target": "policy"},
                    {"keywords": ["如何", "怎么", "怎样", "什么", "为什么"], "target": "faq"},
                    {"keywords": ["手册", "指南", "操作", "使用说明"], "target": "manual"},
                    {"keywords": ["报告", "分析", "总结", "年度"], "target": "report"},
                    {"keywords": ["法律", "条款", "约定", "协议", "合同"], "target": "legal"},
                ],
            },
        }

    @classmethod
    def get_default_config(cls) -> MultiIndexConfig:
        """
        Get a MultiIndexConfig instance with default values.

        Returns:
            MultiIndexConfig with all default values
        """
        return cls.from_dict(cls._get_default_config())


# =============================================================================
# Utility Functions
# =============================================================================

def _deep_merge(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deep merge two dictionaries, with override taking precedence.

    Args:
        base: Base dictionary with default values
        override: Override dictionary

    Returns:
        Merged dictionary
    """
    result = base.copy()

    for key, value in override.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value

    return result


def create_sample_config(file_path: Union[str, Path]) -> None:
    """
    Create a sample configuration file at the specified path.

    Args:
        file_path: Path where the sample config will be created
    """
    config = MultiIndexConfig.get_default_config()
    config.save_to_file(file_path)


# =============================================================================
# Module Exports
# =============================================================================

__all__ = [
    # Enums
    "DocumentType",
    # TypedDicts
    "IndexConfigDict",
    "RetrievalConfigDict",
    "DocumentTypeConfigDict",
    "RouteRuleDict",
    "RoutesConfigDict",
    "GlobalConfigDict",
    "MultiIndexConfigDict",
    # Dataclasses
    "IndexConfig",
    "RetrievalConfig",
    "DocumentTypeConfig",
    "RouteRule",
    "GlobalConfig",
    "RoutesConfig",
    # Main Class
    "MultiIndexConfig",
    # Utility Functions
    "create_sample_config",
]

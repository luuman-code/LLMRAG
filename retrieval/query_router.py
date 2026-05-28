"""
Query Router Module

This module provides intelligent query routing capabilities based on document type
detection and query feature analysis. It uses keyword matching and pattern recognition
to route queries to the appropriate document collections.

Author: LLM RAG Team
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union

from config.multi_index_config import (
    MultiIndexConfig,
    RouteRule,
    RoutesConfig,
)


class ConfidenceLevel(str, Enum):
    """Confidence levels for routing decisions."""
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    UNKNOWN = "unknown"


class QueryLength(str, Enum):
    """Query length categories."""
    SHORT = "short"      # < 10 characters
    MEDIUM = "medium"    # 10-50 characters
    LONG = "long"        # > 50 characters


# Chinese question words for query structure analysis
CHINESE_QUESTION_WORDS = {
    "如何": "how",
    "怎么": "how",
    "怎样": "how",
    "什么": "what",
    "哪个": "which",
    "哪些": "which",
    "为什么": "why",
    "为何": "why",
    "哪里": "where",
    "哪儿": "where",
    "哪里": "where",
    "谁": "who",
    "什么时候": "when",
    "何时": "when",
    "多少": "how_many",
    "几": "how_many",
    "多少钱": "price",
    "好不好": "opinion",
    "可以吗": "permission",
    "能不能": "permission",
    "是否": "yes_no",
    "能不能": "ability",
    "会不会": "possibility",
}

# Pattern types for query analysis
PATTERN_TYPES = {
    "policy_specific": [
        r"规定",
        r"政策",
        r"办法",
        r"条例",
        r"标准",
        r"要求",
        r"必须",
        r"应当",
        r"不得",
        r"禁止",
        r"申报",
        r"审批",
        r"办理",
        r"流程",
    ],
    "faq_specific": [
        r"如何",
        r"怎么",
        r"怎样",
        r"什么",
        r"为什么",
        r"是不是",
        r"能不能",
        r"有没有",
        r"可以吗",
        r"好吗",
        r"吗",
    ],
    "manual_specific": [
        r"手册",
        r"指南",
        r"操作",
        r"使用说明",
        r"步骤",
        r"流程",
        r"方法",
        r"技巧",
        r"说明",
        r"介绍",
    ],
    "report_specific": [
        r"报告",
        r"分析",
        r"总结",
        r"年度",
        r"季度",
        r"月度",
        r"统计",
        r"数据",
        r"趋势",
    ],
    "legal_specific": [
        r"法律",
        r"条款",
        r"约定",
        r"协议",
        r"合同",
        r"规定",
        r"责任",
        r"义务",
        r"权利",
        r"违约",
        r"赔偿",
    ],
}


@dataclass
class QueryFeatures:
    """
    Extracted features from a query for routing analysis.

    Attributes:
        length: Query length category
        char_count: Number of characters in query
        has_question_word: Whether query contains question words
        question_types: Types of question words found
        matched_patterns: Patterns matched in the query
        pattern_types: Types of patterns detected
        is_chinese: Whether query appears to be in Chinese
        has_numbers: Whether query contains numeric content
        has_special_chars: Whether query contains special characters
    """
    length: QueryLength
    char_count: int
    has_question_word: bool
    question_types: List[str]
    matched_patterns: List[str]
    pattern_types: List[str]
    is_chinese: bool
    has_numbers: bool
    has_special_chars: bool

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "length": self.length.value if isinstance(self.length, QueryLength) else self.length,
            "char_count": self.char_count,
            "has_question_word": self.has_question_word,
            "question_types": self.question_types,
            "matched_patterns": self.matched_patterns,
            "pattern_types": self.pattern_types,
            "is_chinese": self.is_chinese,
            "has_numbers": self.has_numbers,
            "has_special_chars": self.has_special_chars,
        }


@dataclass
class RouteDecision:
    """
    Represents a routing decision for a query.

    Attributes:
        doc_type: The target document type (e.g., "policy", "faq", "manual")
        confidence: Confidence level of the routing decision
        reason: Human-readable explanation for the routing
        matched_keywords: List of keywords that triggered the decision
        query_features: Features extracted from the query
    """
    doc_type: str
    confidence: str
    reason: str
    matched_keywords: List[str] = field(default_factory=list)
    query_features: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate confidence level."""
        valid_confidences = [c.value for c in ConfidenceLevel]
        if self.confidence not in valid_confidences:
            # Default to unknown if invalid
            self.confidence = ConfidenceLevel.UNKNOWN.value

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary representation."""
        return {
            "doc_type": self.doc_type,
            "confidence": self.confidence,
            "reason": self.reason,
            "matched_keywords": self.matched_keywords,
            "query_features": self.query_features,
        }

    @property
    def is_confident(self) -> bool:
        """Check if routing confidence is high or medium."""
        return self.confidence in [ConfidenceLevel.HIGH.value, ConfidenceLevel.MEDIUM.value]

    @property
    def is_unknown(self) -> bool:
        """Check if routing could not determine document type."""
        return self.confidence == ConfidenceLevel.UNKNOWN.value or self.doc_type == "unknown"


class QueryRouter:
    """
    Intelligent query router that routes queries to appropriate document types.

    This router analyzes queries using multiple strategies:
    1. Keyword matching against configured route rules
    2. Query feature analysis (length, structure, patterns)
    3. Pattern recognition for document-type-specific indicators

    The routing decision includes confidence levels and detailed reasoning.

    Example:
        >>> config = MultiIndexConfig.get_default_config()
        >>> router = QueryRouter(config)
        >>> decision = router.route("如何办理社保？")
        >>> print(f"Route to: {decision.doc_type}, confidence: {decision.confidence}")

    Attributes:
        config: The MultiIndexConfig instance for routing rules
        default_doc_type: Default document type when no match is found
        enable_fuzzy_match: Whether to use fuzzy keyword matching
    """

    def __init__(
        self,
        config: Optional[MultiIndexConfig] = None,
        default_doc_type: str = "unknown",
        enable_fuzzy_match: bool = False,
    ):
        """
        Initialize the QueryRouter.

        Args:
            config: MultiIndexConfig instance for routing rules.
                   If None, uses default configuration.
            default_doc_type: Default document type when no match found.
                             Defaults to "unknown".
            enable_fuzzy_match: Whether to enable fuzzy keyword matching.
                               Defaults to False for performance.
        """
        self._config = config or MultiIndexConfig.get_default_config()
        self._default_doc_type = default_doc_type
        self._enable_fuzzy_match = enable_fuzzy_match
        self._custom_rules: List[RouteRule] = []

    @property
    def config(self) -> MultiIndexConfig:
        """Get the current configuration."""
        return self._config

    @property
    def default_doc_type(self) -> str:
        """Get the default document type."""
        return self._default_doc_type

    @default_doc_type.setter
    def default_doc_type(self, value: str) -> None:
        """Set the default document type."""
        self._default_doc_type = value

    @property
    def routes(self) -> RoutesConfig:
        """Get the routes configuration."""
        return self._config.routes

    def add_custom_rule(self, rule: RouteRule) -> None:
        """
        Add a custom routing rule.

        Custom rules take precedence over configured rules.

        Args:
            rule: The route rule to add
        """
        self._custom_rules.append(rule)

    def remove_custom_rule(self, rule: RouteRule) -> None:
        """
        Remove a custom routing rule.

        Args:
            rule: The route rule to remove
        """
        if rule in self._custom_rules:
            self._custom_rules.remove(rule)

    def clear_custom_rules(self) -> None:
        """Clear all custom routing rules."""
        self._custom_rules.clear()

    def update_config(self, config: MultiIndexConfig) -> None:
        """
        Update the configuration.

        Args:
            config: New MultiIndexConfig instance
        """
        self._config = config

    def analyze_query_features(self, query: str) -> QueryFeatures:
        """
        Analyze a query and extract relevant features.

        Args:
            query: The query string to analyze

        Returns:
            QueryFeatures object containing extracted features
        """
        query_stripped = query.strip()
        char_count = len(query_stripped)

        # Determine query length
        if char_count < 10:
            length = QueryLength.SHORT
        elif char_count <= 50:
            length = QueryLength.MEDIUM
        else:
            length = QueryLength.LONG

        # Check for Chinese characters
        is_chinese = bool(re.search(r'[\u4e00-\u9fff]', query_stripped))

        # Detect question words
        question_types: List[str] = []
        has_question_word = False
        for word, qtype in CHINESE_QUESTION_WORDS.items():
            if word in query_stripped:
                has_question_word = True
                if qtype not in question_types:
                    question_types.append(qtype)

        # Match patterns
        matched_patterns: List[str] = []
        pattern_types: List[str] = []

        for ptype, patterns in PATTERN_TYPES.items():
            for pattern in patterns:
                if re.search(pattern, query_stripped):
                    matched_patterns.append(pattern)
                    if ptype not in pattern_types:
                        pattern_types.append(ptype)

        # Check for numbers
        has_numbers = bool(re.search(r'\d+', query_stripped))

        # Check for special characters
        has_special_chars = bool(re.search(r'[!@#$%^&*(),.?":{}|<>]', query_stripped))

        return QueryFeatures(
            length=length,
            char_count=char_count,
            has_question_word=has_question_word,
            question_types=question_types,
            matched_patterns=matched_patterns,
            pattern_types=pattern_types,
            is_chinese=is_chinese,
            has_numbers=has_numbers,
            has_special_chars=has_special_chars,
        )

    def _match_keywords(
        self,
        query: str,
        rules: List[RouteRule],
    ) -> Tuple[Optional[str], List[str]]:
        """
        Match query against routing rules and return matched doc type and keywords.

        Args:
            query: The query to match
            rules: List of routing rules to check

        Returns:
            Tuple of (matched_doc_type, list of matched keywords)
        """
        query_lower = query.lower()
        matched_keywords: List[str] = []
        matched_doc_type: Optional[str] = None

        for rule in rules:
            rule_matched_keywords: List[str] = []
            for keyword in rule.keywords:
                if keyword.lower() in query_lower:
                    rule_matched_keywords.append(keyword)

            # Only consider it a match if at least one keyword from the rule matched
            if rule_matched_keywords:
                # Prioritize rules with more keyword matches
                if len(rule_matched_keywords) > len(matched_keywords):
                    matched_keywords = rule_matched_keywords
                    matched_doc_type = rule.target

        return matched_doc_type, matched_keywords

    def _calculate_confidence(
        self,
        matched_keywords: List[str],
        query_features: QueryFeatures,
        has_route_match: bool,
    ) -> Tuple[str, str]:
        """
        Calculate confidence level and reason for the routing decision.

        Args:
            matched_keywords: Keywords that matched
            query_features: Extracted query features
            has_route_match: Whether a route rule matched

        Returns:
            Tuple of (confidence_level, reason)
        """
        reasons: List[str] = []

        # Start with base confidence based on keyword matches
        num_keywords = len(matched_keywords)

        if has_route_match and num_keywords >= 2:
            confidence = ConfidenceLevel.HIGH
            reasons.append(f"Multiple keyword matches ({num_keywords} keywords)")
        elif has_route_match and num_keywords == 1:
            # Check for additional supporting evidence
            if query_features.pattern_types:
                confidence = ConfidenceLevel.HIGH
                reasons.append(f"Keyword match with pattern support ({matched_keywords[0]})")
            else:
                confidence = ConfidenceLevel.MEDIUM
                reasons.append(f"Single keyword match ({matched_keywords[0]})")
        elif has_route_match:
            confidence = ConfidenceLevel.MEDIUM
            reasons.append("Route rule matched")
        else:
            # No direct keyword match, use pattern analysis
            if query_features.pattern_types:
                pattern_confidence = self._assess_pattern_confidence(query_features)
                confidence = pattern_confidence
                reasons.append(f"Pattern-based detection ({', '.join(query_features.pattern_types)})")
            elif query_features.has_question_word:
                confidence = ConfidenceLevel.LOW
                reasons.append("Question word detected but no specific routing match")
            else:
                confidence = ConfidenceLevel.UNKNOWN
                reasons.append("No routing match found")

        # Adjust confidence based on query features
        if query_features.length == QueryLength.SHORT:
            if confidence == ConfidenceLevel.HIGH:
                confidence = ConfidenceLevel.MEDIUM
                reasons.append("Reduced confidence for short query")

        reason = "; ".join(reasons) if reasons else "Unable to determine routing"
        return confidence.value, reason

    def _assess_pattern_confidence(
        self,
        query_features: QueryFeatures,
    ) -> str:
        """
        Assess confidence based on pattern matching.

        Args:
            query_features: Extracted query features

        Returns:
            Confidence level string
        """
        pattern_count = len(query_features.pattern_types)

        if pattern_count >= 2:
            return ConfidenceLevel.MEDIUM.value
        elif pattern_count == 1:
            # Check if patterns are strong indicators
            strong_indicators = ["policy_specific", "legal_specific", "manual_specific"]
            if any(p in strong_indicators for p in query_features.pattern_types):
                return ConfidenceLevel.MEDIUM.value
            return ConfidenceLevel.LOW.value
        else:
            return ConfidenceLevel.UNKNOWN.value

    def route(self, query: str) -> RouteDecision:
        """
        Route a query to the appropriate document type.

        This method analyzes the query using multiple strategies and returns
        a comprehensive routing decision with confidence and reasoning.

        Args:
            query: The query string to route

        Returns:
            RouteDecision containing:
            - doc_type: The target document type
            - confidence: Confidence level (high, medium, low, unknown)
            - reason: Explanation for the routing decision
            - matched_keywords: Keywords that triggered the decision
            - query_features: Features extracted from the query
        """
        if not query or not query.strip():
            return RouteDecision(
                doc_type=self._default_doc_type,
                confidence=ConfidenceLevel.UNKNOWN.value,
                reason="Empty query, using default routing",
                matched_keywords=[],
                query_features={},
            )

        # Step 1: Extract query features
        query_features = self.analyze_query_features(query)
        query_features_dict = query_features.to_dict()

        # Step 2: Try keyword matching with custom rules first (higher priority)
        all_rules = self._custom_rules + list(self.routes.rules)
        matched_doc_type, matched_keywords = self._match_keywords(query, all_rules)

        has_route_match = matched_doc_type is not None

        # Step 3: If no match from rules, try pattern-based inference
        if not has_route_match and query_features.pattern_types:
            # Infer doc type from pattern types
            doc_type_from_pattern = self._infer_doc_type_from_patterns(
                query_features.pattern_types
            )
            if doc_type_from_pattern:
                matched_doc_type = doc_type_from_pattern
                has_route_match = True

        # Step 4: Calculate confidence and reason
        confidence, reason = self._calculate_confidence(
            matched_keywords,
            query_features,
            has_route_match,
        )

        # Step 5: Apply default if no confident match
        if matched_doc_type is None or confidence == ConfidenceLevel.UNKNOWN.value:
            if self._default_doc_type != "unknown":
                matched_doc_type = self._default_doc_type
                reason = f"{reason}. Using default document type: {self._default_doc_type}"
                confidence = ConfidenceLevel.LOW.value
            else:
                matched_doc_type = "unknown"

        return RouteDecision(
            doc_type=matched_doc_type,
            confidence=confidence,
            reason=reason,
            matched_keywords=matched_keywords,
            query_features=query_features_dict,
        )

    def _infer_doc_type_from_patterns(
        self,
        pattern_types: List[str],
    ) -> Optional[str]:
        """
        Infer document type from pattern types.

        Args:
            pattern_types: List of pattern types detected in query

        Returns:
            Inferred document type or None
        """
        # Mapping of pattern types to document types
        pattern_to_doc_type = {
            "policy_specific": "policy",
            "faq_specific": "faq",
            "manual_specific": "manual",
            "report_specific": "report",
            "legal_specific": "legal",
        }

        # Count pattern occurrences for each doc type
        doc_type_scores: Dict[str, int] = {}
        for ptype in pattern_types:
            if ptype in pattern_to_doc_type:
                doc_type = pattern_to_doc_type[ptype]
                doc_type_scores[doc_type] = doc_type_scores.get(doc_type, 0) + 1

        if doc_type_scores:
            # Return the doc type with highest score
            return max(doc_type_scores.items(), key=lambda x: x[1])[0]

        return None

    def route_multiple(self, queries: List[str]) -> List[RouteDecision]:
        """
        Route multiple queries.

        Args:
            queries: List of query strings to route

        Returns:
            List of RouteDecision objects
        """
        return [self.route(query) for query in queries]

    def get_routing_stats(
        self,
        queries: List[str],
    ) -> Dict[str, Any]:
        """
        Get routing statistics for a list of queries.

        Args:
            queries: List of queries to analyze

        Returns:
            Dictionary containing routing statistics
        """
        decisions = self.route_multiple(queries)

        stats = {
            "total_queries": len(queries),
            "by_doc_type": {},
            "by_confidence": {},
            "avg_keywords": 0,
            "total_keywords": 0,
        }

        confidence_counts: Dict[str, int] = {}
        doc_type_counts: Dict[str, int] = {}
        total_kw = 0

        for decision in decisions:
            # Count by doc type
            doc_type = decision.doc_type
            doc_type_counts[doc_type] = doc_type_counts.get(doc_type, 0) + 1

            # Count by confidence
            confidence = decision.confidence
            confidence_counts[confidence] = confidence_counts.get(confidence, 0) + 1

            # Count keywords
            total_kw += len(decision.matched_keywords)

        stats["by_doc_type"] = doc_type_counts
        stats["by_confidence"] = confidence_counts
        stats["total_keywords"] = total_kw
        stats["avg_keywords"] = total_kw / len(queries) if queries else 0

        return stats

    def explain_route(self, query: str) -> str:
        """
        Get a detailed explanation of the routing decision.

        Args:
            query: The query to explain

        Returns:
            Human-readable explanation string
        """
        decision = self.route(query)

        lines = [
            f"Query: {query}",
            f"",
            f"Routing Decision:",
            f"  Document Type: {decision.doc_type}",
            f"  Confidence: {decision.confidence}",
            f"  Reason: {decision.reason}",
        ]

        if decision.matched_keywords:
            lines.append(f"  Matched Keywords: {', '.join(decision.matched_keywords)}")

        features = decision.query_features
        lines.extend([
            "",
            "Query Features:",
            f"  Length: {features.get('length', 'unknown')} ({features.get('char_count', 0)} chars)",
            f"  Has Question Word: {features.get('has_question_word', False)}",
            f"  Question Types: {', '.join(features.get('question_types', [])) or 'none'}",
            f"  Pattern Types: {', '.join(features.get('pattern_types', [])) or 'none'}",
            f"  Is Chinese: {features.get('is_chinese', False)}",
        ])

        return "\n".join(lines)

    def get_available_routes(self) -> List[Dict[str, Any]]:
        """
        Get information about all available routes.

        Returns:
            List of route information dictionaries
        """
        routes_info = []
        for rule in self.routes.rules:
            routes_info.append({
                "keywords": rule.keywords,
                "target": rule.target,
                "num_keywords": len(rule.keywords),
            })

        if self._custom_rules:
            routes_info.append({
                "keywords": [kw for rule in self._custom_rules for kw in rule.keywords],
                "target": "custom",
                "num_keywords": sum(len(r.keywords) for r in self._custom_rules),
                "is_custom": True,
            })

        return routes_info


# =============================================================================
# Module Exports
# =============================================================================

__all__ = [
    "QueryRouter",
    "RouteDecision",
    "QueryFeatures",
    "ConfidenceLevel",
    "QueryLength",
    "PATTERN_TYPES",
    "CHINESE_QUESTION_WORDS",
]

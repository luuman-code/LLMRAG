"""
Route Registry - Custom Routing Rules Management with Priority Ordering

This module provides a RouteRegistry class for managing custom routing rules
with support for both keyword-based and regex pattern-based matching,
priority ordering, enable/disable toggling, and JSON persistence.

Author: LLM RAG Team
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, TypedDict, Union

from config.multi_index_config import MultiIndexConfig, RouteRule as DefaultRouteRule


# =============================================================================
# TypedDict Definitions
# =============================================================================

class RouteRuleDict(TypedDict, total=False):
    """Typed dictionary for a route rule."""
    rule_id: str
    name: str
    rule_type: str  # "keyword" or "regex"
    pattern: str  # The keyword or regex pattern
    target: str  # Target document type
    priority: int  # Higher = evaluated first
    enabled: bool  # Can be temporarily disabled


class RouteRegistryDict(TypedDict, total=False):
    """Typed dictionary for the complete route registry."""
    version: str
    rules: List[RouteRuleDict]
    metadata: Dict[str, Any]


# =============================================================================
# RouteRule Dataclass
# =============================================================================

@dataclass
class RouteRule:
    """
    A routing rule that maps keywords or regex patterns to a target document type.

    Attributes:
        rule_id: Unique identifier for the rule
        name: Human-readable name for the rule
        rule_type: Type of rule - "keyword" or "regex"
        pattern: The keyword or regex pattern to match
        target: The target document type to route to
        priority: Higher priority rules are evaluated first (default: 0)
        enabled: Whether the rule is active (default: True)

    Example:
        >>> rule = RouteRule(
        ...     rule_id="rule_001",
        ...     name="Policy Documents",
        ...     rule_type="keyword",
        ...     pattern="规定",
        ...     target="policy",
        ...     priority=10,
        ...     enabled=True
        ... )
        >>> rule.matches("这是一个规定文件")
        True
    """
    rule_id: str
    name: str
    rule_type: str  # "keyword" or "regex"
    pattern: str  # The keyword or regex pattern
    target: str  # Target document type
    priority: int = 0  # Higher = evaluated first
    enabled: bool = True  # Can be temporarily disabled

    # Cached compiled regex pattern
    _compiled_regex: Optional[re.Pattern] = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate rule_type and compile regex if needed."""
        if self.rule_type not in ("keyword", "regex"):
            raise ValueError(f"rule_type must be 'keyword' or 'regex', got '{self.rule_type}'")
        if self.rule_type == "regex":
            self._compile_regex()

    def _compile_regex(self) -> None:
        """Compile and cache the regex pattern."""
        try:
            self._compiled_regex = re.compile(self.pattern, re.IGNORECASE)
        except re.error as e:
            raise ValueError(f"Invalid regex pattern '{self.pattern}': {e}")

    def matches(self, query: str) -> bool:
        """
        Check if the query matches this rule's pattern.

        Args:
            query: The query string to check

        Returns:
            True if the query matches the pattern, False otherwise
        """
        if not self.enabled:
            return False

        if self.rule_type == "keyword":
            # Case-insensitive substring match
            return self.pattern.lower() in query.lower()
        elif self.rule_type == "regex":
            if self._compiled_regex is None:
                self._compile_regex()
            return self._compiled_regex is not None and bool(self._compiled_regex.search(query))
        return False

    def matches_exact(self, query: str) -> bool:
        """
        Check if the query exactly matches this rule's pattern (keyword only).

        Args:
            query: The query string to check

        Returns:
            True if the query exactly matches the keyword, False otherwise
        """
        if not self.enabled or self.rule_type != "keyword":
            return False
        return query.lower() == self.pattern.lower()

    def to_dict(self) -> RouteRuleDict:
        """
        Convert to dictionary representation.

        Returns:
            Dictionary containing rule data
        """
        return {
            "rule_id": self.rule_id,
            "name": self.name,
            "rule_type": self.rule_type,
            "pattern": self.pattern,
            "target": self.target,
            "priority": self.priority,
            "enabled": self.enabled,
        }

    @classmethod
    def from_dict(cls, data: RouteRuleDict) -> RouteRule:
        """
        Create RouteRule from dictionary.

        Args:
            data: Dictionary containing rule data

        Returns:
            RouteRule instance
        """
        return cls(
            rule_id=data.get("rule_id", str(uuid.uuid4())),
            name=data.get("name", ""),
            rule_type=data.get("rule_type", "keyword"),
            pattern=data.get("pattern", ""),
            target=data.get("target", ""),
            priority=data.get("priority", 0),
            enabled=data.get("enabled", True),
        )

    @classmethod
    def from_default_rule(cls, default_rule: DefaultRouteRule, rule_id: str, name: str, priority: int = 0) -> RouteRule:
        """
        Create a RouteRule from a MultiIndexConfig default RouteRule.

        Args:
            default_rule: The default RouteRule from MultiIndexConfig
            rule_id: Unique identifier for the new rule
            name: Human-readable name for the rule
            priority: Priority for the rule (default: 0)

        Returns:
            RouteRule instance
        """
        # Convert keywords to a combined pattern
        keywords = default_rule.keywords
        if len(keywords) == 1:
            pattern = keywords[0]
        else:
            # Join with | for regex-style matching but treat as keywords
            pattern = "|".join(re.escape(k) for k in keywords)

        return cls(
            rule_id=rule_id,
            name=name,
            rule_type="keyword",
            pattern=pattern,
            target=default_rule.target,
            priority=priority,
            enabled=True,
        )


# =============================================================================
# RouteRegistry Class
# =============================================================================

class RouteRegistry:
    """
    Registry for managing custom routing rules with priority ordering.

    This class provides a comprehensive interface for managing routing rules
    including adding, removing, enabling/disabling rules, and matching queries
    against all rules or finding the best match.

    Attributes:
        rules: Dictionary of rules indexed by rule_id
        default_rules: Reference to MultiIndexConfig default rules

    Example:
        >>> registry = RouteRegistry()
        >>> registry.add_keyword_rule(
        ...     name="Policy Route",
        ...     keywords=["规定", "政策"],
        ...     target="policy",
        ...     priority=10
        ... )
        >>> registry.add_regex_rule(
        ...     name="Email Route",
        ...     pattern=r"[\\w.-]+@[\\w.-]+\\.\\w+",
        ...     target="contact",
        ...     priority=20
        ... )
        >>> matches = registry.match("这是一个规定文件")
        >>> best = registry.get_best_match("规定")
        >>> registry.save_to_file("routes.json")
    """

    VERSION = "1.0.0"

    def __init__(
        self,
        default_config: Optional[MultiIndexConfig] = None,
        custom_rules_path: Optional[Union[str, Path]] = None,
    ):
        """
        Initialize the RouteRegistry.

        Args:
            default_config: Optional MultiIndexConfig to inherit default rules from
            custom_rules_path: Optional path to load custom rules from
        """
        self.rules: Dict[str, RouteRule] = {}
        self.default_config = default_config
        self._custom_rules_path = custom_rules_path

        # Load default rules from MultiIndexConfig if provided
        if self.default_config is not None:
            self._load_default_rules()

        # Load custom rules from file if path provided
        if self._custom_rules_path is not None:
            self.load_from_file(self._custom_rules_path)

    def _load_default_rules(self) -> None:
        """Load default rules from the associated MultiIndexConfig."""
        if self.default_config is None:
            return

        default_rules = self.default_config.routes.rules

        # Map default rules with IDs and names
        default_mappings = {
            "policy": ("Policy Keywords", 0),
            "faq": ("FAQ Keywords", 0),
            "manual": ("Manual Keywords", 0),
            "report": ("Report Keywords", 0),
            "legal": ("Legal Keywords", 0),
        }

        for rule in default_rules:
            target = rule.target
            if target in default_mappings:
                name, priority = default_mappings[target]
                rule_id = f"default_{target}_{uuid.uuid4().hex[:8]}"
                route_rule = RouteRule.from_default_rule(
                    default_rule=rule,
                    rule_id=rule_id,
                    name=name,
                    priority=priority,
                )
                self.rules[rule_id] = route_rule

    # =========================================================================
    # Rule Management Methods
    # =========================================================================

    def add_keyword_rule(
        self,
        name: str,
        keywords: Union[str, List[str]],
        target: str,
        priority: int = 0,
        rule_id: Optional[str] = None,
    ) -> str:
        """
        Add a keyword-based routing rule.

        Args:
            name: Human-readable name for the rule
            keywords: Single keyword or list of keywords to match
            target: Target document type to route to
            priority: Rule priority (higher = evaluated first, default: 0)
            rule_id: Optional custom rule ID (generated if not provided)

        Returns:
            The rule_id of the added rule

        Example:
            >>> rule_id = registry.add_keyword_rule(
            ...     name="Policy Documents",
            ...     keywords=["规定", "政策", "条例"],
            ...     target="policy",
            ...     priority=10
            ... )
        """
        if rule_id is None:
            rule_id = f"custom_{uuid.uuid4().hex[:8]}"

        # Convert single keyword or list to pattern
        if isinstance(keywords, str):
            pattern = keywords
        else:
            # Join multiple keywords with | for regex-style matching
            pattern = "|".join(re.escape(k) for k in keywords)

        rule = RouteRule(
            rule_id=rule_id,
            name=name,
            rule_type="keyword",
            pattern=pattern,
            target=target,
            priority=priority,
            enabled=True,
        )

        self.rules[rule_id] = rule
        return rule_id

    def add_regex_rule(
        self,
        name: str,
        pattern: str,
        target: str,
        priority: int = 0,
        rule_id: Optional[str] = None,
    ) -> str:
        """
        Add a regex pattern-based routing rule.

        Args:
            name: Human-readable name for the rule
            pattern: Regex pattern to match
            target: Target document type to route to
            priority: Rule priority (higher = evaluated first, default: 0)
            rule_id: Optional custom rule ID (generated if not provided)

        Returns:
            The rule_id of the added rule

        Raises:
            ValueError: If the regex pattern is invalid

        Example:
            >>> rule_id = registry.add_regex_rule(
            ...     name="Email Pattern",
            ...     pattern=r"[\\w.-]+@[\\w.-]+\\.\\w+",
            ...     target="contact",
            ...     priority=20
            ... )
        """
        if rule_id is None:
            rule_id = f"regex_{uuid.uuid4().hex[:8]}"

        # Validate regex pattern first
        try:
            re.compile(pattern)
        except re.error as e:
            raise ValueError(f"Invalid regex pattern '{pattern}': {e}")

        rule = RouteRule(
            rule_id=rule_id,
            name=name,
            rule_type="regex",
            pattern=pattern,
            target=target,
            priority=priority,
            enabled=True,
        )

        self.rules[rule_id] = rule
        return rule_id

    def remove_rule(self, rule_id: str) -> bool:
        """
        Remove a rule by its ID.

        Args:
            rule_id: The unique identifier of the rule to remove

        Returns:
            True if the rule was removed, False if it wasn't found

        Example:
            >>> removed = registry.remove_rule("rule_001")
        """
        if rule_id in self.rules:
            del self.rules[rule_id]
            return True
        return False

    def update_rule(
        self,
        rule_id: str,
        name: Optional[str] = None,
        pattern: Optional[str] = None,
        target: Optional[str] = None,
        priority: Optional[int] = None,
        enabled: Optional[bool] = None,
    ) -> bool:
        """
        Update an existing rule's attributes.

        Args:
            rule_id: The unique identifier of the rule to update
            name: New human-readable name (optional)
            pattern: New pattern (optional)
            target: New target document type (optional)
            priority: New priority value (optional)
            enabled: New enabled status (optional)

        Returns:
            True if the rule was updated, False if it wasn't found

        Raises:
            ValueError: If the new regex pattern is invalid

        Example:
            >>> updated = registry.update_rule(
            ...     rule_id="rule_001",
            ...     priority=15,
            ...     enabled=True
            ... )
        """
        if rule_id not in self.rules:
            return False

        rule = self.rules[rule_id]

        if name is not None:
            rule.name = name
        if pattern is not None:
            # Validate new pattern
            if rule.rule_type == "regex":
                try:
                    re.compile(pattern)
                except re.error as e:
                    raise ValueError(f"Invalid regex pattern '{pattern}': {e}")
            rule.pattern = pattern
            rule._compiled_regex = None  # Reset compiled regex
            if rule.rule_type == "regex":
                rule._compile_regex()
        if target is not None:
            rule.target = target
        if priority is not None:
            rule.priority = priority
        if enabled is not None:
            rule.enabled = enabled

        return True

    def enable_rule(self, rule_id: str) -> bool:
        """
        Enable a rule.

        Args:
            rule_id: The unique identifier of the rule to enable

        Returns:
            True if the rule was enabled, False if it wasn't found

        Example:
            >>> enabled = registry.enable_rule("rule_001")
        """
        if rule_id not in self.rules:
            return False
        self.rules[rule_id].enabled = True
        return True

    def disable_rule(self, rule_id: str) -> bool:
        """
        Disable a rule.

        Args:
            rule_id: The unique identifier of the rule to disable

        Returns:
            True if the rule was disabled, False if it wasn't found

        Example:
            >>> disabled = registry.disable_rule("rule_001")
        """
        if rule_id not in self.rules:
            return False
        self.rules[rule_id].enabled = False
        return True

    def get_rule(self, rule_id: str) -> Optional[RouteRule]:
        """
        Get a rule by its ID.

        Args:
            rule_id: The unique identifier of the rule

        Returns:
            The RouteRule if found, None otherwise
        """
        return self.rules.get(rule_id)

    def get_all_rules(self) -> List[RouteRule]:
        """
        Get all rules sorted by priority (descending).

        Returns:
            List of all rules sorted by priority (highest first)
        """
        return sorted(self.rules.values(), key=lambda r: r.priority, reverse=True)

    def get_enabled_rules(self) -> List[RouteRule]:
        """
        Get all enabled rules sorted by priority (descending).

        Returns:
            List of enabled rules sorted by priority (highest first)
        """
        return sorted(
            [r for r in self.rules.values() if r.enabled],
            key=lambda r: r.priority,
            reverse=True,
        )

    def get_rules_by_type(self, rule_type: str) -> List[RouteRule]:
        """
        Get all rules of a specific type sorted by priority.

        Args:
            rule_type: The type of rules to get ("keyword" or "regex")

        Returns:
            List of rules of the specified type
        """
        return sorted(
            [r for r in self.rules.values() if r.rule_type == rule_type],
            key=lambda r: r.priority,
            reverse=True,
        )

    def get_rules_by_target(self, target: str) -> List[RouteRule]:
        """
        Get all rules that route to a specific target document type.

        Args:
            target: The target document type

        Returns:
            List of rules that route to the specified target
        """
        return [r for r in self.rules.values() if r.target == target]

    # =========================================================================
    # Rule Matching Methods
    # =========================================================================

    def match(self, query: str, match_disabled: bool = False) -> List[RouteRule]:
        """
        Find all rules that match the query, sorted by priority.

        Args:
            query: The query string to match against
            match_disabled: If True, include disabled rules in matching

        Returns:
            List of matching rules sorted by priority (highest first)

        Example:
            >>> matches = registry.match("这是一个规定文件")
            >>> for rule in matches:
            ...     print(f"{rule.name}: {rule.target}")
        """
        if match_disabled:
            rules_to_check = self.rules.values()
        else:
            rules_to_check = [r for r in self.rules.values() if r.enabled]

        matching_rules = []
        for rule in rules_to_check:
            if rule.matches(query):
                matching_rules.append(rule)

        # Sort by priority (descending)
        return sorted(matching_rules, key=lambda r: r.priority, reverse=True)

    def match_exact(self, query: str, match_disabled: bool = False) -> List[RouteRule]:
        """
        Find all rules that exactly match the query (keyword rules only).

        Args:
            query: The query string to match against
            match_disabled: If True, include disabled rules in matching

        Returns:
            List of exactly matching rules sorted by priority (highest first)
        """
        if match_disabled:
            rules_to_check = self.rules.values()
        else:
            rules_to_check = [r for r in self.rules.values() if r.enabled]

        matching_rules = []
        for rule in rules_to_check:
            if rule.matches_exact(query):
                matching_rules.append(rule)

        return sorted(matching_rules, key=lambda r: r.priority, reverse=True)

    def get_best_match(self, query: str, match_disabled: bool = False) -> Optional[RouteRule]:
        """
        Get the highest priority rule that matches the query.

        Args:
            query: The query string to match against
            match_disabled: If True, include disabled rules in matching

        Returns:
            The highest priority matching rule, or None if no match

        Example:
            >>> best = registry.get_best_match("如何办理社保？")
            >>> if best:
            ...     print(f"Routing to: {best.target}")
        """
        matches = self.match(query, match_disabled=match_disabled)
        return matches[0] if matches else None

    def route(self, query: str, default_target: Optional[str] = None) -> Optional[str]:
        """
        Route a query to the best matching document type.

        Args:
            query: The query string to route
            default_target: Default target to return if no rule matches

        Returns:
            The target document type of the best matching rule,
            or default_target if no rules match
        """
        best = self.get_best_match(query)
        if best is not None:
            return best.target
        return default_target

    # =========================================================================
    # Persistence Methods
    # =========================================================================

    def to_dict(self) -> RouteRegistryDict:
        """
        Convert the registry to a dictionary representation.

        Returns:
            Dictionary containing all rules and metadata
        """
        return {
            "version": self.VERSION,
            "rules": [rule.to_dict() for rule in self.rules.values()],
            "metadata": {
                "created_at": datetime.now().isoformat(),
                "total_rules": len(self.rules),
                "enabled_rules": sum(1 for r in self.rules.values() if r.enabled),
                "keyword_rules": sum(1 for r in self.rules.values() if r.rule_type == "keyword"),
                "regex_rules": sum(1 for r in self.rules.values() if r.rule_type == "regex"),
            },
        }

    @classmethod
    def from_dict(cls, data: RouteRegistryDict) -> RouteRegistry:
        """
        Create a RouteRegistry from a dictionary.

        Args:
            data: Dictionary containing registry data

        Returns:
            RouteRegistry instance
        """
        registry = cls()

        rules_data = data.get("rules", [])
        for rule_data in rules_data:
            rule = RouteRule.from_dict(rule_data)
            registry.rules[rule.rule_id] = rule

        return registry

    def save_to_file(
        self,
        file_path: Union[str, Path],
        include_metadata: bool = True,
    ) -> None:
        """
        Save the registry to a JSON file.

        Args:
            file_path: Path to save the registry to
            include_metadata: If True, include metadata in the output file

        Raises:
            IOError: If the file cannot be written

        Example:
            >>> registry.save_to_file("routes.json")
        """
        file_path = Path(file_path)
        file_path.parent.mkdir(parents=True, exist_ok=True)

        data = self.to_dict()

        if not include_metadata:
            data = {
                "version": data["version"],
                "rules": data["rules"],
            }

        content = json.dumps(data, indent=2, ensure_ascii=False)
        file_path.write_text(content, encoding="utf-8")

    @classmethod
    def load_from_file(
        cls,
        file_path: Union[str, Path],
        default_config: Optional[MultiIndexConfig] = None,
    ) -> RouteRegistry:
        """
        Load a registry from a JSON file.

        Args:
            file_path: Path to the registry file
            default_config: Optional MultiIndexConfig to merge with

        Returns:
            Loaded RouteRegistry instance

        Raises:
            FileNotFoundError: If the file doesn't exist
            ValueError: If the file format is invalid
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"Registry file not found: {file_path}")

        try:
            content = file_path.read_text(encoding="utf-8")
            data = json.loads(content)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in registry file: {e}")

        if not isinstance(data, dict):
            raise ValueError("Invalid registry file format: expected dictionary")

        registry = cls(default_config=default_config)

        # Load rules from file
        rules_data = data.get("rules", [])
        for rule_data in rules_data:
            try:
                rule = RouteRule.from_dict(rule_data)
                registry.rules[rule.rule_id] = rule
            except (ValueError, KeyError) as e:
                # Skip invalid rules but continue loading
                continue

        return registry

    def merge_from_file(
        self,
        file_path: Union[str, Path],
        override_existing: bool = True,
    ) -> int:
        """
        Merge rules from a JSON file into this registry.

        Args:
            file_path: Path to the registry file to merge
            override_existing: If True, rules with same ID will be overridden

        Returns:
            Number of rules merged

        Raises:
            FileNotFoundError: If the file doesn't exist
            ValueError: If the file format is invalid
        """
        file_path = Path(file_path)

        if not file_path.exists():
            raise FileNotFoundError(f"Registry file not found: {file_path}")

        try:
            content = file_path.read_text(encoding="utf-8")
            data = json.loads(content)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in registry file: {e}")

        rules_data = data.get("rules", [])
        merged_count = 0

        for rule_data in rules_data:
            try:
                rule = RouteRule.from_dict(rule_data)
                if rule.rule_id in self.rules and not override_existing:
                    continue
                self.rules[rule.rule_id] = rule
                merged_count += 1
            except (ValueError, KeyError):
                continue

        return merged_count

    # =========================================================================
    # Default Rules Integration Methods
    # =========================================================================

    def inherit_default_rules(self, default_config: MultiIndexConfig) -> int:
        """
        Inherit default rules from a MultiIndexConfig.

        This adds default rules that are not already present in the registry.

        Args:
            default_config: MultiIndexConfig to inherit rules from

        Returns:
            Number of default rules inherited
        """
        self.default_config = default_config
        self._load_default_rules()

        # Count newly added rules (those with default_ prefix)
        return sum(1 for rule_id in self.rules if rule_id.startswith("default_"))

    def clear_default_rules(self) -> int:
        """
        Remove all inherited default rules, keeping only custom rules.

        Returns:
            Number of default rules removed
        """
        default_rule_ids = [rid for rid in self.rules.keys() if rid.startswith("default_")]
        for rule_id in default_rule_ids:
            del self.rules[rule_id]
        return len(default_rule_ids)

    def get_custom_rules(self) -> List[RouteRule]:
        """
        Get all custom (non-default) rules.

        Returns:
            List of custom rules
        """
        return [r for r in self.rules.values() if not r.rule_id.startswith("default_")]

    def get_default_rules(self) -> List[RouteRule]:
        """
        Get all inherited default rules.

        Returns:
            List of default rules
        """
        return [r for r in self.rules.values() if r.rule_id.startswith("default_")]

    def is_custom_rule(self, rule_id: str) -> bool:
        """
        Check if a rule is a custom rule (not inherited from defaults).

        Args:
            rule_id: The rule ID to check

        Returns:
            True if the rule is custom, False if it's a default rule
        """
        return not rule_id.startswith("default_")

    def convert_to_custom(self, rule_id: str) -> bool:
        """
        Convert a default rule to a custom rule.

        This generates a new custom rule_id for the rule,
        effectively disconnecting it from the default rules.

        Args:
            rule_id: The rule ID to convert

        Returns:
            True if the rule was converted, False if not found
        """
        if rule_id not in self.rules:
            return False

        rule = self.rules[rule_id]
        new_rule_id = f"custom_{uuid.uuid4().hex[:8]}"

        # Create new rule with custom ID
        new_rule = RouteRule(
            rule_id=new_rule_id,
            name=rule.name,
            rule_type=rule.rule_type,
            pattern=rule.pattern,
            target=rule.target,
            priority=rule.priority,
            enabled=rule.enabled,
        )

        # Remove old rule and add new one
        del self.rules[rule_id]
        self.rules[new_rule_id] = new_rule

        return True

    # =========================================================================
    # Utility Methods
    # =========================================================================

    def clear(self) -> int:
        """
        Clear all rules from the registry.

        Returns:
            Number of rules cleared
        """
        count = len(self.rules)
        self.rules.clear()
        return count

    def __len__(self) -> int:
        """Return the number of rules in the registry."""
        return len(self.rules)

    def __repr__(self) -> str:
        """Return a string representation of the registry."""
        enabled = sum(1 for r in self.rules.values() if r.enabled)
        return f"RouteRegistry(rules={len(self.rules)}, enabled={enabled})"

    def __iter__(self):
        """Iterate over rules in priority order."""
        return iter(self.get_all_rules())

    def debug_match(self, query: str) -> Dict[str, Any]:
        """
        Get detailed debugging information about rule matching.

        Args:
            query: The query to debug

        Returns:
            Dictionary containing debug information
        """
        all_rules = self.get_all_rules()
        matches = self.match(query)

        debug_info = {
            "query": query,
            "total_rules": len(all_rules),
            "enabled_rules": sum(1 for r in all_rules if r.enabled),
            "matching_rules": len(matches),
            "best_match": None,
            "all_matches": [],
            "rule_details": [],
        }

        for rule in all_rules:
            rule_info = {
                "rule_id": rule.rule_id,
                "name": rule.name,
                "rule_type": rule.rule_type,
                "pattern": rule.pattern,
                "target": rule.target,
                "priority": rule.priority,
                "enabled": rule.enabled,
                "matched": rule.enabled and rule.matches(query),
                "match_type": None,
            }

            if rule.enabled:
                if rule.matches(query):
                    if rule.rule_type == "keyword":
                        if rule.pattern.lower() in query.lower():
                            rule_info["match_type"] = "substring"
                        else:
                            rule_info["match_type"] = "regex"
                    else:
                        rule_info["match_type"] = "regex"

            debug_info["rule_details"].append(rule_info)

            if rule in matches:
                debug_info["all_matches"].append({
                    "rule_id": rule.rule_id,
                    "name": rule.name,
                    "target": rule.target,
                    "priority": rule.priority,
                })

        if matches:
            debug_info["best_match"] = {
                "rule_id": matches[0].rule_id,
                "name": matches[0].name,
                "target": matches[0].target,
                "priority": matches[0].priority,
            }

        return debug_info


# =============================================================================
# Module Exports
# =============================================================================

__all__ = [
    # TypedDicts
    "RouteRuleDict",
    "RouteRegistryDict",
    # Dataclasses
    "RouteRule",
    # Classes
    "RouteRegistry",
]

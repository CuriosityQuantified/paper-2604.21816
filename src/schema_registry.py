"""
Two-Phase Lazy Schema Loader
============================

Manages compact summary pool (Phase 1) and lazy schema promotion (Phase 2).

§3.3 — Two-Phase Lazy Schema Loader
"""

from typing import Dict, List, Any, Optional
from collections import OrderedDict
from dataclasses import dataclass
import json


@dataclass
class ToolSummary:
    """
    Compact tool summary for Phase 1 — always resident in context.
    
    §3.3: "Compact summaries (≤60 tokens each) for all N tools"
    """
    tool_id: str
    name: str
    description: str  # Brief description
    parameters_summary: str  # Parameter names/types summary
    
    def to_prompt_text(self) -> str:
        """Convert to text format for prompt injection."""
        return (
            f"Tool: {self.name}\n"
            f"  Description: {self.description}\n"
            f"  Parameters: {self.parameters_summary}"
        )


@dataclass  
class FullSchema:
    """
    Full JSON schema for Phase 2 — loaded on-demand for top-k gated tools.
    
    §3.3: "Full JSON schemas injected only for top-k gated tools"
    """
    tool_id: str
    schema: Dict[str, Any]  # Full JSON Schema
    
    def to_prompt_text(self) -> str:
        """Convert to JSON text for prompt injection."""
        return json.dumps(self.schema, indent=2)


class SchemaRegistry:
    """
    Registry for tool schemas with LRU caching.
    
    §3.3: "Fetched from out-of-context registry via LRU cache"
    
    [UNSPECIFIED] Paper mentions "out-of-context registry" but doesn't
    specify implementation. Using in-memory dict with LRU eviction.
    """
    
    def __init__(self, cache_size: int = 100):
        """
        Initialize schema registry.
        
        Args:
            cache_size: LRU cache size. [ASSUMPTION] Paper doesn't specify.
                       Using 100 based on typical deployments.
        """
        self._summaries: Dict[str, ToolSummary] = {}
        self._full_schemas: Dict[str, FullSchema] = {}
        self._cache: OrderedDict[str, FullSchema] = OrderedDict()
        self._cache_size = cache_size
        self._cache_hits = 0
        self._cache_misses = 0
    
    def register_tool(
        self,
        tool_id: str,
        name: str,
        description: str,
        parameters_summary: str,
        full_schema: Dict[str, Any]
    ):
        """Register a tool with both summary and full schema."""
        self._summaries[tool_id] = ToolSummary(
            tool_id=tool_id,
            name=name,
            description=description,
            parameters_summary=parameters_summary
        )
        self._full_schemas[tool_id] = FullSchema(
            tool_id=tool_id,
            schema=full_schema
        )
    
    def get_summary(self, tool_id: str) -> Optional[ToolSummary]:
        """Get compact summary (Phase 1)."""
        return self._summaries.get(tool_id)
    
    def get_full_schema(self, tool_id: str) -> Optional[FullSchema]:
        """
        Get full schema with LRU caching (Phase 2).
        
        §3.3: "Fetched from out-of-context registry via LRU cache"
        """
        # Check cache first
        if tool_id in self._cache:
            # Move to end (most recently used)
            self._cache.move_to_end(tool_id)
            self._cache_hits += 1
            return self._cache[tool_id]
        
        # Load from storage
        self._cache_misses += 1
        schema = self._full_schemas.get(tool_id)
        if schema is None:
            return None
        
        # Add to cache, evict if necessary
        if len(self._cache) >= self._cache_size:
            # Remove oldest (first item)
            oldest_key = next(iter(self._cache))
            del self._cache[oldest_key]
        
        self._cache[tool_id] = schema
        return schema
    
    def get_all_summaries(self) -> List[ToolSummary]:
        """Get all compact summaries for Phase 1 pool."""
        return list(self._summaries.values())
    
    def get_cache_stats(self) -> dict:
        """Return cache statistics."""
        total = self._cache_hits + self._cache_misses
        hit_rate = self._cache_hits / total if total > 0 else 0.0
        return {
            "hits": self._cache_hits,
            "misses": self._cache_misses,
            "total": total,
            "hit_rate": hit_rate,
            "size": len(self._cache),
            "max_size": self._cache_size,
        }


class TwoPhaseLoader:
    """
    Manages two-phase lazy schema loading.
    
    §3.3:
    - Phase 1: Summary pool (always resident, ~40 tokens per summary)
    - Phase 2: Schema promotion (on-demand for top-k gated tools)
    """
    
    def __init__(self, registry: Optional[SchemaRegistry] = None):
        """
        Initialize two-phase loader.
        
        Args:
            registry: Schema registry instance. Creates new if None.
        """
        self.registry = registry or SchemaRegistry()
    
    def load_phase1_summaries(self, tool_ids: Optional[List[str]] = None) -> str:
        """
        Load Phase 1: Compact summary pool.
        
        §3.3: "Phase 1 — Summary Pool (Always Resident)"
              "Cost: ~40 tokens per summary (~4.8k for 120 tools)"
        
        Args:
            tool_ids: Specific tools to include (None = all registered)
            
        Returns:
            Prompt text with all compact summaries
        """
        if tool_ids is None:
            summaries = self.registry.get_all_summaries()
        else:
            summaries = [
                self.registry.get_summary(tid)
                for tid in tool_ids
                if self.registry.get_summary(tid) is not None
            ]
        
        if not summaries:
            return ""
        
        parts = ["# Available Tools (Summaries)\n"]
        for summary in summaries:
            parts.append(summary.to_prompt_text())
            parts.append("")
        
        return "\n".join(parts)
    
    def load_phase2_schemas(
        self, 
        active_tool_ids: List[str]
    ) -> str:
        """
        Load Phase 2: Full schemas for top-k gated tools.
        
        §3.3: "Phase 2 — Schema Promotion (On-Demand)"
              "Full JSON schemas injected only for top-k gated tools"
        
        Args:
            active_tool_ids: List of tool IDs to promote to full schema
            
        Returns:
            Prompt text with full schemas for active tools
        """
        if not active_tool_ids:
            return ""
        
        parts = ["# Detailed Schemas (Active Tools)\n"]
        
        for tool_id in active_tool_ids:
            schema = self.registry.get_full_schema(tool_id)
            if schema:
                summary = self.registry.get_summary(tool_id)
                parts.append(f"## Tool: {summary.name if summary else tool_id}")
                parts.append(schema.to_prompt_text())
                parts.append("")
        
        return "\n".join(parts)
    
    def estimate_token_count(self, text: str) -> int:
        """
        Estimate token count (rough heuristic).
        
        [UNSPECIFIED] Paper measures tokens but doesn't specify tokenizer.
        Using approximate words/0.75 heuristic.
        """
        # [ASSUMPTION] Rough approximation: tokens ≈ words * (1/0.75)
        words = len(text.split())
        return int(words / 0.75)
    
    def get_context_utilization(
        self,
        summary_text: str,
        active_schema_text: str,
        context_window: int = 128000  # §4.1: "128k context"
    ) -> float:
        """
        Compute effective context utilization (rho).
        
        §2: rho(K) = C_task(K) / (C_task(K) + T_tax(N,K) + C_sys)
        
        [UNSPECIFIED] Paper computes this metric but doesn't specify
        exact formula implementation. Using tool-related portion.
        """
        tool_tokens = self.estimate_token_count(summary_text + active_schema_text)
        return tool_tokens / context_window

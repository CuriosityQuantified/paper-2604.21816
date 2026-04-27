"""
Main Tool Attention Implementation
==================================

Complete Algorithm 1 from the paper with all components integrated.

Algorithm 1: Tool Attention (per-turn middleware pass)
"""

from typing import Dict, List, Any, Optional, Tuple
import logging

from .embedding_encoder import EmbeddingEncoder
from .gating import StateAwareGating, Tool
from .schema_registry import TwoPhaseLoader, SchemaRegistry


logger = logging.getLogger(__name__)


class ToolAttention:
    """
    Tool Attention middleware for eliminating MCP/Tools Tax.
    
    Implements Algorithm 1 from §3 with three integrated components:
    1. Intent-Schema Overlap (ISO) Scoring
    2. State-Aware Gating Function  
    3. Two-Phase Lazy Schema Loader
    
    Paper: "Tool Attention Is All You Need" (arXiv:2604.21816)
    """
    
    def __init__(
        self,
        encoder: Optional[EmbeddingEncoder] = None,
        gating: Optional[StateAwareGating] = None,
        loader: Optional[TwoPhaseLoader] = None,
        top_k: int = 10,  # §3.1: "Top-k: 8–12 tools selected by score"
        enable_hallucination_gate: bool = True,  # Algorithm 1, Line 9-10
    ):
        """
        Initialize Tool Attention middleware.
        
        Args:
            encoder: ISO scoring encoder
            gating: State-aware gating function
            loader: Two-phase schema loader
            top_k: Number of top tools to promote to full schema
                   §3.1: "8–12 tools selected by score"
                   [PARTIALLY_SPECIFIED] Using 10 as midpoint.
            enable_hallucination_gate: Whether to reject calls to non-active tools
        """
        self.encoder = encoder or EmbeddingEncoder()
        self.gating = gating or StateAwareGating()
        self.loader = loader or TwoPhaseLoader()
        self.top_k = top_k
        self.enable_hallucination_gate = enable_hallucination_gate
        
        # Statistics tracking
        self._stats = {
            "total_turns": 0,
            "hallucination_attempts": 0,
            "hallucination_rejections": 0,
            "avg_active_tools": 0.0,
        }
    
    def process_turn(
        self,
        query: str,
        state: Dict[str, Any],
        tools: List[Tool],
        system_prompt: str = "",
        conversation_history: str = "",
    ) -> Tuple[str, List[str], Dict[str, Any]]:
        """
        Process a single turn with Tool Attention.
        
        Algorithm 1 (adapted):
        1. Encode query to embedding
        2. Compute ISO scores for all tools
        3. Apply gating (ISO threshold + preconditions)
        4. Select top-k candidates
        5. Load Phase 1 summaries (all tools)
        6. Load Phase 2 full schemas (top-k only)
        7. Render final prompt
        
        Args:
            query: User query text
            state: Current conversation state
            tools: List of available tools
            system_prompt: System instruction text
            conversation_history: Previous conversation turns
            
        Returns:
            Tuple of (decorated_prompt, active_tool_ids, metadata)
        """
        self._stats["total_turns"] += 1
        
        # Algorithm 1, Line 1: e_q <- phi(q)
        # (Handled in batch_compute_iso)
        
        # Algorithm 1, Lines 2-3: 
        # for each t_i in M: scores[i] <- cosine(e_q, e_{t_i})
        tool_summaries = [t.summary for t in tools]
        iso_scores = self.encoder.batch_compute_iso(query, tool_summaries)
        
        # Algorithm 1, Line 4: 
        # candidates <- { i : scores[i] >= theta AND state_t |= pre_i }
        gated_tools = self.gating.gate(tools, iso_scores.tolist(), state)
        
        # Algorithm 1, Line 5: A_t <- top-k(candidates by scores)
        # Sort by ISO score and take top-k
        gated_with_scores = [
            (tool, score) for tool, score in zip(tools, iso_scores)
            if tool in gated_tools
        ]
        gated_with_scores.sort(key=lambda x: x[1], reverse=True)
        
        active_tools = gated_with_scores[:self.top_k]
        active_tool_ids = [t[0].id for t in active_tools]
        
        # Update stats
        self._stats["avg_active_tools"] = (
            (self._stats["avg_active_tools"] * (self._stats["total_turns"] - 1) + len(active_tools))
            / self._stats["total_turns"]
        )
        
        # Algorithm 1, Line 6: 
        # full_schemas <- [ schema_i for i in A_t ]  # lazy-load from registry
        # (Handled in load_phase2_schemas)
        
        # Algorithm 1, Line 7: 
        # prompt <- render(system, S, full_schemas, history, q)
        prompt = self._render_prompt(
            system_prompt=system_prompt,
            all_tools=tools,  # Phase 1: all summaries
            active_tool_ids=active_tool_ids,  # Phase 2: only top-k
            history=conversation_history,
            query=query,
        )
        
        # Metadata for analysis
        metadata = {
            "iso_scores": {t.id: float(s) for t, s in zip(tools, iso_scores)},
            "gated_count": len(gated_tools),
            "active_count": len(active_tools),
            "active_tool_ids": active_tool_ids,
            "token_estimates": self._estimate_tokens(tools, active_tool_ids),
            "context_utilization": self._compute_context_utilization(
                tools, active_tool_ids
            ),
        }
        
        logger.info(
            f"Tool Attention: {len(tools)} tools -> {len(gated_tools)} gated -> "
            f"{len(active_tools)} active"
        )
        
        return prompt, active_tool_ids, metadata
    
    def _render_prompt(
        self,
        system_prompt: str,
        all_tools: List[Tool],
        active_tool_ids: List[str],
        history: str,
        query: str,
    ) -> str:
        """
        Render the final prompt with two-phase schema loading.
        
        §3: "Protocol-level efficiency, not raw context length, is a binding 
              constraint on scalable agentic systems."
        """
        parts = []
        
        # System prompt
        if system_prompt:
            parts.append(f"# System\n{system_prompt}")
            parts.append("")
        
        # Phase 1: Summary pool (all tools)
        # §3.3: "Maintains a compact summary pool in active context"
        summary_text = self.loader.load_phase1_summaries([t.id for t in all_tools])
        if summary_text:
            parts.append(summary_text)
            parts.append("")
        
        # Phase 2: Full schemas (top-k gated tools only)
        # §3.3: "Promotes full JSON schemas only for top-k gated tools"
        if active_tool_ids:
            schema_text = self.loader.load_phase2_schemas(active_tool_ids)
            if schema_text:
                parts.append(schema_text)
                parts.append("")
        
        # Conversation history
        if history:
            parts.append(f"# Conversation History\n{history}")
            parts.append("")
        
        # User query
        parts.append(f"# User Query\n{query}")
        
        return "\n".join(parts)
    
    def check_tool_call(
        self,
        tool_name: str,
        active_tool_ids: List[str]
    ) -> Tuple[bool, Optional[str]]:
        """
        Hallucination gate: Check if tool call is valid.
        
        Algorithm 1, Lines 9-10:
        "if model emits tool call c not in A_t: 
           reject c, return 'tool not available'"
        
        §4.2: "Triggers on 2.3% of turns with 78% recovery rate on retry."
        
        Args:
            tool_name: Name/ID of tool being called
            active_tool_ids: Currently active tool set
            
        Returns:
            (is_valid, rejection_message)
        """
        self._stats["hallucination_attempts"] += 1
        
        if not self.enable_hallucination_gate:
            return True, None
        
        # Check if tool is in active set
        # [UNSPECIFIED] Matching by ID or name. Using ID for exactness.
        is_valid = tool_name in active_tool_ids
        
        if not is_valid:
            self._stats["hallucination_rejections"] += 1
            rejection_msg = (
                f"Tool '{tool_name}' is not available. "
                f"Available tools: {', '.join(active_tool_ids)}. "
                "Please select from the active tool set."
            )
            logger.warning(f"Hallucination gate triggered: {tool_name}")
            return False, rejection_msg
        
        return True, None
    
    def _estimate_tokens(
        self, 
        all_tools: List[Tool], 
        active_tool_ids: List[str]
    ) -> Dict[str, int]:
        """Estimate token counts for comparison with baseline."""
        # Phase 1 tokens (all summaries)
        summary_text = self.loader.load_phase1_summaries([t.id for t in all_tools])
        phase1_tokens = self.loader.estimate_token_count(summary_text)
        
        # Phase 2 tokens (active schemas)
        schema_text = self.loader.load_phase2_schemas(active_tool_ids)
        phase2_tokens = self.loader.estimate_token_count(schema_text)
        
        # Baseline (eager loading - all full schemas)
        baseline_text = self.loader.load_phase2_schemas([t.id for t in all_tools])
        baseline_tokens = self.loader.estimate_token_count(baseline_text)
        
        return {
            "phase1_summaries": phase1_tokens,
            "phase2_schemas": phase2_tokens,
            "tool_attention_total": phase1_tokens + phase2_tokens,
            "baseline_eager": baseline_tokens,
            "savings": baseline_tokens - (phase1_tokens + phase2_tokens),
            "reduction_pct": (
                (baseline_tokens - (phase1_tokens + phase2_tokens)) / baseline_tokens * 100
                if baseline_tokens > 0 else 0
            ),
        }
    
    def _compute_context_utilization(
        self,
        all_tools: List[Tool],
        active_tool_ids: List[str],
        context_window: int = 128000
    ) -> float:
        """
        Compute effective context utilization (rho).
        
        §2: "rho(K) = C_task(K) / (C_task(K) + T_tax(N,K) + C_sys)"
        
        Simplified: Tool portion / context window
        """
        summary_text = self.loader.load_phase1_summaries([t.id for t in all_tools])
        schema_text = self.loader.load_phase2_schemas(active_tool_ids)
        
        total_tool_tokens = self.loader.estimate_token_count(summary_text + schema_text)
        return total_tool_tokens / context_window
    
    def get_statistics(self) -> Dict[str, Any]:
        """Return processing statistics."""
        stats = self._stats.copy()
        
        # Add encoder stats
        stats["encoder"] = self.encoder.get_cache_stats()
        
        # Add registry stats
        stats["registry"] = self.loader.registry.get_cache_stats()
        
        # Hallucination rate
        if stats["hallucination_attempts"] > 0:
            stats["hallucination_rate"] = (
                stats["hallucination_rejections"] / stats["hallucination_attempts"]
            )
        
        return stats
    
    def reset_statistics(self):
        """Reset all statistics counters."""
        self._stats = {
            "total_turns": 0,
            "hallucination_attempts": 0,
            "hallucination_rejections": 0,
            "avg_active_tools": 0.0,
        }

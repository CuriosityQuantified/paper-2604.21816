"""
State-Aware Gating Function
===========================

Deterministic precondition and access scope enforcement for tool selection.

§3.2 — Stateful Gating Function
"""

from typing import Dict, List, Any, Optional, Callable
from dataclasses import dataclass
import re


@dataclass
class Tool:
    """Represents a tool with its metadata and preconditions."""
    id: str
    name: str
    description: str
    summary: str  # §3.3: "Compact summaries (≤60 tokens each)"
    full_schema: Dict[str, Any]
    preconditions: List[str]  # §3.2: List of precondition predicates
    required_scopes: List[str]
    
    def __post_init__(self):
        """Validate summary length. [UNSPECIFIED] Paper doesn't specify strict limit."""
        # Approximate token count (rough heuristic: words / 0.75)
        approx_tokens = len(self.summary.split()) / 0.75
        if approx_tokens > 80:  # [ASSUMPTION] Allow some buffer over 60
            import warnings
            warnings.warn(f"Tool {self.id} summary exceeds ~60 tokens")


class PreconditionEvaluator:
    """
    Evaluates precondition predicates against conversation state.
    
    §3.2: "The gating function enforces preconditions and access scopes 
    deterministically."
    
    [UNSPECIFIED] Paper shows example predicates but doesn't specify
    formal grammar. Using simple key:value string format.
    """
    
    def __init__(self):
        """Initialize with default predicate handlers."""
        self._handlers: Dict[str, Callable] = {
            "is_authenticated": self._check_authentication,
            "has_scope": self._check_scope,
            "has_prior_tool_output": self._check_prior_output,
            "milestone_reached": self._check_milestone,
        }
    
    def register_handler(self, predicate: str, handler: Callable):
        """Register a custom predicate handler."""
        self._handlers[predicate] = handler
    
    def evaluate(
        self, 
        precondition: str, 
        state: Dict[str, Any]
    ) -> bool:
        """
        Evaluate a single precondition against state.
        
        Args:
            precondition: Predicate string (e.g., "is_authenticated(scope='github:write')")
            state: Current conversation state
            
        Returns:
            True if precondition satisfied
            
        [UNSPECIFIED] Paper shows examples but no formal syntax.
        Parsing as: predicate_name(key='value', key2='value2')
        """
        # Parse predicate: name(args)
        match = re.match(r"(\w+)\((.*)\)", precondition)
        if not match:
            # Simple predicate without args
            if precondition in self._handlers:
                return self._handlers[precondition]({}, state)
            return False
        
        pred_name, args_str = match.groups()
        
        # Parse arguments: key='value' or key="value"
        args = {}
        for arg_match in re.finditer(r"(\w+)=[\"']([^\"']+)[\"']", args_str):
            args[arg_match.group(1)] = arg_match.group(2)
        
        if pred_name in self._handlers:
            return self._handlers[pred_name](args, state)
        
        # Unknown predicate — fail closed (security)
        return False
    
    def _check_authentication(self, args: Dict, state: Dict) -> bool:
        """Check if user is authenticated with required scope."""
        required_scope = args.get("scope", "")
        auth_state = state.get("auth", {})
        
        if not auth_state.get("is_authenticated", False):
            return False
        
        if required_scope:
            user_scopes = auth_state.get("scopes", [])
            return required_scope in user_scopes
        
        return True
    
    def _check_scope(self, args: Dict, state: Dict) -> bool:
        """Check if user has specific scope."""
        scope = args.get("scope", args.get("name", ""))
        user_scopes = state.get("auth", {}).get("scopes", [])
        return scope in user_scopes
    
    def _check_prior_output(self, args: Dict, state: Dict) -> bool:
        """Check if prior tool outputs match pattern."""
        prefix = args.get("prefix", args.get("tool_name", ""))
        prior_outputs = state.get("prior_outputs", [])
        
        return any(
            output.get("tool", "").startswith(prefix)
            for output in prior_outputs
        )
    
    def _check_milestone(self, args: Dict, state: Dict) -> bool:
        """Check if conversation milestone reached."""
        milestone = args.get("name", args.get("milestone", ""))
        reached = state.get("milestones", [])
        return milestone in reached


class StateAwareGating:
    """
    State-aware gating function for tool selection.
    
    §3.2, Eq. 2:
    g(t_i; q, state_t) = 1[ISO(q,t_i) >= theta] * 1[state_t |= pre_i]
    
    Combines ISO score threshold with precondition satisfaction.
    """
    
    def __init__(
        self, 
        iso_threshold: float = 0.27,  # §3.1: "θ ∈ [0.22, 0.32]"
        precondition_evaluator: Optional[PreconditionEvaluator] = None
    ):
        """
        Initialize gating function.
        
        Args:
            iso_threshold: Minimum ISO score for tool consideration.
                          §3.1: "θ ∈ [0.22, 0.32] (calibrated per deployment)"
                          [PARTIALLY_SPECIFIED] Using midpoint 0.27 as default.
            precondition_evaluator: Optional custom precondition evaluator.
        """
        self.iso_threshold = iso_threshold
        self.precondition_eval = precondition_evaluator or PreconditionEvaluator()
    
    def gate(
        self,
        tools: List[Tool],
        iso_scores: List[float],
        state: Dict[str, Any]
    ) -> List[Tool]:
        """
        Apply gating to select candidate tools.
        
        §3.2, Eq. 2: g(t_i; q, state_t) = 1[ISO(q,t_i) >= theta] * 1[state_t |= pre_i]
        
        Args:
            tools: List of available tools
            iso_scores: ISO scores for each tool (parallel to tools list)
            state: Current conversation state
            
        Returns:
            List of tools passing both ISO threshold and preconditions
        """
        gated_tools = []
        
        for tool, score in zip(tools, iso_scores):
            # Check ISO threshold: 1[ISO(q,t_i) >= theta]
            if score < self.iso_threshold:
                continue
            
            # Check preconditions: 1[state_t |= pre_i]
            preconditions_satisfied = all(
                self.precondition_eval.evaluate(precond, state)
                for precond in tool.preconditions
            )
            
            if preconditions_satisfied:
                gated_tools.append(tool)
        
        return gated_tools
    
    def compute_gate_scores(
        self,
        tools: List[Tool],
        iso_scores: List[float],
        state: Dict[str, Any]
    ) -> List[tuple]:
        """
        Compute detailed gating scores for analysis.
        
        Returns:
            List of (tool, iso_score, passes_iso, passes_precond, precond_details)
        """
        results = []
        
        for tool, score in zip(tools, iso_scores):
            passes_iso = score >= self.iso_threshold
            
            precond_details = []
            for precond in tool.preconditions:
                satisfied = self.precondition_eval.evaluate(precond, state)
                precond_details.append((precond, satisfied))
            
            passes_precond = all(p[1] for p in precond_details)
            
            results.append((
                tool, score, passes_iso, passes_precond, precond_details
            ))
        
        return results

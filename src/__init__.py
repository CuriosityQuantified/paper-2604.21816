"""
Tool Attention Implementation
============================

Middleware-layer mechanism for eliminating the MCP/Tools Tax through
dynamic tool gating and lazy schema loading.

Paper: "Tool Attention Is All You Need" (arXiv:2604.21816)
Authors: Anuj Sadani, Deepak Kumar
"""

from .tool_attention import ToolAttention
from .embedding_encoder import EmbeddingEncoder
from .schema_registry import SchemaRegistry, TwoPhaseLoader
from .gating import StateAwareGating, PreconditionEvaluator

__version__ = "0.1.0"
__all__ = [
    "ToolAttention",
    "EmbeddingEncoder",
    "SchemaRegistry",
    "TwoPhaseLoader",
    "StateAwareGating",
    "PreconditionEvaluator",
]

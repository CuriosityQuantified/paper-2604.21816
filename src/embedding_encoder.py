"""
Embedding Encoder for ISO Scoring
===================================

Sentence transformer-based encoder for computing Intent-Schema Overlap (ISO)
scores between queries and tool summaries.

§3.1 — Intent-Schema Overlap (ISO) Score
"""

import numpy as np
from typing import List, Union
import hashlib
from functools import lru_cache


class EmbeddingEncoder:
    """
    Encoder for computing semantic similarity between queries and tools.
    
    §3.1: "We use sentence embeddings to compute semantic similarity between
    the user query and compact tool summaries."
    
    Uses sentence-transformers/all-MiniLM-L6-v2 (384-d, 22M params) as specified.
    """
    
    # §3.1: "Encoder: sentence-transformers/all-MiniLM-L6-v2 (384-d, 22M params)"
    DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    EMBEDDING_DIM = 384  # §3.1: Model dimensionality
    
    def __init__(self, model_name: str = None, cache_size: int = 1000):
        """
        Initialize the embedding encoder.
        
        Args:
            model_name: Sentence transformer model to use. [UNSPECIFIED] Paper 
                       specifies all-MiniLM-L6-v2, but allows substitution.
            cache_size: LRU cache size for embeddings. [ASSUMPTION] Paper mentions
                       "precomputed and cached" but doesn't specify cache size.
                       Using 1000 based on typical 120-tool deployments.
        """
        self.model_name = model_name or self.DEFAULT_MODEL
        self.cache_size = cache_size
        self._model = None
        self._embedding_cache = {}
        self._cache_hits = 0
        self._cache_misses = 0
        
    def _load_model(self):
        """Lazy load the sentence transformer model."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name)
            except ImportError:
                raise ImportError(
                    "sentence-transformers required. Install: "
                    "pip install sentence-transformers"
                )
        return self._model
    
    def _get_cache_key(self, text: str) -> str:
        """Generate cache key for text."""
        return hashlib.md5(text.encode()).hexdigest()
    
    def encode(self, texts: Union[str, List[str]], use_cache: bool = True) -> np.ndarray:
        """
        Encode text(s) to embedding vectors.
        
        Args:
            texts: Single text or list of texts to encode
            use_cache: Whether to use embedding cache for known texts
            
        Returns:
            Embedding vectors (N, 384) or (384,) for single text
            
        §3.1: "Tool embeddings are precomputed and cached"
        """
        is_single = isinstance(texts, str)
        if is_single:
            texts = [texts]
            
        model = self._load_model()
        embeddings = []
        
        for text in texts:
            if use_cache:
                cache_key = self._get_cache_key(text)
                if cache_key in self._embedding_cache:
                    self._cache_hits += 1
                    embeddings.append(self._embedding_cache[cache_key])
                    continue
                self._cache_misses += 1
            
            # Compute embedding
            embedding = model.encode(text, convert_to_numpy=True)
            
            if use_cache:
                # Manage cache size (simple LRU eviction)
                if len(self._embedding_cache) >= self.cache_size:
                    # Remove oldest entry (simplistic LRU)
                    oldest_key = next(iter(self._embedding_cache))
                    del self._embedding_cache[oldest_key]
                self._embedding_cache[cache_key] = embedding
            
            embeddings.append(embedding)
        
        result = np.stack(embeddings)
        return result[0] if is_single else result
    
    def compute_iso_score(self, query: str, tool_summary: str) -> float:
        """
        Compute Intent-Schema Overlap (ISO) score.
        
        §3.1, Eq. 1:
        ISO(q, t_i) = (e_q^T e_{t_i}) / (||e_q||_2 ||e_{t_i}||_2)
        
        Args:
            query: User query text
            tool_summary: Tool summary text
            
        Returns:
            Cosine similarity score in [-1, 1], typically [0, 1]
        """
        # Encode query and tool
        e_q = self.encode(query, use_cache=False)  # Fresh embedding for query
        e_t = self.encode(tool_summary, use_cache=True)  # Cache tool embeddings
        
        # Compute cosine similarity
        # §3.1, Eq. 1: "ISO(q, t_i) = (e_q^T e_{t_i}) / (||e_q||_2 ||e_{t_i}||_2)"
        dot_product = np.dot(e_q, e_t)
        norm_q = np.linalg.norm(e_q)
        norm_t = np.linalg.norm(e_t)
        
        if norm_q == 0 or norm_t == 0:
            return 0.0
            
        cosine_sim = dot_product / (norm_q * norm_t)
        return float(cosine_sim)
    
    def batch_compute_iso(
        self, 
        query: str, 
        tool_summaries: List[str]
    ) -> np.ndarray:
        """
        Compute ISO scores for multiple tools efficiently.
        
        Args:
            query: User query
            tool_summaries: List of tool summary texts
            
        Returns:
            Array of ISO scores
        """
        # Encode query once
        e_q = self.encode(query, use_cache=False)
        
        # Batch encode tools
        e_tools = self.encode(tool_summaries, use_cache=True)
        
        # Compute cosine similarities
        # Vectorized: scores = (e_q @ e_tools.T) / (||e_q|| * ||e_tools||)
        dot_products = np.dot(e_tools, e_q)
        norm_q = np.linalg.norm(e_q)
        norms_tools = np.linalg.norm(e_tools, axis=1)
        
        # Avoid division by zero
        denominators = norm_q * norms_tools
        scores = np.where(
            denominators > 0,
            dot_products / denominators,
            0.0
        )
        
        return scores
    
    def get_cache_stats(self) -> dict:
        """Return cache statistics."""
        total = self._cache_hits + self._cache_misses
        hit_rate = self._cache_hits / total if total > 0 else 0.0
        return {
            "hits": self._cache_hits,
            "misses": self._cache_misses,
            "total": total,
            "hit_rate": hit_rate,
            "size": len(self._embedding_cache),
            "max_size": self.cache_size,
        }

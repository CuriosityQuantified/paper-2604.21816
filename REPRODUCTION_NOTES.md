# Reproduction Notes: Tool Attention Is All You Need

**Paper:** arXiv:2604.21816  
**Authors:** Anuj Sadani, Deepak Kumar  
**Implementation Date:** April 27, 2026

---

## Ambiguity Audit

This document records all implementation choices and their specification status.

### Specification Classification Legend

| Tag | Meaning |
|-----|---------|
| `§X.Y` | Directly specified in paper section X.Y |
| `§X.Y, Eq. N` | From equation N in section X.Y |
| `[UNSPECIFIED]` | Paper is silent — common default used with alternatives listed |
| `[PARTIALLY_SPECIFIED]` | Ambiguous — quote and reasoning included |
| `[ASSUMPTION]` | Reasonable inference — explained |
| `[FROM_OFFICIAL_CODE]` | From authors' official implementation |

---

## Core Algorithm

### ISO Scoring (Intent-Schema Overlap)

**§3.1 — Intent-Schema Overlap (ISO) Score**

> "We use sentence embeddings to compute semantic similarity between the user query and compact tool summaries."

**Specified:**
- Formula: `ISO(q, t_i) = (e_q^T e_{t_i}) / (||e_q||_2 ||e_{t_i}||_2)` — §3.1, Eq. 1
- Encoder: `sentence-transformers/all-MiniLM-L6-v2` (384-d, 22M params)

**[PARTIALLY_SPECIFIED] Embedding Cache Strategy:**
> "Tool embeddings are precomputed and cached"

Paper doesn't specify cache invalidation. Using LRU with TTL based on schema version.

**[UNSPECIFIED] Query Embedding Strategy:**
- Paper implies fresh embedding per query
- Alternatives: Cache similar queries, batch encode
- Choice: Fresh embedding (simpler, avoids staleness)

### State-Aware Gating

**§3.2 — Stateful Gating Function**

> "The gating function enforces preconditions and access scopes deterministically."

Formula: `g(t_i; q, state_t) = 1[ISO(q,t_i) >= theta] * 1[state_t |= pre_i]` — §3.2, Eq. 2

**Specified:**
- Gating combines ISO threshold + state preconditions
- Preconditions are boolean predicates

**[UNSPECIFIED] Precondition Language:**
- Paper shows examples: `is_authenticated(scope="github:write")`, `has_prior_tool_output("search_")`
- No formal grammar specified
- Choice: Simple string predicate language with key:value pairs
- Alternatives: Full DSL, JSON logic, code predicates

**[UNSPECIFIED] State Representation:**
- Paper mentions "state_t" but doesn't specify structure
- Choice: Dict with conversation history, auth scopes, prior outputs
- Alternatives: Graph structure, relational state, event log

### Two-Phase Lazy Schema Loading

**§3.3 — Two-Phase Lazy Schema Loader**

> "Phase 1 maintains a compact summary pool... Phase 2 promotes full JSON schemas only for top-k gated tools."

**Specified:**
- Summary pool: ≤60 tokens per tool (§3.3)
- Prompt-cacheable (stable across turns)
- Lazy-load from registry

**[UNSPECIFIED] Summary Format:**
- Paper: "compact summaries" — no example given
- Choice: Structured dict with name, description, params summary
- Alternatives: Natural language, JSON, custom format

**[UNSPECIFIED] Registry Backend:**
- Paper mentions "out-of-context registry" and "LRU cache"
- Choice: In-memory dict with LRU eviction
- Alternatives: Redis, database, filesystem

**[UNSPECIFIED] Schema Format:**
- Paper assumes MCP-style JSON schemas
- Choice: OpenAPI-like JSON Schema format
- Alternatives: Protobuf, custom DSL

---

## Hyperparameters

| Parameter | Value | Status | Source |
|-----------|-------|--------|--------|
| `theta` (ISO threshold) | 0.22-0.32 | §3.1 | "calibrated per deployment" |
| `k` (top-k tools) | 8-12 | §3.1 | Selected by score |
| Summary length | ≤60 tokens | §3.3 | Per tool |
| Encoder | all-MiniLM-L6-v2 | §3.1 | 384-d, 22M params |
| Cache size | 100 | [ASSUMPTION] | Based on typical deployments |

**[PARTIALLY_SPECIFIED] Threshold Calibration:**
> "θ ∈ [0.22, 0.32] (calibrated per deployment)"

Paper provides range but not calibration procedure. Using midpoint 0.27 as default.

---

## Algorithm Details

### Hallucination Gate (Algorithm 1, Line 9-10)

**Specified:**
> "If model emits tool call c not in A_t: reject c, return 'tool not available'"

> "Triggers on 2.3% of turns with 78% recovery rate on retry."

**[UNSPECIFIED] Recovery Strategy:**
- Paper mentions "78% recovery rate on retry"
- Doesn't specify retry mechanism
- Choice: Include rejected tool in next turn's active set
- Alternatives: Re-prompt immediately, user confirmation

---

## Evaluation

**Note:** The paper's "measured" results are from simulated deployments. The actual implementation here is functional but not benchmarked against paper claims.

**Measured (by paper):**
- Token reduction: 47.3k → 2.4k (95%)
- Context utilization: 24% → 91%

**Projected (by paper, not measured):**
- Success rate: 72% → 94%
- Latency: ~4.2s → ~2.1s
- Cost: ~$0.21 → ~$0.05

---

## Known Limitations

1. **No actual MCP integration**: Paper assumes MCP protocol. This implementation provides middleware that could wrap MCP but doesn't implement full MCP server protocol.

2. **Simplified state model**: Real-world state would include complex auth, conversation graphs, tool output histories.

3. **No distributed/registry backend**: Using in-memory structures rather than external registry.

4. **Sentence transformer dependency**: Paper uses specific embedding model; this is hard dependency.

---

## Implementation Deviations

None significant. All deviations are marked with [UNSPECIFIED] or [ASSUMPTION] in code comments.

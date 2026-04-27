# Tool Attention Is All You Need

[![arXiv](https://img.shields.io/badge/arXiv-2604.21816-red.svg)](https://arxiv.org/abs/2604.21816)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Dynamic Tool Gating and Lazy Schema Loading for Eliminating the MCP/Tools Tax in Scalable Agentic Workflows**

Implementation of ["Tool Attention Is All You Need"](https://arxiv.org/abs/2604.21816) by Anuj Sadani and Deepak Kumar.

---

## 🎯 The Problem: MCP/Tools Tax

The Model Context Protocol (MCP) requires **stateless, eager injection of full JSON tool schemas** on every conversational turn:

| Deployment | Tools | Tokens/Turn |
|------------|-------|-------------|
| Typical 4-server | 40-60 | 15k–20k |
| Enterprise DB | 106 | ~54,600 |
| Full GitHub suite | 93 | ~55,000 |

**Cascading failures:**
- Economic: 17× cost inflation for equivalent workflows
- Cognitive: Reasoning fractures when context utilization exceeds ~70%
- Security: Large schema surfaces enable Tool Poisoning Attacks

---

## 💡 The Solution: Tool Attention

**Tool Attention** applies the "Attention Is All You Need" paradigm from tokens to tools:

| Component | Function |
|-----------|----------|
| **ISO Scoring** | Sentence embeddings measure query↔tool relevance |
| **State-Aware Gating** | Enforces preconditions and access scopes |
| **Two-Phase Lazy Loading** | Full schemas only for top-k gated tools |

### Results (Simulated 120-Tool Benchmark)

| Metric | Baseline | Tool Attention | Improvement |
|--------|----------|----------------|-------------|
| **Tokens/Turn** | 47.3k | **2.4k** | **95% ↓** |
| **Context Utilization** | 24% | **91%** | +67pp |

---

## 🚀 Quick Start

### Installation

```bash
git clone https://github.com/halgorithm/paper-2604.21816.git
cd paper-2604.21816
pip install -r requirements.txt
```

### Basic Usage

```python
from src import ToolAttention, Tool, SchemaRegistry

# Initialize middleware
tool_attention = ToolAttention(top_k=10)

# Register tools
registry = tool_attention.loader.registry
registry.register_tool(
    tool_id="search_web",
    name="Web Search",
    description="Search the web for information",
    parameters_summary="query (string): search terms",
    full_schema={
        "name": "search_web",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search terms"}
            },
            "required": ["query"]
        }
    }
)

# Process a turn
prompt, active_tools, metadata = tool_attention.process_turn(
    query="Find recent AI papers",
    state={"auth": {"is_authenticated": True, "scopes": ["search"]}},
    tools=[...],
)

print(f"Active tools: {active_tools}")
print(f"Token reduction: {metadata['token_estimates']['reduction_pct']:.1f}%")
```

---

## 📁 Repository Structure

```
paper-2604.21816/
├── README.md                    # This file
├── REPRODUCTION_NOTES.md        # Ambiguity audit and implementation notes
├── requirements.txt             # Dependencies
├── configs/
│   └── base.yaml                # Hyperparameters (all cited to paper)
├── src/
│   ├── __init__.py
│   ├── tool_attention.py        # Main Algorithm 1 implementation
│   ├── embedding_encoder.py     # §3.1 ISO scoring
│   ├── gating.py                # §3.2 State-aware gating
│   └── schema_registry.py       # §3.3 Two-phase lazy loading
└── notebooks/
    └── walkthrough.ipynb        # Interactive tutorial
```

---

## 🔬 Implementation Details

### Citation Anchoring

Every implementation choice is anchored to the paper:

```python
# §3.1, Eq. 1 — ISO(q, t_i) = (e_q^T e_{t_i}) / (||e_q||_2 ||e_{t_i}||_2)
cosine_sim = dot_product / (norm_q * norm_t)

# §3.2, Eq. 2 — gating combines ISO threshold + preconditions
gated_tools = self.gating.gate(tools, iso_scores, state)

# §3.3 — Phase 1 summaries (always resident) + Phase 2 schemas (top-k only)
summary_text = self.loader.load_phase1_summaries(all_tool_ids)
schema_text = self.loader.load_phase2_schemas(active_tool_ids)
```

See [REPRODUCTION_NOTES.md](REPRODUCTION_NOTES.md) for full ambiguity audit.

---

## 📊 Key Equations

### Intent-Schema Overlap (ISO)

$$\text{ISO}(q, t_i) = \frac{e_q^\top e_{t_i}}{\|e_q\|_2 \|e_{t_i}\|_2}$$

### State-Aware Gating

$$g(t_i; q, \text{state}_t) = \mathbb{1}[\text{ISO}(q,t_i) \geq \theta] \cdot \mathbb{1}[\text{state}_t \models \text{pre}_i]$$

### Context Utilization

$$\rho(K) = \frac{C_{\text{task}}(K)}{C_{\text{task}}(K) + \mathcal{T}_{\text{tax}}(N,K) + C_{\text{sys}}}$$

---

## 🔧 Configuration

All hyperparameters are in `configs/base.yaml` with citations:

```yaml
encoder:
  model_name: "sentence-transformers/all-MiniLM-L6-v2"  # §3.1
gating:
  iso_threshold: 0.27  # §3.1: midpoint of [0.22, 0.32]
tool_attention:
  top_k: 10  # §3.1: midpoint of [8, 12]
```

---

## 🧪 Testing

```bash
# Run tests
pytest tests/

# Run with coverage
pytest --cov=src tests/

# Type checking
mypy src/
```

---

## 📖 Citation

```bibtex
@article{sadani2026tool,
  title={Tool Attention Is All You Need: Dynamic Tool Gating and Lazy Schema Loading for Eliminating the MCP/Tools Tax in Scalable Agentic Workflows},
  author={Sadani, Anuj and Kumar, Deepak},
  journal={arXiv preprint arXiv:2604.21816},
  year={2026}
}
```

---

## 📝 License

MIT License — see LICENSE file.

---

## 🙏 Acknowledgments

Implementation methodology based on [paper2code](https://github.com/PrathamLearnsToCode/paper2code) — citation-anchored paper reproduction.

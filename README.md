# Nexus-7 — CARM Agent

**Cosine-Conflict Adaptive Replay Memory** agent for the nexus benchmark suite.

Monitors embedding-space interference during fact storage and adaptively adjusts memory protection to prevent retrieval confusion. Based on fluid-weight-plasticity findings D-515, D-520, L-382, L-383, L-387, L-388.

## Architecture

```
teach(text) ──→ Encode ──→ CARM Monitor ──→ Protected Store
                              │                    │
                              └─ conflict signal ──→ Protection Controller
                                                    (EMA + hysteresis + cooldown)

query(text) ──→ Encode ──→ CARM-weighted Retrieve ──→ Reason ──→ LLM Generate
```

- **FrozenEncoder** — all-MiniLM-L6-v2 (384d)
- **EmbeddingConflictMonitor** — max cosine sim vs sliding window of recent embeddings
- **CARMProtectionController** — EMA thresholding → zone classification → weight adjustment with cooldown
- **CARMCommitmentStore** — hard-slot memory with CARM-adjusted dedup threshold and recency bias
- **ChainOfMemoryReasoner** — multi-hop reasoning with narrative accumulation
- **LLMEngine** — Qwen2.5-7B-Instruct, 4-bit quantized, greedy decoding

## Benchmark Results (v1.0.0)

| Suite | Score | Details |
|-------|-------|---------|
| memory_recall | **1.0000** | 70/70 queries correct |
| multihop | **0.9938** | 159/160; hop-2/3/4 perfect, hop-5 at 0.975 |
| scalability | **1.0000** | recall@k 1.0 at all k (10/25/50/100/200/500) |
| learning_transfer | **0.6667** | 2/3 queries correct |
| composite | **0.8600** | 17/20; hop-2/3 perfect, hop-1 at 0.80 |
| **Overall** | **0.9201** | |

## Usage

```bash
# Smoke test
python run_benchmark.py --profile smoke

# Full benchmark
python run_benchmark.py

# Single suite
python run_benchmark.py --suites scalability
```

## Requirements

```
pip install -r requirements.txt
```

Requires CUDA 12+ for GPU inference (Qwen2.5-7B-Instruct with 4-bit quantization).

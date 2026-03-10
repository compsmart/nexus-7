# Nexus-7 — CARM Agent Development Instructions

## Architecture

CARM (Cosine-Conflict Adaptive Replay Memory) agent. Monitors embedding-space interference
during fact storage and adaptively adjusts memory protection.

```
teach(text) ──→ Encode ──→ CARM Monitor ──→ Protected Store
                              │                    │
                              └─ conflict signal ──→ Protection Controller
                                                    (EMA + hysteresis + cooldown)

query(text) ──→ Encode ──→ CARM-weighted Retrieve ──→ Reason ──→ LLM Generate
```

### Pipeline
- **FrozenEncoder** (all-MiniLM-L6-v2, 384d) — shared for store and retrieve
- **EmbeddingConflictMonitor** — tracks max cosine sim vs sliding window of recent embeddings
- **CARMProtectionController** — EMA thresholding → zone classification → weight adjustment with cooldown
- **CARMCommitmentStore** — hard-slot memory with CARM-adjusted dedup threshold and recency bias
- **ChainOfMemoryReasoner** — multi-hop reasoning with narrative accumulation (D-316)
- **LLMEngine** — Qwen2.5-7B-Instruct, 4-bit quantized, greedy decoding

### CARM Hooks
1. **store()**: After encoding new fact, `monitor.observe(emb)` computes conflict signal.
   `controller.step(ema)` returns `protection_weight`. Effective dedup threshold =
   `dedup_threshold - protection_weight * 0.03` (more protection → less merging → more slots).
2. **retrieve()**: `recency_weight = 0.05 + protection_weight * 0.10`
   (more protection → more recency bias → protects older facts from being outranked).

## Key Research Findings

| Finding | Summary |
|---------|---------|
| D-515 | CosSim between gradient streams is strongest interference signal |
| D-520 | CosSim-adaptive achieves 22% better forgetting, BUT 2x sample cost |
| L-382 | EMA smoothing prevents oscillation in adaptive controllers |
| L-383 | Hysteresis zones (high/low thresholds) stabilize control |
| L-387 | Cooldown period after protection increase prevents over-reaction |
| L-388 | Relax-to-base in neutral zone prevents protection drift |

## Anti-Patterns (from lab knowledge base)

- **NEVER** use BiLSTM encoder (L-025) — frozen SentenceTransformer only
- **NEVER** use d_key < 256 (D-199)
- **NEVER** set dedup_threshold < 0.95 at high k — causes entity merging (Nexus-3 D-377)
- **NEVER** use apply_chat_template(return_tensors='pt') — two-step tokenization required (L-347)
- **ALWAYS** call .cpu() before .numpy() on CUDA tensors
- **ALWAYS** call .item() on scalar tensors before returning as float

## Benchmark Quality Standards

- All five suites must score > 0.90 for a release
- Scalability suite (k=200, k=500) is the CARM stress test — protection_weight should ramp up
- Multihop suite tests chain traversal — CARM should NOT interfere with chain following
- Run `--profile smoke` for fast validation before full benchmarks

## Development Loop

1. **DIAGNOSE** — Check baselines, identify weakest suite
2. **HYPOTHESIZE** — Consult lab findings/techniques, form hypothesis
3. **IMPLEMENT** — Create branch, make targeted code changes
4. **BENCHMARK** — `run_benchmark_local()` or direct `python run_benchmark.py --profile smoke`
5. **EVALUATE** — Compare vs nexus-6 baseline, merge/iterate/rollback
6. **ESCALATE** — `request_escalation()` if stuck after 2+ attempts

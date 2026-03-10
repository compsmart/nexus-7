"""Nexus-7 configuration dataclass with CARM parameters.

Fork of Nexus-6 config: removed Mamba preprocessor params, added CARM.
Anti-pattern guards documented inline. Violating any WILL break the system.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class Nexus7Config:
    """Central configuration for all Nexus-7 components."""

    # --- LLM ---
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    use_4bit: bool = True
    device: str = "auto"  # "auto", "cuda", "cpu"
    max_new_tokens: int = 128
    temperature: float = 0.1  # < 0.15 threshold -> greedy decoding
    repetition_penalty: float = 1.15
    max_context_length: int = 4096

    # --- Encoder ---
    # ANTI-PATTERN: NEVER use BiLSTM (L-025).
    # ANTI-PATTERN: NEVER use d_key < 256 (D-199).
    encoder_model: str = "all-MiniLM-L6-v2"
    d_embed: int = 384  # output dim of all-MiniLM-L6-v2

    # --- Commitment Store (L-362, D-422) ---
    max_slots: int = 10000
    dedup_threshold: float = 0.98  # Nexus-3 D-377
    slot_types: List[str] = field(default_factory=lambda: [
        "identity", "fact", "relation", "rule", "correction",
    ])

    # --- Reasoning ---
    max_hops: int = 7  # breaks K=3 ceiling (D-329)
    default_k: int = 3  # D-261
    narrative_format: bool = True  # D-316: +33pp EM

    # --- Bridge Extraction (D-422, L-339) ---
    bridge_max_tokens: int = 30
    bm25_title_threshold: float = 0.5
    pair_rerank_enabled: bool = True
    full_context_max_paragraphs: int = 15

    # --- Generation ---
    greedy_temp_threshold: float = 0.15
    top_p: float = 0.9

    # --- Benchmarks ---
    max_tool_calls: int = 3
    tool_call_pattern: str = r'\[\s*(?:TOOL_?CALL|TOOLCall\w*|Tool_?Call)\s*:\s*(\w+)\s*\|\s*(.+?)\s*\]'

    # --- CARM (Cosine-Conflict Adaptive Replay Memory) ---
    # Based on D-515, D-520, L-382, L-383, L-387, L-388
    carm_enabled: bool = True
    carm_ema_alpha: float = 0.8       # EMA smoothing factor
    carm_high_threshold: float = 0.25  # increase protection (from L-383/D-515)
    carm_low_threshold: float = 0.10   # decrease protection
    carm_base_weight: float = 0.15     # target when neutral
    carm_min_weight: float = 0.05      # floor
    carm_max_weight: float = 0.60      # ceiling
    carm_up_step: float = 0.05         # weight increment
    carm_down_step: float = 0.02       # weight decrement
    carm_relax_rate: float = 0.05      # decay toward base
    carm_cooldown_steps: int = 3       # hold after upward step
    carm_window_size: int = 20         # sliding window for conflict detection

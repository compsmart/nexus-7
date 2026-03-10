"""CARM Protection Controller — EMA + hysteresis + cooldown for memory protection.

Direct port of ProtectionController from carm-v1-controller experiment (L-382, L-383, L-388).
Adapted: instead of controlling replay ratio, outputs a protection_weight that modulates
dedup threshold and recency bias in the CARMCommitmentStore.
"""

import logging
from typing import Dict, List

log = logging.getLogger(__name__)


class CARMProtectionController:
    """CARM v1: Cosine-Conflict Adaptive Replay Memory controller.

    Adds EMA smoothing, baseline relaxation, hysteresis, and cooldown.
    Output: protection_weight in [min_weight, max_weight] that controls
    how aggressively the store protects existing memories.
    """

    def __init__(
        self,
        base_weight: float = 0.15,
        min_weight: float = 0.05,
        max_weight: float = 0.60,
        high_threshold: float = 0.25,
        low_threshold: float = 0.10,
        up_step: float = 0.05,
        down_step: float = 0.02,
        relax_rate: float = 0.05,
        cooldown_steps: int = 3,
    ):
        self.weight = base_weight
        self.base_weight = base_weight
        self.min_weight = min_weight
        self.max_weight = max_weight
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        self.up_step = up_step
        self.down_step = down_step
        self.relax_rate = relax_rate
        self.cooldown_steps = cooldown_steps
        self.cooldown_remaining = 0
        self.history: List[float] = []
        self.zone_counts: Dict[str, int] = {
            "high": 0, "recovery": 0, "neutral": 0, "cooldown": 0,
        }

    def step(self, ema_conflict: float) -> float:
        """Update protection weight based on EMA-smoothed conflict signal.

        Args:
            ema_conflict: EMA-smoothed embedding conflict from monitor.

        Returns:
            Updated protection_weight.
        """
        if ema_conflict >= self.high_threshold:
            # HIGH zone: embedding crowding detected, increase protection
            self.weight += self.up_step
            self.cooldown_remaining = self.cooldown_steps
            self.zone_counts["high"] += 1
        elif self.cooldown_remaining > 0:
            # In cooldown: hold weight steady
            self.cooldown_remaining -= 1
            self.zone_counts["cooldown"] += 1
        elif ema_conflict <= self.low_threshold:
            # RECOVERY zone: conflict resolved, decrease protection
            self.weight -= self.down_step
            self.zone_counts["recovery"] += 1
        else:
            # NEUTRAL zone: relax toward base weight
            self.weight -= self.relax_rate * (self.weight - self.base_weight)
            self.zone_counts["neutral"] += 1

        self.weight = max(self.min_weight, min(self.max_weight, self.weight))
        self.history.append(self.weight)
        return self.weight

    def reset(self):
        """Reset controller state for a new benchmark scenario."""
        self.weight = self.base_weight
        self.cooldown_remaining = 0
        self.history.clear()
        self.zone_counts = {
            "high": 0, "recovery": 0, "neutral": 0, "cooldown": 0,
        }

    @property
    def protection_weight(self) -> float:
        return self.weight

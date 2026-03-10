"""Embedding Conflict Monitor — CARM embedding-space analog of gradient conflict.

Port of CosineConflictMonitor from carm-v1-controller experiment (D-515, D-520).
Adapted: instead of gradient cosine similarity between tasks, computes max cosine
similarity between a new fact embedding and a sliding window of recent embeddings.
High similarity = new fact crowds existing embedding region = retrieval confusion risk.
"""

import logging
from collections import deque
from typing import List, Optional, Tuple

import numpy as np

log = logging.getLogger(__name__)


class EmbeddingConflictMonitor:
    """Monitors embedding-space interference during fact storage.

    Tracks cosine similarity between new embeddings and recent ones,
    maintaining an EMA-smoothed conflict signal for the protection controller.
    """

    def __init__(self, ema_alpha: float = 0.8, window_size: int = 20):
        self.ema_alpha = ema_alpha
        self.window_size = window_size
        self.ema = 0.0
        self.initialized = False
        self.history_raw: List[float] = []
        self.history_ema: List[float] = []
        self._window: deque = deque(maxlen=window_size)

    def observe(self, embedding: np.ndarray) -> Tuple[float, float]:
        """Observe a new embedding and compute conflict signal.

        Args:
            embedding: 1-D normalized embedding vector (d_embed,).

        Returns:
            (raw_conflict, ema_conflict) where raw_conflict is the max cosine
            similarity between this embedding and the recent window, and
            ema_conflict is the EMA-smoothed value.
        """
        emb = embedding.flatten()
        if len(emb.shape) == 0:
            emb = embedding.reshape(1)

        # Compute raw conflict: max cosine sim against recent window
        raw_conflict = 0.0
        if self._window:
            window_matrix = np.stack(list(self._window))
            # Both are L2-normalized (from FrozenEncoder), so dot = cosine
            sims = window_matrix @ emb
            raw_conflict = float(np.max(sims))

        # Update EMA
        if not self.initialized:
            self.ema = raw_conflict
            self.initialized = True
        else:
            self.ema = self.ema_alpha * self.ema + (1 - self.ema_alpha) * raw_conflict

        self.history_raw.append(raw_conflict)
        self.history_ema.append(self.ema)

        # Add to sliding window
        self._window.append(emb.copy())

        return raw_conflict, self.ema

    def reset(self):
        """Reset all state for a new benchmark scenario."""
        self.ema = 0.0
        self.initialized = False
        self.history_raw.clear()
        self.history_ema.clear()
        self._window.clear()

    @property
    def current_ema(self) -> float:
        return self.ema

    @property
    def n_observations(self) -> int:
        return len(self.history_raw)

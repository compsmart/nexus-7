"""Unit tests for CARM components — monitor, controller, and store integration."""

import numpy as np
import pytest

from nexus7.memory.carm_monitor import EmbeddingConflictMonitor
from nexus7.memory.protection import CARMProtectionController


class TestEmbeddingConflictMonitor:
    def test_first_observation_zero_conflict(self):
        monitor = EmbeddingConflictMonitor(ema_alpha=0.8, window_size=5)
        emb = np.random.randn(384).astype(np.float32)
        emb /= np.linalg.norm(emb)
        raw, ema = monitor.observe(emb)
        # First observation: empty window, so raw conflict = 0
        assert raw == 0.0
        assert ema == 0.0
        assert monitor.n_observations == 1

    def test_identical_embeddings_high_conflict(self):
        monitor = EmbeddingConflictMonitor(ema_alpha=0.8, window_size=5)
        emb = np.random.randn(384).astype(np.float32)
        emb /= np.linalg.norm(emb)
        monitor.observe(emb)
        # Second identical embedding should have very high conflict
        raw, ema = monitor.observe(emb.copy())
        assert raw > 0.99
        assert ema > 0.0

    def test_orthogonal_embeddings_low_conflict(self):
        monitor = EmbeddingConflictMonitor(ema_alpha=0.8, window_size=5)
        rng = np.random.RandomState(42)
        # Create orthogonal embeddings
        emb1 = np.zeros(384, dtype=np.float32)
        emb1[0] = 1.0
        emb2 = np.zeros(384, dtype=np.float32)
        emb2[1] = 1.0
        monitor.observe(emb1)
        raw, ema = monitor.observe(emb2)
        assert raw < 0.01  # orthogonal = zero cosine sim

    def test_window_size_respected(self):
        monitor = EmbeddingConflictMonitor(ema_alpha=0.8, window_size=3)
        rng = np.random.RandomState(42)
        for _ in range(10):
            emb = rng.randn(384).astype(np.float32)
            emb /= np.linalg.norm(emb)
            monitor.observe(emb)
        assert len(monitor._window) == 3
        assert monitor.n_observations == 10

    def test_reset(self):
        monitor = EmbeddingConflictMonitor()
        emb = np.random.randn(384).astype(np.float32)
        emb /= np.linalg.norm(emb)
        monitor.observe(emb)
        monitor.reset()
        assert monitor.n_observations == 0
        assert monitor.ema == 0.0
        assert not monitor.initialized


class TestCARMProtectionController:
    def test_initial_weight(self):
        ctrl = CARMProtectionController(base_weight=0.15)
        assert ctrl.protection_weight == 0.15

    def test_high_conflict_increases_weight(self):
        ctrl = CARMProtectionController(
            base_weight=0.15, high_threshold=0.25, up_step=0.05,
        )
        initial = ctrl.protection_weight
        ctrl.step(0.30)  # above high_threshold
        assert ctrl.protection_weight > initial
        assert ctrl.zone_counts["high"] == 1

    def test_low_conflict_decreases_weight(self):
        ctrl = CARMProtectionController(
            base_weight=0.15, low_threshold=0.10, down_step=0.02,
        )
        # First push up
        ctrl.step(0.30)
        ctrl.cooldown_remaining = 0  # skip cooldown for test
        high_weight = ctrl.protection_weight
        ctrl.step(0.05)  # below low_threshold
        assert ctrl.protection_weight < high_weight

    def test_cooldown_holds_weight(self):
        ctrl = CARMProtectionController(
            base_weight=0.15, cooldown_steps=3,
        )
        ctrl.step(0.30)  # triggers high zone + cooldown
        weight_after_high = ctrl.protection_weight
        ctrl.step(0.05)  # should be in cooldown, not recovery
        assert ctrl.protection_weight == weight_after_high
        assert ctrl.zone_counts["cooldown"] == 1

    def test_weight_clamped(self):
        ctrl = CARMProtectionController(
            base_weight=0.15, min_weight=0.05, max_weight=0.60,
            up_step=0.50,
        )
        ctrl.step(0.30)
        assert ctrl.protection_weight <= 0.60
        ctrl.weight = 0.06
        ctrl.cooldown_remaining = 0
        ctrl.step(0.01)  # recovery
        assert ctrl.protection_weight >= 0.05

    def test_reset(self):
        ctrl = CARMProtectionController(base_weight=0.15)
        ctrl.step(0.30)
        ctrl.reset()
        assert ctrl.protection_weight == 0.15
        assert ctrl.cooldown_remaining == 0
        assert all(v == 0 for v in ctrl.zone_counts.values())


class TestCARMIntegration:
    """Test monitor + controller working together."""

    def test_conflict_ramp_up(self):
        """Simulates dense embedding space — protection should increase."""
        monitor = EmbeddingConflictMonitor(ema_alpha=0.8, window_size=20)
        ctrl = CARMProtectionController(
            base_weight=0.15, high_threshold=0.25, up_step=0.05,
        )

        rng = np.random.RandomState(42)
        base = rng.randn(384).astype(np.float32)
        base /= np.linalg.norm(base)

        initial_weight = ctrl.protection_weight

        # Feed similar embeddings (small perturbations of base)
        for i in range(30):
            noise = rng.randn(384).astype(np.float32) * 0.05
            emb = base + noise
            emb /= np.linalg.norm(emb)
            raw, ema = monitor.observe(emb)
            ctrl.step(ema)

        # After many similar embeddings, protection should have increased
        assert ctrl.protection_weight > initial_weight
        assert monitor.n_observations == 30
        assert len(monitor.history_ema) == 30

    def test_diverse_embeddings_low_protection(self):
        """Diverse embeddings should keep protection near base."""
        monitor = EmbeddingConflictMonitor(ema_alpha=0.8, window_size=20)
        ctrl = CARMProtectionController(base_weight=0.15)

        rng = np.random.RandomState(123)
        for _ in range(30):
            emb = rng.randn(384).astype(np.float32)
            emb /= np.linalg.norm(emb)
            raw, ema = monitor.observe(emb)
            ctrl.step(ema)

        # Random 384-d vectors have near-zero cosine sim; protection stays low
        assert ctrl.protection_weight <= 0.20


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

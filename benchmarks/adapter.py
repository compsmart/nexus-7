"""Clean adapter wrapping the Nexus-7 agent for benchmarking.

No shortcuts — all queries go through the real CARM-protected agent pipeline.
"""

import sys
from pathlib import Path

# Ensure nexus-7 root is importable
_NEXUS7_DIR = Path(__file__).resolve().parent.parent
if str(_NEXUS7_DIR) not in sys.path:
    sys.path.insert(0, str(_NEXUS7_DIR))


class Nexus7Adapter:
    """Wraps the actual Nexus7Agent for benchmark evaluation."""

    agent_name = "nexus-7"

    def __init__(self, device="cpu", **kwargs):
        self.device = device
        self._agent = None
        self.model_name = "Qwen/Qwen2.5-7B-Instruct"

    def _ensure_loaded(self):
        if self._agent is not None:
            return
        from nexus7.config import Nexus7Config
        from nexus7.agent import Nexus7Agent
        cfg = Nexus7Config()
        self._agent = Nexus7Agent(config=cfg, device=self.device)

    def reset(self):
        self._ensure_loaded()
        self._agent.reset()

    def teach(self, text: str):
        self._ensure_loaded()
        self._agent.memory.store(text, slot_type="fact")

    def query(self, text: str) -> str:
        self._ensure_loaded()
        return self._agent.interact(text)

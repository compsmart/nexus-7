"""Nexus-7 Agent — CARM (Cosine-Conflict Adaptive Replay Memory) architecture.

Pipeline: Encode -> CARM-protected Store -> Reason -> Generate

Core innovation: embedding-space conflict monitor detects when new facts crowd
existing embedding regions (risk of retrieval confusion) and adaptively adjusts
memory protection. Based on D-515, D-520, L-382, L-383, L-387, L-388.
"""

import logging
import re
import time
from typing import Any, Dict, List, Optional, Set

from .config import Nexus7Config
from .memory.encoder import FrozenEncoder
from .memory.carm_monitor import EmbeddingConflictMonitor
from .memory.protection import CARMProtectionController
from .memory.store import CARMCommitmentStore, extract_ptc_tags
from .reasoning.bridge_extractor import BridgeExtractor
from .reasoning.chain_of_memory import ChainOfMemoryReasoner
from .generation.llm_engine import LLMEngine

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are NEXUS-7, an advanced AI assistant with CARM-protected persistent memory and dynamic multi-hop reasoning.

CARM (Cosine-Conflict Adaptive Replay Memory) monitors embedding-space interference when new facts are stored and adaptively adjusts memory protection to prevent retrieval confusion.

You have access to your memory — a network of interconnected facts. When [Retrieved Memory] appears below, those are facts you know. Trust them fully.

CRITICAL RULES:
1. If the answer IS in [Retrieved Memory], use it confidently and directly.
2. If the answer is NOT in [Retrieved Memory], say "That information is not in my memory."
3. NEVER fabricate facts, names, numbers, or URLs.
4. When the user teaches you something new, acknowledge it and remember it.
5. Be concise: 1-3 sentences unless more detail is requested.
6. For multi-hop questions, reason step-by-step using the narrative chain provided.

Available tools (invoke with [TOOL_CALL: name | argument]):
- remember | fact1; fact2; fact3 — Store new facts (semicolon-separated)
- correct | wrong info | correct info — Fix an incorrect memory
- think | question — Reason through a complex question step by step
"""


class CARMMemory:
    """Wrapper that provides the same API as DualStreamMemory but uses CARM store."""

    def __init__(self, encoder, store: CARMCommitmentStore):
        self.encoder = encoder
        self.commitment = store

    def store(self, text: str, slot_type: str = "fact"):
        self.commitment.store(text, slot_type=slot_type)

    def retrieve(self, query: str, top_k: int = 3) -> List:
        results = self.commitment.retrieve(query, top_k=top_k)
        return [(slot.text, score) for slot, score in results]

    def text_search(self, entity: str, top_k: int = 5) -> List:
        results = self.commitment.text_search(entity, top_k=top_k)
        return [(slot.text, score) for slot, score in results]

    def title_lookup(self, title: str) -> List:
        results = self.commitment.title_lookup(title)
        return [(slot.text, score) for slot, score in results]

    def get_all_titles(self) -> List[str]:
        return self.commitment.get_all_titles()

    def get_all_texts(self) -> List[str]:
        return [slot.text for slot in self.commitment.slots]

    @staticmethod
    def extract_entities(text: str) -> Set[str]:
        entities = set()
        for m in re.finditer(r'\[([^\]]+)\]', text):
            entities.add(m.group(1).strip().lower())
        for m in re.finditer(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b', text):
            entities.add(m.group(1).lower())
        for m in re.finditer(r'\b([A-Z][a-z]{2,})\b', text):
            entities.add(m.group(1).lower())
        return entities

    def clear(self):
        self.commitment.clear()

    def __len__(self):
        return len(self.commitment)


class Nexus7Agent:
    """Main Nexus-7 agent with CARM-protected memory pipeline."""

    def __init__(self, config: Optional[Nexus7Config] = None, device: str = "auto"):
        self.config = config or Nexus7Config()

        if device != "auto":
            self.config.device = device

        import torch
        if self.config.device == "auto":
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = self.config.device

        # Encoder
        self.encoder = FrozenEncoder(
            model_name=self.config.encoder_model,
            device=self._device,
        )

        # CARM components
        self.monitor = EmbeddingConflictMonitor(
            ema_alpha=self.config.carm_ema_alpha,
            window_size=self.config.carm_window_size,
        )
        self.controller = CARMProtectionController(
            base_weight=self.config.carm_base_weight,
            min_weight=self.config.carm_min_weight,
            max_weight=self.config.carm_max_weight,
            high_threshold=self.config.carm_high_threshold,
            low_threshold=self.config.carm_low_threshold,
            up_step=self.config.carm_up_step,
            down_step=self.config.carm_down_step,
            relax_rate=self.config.carm_relax_rate,
            cooldown_steps=self.config.carm_cooldown_steps,
        )

        # CARM-protected store
        store = CARMCommitmentStore(
            encoder=self.encoder,
            monitor=self.monitor,
            controller=self.controller,
            max_slots=self.config.max_slots,
            dedup_threshold=self.config.dedup_threshold,
            bm25_title_threshold=self.config.bm25_title_threshold,
            carm_enabled=self.config.carm_enabled,
        )

        # Memory wrapper (provides DualStreamMemory-compatible API)
        self.memory = CARMMemory(encoder=self.encoder, store=store)

        # LLM
        self.llm = LLMEngine(
            model_name=self.config.model_name,
            device=self._device,
            use_4bit=self.config.use_4bit,
            max_new_tokens=self.config.max_new_tokens,
            temperature=self.config.temperature,
            repetition_penalty=self.config.repetition_penalty,
            top_p=self.config.top_p,
            max_context_length=self.config.max_context_length,
        )

        # Reasoning
        self.bridge_extractor = BridgeExtractor(llm=self.llm)
        self.reasoner = ChainOfMemoryReasoner(
            memory=self.memory,
            bridge_extractor=self.bridge_extractor,
            max_hops=self.config.max_hops,
            top_k_per_hop=self.config.default_k,
            pair_rerank=self.config.pair_rerank_enabled,
            full_context_max=self.config.full_context_max_paragraphs,
        )

        self.history: List[Dict[str, str]] = []

    _REFUSAL_PATTERNS = [
        'not in my memory',
        'not in my retrieved memory',
        'i don\'t have',
        'i do not have',
        'information is not available',
        'does not provide',
        'does not contain',
        'no information about',
        'cannot determine',
        'cannot answer',
        'not enough information',
        'not mentioned in',
    ]

    def interact(self, user_input: str) -> str:
        """Process a user query and return a response."""
        self._extract_and_store_facts(user_input)

        initial_results = self._entity_aware_retrieval(user_input)

        reasoning_result = self.reasoner.reason(user_input, initial_results=initial_results)
        narrative = reasoning_result["narrative"]
        chain = reasoning_result["chain"]

        log.info("Reasoning: %d hops, %d chain entries, bridges=%s",
                 reasoning_result["hops_used"], len(chain),
                 reasoning_result["bridge_entities"])

        messages = self._build_messages(user_input, narrative)

        response = self.llm.generate(
            messages,
            greedy=(self.config.temperature < self.config.greedy_temp_threshold),
        )

        response = self._handle_tool_calls(response, user_input)
        response = self._extract_structured_answer(response)

        # Pass 2: if pass 1 refused but we had evidence, retry with directive prompt
        if chain and self._is_refusal(response):
            log.info("Pass 1 refused with %d evidence texts, attempting pass 2", len(chain))
            pass2 = self._extraction_pass2(user_input, chain)
            if pass2:
                pass2 = self._extract_structured_answer(pass2)
                if not self._is_refusal(pass2):
                    log.info("Pass 2 recovered answer: %s", pass2[:100])
                    response = pass2

        self.history.append({"role": "user", "content": user_input})
        self.history.append({"role": "assistant", "content": response})
        if len(self.history) > 20:
            self.history = self.history[-20:]

        return response

    _ANSWER_PATTERN = re.compile(r'(?i)\b(?:final\s+)?answer\s*:\s*(.+)')

    def _extract_structured_answer(self, response: str) -> str:
        if not response:
            return response
        for line in reversed(response.strip().split('\n')):
            m = self._ANSWER_PATTERN.search(line)
            if m:
                answer = m.group(1).strip().rstrip('.')
                if answer and answer.lower() not in ("i don't know", "unknown", "n/a", "none"):
                    return answer
                return response
        return response

    def _is_refusal(self, response: str) -> bool:
        if not response or not response.strip():
            return True
        resp_lower = response.lower()
        return any(p in resp_lower for p in self._REFUSAL_PATTERNS)

    def _extraction_pass2(self, question: str, chain: List[str]) -> Optional[str]:
        evidence = chain[:3] if len(chain) <= 5 else self._pick_top_evidence(question, chain)
        evidence_block = "\n\n".join(f"Fact {i+1}: {t}" for i, t in enumerate(evidence))
        messages = [
            {"role": "system", "content": (
                "You are an answer extraction system. Given a question and supporting facts, "
                "extract the shortest exact answer. Rules:\n"
                "1. The answer IS in the facts below. Find it.\n"
                "2. Return ONLY the answer — a name, number, yes/no, or short phrase.\n"
                "3. Do NOT say 'not in my memory' or 'I don't know'.\n"
                "4. If the question asks yes/no, answer 'Yes' or 'No' first, then briefly explain.\n"
                "5. Prefer exact spans from the evidence over paraphrasing."
            )},
            {"role": "user", "content": (
                f"Question: {question}\n\n"
                f"Supporting facts:\n{evidence_block}\n\n"
                f"Answer:"
            )},
        ]
        try:
            return self.llm.generate(messages, greedy=True)
        except Exception as e:
            log.warning("Pass 2 extraction failed: %s", e)
            return None

    def _pick_top_evidence(self, question: str, chain: List[str]) -> List[str]:
        q_tokens = set(re.findall(r'\w+', question.lower()))
        scored = []
        for text in chain:
            t_tokens = set(re.findall(r'\w+', text.lower()))
            overlap = len(q_tokens & t_tokens)
            scored.append((text, overlap))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [t for t, _ in scored[:3]]

    def _build_messages(
        self,
        user_input: str,
        context: str,
    ) -> List[Dict[str, str]]:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        for msg in self.history[-10:]:
            messages.append(msg)

        if context:
            context_block = f"[Retrieved Memory]\n{context}"
            answer_instruction = (
                "\n\nThink step by step, then provide your final answer on the last line "
                "in the format: Answer: <short answer>\n"
                "The answer must be the shortest exact span from the evidence — "
                "a name, number, yes/no, or short phrase."
            )
            user_msg = f"{context_block}\n\nUser: {user_input}{answer_instruction}"
        else:
            user_msg = user_input

        messages.append({"role": "user", "content": user_msg})
        return messages

    _STOP_WORDS = frozenset({
        'what', 'where', 'who', 'which', 'when', 'how', 'why', 'does', 'did',
        'is', 'are', 'was', 'were', 'the', 'that', 'this', 'from', 'with',
        'for', 'not', 'all', 'but', 'can', 'has', 'have', 'using', 'rule',
        'starting', 'following', 'links', 'times', 'hops', 'steps',
        'like', 'own', 'know', 'reach', 'three', 'boxes', 'key',
        'if', 'and', 'or', 'then', 'furthermore',
    })

    def _entity_aware_retrieval(self, query: str):
        seen = set()
        merged = []

        for entity in re.findall(r'\b(Entity_\d+)\b', query, re.IGNORECASE):
            for text, score in self.memory.text_search(entity, top_k=5):
                if text not in seen:
                    seen.add(text)
                    merged.append((text, score))

        if not merged:
            for entity in re.findall(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b', query):
                if entity.lower() in self._STOP_WORDS:
                    continue
                for text, score in self.memory.text_search(entity, top_k=3):
                    if text not in seen:
                        seen.add(text)
                        merged.append((text, score))

        if not merged:
            for entity in re.findall(r'\b([A-Z][a-zA-Z]*(?:_\d+)?)\b', query):
                if entity.lower() in self._STOP_WORDS:
                    continue
                for text, score in self.memory.text_search(entity, top_k=3):
                    if text not in seen:
                        seen.add(text)
                        merged.append((text, score))

        if not merged:
            return None

        semantic_results = self.memory.retrieve(query, top_k=8)

        for text, score in semantic_results:
            if text not in seen:
                seen.add(text)
                merged.append((text, score))

        return merged[:12] if merged else None

    def _extract_and_store_facts(self, user_input: str):
        fact_patterns = [
            (r"\bmy name is\s+(.+?)(?:\.|$)", "identity"),
            (r"\bi am\s+(.+?)(?:\.|$)", "identity"),
            (r"\bi live in\s+(.+?)(?:\.|$)", "fact"),
            (r"\bi work (?:at|for)\s+(.+?)(?:\.|$)", "fact"),
            (r"\bremember that\s+(.+?)(?:\.|$)", "fact"),
        ]

        for pattern, slot_type in fact_patterns:
            match = re.search(pattern, user_input, re.IGNORECASE)
            if match:
                fact = match.group(1).strip()
                self.memory.store(f"User: {fact}", slot_type=slot_type)

    def _handle_tool_calls(self, response: str, user_input: str) -> str:
        pattern = re.compile(self.config.tool_call_pattern)
        calls = 0

        while calls < self.config.max_tool_calls:
            match = pattern.search(response)
            if not match:
                break

            name = match.group(1).strip().lower()
            arg = match.group(2).strip()
            calls += 1

            result = self._execute_tool(name, arg, user_input)
            response = response[:match.start()] + result + response[match.end():]

        return response.strip()

    def _execute_tool(self, name: str, arg: str, user_input: str) -> str:
        if name == "remember":
            facts = [f.strip() for f in arg.split(";") if f.strip()]
            for fact in facts:
                self.memory.store(fact, slot_type="fact")
            return f"(Stored {len(facts)} fact(s))"

        elif name == "correct":
            parts = [p.strip() for p in arg.split("|")]
            if len(parts) >= 2:
                self.memory.store(parts[1], slot_type="correction")
                return f"(Corrected: {parts[0]} -> {parts[1]})"
            return "(Correction failed)"

        elif name == "think":
            result = self.reasoner.reason(arg)
            if result["chain"]:
                return f"(Reasoning: {result['narrative'][:200]}...)"
            return "(No relevant memories)"

        return f"(Unknown tool: {name})"

    def reset(self):
        """Clear all memory, CARM state, and history (for benchmark isolation)."""
        self.memory.clear()
        self.history.clear()

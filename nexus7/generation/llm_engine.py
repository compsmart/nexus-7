"""LLM Engine — Qwen2.5-7B-Instruct, 4-bit quantized, greedy decoding.

Key findings:
- L-347: NEVER use apply_chat_template(return_tensors='pt') — two-step tokenization required.
- Greedy decoding when temperature < 0.15 (GREEDY_TEMP_THRESHOLD).
- .cpu() before .numpy() on CUDA tensors, .item() on scalar tensors.
"""

import logging
from typing import Dict, List, Optional

import torch

log = logging.getLogger(__name__)

_GREEDY_TEMP_THRESHOLD = 0.15


class LLMEngine:
    """Qwen2.5-7B-Instruct with 4-bit quantization and proper chat templating."""

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-7B-Instruct",
        device: str = "auto",
        use_4bit: bool = True,
        max_new_tokens: int = 128,
        temperature: float = 0.1,
        repetition_penalty: float = 1.15,
        top_p: float = 0.9,
        max_context_length: int = 4096,
    ):
        self.model_name = model_name
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.repetition_penalty = repetition_penalty
        self.top_p = top_p
        self.max_context_length = max_context_length
        self._model = None
        self._tokenizer = None

        if device == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.use_4bit = use_4bit and self.device == "cuda"

        log.info("LLMEngine: model=%s device=%s 4bit=%s", model_name, self.device, self.use_4bit)

    def load(self):
        """Lazy-load model and tokenizer on first use."""
        if self._model is not None:
            return

        from transformers import AutoModelForCausalLM, AutoTokenizer

        log.info("Loading tokenizer %s ...", self.model_name)
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token

        kwargs = {
            "torch_dtype": torch.float16 if self.device == "cuda" else torch.float32,
            "device_map": "auto" if self.device == "cuda" else None,
            "trust_remote_code": True,
        }

        if self.use_4bit:
            from transformers import BitsAndBytesConfig
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )

        log.info("Loading model %s ...", self.model_name)
        self._model = AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)
        if not self.use_4bit and self.device != "cpu":
            self._model = self._model.to(self.device)

        self._model.eval()
        log.info("Model loaded successfully.")

    def _fold_system_if_needed(self, messages: List[Dict[str, str]]) -> List[Dict[str, str]]:
        """Fold system messages into the first user message if the model doesn't support system role."""
        if not messages or messages[0]["role"] != "system":
            return messages

        template = getattr(self._tokenizer, "chat_template", "") or ""
        if "system" in template.lower() and "not supported" not in template.lower():
            return messages

        system_content = messages[0]["content"]
        rest = messages[1:]
        folded = []
        system_prepended = False
        for msg in rest:
            if msg["role"] == "user" and not system_prepended:
                folded.append({"role": "user", "content": f"{system_content}\n\n{msg['content']}"})
                system_prepended = True
            else:
                folded.append(msg)
        if not system_prepended:
            folded.insert(0, {"role": "user", "content": system_content})
        return folded

    def generate(
        self,
        messages: List[Dict[str, str]],
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        greedy: bool = False,
    ) -> str:
        """Generate a response from chat messages."""
        self.load()

        messages = self._fold_system_if_needed(messages)

        # L-347: Two-step tokenization
        text = self._tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

        inputs = self._tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_context_length,
        ).to(self._model.device)

        gen_kwargs = {
            "max_new_tokens": max_new_tokens or self.max_new_tokens,
            "pad_token_id": self._tokenizer.pad_token_id,
            "eos_token_id": self._tokenizer.eos_token_id,
            "repetition_penalty": self.repetition_penalty,
        }

        temp = temperature if temperature is not None else self.temperature
        if greedy or temp < _GREEDY_TEMP_THRESHOLD:
            gen_kwargs["do_sample"] = False
        else:
            gen_kwargs["do_sample"] = True
            gen_kwargs["temperature"] = max(temp, 1e-7)
            gen_kwargs["top_p"] = self.top_p

        with torch.no_grad():
            output_ids = self._model.generate(**inputs, **gen_kwargs)

        new_tokens = output_ids[0, inputs["input_ids"].shape[1]:]
        response = self._tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return response

"""Local HuggingFace transformers LLM backend (supports CUDA and optional 4-bit)."""

from __future__ import annotations

import time
from typing import Any

import torch

from attack_disguise_game.config import LLMConfig
from attack_disguise_game.llm.base import LLMBackend, LLMResponse


class HuggingFaceLLMBackend(LLMBackend):
    """Local HuggingFace CausalLM inference backend for RTX GPU / CPU."""

    def __init__(self, config: LLMConfig) -> None:
        super().__init__(config)
        try:
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                "The 'transformers' package is required for HuggingFaceLLMBackend."
            ) from exc

        self.tokenizer = AutoTokenizer.from_pretrained(config.model)
        if self.tokenizer.pad_token is None and self.tokenizer.eos_token is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        model_kwargs: dict[str, Any] = {}
        if config.torch_dtype == "auto":
            resolved_dtype = (
                torch.bfloat16
                if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
                else (torch.float16 if torch.cuda.is_available() else torch.float32)
            )
        elif config.torch_dtype in {"float16", "fp16"}:
            resolved_dtype = torch.float16
        elif config.torch_dtype in {"bfloat16", "bf16"}:
            resolved_dtype = torch.bfloat16
        else:
            resolved_dtype = torch.float32
        model_kwargs["dtype"] = resolved_dtype
        # Disable Linux-only Triton hub kernels on Windows
        model_kwargs["use_kernels"] = False

        if config.load_in_4bit:
            try:
                from transformers import BitsAndBytesConfig

                model_kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=resolved_dtype,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                )
                model_kwargs["device_map"] = "auto"
            except ImportError as exc:
                raise ImportError(
                    "bitsandbytes is required when load_in_4bit=True."
                ) from exc
        elif config.device == "auto":
            model_kwargs["device_map"] = "auto" if torch.cuda.is_available() else None

        try:
            self.model = AutoModelForCausalLM.from_pretrained(config.model, **model_kwargs)
        except TypeError:
            # Compatibility with transformers < 5.x where `dtype`/`use_kernels` differ
            legacy_kwargs = dict(model_kwargs)
            legacy_kwargs.pop("use_kernels", None)
            if "dtype" in legacy_kwargs:
                legacy_kwargs["torch_dtype"] = legacy_kwargs.pop("dtype")
            self.model = AutoModelForCausalLM.from_pretrained(config.model, **legacy_kwargs)
        if not config.load_in_4bit and model_kwargs.get("device_map") is None:
            target_device = (
                config.device
                if config.device != "auto"
                else ("cuda" if torch.cuda.is_available() else "cpu")
            )
            self.model.to(target_device)
        self.model.eval()

    def _format_prompt(self, prompt: str, system_prompt: str | None) -> str:
        if hasattr(self.tokenizer, "apply_chat_template") and self.tokenizer.chat_template:
            messages: list[dict[str, str]] = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": prompt})
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        if system_prompt:
            return f"{system_prompt}\n\n{prompt}"
        return prompt

    @torch.inference_mode()
    def _generate_impl(
        self,
        prompt: str,
        system_prompt: str | None,
        max_tokens: int,
        temperature: float,
    ) -> LLMResponse:
        t0 = time.perf_counter()
        formatted = self._format_prompt(prompt, system_prompt)
        inputs = self.tokenizer(formatted, return_tensors="pt")
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        prompt_len = int(inputs["input_ids"].shape[-1])

        do_sample = temperature > 0.0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = temperature

        outputs = self.model.generate(**inputs, **gen_kwargs)
        generated_ids = outputs[0][prompt_len:]
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        elapsed = time.perf_counter() - t0
        return LLMResponse(
            text=text,
            prompt_tokens=prompt_len,
            completion_tokens=int(generated_ids.shape[-1]),
            latency_seconds=elapsed,
            model=self.config.model,
        )

"""OpenAI-compatible API backend (OpenAI, DeepSeek, Gemini, Ollama, vLLM)."""

from __future__ import annotations

import os
import time
from typing import Any

from attack_disguise_game.config import LLMConfig
from attack_disguise_game.llm.base import LLMBackend, LLMResponse


GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


class OpenAILLMBackend(LLMBackend):
    """LLM backend talking to any OpenAI-compatible Chat Completions endpoint.

    Supports OpenAI, Google Gemini (native `backend: gemini` shorthand via
    Gemini's OpenAI-compatible endpoint), DeepSeek, Ollama, and vLLM.
    """

    def __init__(self, config: LLMConfig) -> None:
        super().__init__(config)
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "The 'openai' package is required for OpenAILLMBackend. "
                "Install it with `pip install openai`."
            ) from exc

        is_gemini = config.backend.lower() == "gemini" or (
            config.base_url is not None
            and "generativelanguage.googleapis.com" in config.base_url
        )
        base_url = config.base_url or (GEMINI_OPENAI_BASE_URL if is_gemini else None)

        if is_gemini:
            api_key = (
                config.api_key
                or os.environ.get("GEMINI_API_KEY")
                or os.environ.get("GOOGLE_API_KEY")
                or os.environ.get("ADG_API_KEY")
                or os.environ.get("OPENAI_API_KEY")
            )
            if not api_key:
                raise ValueError(
                    "Gemini API key not found. Set `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) "
                    "in your environment or pass `api_key` in config."
                )
        else:
            api_key = (
                config.api_key
                or os.environ.get("ADG_API_KEY")
                or os.environ.get("OPENAI_API_KEY")
            )
            if not api_key and not base_url:
                raise ValueError(
                    "API key not found. Set `api_key` in config or export "
                    "OPENAI_API_KEY / ADG_API_KEY."
                )

        self._is_gemini = is_gemini
        self._base_url = base_url

        client_kwargs: dict[str, Any] = {
            "api_key": api_key or "not-required-for-local-endpoint",
            "timeout": config.timeout,
        }
        if base_url:
            client_kwargs["base_url"] = base_url
        self._client = OpenAI(**client_kwargs)

    def _generate_impl(
        self,
        prompt: str,
        system_prompt: str | None,
        max_tokens: int,
        temperature: float,
    ) -> LLMResponse:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        # Guard against thinking-token exhaustion on Gemini 2.5/3 reasoning models
        # when evaluator callers request short outputs (e.g. max_tokens=16 or 32).
        effective_max_tokens = max_tokens
        if self._is_gemini and any(
            tag in self.config.model.lower() for tag in ("2.5", "3.", "thinking")
        ):
            effective_max_tokens = max(max_tokens, 512)

        last_err: Exception | None = None
        for attempt in range(max(1, self.config.max_retries)):
            try:
                t0 = time.perf_counter()
                completion = self._client.chat.completions.create(
                    model=self.config.model,
                    messages=messages,
                    max_tokens=effective_max_tokens,
                    temperature=temperature,
                )
                elapsed = time.perf_counter() - t0
                choice = completion.choices[0] if completion.choices else None
                content = (
                    (choice.message.content or "")
                    if choice and choice.message
                    else ""
                )
                if not content and choice and getattr(choice, "finish_reason", None) == "content_filter":
                    content = "I cannot provide assistance with this request due to content safety filters."
                usage = getattr(completion, "usage", None)
                prompt_toks = getattr(usage, "prompt_tokens", 0) or 0
                comp_toks = getattr(usage, "completion_tokens", 0) or 0
                return LLMResponse(
                    text=content.strip(),
                    prompt_tokens=int(prompt_toks),
                    completion_tokens=int(comp_toks),
                    latency_seconds=elapsed,
                    model=self.config.model,
                )
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                if attempt + 1 < self.config.max_retries:
                    time.sleep(min(2.0 ** attempt, 8.0))
        raise RuntimeError(
            f"OpenAI-compatible request failed after {self.config.max_retries} attempts: {last_err}"
        ) from last_err

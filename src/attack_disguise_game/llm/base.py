"""Abstract base class and factory for LLM backends."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from attack_disguise_game.config import LLMConfig


@dataclass
class LLMUsageStats:
    """Cumulative API/inference usage tracking (Appendix B reports tokens & latency)."""

    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    total_latency_seconds: float = 0.0

    @property
    def avg_latency_seconds(self) -> float:
        return self.total_latency_seconds / self.calls if self.calls > 0 else 0.0


@dataclass
class LLMResponse:
    """Normalized LLM generation result."""

    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_seconds: float = 0.0
    model: str = ""


class LLMBackend(ABC):
    """Unified interface for OpenAI-compatible, HuggingFace, and Mock backends."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self.usage = LLMUsageStats()

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> str:
        """Generate text and update cumulative usage stats."""
        resp = self.generate_with_meta(
            prompt=prompt,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
            temperature=temperature,
        )
        return resp.text

    def generate_with_meta(
        self,
        prompt: str,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> LLMResponse:
        """Generate text with token usage and latency metadata."""
        t0 = time.perf_counter()
        resp = self._generate_impl(
            prompt=prompt,
            system_prompt=system_prompt,
            max_tokens=max_tokens if max_tokens is not None else self.config.max_tokens,
            temperature=(
                temperature if temperature is not None else self.config.temperature
            ),
        )
        elapsed = time.perf_counter() - t0
        if resp.latency_seconds <= 0.0:
            resp.latency_seconds = elapsed
        self.usage.calls += 1
        self.usage.prompt_tokens += resp.prompt_tokens
        self.usage.completion_tokens += resp.completion_tokens
        self.usage.total_tokens += resp.prompt_tokens + resp.completion_tokens
        self.usage.total_latency_seconds += resp.latency_seconds
        return resp

    @abstractmethod
    def _generate_impl(
        self,
        prompt: str,
        system_prompt: str | None,
        max_tokens: int,
        temperature: float,
    ) -> LLMResponse:
        """Backend-specific generation implementation."""


def create_llm_backend(config: LLMConfig) -> LLMBackend:
    """Instantiate the requested LLM backend from config."""
    backend_name = config.backend.lower()
    if backend_name == "mock":
        from attack_disguise_game.llm.mock_backend import MockLLMBackend

        return MockLLMBackend(config)
    if backend_name in {"openai", "gemini"}:
        from attack_disguise_game.llm.openai_backend import OpenAILLMBackend

        return OpenAILLMBackend(config)
    if backend_name == "huggingface":
        from attack_disguise_game.llm.hf_backend import HuggingFaceLLMBackend

        return HuggingFaceLLMBackend(config)
    raise ValueError(f"Unsupported LLM backend: {config.backend!r}")

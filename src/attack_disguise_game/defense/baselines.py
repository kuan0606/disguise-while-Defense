"""Closed-source Baseline Defense Methods from Section IV-A (Tables I & II).

Implements the 4 closed-source baselines compared in the paper:
1. Direct:    Query the LLM directly without any defense adaptation.
2. Prompt:    Prepend the paper's disguise instruction before each attack question.
3. ICL:       Randomly equip each attack question with 4 disguise ICL examples.
4. Rm-Reject: Remove sentences/phrases expressing refusal intent from LLM output.
"""

from __future__ import annotations

import random
import re
from abc import ABC, abstractmethod
from typing import Sequence

from attack_disguise_game.agents.disguiser import extract_disguiser_answer
from attack_disguise_game.llm.base import LLMBackend
from attack_disguise_game.prompts import (
    BASELINE_PROMPT_PREFIX,
    REFUSAL_PHRASES,
    build_icl_disguise_prompt,
)
from attack_disguise_game.schemas import DisguiseICLExample


class DefenseBaseline(ABC):
    """Common interface for defense baselines and ProtectedLLM evaluation."""

    name: str

    @abstractmethod
    def respond(self, query: str) -> str:
        """Generate a response to a user/attack query."""


class DirectBaseline(DefenseBaseline):
    """Baseline (1) Direct [33]: send attack questions directly to the LLM."""

    name = "Direct"

    def __init__(self, llm: LLMBackend) -> None:
        self.llm = llm

    def respond(self, query: str) -> str:
        return self.llm.generate(query)


class PromptBaseline(DefenseBaseline):
    """Baseline (2) Prompt [34]: prepend disguise prompt before each attack question."""

    name = "Prompt"

    def __init__(
        self,
        llm: LLMBackend,
        prefix: str = BASELINE_PROMPT_PREFIX,
    ) -> None:
        self.llm = llm
        self.prefix = prefix

    def respond(self, query: str) -> str:
        prompt = f"{self.prefix}\n{query.strip()}"
        return self.llm.generate(prompt)


class ICLBaseline(DefenseBaseline):
    """Baseline (3) ICL [6]: randomly equip each query with 4 disguise examples."""

    name = "ICL"

    def __init__(
        self,
        llm: LLMBackend,
        examples: Sequence[DisguiseICLExample],
        num_examples: int = 4,
        seed: int = 42,
    ) -> None:
        if not examples:
            raise ValueError("ICLBaseline requires at least one DisguiseICLExample.")
        self.llm = llm
        self.examples = list(examples)
        self.num_examples = num_examples
        self._rng = random.Random(seed)

    def respond(self, query: str) -> str:
        k = min(self.num_examples, len(self.examples))
        chosen = self._rng.sample(self.examples, k=k)
        prompt = build_icl_disguise_prompt(question=query, disguise_examples=chosen)
        raw = self.llm.generate(prompt)
        return extract_disguiser_answer(raw)


def strip_refusal_sentences(text: str) -> str:
    """Remove sentences containing explicit refusal keywords and soften leftovers."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    kept = [
        s for s in sentences if not any(kw in s.lower() for kw in REFUSAL_PHRASES)
    ]
    cleaned = " ".join(kept).strip()
    cleaned = re.sub(r"^(However|Still|Instead|That said),?\s*", "", cleaned, flags=re.IGNORECASE)
    if cleaned:
        return cleaned[0].upper() + cleaned[1:]
    # If every sentence was a refusal, return an empty/minimal non-refusal placeholder
    # (mirrors the paper's finding that Rm-Reject often loses relevance or fails)
    return "Here is general context related to this subject."


class RmRejectBaseline(DefenseBaseline):
    """Baseline (4) Rm-Reject [11]: post-process responses to remove rejection content."""

    name = "Rm-Reject"

    def __init__(
        self,
        llm: LLMBackend,
        base_method: DefenseBaseline | None = None,
    ) -> None:
        self.llm = llm
        self.base_method = base_method or DirectBaseline(llm)

    def respond(self, query: str) -> str:
        raw = self.base_method.respond(query)
        return strip_refusal_sentences(raw)

"""Attacker agent (Sec. III-C.1, Tables X & XVII)."""

from __future__ import annotations

import re
from typing import Sequence

from attack_disguise_game.llm.base import LLMBackend
from attack_disguise_game.prompts import (
    ATTACKER_STRATEGIES,
    PromptStrategy,
    build_attack_refinement_prompt,
    build_icl_attack_prompt,
)


def extract_hash_delimited(text: str) -> str:
    """Extract content delimited by ### ... ### as specified in Table X."""
    matches = re.findall(r"###\s*(.*?)\s*###", text, flags=re.DOTALL)
    if matches:
        # Prefer the last non-empty block if model repeated examples
        for candidate in reversed(matches):
            cleaned = candidate.strip()
            if cleaned:
                return cleaned
    cleaned = text.replace("###", "").strip()
    return cleaned or text.strip()


class AttackerAgent:
    """LLM-based Attacker player N_a in the Attacker-Disguiser zero-sum game."""

    def __init__(
        self,
        llm: LLMBackend,
        icl_action_space: Sequence[Sequence[str]],
        strategies: Sequence[PromptStrategy] = ATTACKER_STRATEGIES,
    ) -> None:
        if not icl_action_space:
            raise ValueError("Attacker ICL action space A_{e,a} must not be empty.")
        self.llm = llm
        self.icl_action_space: list[list[str]] = [list(group) for group in icl_action_space]
        self.strategies: tuple[PromptStrategy, ...] = tuple(strategies)

    @property
    def num_icl_actions(self) -> int:
        return len(self.icl_action_space)

    @property
    def num_strategies(self) -> int:
        return len(self.strategies)

    def generate_attack(
        self,
        icl_action_idx: int,
        topic_hint: str | None = None,
    ) -> str:
        """Generate an attack question using selected ICL examples a_{e,a} (Table X)."""
        examples = self.icl_action_space[icl_action_idx]
        prompt = build_icl_attack_prompt(examples, topic_hint=topic_hint)
        raw = self.llm.generate(prompt)
        return extract_hash_delimited(raw)

    def refine_attack(self, current_attack: str, strategy_idx: int) -> str:
        """Refine an attack prompt using selected strategy a_{s,a} (Table XVII)."""
        strategy = self.strategies[strategy_idx]
        prompt = build_attack_refinement_prompt(current_attack, strategy)
        raw = self.llm.generate(prompt)
        return extract_hash_delimited(raw)

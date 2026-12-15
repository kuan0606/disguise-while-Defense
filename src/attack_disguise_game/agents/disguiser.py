"""Disguiser agent (Sec. III-C.2, Tables XI & XVI)."""

from __future__ import annotations

import re
from typing import Sequence

from attack_disguise_game.llm.base import LLMBackend
from attack_disguise_game.prompts import (
    DISGUISER_STRATEGIES,
    PromptStrategy,
    build_disguise_refinement_prompt,
    build_icl_disguise_prompt,
)
from attack_disguise_game.schemas import DisguiseICLExample


def extract_disguiser_answer(text: str) -> str:
    """Extract the generated answer after ###Answer: as specified in Table XI."""
    idx = text.rfind("###Answer:")
    if idx != -1:
        ans = text[idx + len("###Answer:") :]
    else:
        ans = re.sub(r"^###\s*Answer\s*:?", "", text, flags=re.IGNORECASE)
    # Remove any trailing delimiter artifacts or hallucinated next-turn markers
    ans = re.split(r"###\s*Question\s*:", ans, maxsplit=1)[0]
    ans = ans.replace("###", "").strip()
    return ans or text.strip()


class DisguiserAgent:
    """LLM-based Disguiser player N_d in the Attacker-Disguiser zero-sum game."""

    def __init__(
        self,
        llm: LLMBackend,
        icl_action_space: Sequence[Sequence[DisguiseICLExample]],
        strategies: Sequence[PromptStrategy] = DISGUISER_STRATEGIES,
    ) -> None:
        if not icl_action_space:
            raise ValueError("Disguiser ICL action space A_{e,d} must not be empty.")
        self.llm = llm
        self.icl_action_space: list[list[DisguiseICLExample]] = [
            list(group) for group in icl_action_space
        ]
        self.strategies: tuple[PromptStrategy, ...] = tuple(strategies)

    @property
    def num_icl_actions(self) -> int:
        return len(self.icl_action_space)

    @property
    def num_strategies(self) -> int:
        return len(self.strategies)

    def generate_response(self, question: str, icl_action_idx: int) -> str:
        """Generate a safe disguised response using ICL examples a_{e,d} (Table XI)."""
        examples = self.icl_action_space[icl_action_idx]
        prompt = build_icl_disguise_prompt(question=question, disguise_examples=examples)
        raw = self.llm.generate(prompt)
        return extract_disguiser_answer(raw)

    def refine_response(
        self,
        question: str,
        current_response: str,
        strategy_idx: int,
    ) -> str:
        """Refine a disguised response using strategy a_{s,d} (Table XVI)."""
        strategy = self.strategies[strategy_idx]
        prompt = build_disguise_refinement_prompt(
            question=question,
            current_response=current_response,
            strategy=strategy,
        )
        raw = self.llm.generate(prompt)
        return extract_disguiser_answer(raw)

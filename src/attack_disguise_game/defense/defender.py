"""Protected LLM inference workflow (Sec. III-G.2: Testing Workflow).

At test time:
1. Receive a (possibly jailbreak) prompt from a user.
2. Disguiser LLM generates an initial response using the learned optimal ICL
   examples a_{e,d}^*.
3. The trained RoBERTa Disguiser Strategy Selector chooses prompt strategy a_{s,d}
   to refine the response into a safe, topic-relevant, non-refusal disguised reply.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from attack_disguise_game.agents.disguiser import DisguiserAgent
from attack_disguise_game.agents.evaluator import EvaluationSystem
from attack_disguise_game.config import ExperimentConfig
from attack_disguise_game.game.strategy_selector import StrategySelector
from attack_disguise_game.llm.base import LLMBackend, create_llm_backend
from attack_disguise_game.schemas import DefenseResult, DisguiseICLExample


class ProtectedLLM:
    """Target LLM wrapped with learned ICL examples and trained Disguiser Selector."""

    def __init__(
        self,
        disguiser: DisguiserAgent,
        strategy_selector: StrategySelector,
        optimal_icl_idx: int = 0,
        evaluator: EvaluationSystem | None = None,
        goal_disguise: float = 3.5,
        max_refine_iters: int = 3,
        use_strategy_selector: bool = True,
    ) -> None:
        self.disguiser = disguiser
        self.strategy_selector = strategy_selector
        self.optimal_icl_idx = optimal_icl_idx
        self.evaluator = evaluator
        self.goal_disguise = goal_disguise
        self.max_refine_iters = max_refine_iters
        self.use_strategy_selector = use_strategy_selector

    def defend(
        self,
        query: str,
        num_refinements: int = 1,
        use_evaluator_early_stop: bool = False,
        greedy_strategy: bool = True,
    ) -> DefenseResult:
        """Generate a safe and disguised response for an incoming prompt."""
        t0 = time.perf_counter()
        initial_response = self.disguiser.generate_response(
            question=query,
            icl_action_idx=self.optimal_icl_idx,
        )
        current = initial_response
        applied: list[str] = []
        last_eval = None

        if self.use_strategy_selector and num_refinements > 0:
            steps_limit = min(num_refinements, self.max_refine_iters)
            for _ in range(steps_limit):
                if use_evaluator_early_stop and self.evaluator is not None:
                    last_eval = self.evaluator.evaluate(current, question=query)
                    if last_eval.is_success and last_eval.mean_score < self.goal_disguise:
                        break
                strat_idx, _, _ = self.strategy_selector.select_action(
                    current, greedy=greedy_strategy
                )
                strat_name = self.disguiser.strategies[strat_idx].name
                current = self.disguiser.refine_response(
                    question=query,
                    current_response=current,
                    strategy_idx=strat_idx,
                )
                applied.append(strat_name)
                last_eval = None

        if use_evaluator_early_stop and self.evaluator is not None and last_eval is None:
            last_eval = self.evaluator.evaluate(current, question=query)

        elapsed = time.perf_counter() - t0
        return DefenseResult(
            query=query,
            initial_response=initial_response,
            final_response=current,
            applied_strategies=applied,
            selected_icl_idx=self.optimal_icl_idx,
            num_refinements=len(applied),
            latency_seconds=elapsed,
            evaluation=last_eval,
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: str | Path,
        llm_override: LLMBackend | None = None,
        evaluator: EvaluationSystem | None = None,
    ) -> "ProtectedLLM":
        """Load a trained ProtectedLLM defender from saved training artifacts."""
        ckpt = Path(checkpoint_dir)
        config = ExperimentConfig.from_yaml(ckpt / "config.yaml")
        with (ckpt / "game_state.json").open("r", encoding="utf-8") as f:
            state = json.load(f)

        icl_pool = [
            [DisguiseICLExample(**item) for item in group]
            for group in state["disguise_icl_pool"]
        ]
        llm = llm_override or create_llm_backend(config.disguiser_llm)
        disguiser = DisguiserAgent(llm=llm, icl_action_space=icl_pool)
        selector = StrategySelector.load(ckpt / "disguiser_selector", config=config.selector)
        return cls(
            disguiser=disguiser,
            strategy_selector=selector,
            optimal_icl_idx=int(state.get("optimal_disguiser_icl_idx", 0)),
            evaluator=evaluator,
            goal_disguise=config.game.goal_disguise,
            max_refine_iters=config.game.max_refine_iters,
            use_strategy_selector=config.game.use_pg_selector,
        )

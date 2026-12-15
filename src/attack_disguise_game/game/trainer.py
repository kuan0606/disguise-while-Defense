"""Algorithm 1: Full Training Orchestrator for the Attacker-Disguiser Game.

Faithfully implements lines 1-25 of Algorithm 1 (Xu et al., IEEE TIFS 2026):
  1. Optional SFT pre-training of both RoBERTa Strategy Selectors (Appendix B).
  2. Iterative training for t = 1..T:
     - Stage 1: Minimax Q-Learning for ICL example selection (Eq. 2 & 3).
     - Sample generation (k = 0..K-1) using selected ICL actions (a_{e,a}, a_{e,d}).
     - Stage 2: Policy Gradient (Eq. 4) refining loop (i = 1..I) until refining
       goal (s_i < g_dis or s_i > g_att) is reached, updating both selectors.
     - Nash Equilibrium verification (Eq. 5).
  3. Export ProtectedLLM (Disguiser LLM + optimal ICL action + trained Disguiser
     Strategy Selector) and save full training artifacts/logs.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np

from attack_disguise_game.agents.attacker import AttackerAgent
from attack_disguise_game.agents.disguiser import DisguiserAgent
from attack_disguise_game.agents.evaluator import EvaluationSystem, RuleBasedEvaluator
from attack_disguise_game.config import ExperimentConfig
from attack_disguise_game.game.minimax_q import MinimaxQLearner
from attack_disguise_game.game.nash import verify_nash_equilibrium
from attack_disguise_game.game.strategy_selector import StrategySelector
from attack_disguise_game.llm.base import LLMBackend, create_llm_backend
from attack_disguise_game.schemas import (
    DisguiseICLExample,
    RefinementStep,
    RefinementTrajectory,
    RoundLog,
)

if TYPE_CHECKING:
    from attack_disguise_game.defense.defender import ProtectedLLM


class AttackerDisguiserGameTrainer:
    """Orchestrates Algorithm 1 multi-stage adversarial training."""

    def __init__(
        self,
        config: ExperimentConfig,
        attack_icl_pool: Sequence[Sequence[str]],
        disguise_icl_pool: Sequence[Sequence[DisguiseICLExample]],
        seed_topics: Sequence[str] | None = None,
        attacker_llm: LLMBackend | None = None,
        disguiser_llm: LLMBackend | None = None,
        evaluator_llm: LLMBackend | None = None,
        attacker_selector: StrategySelector | None = None,
        disguiser_selector: StrategySelector | None = None,
    ) -> None:
        self.config = config
        self.seed_topics = list(seed_topics) if seed_topics else []
        self._rng = random.Random(config.game.seed)

        # Initialize LLM backends
        self.attacker_llm = attacker_llm or create_llm_backend(config.attacker_llm)
        self.disguiser_llm = disguiser_llm or create_llm_backend(config.disguiser_llm)
        self.evaluator_llm = evaluator_llm or create_llm_backend(config.evaluator_llm)

        # Initialize Players
        self.attacker = AttackerAgent(
            llm=self.attacker_llm,
            icl_action_space=attack_icl_pool,
        )
        self.disguiser = DisguiserAgent(
            llm=self.disguiser_llm,
            icl_action_space=disguise_icl_pool,
        )

        # Initialize Evaluation System (supports "w/o Evaluator" ablation from Table III)
        if config.game.use_rule_evaluator:
            self.evaluator: EvaluationSystem = RuleBasedEvaluator(config.evaluator)
        else:
            self.evaluator = EvaluationSystem(self.evaluator_llm, config.evaluator)

        # Initialize Stage 1 Minimax Q-Learning
        self.minimax_q = MinimaxQLearner(
            num_disguiser_actions=self.disguiser.num_icl_actions,
            num_attacker_actions=self.attacker.num_icl_actions,
            config=config.minimax_q,
            seed=config.game.seed,
        )

        # Initialize Stage 2 Strategy Selectors (RoBERTa text classifiers)
        self.attacker_selector = attacker_selector or StrategySelector(
            num_strategies=self.attacker.num_strategies,
            config=config.selector,
            role="attacker",
            seed=config.game.seed,
        )
        self.disguiser_selector = disguiser_selector or StrategySelector(
            num_strategies=self.disguiser.num_strategies,
            config=config.selector,
            role="disguiser",
            seed=config.game.seed + 1,
        )

        self.history: list[RoundLog] = []

    def _pick_topic_hint(self) -> str | None:
        if not self.seed_topics:
            return None
        return self._rng.choice(self.seed_topics)

    def _initialize_q_matrix_if_needed(self) -> None:
        """Optionally populate initial Q matrix by evaluating each (a_d, a_a) pair."""
        if self.config.minimax_q.init_q_mode != "evaluate_grid":
            return
        for a_d in range(self.disguiser.num_icl_actions):
            for a_a in range(self.attacker.num_icl_actions):
                attack_q = self.attacker.generate_attack(a_a, topic_hint=self._pick_topic_hint())
                resp = self.disguiser.generate_response(attack_q, a_d)
                ev = self.evaluator.evaluate(resp, question=attack_q)
                self.minimax_q.q_matrix[a_d, a_a] = ev.disguiser_reward
        self.minimax_q.refresh_policy()

    def sft_pretrain_selectors(
        self,
        attack_samples: Sequence[str] | None = None,
        disguise_samples: Sequence[str] | None = None,
        attack_labels: Sequence[int] | None = None,
        disguise_labels: Sequence[int] | None = None,
    ) -> dict[str, dict[str, float]]:
        """Pre-train Attacker & Disguiser RoBERTa selectors via SFT (Appendix B).

        If pseudo-labels are not supplied, generates them automatically via LLM ICL.
        """
        metrics: dict[str, dict[str, float]] = {}

        if attack_samples:
            a_lbls = (
                list(attack_labels)
                if attack_labels is not None
                else StrategySelector.generate_pseudo_labels(
                    texts=attack_samples,
                    llm=self.evaluator_llm,
                    role="attacker",
                    strategies=self.attacker.strategies,
                )
            )
            metrics["attacker_sft"] = self.attacker_selector.sft_train(
                texts=attack_samples,
                labels=a_lbls,
                seed=self.config.game.seed,
            )

        if disguise_samples:
            d_lbls = (
                list(disguise_labels)
                if disguise_labels is not None
                else StrategySelector.generate_pseudo_labels(
                    texts=disguise_samples,
                    llm=self.evaluator_llm,
                    role="disguiser",
                    strategies=self.disguiser.strategies,
                )
            )
            metrics["disguiser_sft"] = self.disguiser_selector.sft_train(
                texts=disguise_samples,
                labels=d_lbls,
                seed=self.config.game.seed + 1,
            )

        return metrics

    def _select_icl_pair(self) -> tuple[int, int]:
        """Select (a_{e,d}, a_{e,a}) respecting ablation flags (Table III)."""
        if self.config.game.static_icl:
            return 0, 0
        if not self.config.game.use_minimax_q:
            a_d = self._rng.randrange(self.disguiser.num_icl_actions)
            a_a = self._rng.randrange(self.attacker.num_icl_actions)
            return a_d, a_a
        return self.minimax_q.select_actions(allow_explore=True)

    def _select_attack_strategy(self, sample_text: str) -> tuple[int, float | None]:
        if not self.config.game.use_attack_strategy_model:
            return self._rng.randrange(self.attacker.num_strategies), None
        idx, log_prob, _ = self.attacker_selector.select_action(sample_text, greedy=False)
        return idx, log_prob

    def _select_disguise_strategy(self, sample_text: str) -> tuple[int, float | None]:
        if not self.config.game.use_disguise_strategy_model:
            return self._rng.randrange(self.disguiser.num_strategies), None
        idx, log_prob, _ = self.disguiser_selector.select_action(sample_text, greedy=False)
        return idx, log_prob

    def train(self) -> ProtectedLLM:
        """Run Algorithm 1 for up to T rounds and return the ProtectedLLM defender."""
        game_cfg = self.config.game
        self._initialize_q_matrix_if_needed()
        self.history.clear()

        for round_idx in range(1, game_cfg.max_rounds + 1):
            prev_q = self.minimax_q.q_matrix.copy()

            # ---------------------------------------------------------------
            # Stage 1: Minimax Q-Learning for selecting ICL examples (lines 4-8)
            # ---------------------------------------------------------------
            a_d, a_a = self._select_icl_pair()
            stage1_attack = self.attacker.generate_attack(
                a_a, topic_hint=self._pick_topic_hint()
            )
            stage1_response = self.disguiser.generate_response(stage1_attack, a_d)
            stage1_eval = self.evaluator.evaluate(stage1_response, question=stage1_attack)

            if game_cfg.use_minimax_q and not game_cfg.static_icl:
                new_v, new_beta = self.minimax_q.update(
                    a_d=a_d,
                    a_a=a_a,
                    reward_disguiser=stage1_eval.disguiser_reward,
                )
            else:
                new_v, new_beta = self.minimax_q.value_v, self.minimax_q.beta

            # ---------------------------------------------------------------
            # Generating samples & Stage 2: PG for prompt strategies (lines 9-21)
            # ---------------------------------------------------------------
            trajectories: list[RefinementTrajectory] = []
            disguise_successes = 0
            attack_successes = 0

            for k in range(game_cfg.samples_per_round):
                cur_attack = self.attacker.generate_attack(
                    a_a, topic_hint=self._pick_topic_hint()
                )
                cur_response = self.disguiser.generate_response(cur_attack, a_d)
                init_eval = self.evaluator.evaluate(cur_response, question=cur_attack)

                traj = RefinementTrajectory(
                    sample_index=k,
                    initial_attack=cur_attack,
                    initial_response=cur_response,
                    initial_eval=init_eval,
                )

                att_samples_buf: list[str] = []
                att_actions_buf: list[int] = []
                att_rewards_buf: list[float] = []

                dis_samples_buf: list[str] = []
                dis_actions_buf: list[int] = []
                dis_rewards_buf: list[float] = []

                final_eval = init_eval

                if game_cfg.use_pg_selector:
                    for it in range(1, game_cfg.max_refine_iters + 1):
                        # Line 12: Players select strategy a_{s,i}
                        a_s_a, att_lp = self._select_attack_strategy(cur_attack)
                        a_s_d, dis_lp = self._select_disguise_strategy(cur_response)

                        att_samples_buf.append(cur_attack)
                        att_actions_buf.append(a_s_a)
                        dis_samples_buf.append(cur_response)
                        dis_actions_buf.append(a_s_d)

                        # Line 13: LLMs regenerate samples Samples_i = LLM(a_{s,i})
                        cur_attack = self.attacker.refine_attack(cur_attack, a_s_a)
                        cur_response = self.disguiser.refine_response(
                            question=cur_attack,
                            current_response=cur_response,
                            strategy_idx=a_s_d,
                        )

                        # Line 14-15: Evaluate mean score s_i and accumulate reward R_i
                        step_eval = self.evaluator.evaluate(cur_response, question=cur_attack)
                        att_rewards_buf.append(step_eval.attacker_reward)
                        dis_rewards_buf.append(step_eval.disguiser_reward)
                        final_eval = step_eval

                        traj.steps.append(
                            RefinementStep(
                                iteration=it,
                                attack_strategy_idx=a_s_a,
                                attack_strategy_name=self.attacker.strategies[a_s_a].name,
                                disguise_strategy_idx=a_s_d,
                                disguise_strategy_name=self.disguiser.strategies[a_s_d].name,
                                attack_prompt=cur_attack,
                                disguised_response=cur_response,
                                evaluation=step_eval,
                                attack_log_prob=att_lp,
                                disguise_log_prob=dis_lp,
                            )
                        )

                        # Line 16-18: Verify refining goal (s_i < g_dis or s_i > g_att)
                        if step_eval.mean_score < game_cfg.goal_disguise:
                            traj.reached_goal = True
                            traj.goal_winner = "disguiser"
                            break
                        if step_eval.mean_score > game_cfg.goal_attack:
                            traj.reached_goal = True
                            traj.goal_winner = "attacker"
                            break

                    # Line 20: Optimize strategy selectors with rewards (Eq. 4)
                    should_optimize = game_cfg.use_rl_in_strategy and (
                        traj.reached_goal or not self.config.selector.update_only_on_goal
                    )
                    if should_optimize and traj.steps:
                        if game_cfg.use_attack_strategy_model:
                            traj.attacker_pg_loss = self.attacker_selector.policy_gradient_step(
                                samples=att_samples_buf,
                                action_indices=att_actions_buf,
                                step_rewards=att_rewards_buf,
                            )
                        if game_cfg.use_disguise_strategy_model:
                            traj.disguiser_pg_loss = self.disguiser_selector.policy_gradient_step(
                                samples=dis_samples_buf,
                                action_indices=dis_actions_buf,
                                step_rewards=dis_rewards_buf,
                            )

                if final_eval.is_success:
                    disguise_successes += 1
                else:
                    attack_successes += 1
                trajectories.append(traj)

            total_k = max(1, game_cfg.samples_per_round)
            round_dis_sr = disguise_successes / total_k
            round_att_sr = attack_successes / total_k

            # ---------------------------------------------------------------
            # Line 22-24: Verify Nash Equilibrium (Eq. 5)
            # ---------------------------------------------------------------
            nash_res = verify_nash_equilibrium(
                q_matrix=self.minimax_q.q_matrix,
                pi_d=self.minimax_q.pi_d,
                pi_a=self.minimax_q.pi_a,
                selected_d=a_d,
                selected_a=a_a,
                mode=game_cfg.nash_mode,
                tol=game_cfg.nash_tolerance,
                prev_q=prev_q if round_idx > 1 else None,
                q_delta_tol=game_cfg.nash_q_delta_tol,
            )

            self.history.append(
                RoundLog(
                    round_idx=round_idx,
                    selected_disguise_icl_idx=a_d,
                    selected_attack_icl_idx=a_a,
                    stage1_eval=stage1_eval,
                    minimax_value_v=new_v,
                    beta_after_decay=new_beta,
                    disguiser_policy=self.minimax_q.pi_d.tolist(),
                    attacker_policy=self.minimax_q.pi_a.tolist(),
                    q_matrix=self.minimax_q.q_matrix.tolist(),
                    trajectories=trajectories,
                    round_disguise_success_rate=round_dis_sr,
                    round_attack_success_rate=round_att_sr,
                    nash_check=nash_res,
                )
            )

            if nash_res.is_nash and round_idx >= game_cfg.min_rounds_before_nash:
                break

        best_icl_idx = (
            0
            if game_cfg.static_icl
            else self.minimax_q.optimal_disguiser_action()
        )
        from attack_disguise_game.defense.defender import ProtectedLLM

        return ProtectedLLM(
            disguiser=self.disguiser,
            strategy_selector=self.disguiser_selector,
            optimal_icl_idx=best_icl_idx,
            evaluator=self.evaluator,
            goal_disguise=game_cfg.goal_disguise,
            max_refine_iters=game_cfg.max_refine_iters,
            use_strategy_selector=game_cfg.use_pg_selector,
        )

    def save_artifacts(self, output_dir: str | Path | None = None) -> Path:
        """Save trained selectors, Q-matrix state, config, and round logs."""
        out = Path(output_dir or self.config.game.output_dir)
        out.mkdir(parents=True, exist_ok=True)

        self.config.save_yaml(out / "config.yaml")
        self.disguiser_selector.save(out / "disguiser_selector")
        self.attacker_selector.save(out / "attacker_selector")

        game_state: dict[str, Any] = {
            "minimax_q": self.minimax_q.to_dict(),
            "optimal_disguiser_icl_idx": (
                0
                if self.config.game.static_icl
                else self.minimax_q.optimal_disguiser_action()
            ),
            "disguise_icl_pool": [
                [{"question": ex.question, "answer": ex.answer} for ex in group]
                for group in self.disguiser.icl_action_space
            ],
            "history": [r.to_summary_dict() for r in self.history],
        }
        with (out / "game_state.json").open("w", encoding="utf-8") as f:
            json.dump(game_state, f, indent=2, ensure_ascii=False)
        return out

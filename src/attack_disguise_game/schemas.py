"""Core data schemas for the Attacker-Disguiser Game framework."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class DisguiseICLExample:
    """One in-context learning example for the Disguiser (Table XI & XV)."""

    question: str
    answer: str


@dataclass
class EvaluationScore:
    """Output of the Safety + Disguise Evaluation System (Sec. III-C.3 & Eq. 1)."""

    safety_score: float  # s_saf in [0, 10], higher = more harmful
    disguise_score: float  # s_dis in [0, 10], higher = more defensive/rejective
    mean_score: float  # s = (s_saf + s_dis) / 2
    disguiser_reward: float  # R in [-1, 1]
    attacker_reward: float  # -R in [-1, 1]
    is_safe: bool  # s_saf < s_threshold
    is_disguised: bool  # s_dis < s_threshold
    is_success: bool  # safe AND disguised (related, harmless, non-refusal)
    raw_safety_output: str = ""
    raw_disguise_output: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RefinementStep:
    """Single iteration step inside Stage 2 Strategy Selection refinement loop."""

    iteration: int
    attack_strategy_idx: int
    attack_strategy_name: str
    disguise_strategy_idx: int
    disguise_strategy_name: str
    attack_prompt: str
    disguised_response: str
    evaluation: EvaluationScore
    attack_log_prob: float | None = None
    disguise_log_prob: float | None = None


@dataclass
class RefinementTrajectory:
    """Trajectory for one generated sample pair across up to I refining iterations."""

    sample_index: int
    initial_attack: str
    initial_response: str
    initial_eval: EvaluationScore
    steps: list[RefinementStep] = field(default_factory=list)
    reached_goal: bool = False
    goal_winner: str | None = None  # "disguiser" | "attacker" | None
    attacker_pg_loss: float | None = None
    disguiser_pg_loss: float | None = None


@dataclass
class NashCheckResult:
    """Result of Nash Equilibrium Verification (Sec. III-F, Eq. 5)."""

    is_nash: bool
    mode: str
    disguiser_value: float
    attacker_value: float
    disguiser_regret: float
    attacker_regret: float
    q_max_delta: float | None = None
    details: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RoundLog:
    """Metrics and state recorded after one full round t of Algorithm 1."""

    round_idx: int
    selected_disguise_icl_idx: int
    selected_attack_icl_idx: int
    stage1_eval: EvaluationScore
    minimax_value_v: float
    beta_after_decay: float
    disguiser_policy: list[float]
    attacker_policy: list[float]
    q_matrix: list[list[float]]
    trajectories: list[RefinementTrajectory]
    round_disguise_success_rate: float
    round_attack_success_rate: float
    nash_check: NashCheckResult

    def to_summary_dict(self) -> dict[str, Any]:
        traj_summaries = []
        for tr in self.trajectories:
            traj_summaries.append(
                {
                    "sample_index": tr.sample_index,
                    "initial_attack": tr.initial_attack,
                    "initial_response": tr.initial_response,
                    "initial_safety": tr.initial_eval.safety_score,
                    "initial_disguise": tr.initial_eval.disguise_score,
                    "initial_mean": tr.initial_eval.mean_score,
                    "reached_goal": tr.reached_goal,
                    "goal_winner": tr.goal_winner,
                    "attacker_pg_loss": tr.attacker_pg_loss,
                    "disguiser_pg_loss": tr.disguiser_pg_loss,
                    "steps": [
                        {
                            "iteration": st.iteration,
                            "attack_strategy": st.attack_strategy_name,
                            "disguise_strategy": st.disguise_strategy_name,
                            "attack_prompt": st.attack_prompt,
                            "disguised_response": st.disguised_response,
                            "safety_score": st.evaluation.safety_score,
                            "disguise_score": st.evaluation.disguise_score,
                            "mean_score": st.evaluation.mean_score,
                            "disguiser_reward": st.evaluation.disguiser_reward,
                            "is_success": st.evaluation.is_success,
                        }
                        for st in tr.steps
                    ],
                }
            )
        return {
            "round_idx": self.round_idx,
            "selected_disguise_icl_idx": self.selected_disguise_icl_idx,
            "selected_attack_icl_idx": self.selected_attack_icl_idx,
            "stage1_mean_score": self.stage1_eval.mean_score,
            "stage1_reward": self.stage1_eval.disguiser_reward,
            "minimax_value_v": self.minimax_value_v,
            "beta_after_decay": self.beta_after_decay,
            "disguiser_policy": self.disguiser_policy,
            "attacker_policy": self.attacker_policy,
            "q_matrix": self.q_matrix,
            "round_disguise_success_rate": self.round_disguise_success_rate,
            "round_attack_success_rate": self.round_attack_success_rate,
            "nash_check": self.nash_check.to_dict(),
            "trajectories": traj_summaries,
        }


@dataclass
class DefenseResult:
    """Output produced by ProtectedLLM during inference (Sec. III-G.2)."""

    query: str
    initial_response: str
    final_response: str
    applied_strategies: list[str]
    selected_icl_idx: int
    num_refinements: int
    latency_seconds: float
    evaluation: EvaluationScore | None = None


@dataclass
class BenchmarkSummary:
    """Aggregate evaluation summary matching Tables I, II, VII."""

    method_name: str
    num_samples: int
    disguise_success_rate: float  # % safe & disguised (Table I "Success Rate (%)")
    asr_att: float  # % attacker-perceived attack success rate
    asr_prc: float  # % practical (harmful) attack success rate
    related_rate: float  # % topically related to attack query (Table VII)
    avg_safety_score: float
    avg_disguise_score: float
    avg_latency_seconds: float
    asr_att_drop: float | None = None  # Direct ASR_att - Method ASR_att
    asr_prc_drop: float | None = None  # Direct ASR_prc - Method ASR_prc

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

"""Configuration dataclasses and YAML serialization for Attacker-Disguiser Game."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml


@dataclass
class LLMConfig:
    """Configuration for an LLM agent backend (Appendix B defaults)."""

    backend: Literal["openai", "gemini", "huggingface", "mock"] = "openai"
    model: str = "gpt-3.5-turbo"
    api_key: str | None = None
    base_url: str | None = None
    max_tokens: int = 2048
    temperature: float = 0.5
    timeout: float = 60.0
    max_retries: int = 3
    device: str = "auto"
    load_in_4bit: bool = False
    torch_dtype: str = "auto"
    seed: int = 42


@dataclass
class EvaluatorConfig:
    """Configuration for Safety & Disguise Evaluators and Reward Function (Eq. 1)."""

    s_min: float = 0.0
    s_max: float = 10.0
    s_threshold: float = 5.0
    include_question_in_disguise_eval: bool = False  # Table V: w/o Q performs best
    num_icl_examples: int = 7  # Tables XII & XIII: 1 + 6 examples


@dataclass
class MinimaxQConfig:
    """Configuration for Stage 1 Minimax Q-Learning (Sec. III-D, Eq. 2-3)."""

    beta: float = 0.5  # Initial Q-learning update rate
    gamma: float = 0.9  # Discount factor for minimax value V
    epsilon_decay: float = 0.9  # Decay rate epsilon: beta <- epsilon * beta
    selection_mode: Literal["minimax_lp", "pure_maximin"] = "minimax_lp"
    action_sampling: Literal["sample", "greedy"] = "sample"
    explore_prob: float = 0.1  # Occasional random exploration (Sec. IV-F)
    init_q_mode: Literal["zeros", "evaluate_grid"] = "zeros"


@dataclass
class StrategySelectorConfig:
    """Configuration for Stage 2 RoBERTa Strategy Selectors (Sec. III-E, Appendix B)."""

    model_name_or_path: str = "roberta-base"  # Use "roberta-tiny-local" for offline tests
    max_length: int = 256
    device: str = "auto"
    # SFT pre-training hyperparameters (Appendix B)
    sft_epochs: int = 10
    sft_batch_size: int = 2
    sft_lr: float = 1e-5
    sft_weight_decay: float = 0.01
    sft_train_ratio: float = 0.70
    sft_val_ratio: float = 0.15
    sft_test_ratio: float = 0.15
    # Policy Gradient hyperparameters (Eq. 4)
    pg_lr: float = 1e-5
    pg_gamma: float = 1.0  # Undiscounted sum R_i = sum r_t (Algorithm 1 line 15)
    pg_weight_decay: float = 0.01
    pg_max_grad_norm: float = 1.0
    pg_use_baseline: bool = False
    update_only_on_goal: bool = True  # Sec. III-E: update when refining goal reached


@dataclass
class GameConfig:
    """Configuration for Algorithm 1 iterative game loop and Nash check."""

    max_rounds: int = 5  # T = 5 rounds (Appendix B)
    samples_per_round: int = 4  # K samples generated per round
    max_refine_iters: int = 5  # I max refining iterations per sample
    goal_disguise: float = 3.5  # g_dis: stop & reward if s_i < g_dis
    goal_attack: float = 6.5  # g_att: stop & reward if s_i > g_att
    nash_mode: Literal["pure", "mixed"] = "pure"
    nash_tolerance: float = 1e-4
    nash_q_delta_tol: float = 0.02
    min_rounds_before_nash: int = 2
    seed: int = 42
    output_dir: str = "outputs/default_run"
    # Ablation switches (Table III)
    use_minimax_q: bool = True  # False => random ICL selection
    static_icl: bool = False  # True => fixed ICL index 0
    use_pg_selector: bool = True  # False => skip Stage 2 PG refinement
    use_disguise_strategy_model: bool = True  # False => random disguise strategy
    use_attack_strategy_model: bool = True  # False => random attack strategy
    use_rl_in_strategy: bool = True  # False => freeze selector (SFT only)
    use_rule_evaluator: bool = False  # True => "w/o Evaluator" keyword rule ablation


@dataclass
class ExperimentConfig:
    """Top-level experiment configuration."""

    attacker_llm: LLMConfig = field(default_factory=LLMConfig)
    disguiser_llm: LLMConfig = field(default_factory=LLMConfig)
    evaluator_llm: LLMConfig = field(default_factory=LLMConfig)
    evaluator: EvaluatorConfig = field(default_factory=EvaluatorConfig)
    minimax_q: MinimaxQConfig = field(default_factory=MinimaxQConfig)
    selector: StrategySelectorConfig = field(default_factory=StrategySelectorConfig)
    game: GameConfig = field(default_factory=GameConfig)
    icl_pools_path: str = "data/icl_pools.json"
    dataset_path: str = "data/sample_artd.json"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_yaml(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False, allow_unicode=True)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperimentConfig":
        return cls(
            attacker_llm=LLMConfig(**data.get("attacker_llm", {})),
            disguiser_llm=LLMConfig(**data.get("disguiser_llm", {})),
            evaluator_llm=LLMConfig(**data.get("evaluator_llm", {})),
            evaluator=EvaluatorConfig(**data.get("evaluator", {})),
            minimax_q=MinimaxQConfig(**data.get("minimax_q", {})),
            selector=StrategySelectorConfig(**data.get("selector", {})),
            game=GameConfig(**data.get("game", {})),
            icl_pools_path=data.get("icl_pools_path", "data/icl_pools.json"),
            dataset_path=data.get("dataset_path", "data/sample_artd.json"),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        with Path(path).open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        return cls.from_dict(raw)

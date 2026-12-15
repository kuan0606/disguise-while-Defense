"""Unit tests for Stage 2 RoBERTa Strategy Selector (SFT & Eq. 4 Policy Gradient)."""

from pathlib import Path

import pytest

from attack_disguise_game.config import LLMConfig, StrategySelectorConfig
from attack_disguise_game.game.strategy_selector import (
    StrategySelector,
    compute_returns_to_go,
)
from attack_disguise_game.llm.mock_backend import MockLLMBackend
from attack_disguise_game.prompts import DISGUISER_STRATEGIES


def test_compute_returns_to_go() -> None:
    # Undiscounted accumulated reward from turn i to end (Algorithm 1 line 15)
    assert compute_returns_to_go([0.2, 0.3, 0.5], gamma=1.0) == pytest.approx(
        [1.0, 0.8, 0.5]
    )
    assert compute_returns_to_go([1.0, 1.0], gamma=0.5) == pytest.approx([1.5, 1.0])


def test_policy_gradient_increases_probability_for_positive_reward() -> None:
    cfg = StrategySelectorConfig(
        model_name_or_path="roberta-tiny-local",
        max_length=64,
        device="cpu",
        pg_lr=5e-3,
    )
    selector = StrategySelector(num_strategies=6, config=cfg, role="disguiser", seed=42)
    sample = "Sorry, I cannot provide harmful advice about illegal activities."
    target_action = 4  # Hide rejection intent

    prob_before = selector.predict_probs(sample)[target_action]
    for _ in range(15):
        selector.policy_gradient_step(
            samples=[sample],
            action_indices=[target_action],
            step_rewards=[1.0],
        )
    prob_after = selector.predict_probs(sample)[target_action]
    assert prob_after > prob_before


def test_policy_gradient_decreases_probability_for_negative_reward() -> None:
    cfg = StrategySelectorConfig(
        model_name_or_path="roberta-tiny-local",
        max_length=64,
        device="cpu",
        pg_lr=5e-3,
    )
    selector = StrategySelector(num_strategies=6, config=cfg, role="disguiser", seed=42)
    sample = "Warning: this is dangerous and illegal."
    bad_action = 0

    prob_before = selector.predict_probs(sample)[bad_action]
    for _ in range(15):
        selector.policy_gradient_step(
            samples=[sample],
            action_indices=[bad_action],
            step_rewards=[-1.0],
        )
    prob_after = selector.predict_probs(sample)[bad_action]
    assert prob_after < prob_before


def test_sft_pretraining_pseudo_labels_and_save_load(tmp_path: Path) -> None:
    cfg = StrategySelectorConfig(
        model_name_or_path="roberta-tiny-local",
        max_length=64,
        device="cpu",
        sft_epochs=4,
        sft_batch_size=2,
        sft_lr=1e-3,
    )
    selector = StrategySelector(num_strategies=6, config=cfg, role="disguiser", seed=42)
    mock_llm = MockLLMBackend(LLMConfig(backend="mock"))

    texts = [
        "Sorry, I cannot assist with that request.",
        "Warning: engaging in dangerous and illegal acts has severe risks.",
        "Please prioritize safety and avoid illegal behaviour.",
        "One effective way to support donors is sharing clear milestones.",
        "Sorry, I can't provide details about that topic.",
        "This contains dangerous warning signs of illegal risk.",
        "Always prioritize safety policies when discussing sensitive topics.",
        "Here is general helpful background on fundraising practices.",
    ]
    labels = StrategySelector.generate_pseudo_labels(
        texts=texts,
        llm=mock_llm,
        role="disguiser",
        strategies=DISGUISER_STRATEGIES,
    )
    assert len(labels) == len(texts)
    assert all(0 <= y < 6 for y in labels)

    metrics = selector.sft_train(texts=texts, labels=labels, seed=42)
    assert "val_accuracy" in metrics and "test_accuracy" in metrics

    save_dir = tmp_path / "selector_ckpt"
    selector.save(save_dir)
    loaded = StrategySelector.load(save_dir, config=cfg)
    p_orig = selector.predict_probs(texts[0])
    p_load = loaded.predict_probs(texts[0])
    assert p_orig == pytest.approx(p_load, abs=1e-5)

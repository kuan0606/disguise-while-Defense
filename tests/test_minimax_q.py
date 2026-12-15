"""Unit tests for Stage 1 Minimax Q-Learning (Eq. 2 & Eq. 3)."""

import numpy as np
import pytest

from attack_disguise_game.config import MinimaxQConfig
from attack_disguise_game.game.minimax_q import (
    MinimaxQLearner,
    solve_minimax_lp,
    solve_pure_maximin,
)


def test_solve_minimax_lp_matching_pennies() -> None:
    # Classic zero-sum matching pennies: unique mixed Nash (0.5, 0.5), value = 0
    q = np.array([[1.0, -1.0], [-1.0, 1.0]])
    v, pi_d, pi_a = solve_minimax_lp(q)
    assert v == pytest.approx(0.0, abs=1e-6)
    assert np.allclose(pi_d, [0.5, 0.5], atol=1e-5)
    assert np.allclose(pi_a, [0.5, 0.5], atol=1e-5)


def test_solve_minimax_lp_pure_saddle_point() -> None:
    # Pure saddle point at (row=0, col=1) with value 0.4
    q = np.array(
        [
            [0.8, 0.4, 0.9],
            [0.1, 0.2, 0.5],
            [-0.3, 0.0, 0.7],
        ]
    )
    v, pi_d, pi_a = solve_minimax_lp(q)
    assert v == pytest.approx(0.4, abs=1e-6)
    assert np.argmax(pi_d) == 0
    assert np.argmax(pi_a) == 1

    v_pure, pi_d_pure, pi_a_pure = solve_pure_maximin(q)
    assert v_pure == pytest.approx(0.4, abs=1e-6)
    assert np.argmax(pi_d_pure) == 0
    assert np.argmax(pi_a_pure) == 1


def test_solve_minimax_lp_asymmetric_game() -> None:
    # Asymmetric 2x2 zero-sum game: [[3, 0], [1, 2]]
    # Row player: 3p + 1(1-p) = 0p + 2(1-p) => 2p + 1 = 2 - 2p => p = 0.25, V = 1.5
    q = np.array([[3.0, 0.0], [1.0, 2.0]])
    v, pi_d, pi_a = solve_minimax_lp(q)
    assert v == pytest.approx(1.5, abs=1e-6)
    assert np.allclose(pi_d, [0.25, 0.75], atol=1e-5)
    assert np.allclose(pi_a, [0.5, 0.5], atol=1e-5)


def test_minimax_q_update_eq3_and_beta_decay() -> None:
    cfg = MinimaxQConfig(
        beta=0.5,
        gamma=0.9,
        epsilon_decay=0.8,
        explore_prob=0.0,
    )
    init_q = np.array([[0.2, -0.1], [0.0, 0.3]])
    learner = MinimaxQLearner(2, 2, config=cfg, initial_q=init_q, seed=7)
    old_v = learner.value_v
    old_q01 = float(learner.q_matrix[0, 1])

    new_v, new_beta = learner.update(a_d=0, a_a=1, reward_disguiser=0.8)
    expected_q01 = (1.0 - 0.5) * old_q01 + 0.5 * (0.8 + 0.9 * old_v)

    assert learner.q_matrix[0, 1] == pytest.approx(expected_q01, abs=1e-6)
    assert new_beta == pytest.approx(0.5 * 0.8, abs=1e-6)
    assert isinstance(new_v, float)

    # Serialization round-trip
    restored = MinimaxQLearner.from_dict(learner.to_dict(), config=cfg)
    assert np.allclose(restored.q_matrix, learner.q_matrix)
    assert restored.beta == pytest.approx(learner.beta)

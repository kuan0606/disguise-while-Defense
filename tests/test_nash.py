"""Unit tests for Nash Equilibrium Verification (Sec. III-F, Eq. 5)."""

import numpy as np

from attack_disguise_game.game.minimax_q import solve_minimax_lp
from attack_disguise_game.game.nash import verify_nash_equilibrium


def test_pure_nash_equilibrium_detected_at_saddle_point() -> None:
    # Saddle point at (0, 1) with Q[0,1] = 0.4
    q = np.array(
        [
            [0.8, 0.4, 0.9],
            [0.1, 0.2, 0.5],
        ]
    )
    _, pi_d, pi_a = solve_minimax_lp(q)
    res = verify_nash_equilibrium(
        q_matrix=q,
        pi_d=pi_d,
        pi_a=pi_a,
        selected_d=0,
        selected_a=1,
        mode="pure",
    )
    assert res.is_nash
    assert res.disguiser_regret == 0.0
    assert res.attacker_regret == 0.0


def test_pure_nash_rejected_when_unilateral_deviation_exists() -> None:
    # Matching pennies has NO pure Nash equilibrium
    q = np.array([[1.0, -1.0], [-1.0, 1.0]])
    _, pi_d, pi_a = solve_minimax_lp(q)
    for d in (0, 1):
        for a in (0, 1):
            res = verify_nash_equilibrium(
                q_matrix=q,
                pi_d=pi_d,
                pi_a=pi_a,
                selected_d=d,
                selected_a=a,
                mode="pure",
            )
            assert not res.is_nash
            assert max(res.disguiser_regret, res.attacker_regret) > 0.0


def test_mixed_nash_requires_q_convergence_when_prev_q_given() -> None:
    q = np.array([[1.0, -1.0], [-1.0, 1.0]])
    _, pi_d, pi_a = solve_minimax_lp(q)

    # Large Q change -> not yet converged
    prev_q_far = q - 0.5
    res_not_stable = verify_nash_equilibrium(
        q_matrix=q,
        pi_d=pi_d,
        pi_a=pi_a,
        selected_d=0,
        selected_a=0,
        mode="mixed",
        prev_q=prev_q_far,
        q_delta_tol=0.05,
    )
    assert not res_not_stable.is_nash

    # Small Q change -> mixed Nash converged
    prev_q_near = q - 0.005
    res_stable = verify_nash_equilibrium(
        q_matrix=q,
        pi_d=pi_d,
        pi_a=pi_a,
        selected_d=0,
        selected_a=0,
        mode="mixed",
        prev_q=prev_q_near,
        q_delta_tol=0.05,
    )
    assert res_stable.is_nash
    assert res_stable.disguiser_regret < 1e-4
    assert res_stable.attacker_regret < 1e-4

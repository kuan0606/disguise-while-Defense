"""Nash Equilibrium Verification (Sec. III-F, Eq. 5, Algorithm 1 lines 22-24).

Equation 5:
    R_{(pi^i)^*, (pi^{-i})^*} >= R_{(pi^i), (pi^{-i})^*},  for all i in {N_a, N_d}

Supports two verification modes:
1. "pure": Traverses every candidate action a_d in A_{e,d} against a_a^* and every
   a_a in A_{e,a} against a_d^* (exact pure saddle-point check on Q).
2. "mixed": Computes unilateral best-response regret against mixed policies
   (pi^d)^*, (pi^a)^* AND checks Q-matrix stabilization across consecutive rounds.
"""

from __future__ import annotations

import numpy as np

from attack_disguise_game.schemas import NashCheckResult


def verify_nash_equilibrium(
    q_matrix: np.ndarray,
    pi_d: np.ndarray,
    pi_a: np.ndarray,
    selected_d: int,
    selected_a: int,
    mode: str = "pure",
    tol: float = 1e-4,
    prev_q: np.ndarray | None = None,
    q_delta_tol: float = 0.02,
) -> NashCheckResult:
    """Verify whether the current game state satisfies Nash equilibrium (Eq. 5)."""
    q = np.asarray(q_matrix, dtype=np.float64)
    q_max_delta: float | None = None
    if prev_q is not None:
        q_max_delta = float(np.max(np.abs(q - np.asarray(prev_q, dtype=np.float64))))

    if mode == "pure":
        # Disguiser payoff matrix is Q; Attacker payoff matrix is -Q
        u_d = float(q[selected_d, selected_a])
        u_a = -u_d

        # Traverse all candidate actions of Disguiser holding Attacker fixed at selected_a
        best_d_dev = float(np.max(q[:, selected_a]))
        regret_d = max(0.0, best_d_dev - u_d)

        # Traverse all candidate actions of Attacker holding Disguiser fixed at selected_d
        best_a_dev = float(np.max(-q[selected_d, :]))
        regret_a = max(0.0, best_a_dev - u_a)

        eq_holds = (regret_d <= tol) and (regret_a <= tol)
        stable = True if (q_max_delta is None or q_delta_tol <= 0) else (q_max_delta <= q_delta_tol)
        is_nash = eq_holds and stable
        return NashCheckResult(
            is_nash=is_nash,
            mode="pure",
            disguiser_value=u_d,
            attacker_value=u_a,
            disguiser_regret=regret_d,
            attacker_regret=regret_a,
            q_max_delta=q_max_delta,
            details=(
                f"Pure check at (a_d={selected_d}, a_a={selected_a}): "
                f"regret_d={regret_d:.5f}, regret_a={regret_a:.5f}, "
                f"q_delta={q_max_delta if q_max_delta is not None else 'N/A'}"
            ),
        )

    if mode == "mixed":
        pd = np.asarray(pi_d, dtype=np.float64)
        pa = np.asarray(pi_a, dtype=np.float64)
        u_d = float(pd @ q @ pa)
        u_a = -u_d

        # Best unilateral pure deviation against opponent's mixed strategy
        best_d_dev = float(np.max(q @ pa))
        best_a_dev = float(np.max(-(pd @ q)))
        regret_d = max(0.0, best_d_dev - u_d)
        regret_a = max(0.0, best_a_dev - u_a)

        eq_holds = (regret_d <= tol) and (regret_a <= tol)
        # In mixed mode, require empirical Q-matrix convergence if prev_q is given
        stable = (
            q_max_delta is not None and q_max_delta <= q_delta_tol
            if prev_q is not None
            else True
        )
        is_nash = eq_holds and stable
        return NashCheckResult(
            is_nash=is_nash,
            mode="mixed",
            disguiser_value=u_d,
            attacker_value=u_a,
            disguiser_regret=regret_d,
            attacker_regret=regret_a,
            q_max_delta=q_max_delta,
            details=(
                f"Mixed check: u_d={u_d:.5f}, regret_d={regret_d:.5f}, "
                f"regret_a={regret_a:.5f}, "
                f"q_delta={q_max_delta if q_max_delta is not None else 'N/A'}"
            ),
        )

    raise ValueError(f"Unsupported Nash verification mode: {mode!r}")

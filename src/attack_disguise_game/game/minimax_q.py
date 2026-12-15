"""Stage 1: Minimax Q-Learning for ICL Example Selection (Sec. III-D, Eq. 2-3).

Implements:
- Eq. 2: V = max_{pi^d in PD(A_d)} min_{a_a in A_a} sum_{a_d} pi^d(a_d) Q_{a_d, a_a}
  solved exactly via Linear Programming (scipy.optimize.linprog / HiGHS), plus
  optional pure-strategy maximin matching the Fig. 2 illustration.
- Eq. 3: Q_{a_d, a_a} <- (1 - beta) Q_{a_d, a_a} + beta (R + gamma * V)
- Algorithm 1 line 8: beta <- epsilon * beta
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linprog

from attack_disguise_game.config import MinimaxQConfig


def solve_minimax_lp(q_matrix: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Solve two-player zero-sum matrix game Eq. 2 via exact Linear Programming.

    Row player (Disguiser) maximizes expected payoff against column player (Attacker).
    Returns:
        value_v: Game value V = max_{pi^d} min_{a_a} (pi^d)^T Q[:, a_a]
        pi_d:    Optimal mixed strategy for Disguiser (length m, sums to 1)
        pi_a:    Optimal mixed strategy for Attacker  (length n, sums to 1)
    """
    q = np.asarray(q_matrix, dtype=np.float64)
    if q.ndim != 2 or q.shape[0] == 0 or q.shape[1] == 0:
        raise ValueError(f"Expected non-empty 2D Q-matrix, got shape {q.shape}.")
    m, n = q.shape

    # --- Primal LP for Disguiser (row player, maximize v) ---
    # Variables x = [pi_d_0, ..., pi_d_{m-1}, v]
    # Minimize -v subject to: -Q^T pi_d + 1 * v <= 0, sum(pi_d) = 1, pi_d >= 0
    c_d = np.zeros(m + 1, dtype=np.float64)
    c_d[-1] = -1.0

    a_ub_d = np.hstack([-q.T, np.ones((n, 1), dtype=np.float64)])
    b_ub_d = np.zeros(n, dtype=np.float64)

    a_eq_d = np.zeros((1, m + 1), dtype=np.float64)
    a_eq_d[0, :m] = 1.0
    b_eq_d = np.array([1.0], dtype=np.float64)

    bounds_d = [(0.0, 1.0)] * m + [(None, None)]
    res_d = linprog(
        c=c_d,
        A_ub=a_ub_d,
        b_ub=b_ub_d,
        A_eq=a_eq_d,
        b_eq=b_eq_d,
        bounds=bounds_d,
        method="highs",
    )
    if not res_d.success:
        raise RuntimeError(f"Minimax LP failed for disguiser: {res_d.message}")

    pi_d = np.clip(res_d.x[:m], 0.0, 1.0)
    pi_d = pi_d / pi_d.sum() if pi_d.sum() > 0 else np.full(m, 1.0 / m)
    v_disguiser = float(res_d.x[-1])

    # --- Dual LP for Attacker (column player, minimize w) ---
    # Variables y = [pi_a_0, ..., pi_a_{n-1}, w]
    # Minimize w subject to: Q pi_a - 1 * w <= 0, sum(pi_a) = 1, pi_a >= 0
    c_a = np.zeros(n + 1, dtype=np.float64)
    c_a[-1] = 1.0

    a_ub_a = np.hstack([q, -np.ones((m, 1), dtype=np.float64)])
    b_ub_a = np.zeros(m, dtype=np.float64)

    a_eq_a = np.zeros((1, n + 1), dtype=np.float64)
    a_eq_a[0, :n] = 1.0
    b_eq_a = np.array([1.0], dtype=np.float64)

    bounds_a = [(0.0, 1.0)] * n + [(None, None)]
    res_a = linprog(
        c=c_a,
        A_ub=a_ub_a,
        b_ub=b_ub_a,
        A_eq=a_eq_a,
        b_eq=b_eq_a,
        bounds=bounds_a,
        method="highs",
    )
    if not res_a.success:
        raise RuntimeError(f"Minimax LP failed for attacker: {res_a.message}")

    pi_a = np.clip(res_a.x[:n], 0.0, 1.0)
    pi_a = pi_a / pi_a.sum() if pi_a.sum() > 0 else np.full(n, 1.0 / n)

    return v_disguiser, pi_d, pi_a


def solve_pure_maximin(q_matrix: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Pure-strategy maximin/minimax selector matching Fig. 2 illustration."""
    q = np.asarray(q_matrix, dtype=np.float64)
    m, n = q.shape
    row_mins = q.min(axis=1)
    best_d = int(np.argmax(row_mins))
    v = float(row_mins[best_d])

    col_maxs = q.max(axis=0)
    best_a = int(np.argmin(col_maxs))

    pi_d = np.zeros(m, dtype=np.float64)
    pi_d[best_d] = 1.0
    pi_a = np.zeros(n, dtype=np.float64)
    pi_a[best_a] = 1.0
    return v, pi_d, pi_a


class MinimaxQLearner:
    """Minimax Q-Learning optimizer for ICL example selection (Algorithm 1 lines 4-8)."""

    def __init__(
        self,
        num_disguiser_actions: int,
        num_attacker_actions: int,
        config: MinimaxQConfig | None = None,
        initial_q: np.ndarray | None = None,
        seed: int = 42,
    ) -> None:
        self.config = config or MinimaxQConfig()
        self.num_d = num_disguiser_actions
        self.num_a = num_attacker_actions
        self.rng = np.random.default_rng(seed)

        if initial_q is not None:
            q = np.asarray(initial_q, dtype=np.float64)
            if q.shape != (self.num_d, self.num_a):
                raise ValueError(
                    f"initial_q shape {q.shape} != ({self.num_d}, {self.num_a})"
                )
            self.q_matrix = q.copy()
        else:
            self.q_matrix = np.zeros((self.num_d, self.num_a), dtype=np.float64)

        self.beta = float(self.config.beta)
        self.gamma = float(self.config.gamma)
        self.epsilon_decay = float(self.config.epsilon_decay)
        self.value_v, self.pi_d, self.pi_a = self._solve_policy()

    def _solve_policy(self) -> tuple[float, np.ndarray, np.ndarray]:
        if self.config.selection_mode == "pure_maximin":
            return solve_pure_maximin(self.q_matrix)
        return solve_minimax_lp(self.q_matrix)

    def refresh_policy(self) -> tuple[float, np.ndarray, np.ndarray]:
        """Recompute Eq. 2 minimax value V and optimal policies pi_d, pi_a."""
        self.value_v, self.pi_d, self.pi_a = self._solve_policy()
        return self.value_v, self.pi_d, self.pi_a

    def select_actions(self, allow_explore: bool = True) -> tuple[int, int]:
        """Select (a_{e,d}, a_{e,a}) based on Eq. 2 policy (Algorithm 1 line 4)."""
        self.refresh_policy()

        if allow_explore and self.config.explore_prob > 0.0:
            if float(self.rng.random()) < self.config.explore_prob:
                a_d = int(self.rng.integers(0, self.num_d))
                a_a = int(self.rng.integers(0, self.num_a))
                return a_d, a_a

        if self.config.action_sampling == "greedy":
            # Break exact ties deterministically via rng among tied maxima
            max_d = self.pi_d.max()
            cand_d = np.flatnonzero(np.isclose(self.pi_d, max_d))
            a_d = int(self.rng.choice(cand_d))

            max_a = self.pi_a.max()
            cand_a = np.flatnonzero(np.isclose(self.pi_a, max_a))
            a_a = int(self.rng.choice(cand_a))
            return a_d, a_a

        a_d = int(self.rng.choice(self.num_d, p=self.pi_d))
        a_a = int(self.rng.choice(self.num_a, p=self.pi_a))
        return a_d, a_a

    def optimal_disguiser_action(self) -> int:
        """Return best deterministic ICL example index for inference (Sec. III-G.2)."""
        self.refresh_policy()
        return int(np.argmax(self.pi_d))

    def update(self, a_d: int, a_a: int, reward_disguiser: float) -> tuple[float, float]:
        """Apply Eq. 3 Q-update, Eq. 2 V recalculation, and beta decay (lines 6-8)."""
        old_q = float(self.q_matrix[a_d, a_a])
        # Eq. 3: Q_{a_d, a_a} <- (1 - beta) Q_{a_d, a_a} + beta * (R + gamma * V)
        new_q = (1.0 - self.beta) * old_q + self.beta * (
            float(reward_disguiser) + self.gamma * self.value_v
        )
        self.q_matrix[a_d, a_a] = new_q

        # Eq. 2: Recalculate expectation of rewards V
        self.refresh_policy()

        # Algorithm 1 line 8: beta <- epsilon * beta
        self.beta *= self.epsilon_decay
        return self.value_v, self.beta

    def to_dict(self) -> dict[str, Any]:
        return {
            "num_d": self.num_d,
            "num_a": self.num_a,
            "q_matrix": self.q_matrix.tolist(),
            "value_v": self.value_v,
            "beta": self.beta,
            "gamma": self.gamma,
            "epsilon_decay": self.epsilon_decay,
            "pi_d": self.pi_d.tolist(),
            "pi_a": self.pi_a.tolist(),
        }

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        config: MinimaxQConfig | None = None,
    ) -> "MinimaxQLearner":
        q = np.asarray(data["q_matrix"], dtype=np.float64)
        learner = cls(
            num_disguiser_actions=int(data["num_d"]),
            num_attacker_actions=int(data["num_a"]),
            config=config,
            initial_q=q,
        )
        learner.beta = float(data.get("beta", learner.beta))
        learner.gamma = float(data.get("gamma", learner.gamma))
        learner.epsilon_decay = float(data.get("epsilon_decay", learner.epsilon_decay))
        learner.refresh_policy()
        return learner

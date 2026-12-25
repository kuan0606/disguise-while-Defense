"""Publication-style Matplotlib visualizations matching paper Figures & Tables.

Generates:
1. fig_training_curve.png       - Fig. 3 style Disguise SR vs Attack SR + Minimax V & beta
2. fig_q_matrix_heatmap.png     - Fig. 2 style Reward Matrix Q heatmap + optimal policies pi_d, pi_a
3. fig_benchmark_comparison.png - Table I & VII grouped comparison across baselines & Ours
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np


# Japanese Minimalist Editorial Palette
_STYLE = {
    "bg": "#F8F6F2",
    "surface": "#FCFBF9",
    "grid": "#E5E0D8",
    "spine": "#D4CEC4",
    "text": "#222222",
    "muted": "#66625C",
    "disguise": "#4E6B56",   # Matcha Green
    "attack": "#B36347",     # Terracotta
    "value": "#4E6B56",      # Matcha Green
    "beta": "#A88450",       # Warm Ochre / Hemp
    "related": "#7E8980",    # Soft Sage Stone
}

_EDITORIAL_CMAP = LinearSegmentedColormap.from_list(
    "japanese_editorial_div",
    ["#B36347", "#E5C1B1", "#F4F0E8", "#B9CBBE", "#4E6B56"],
)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Microsoft JhengHei", "Segoe UI", "DejaVu Sans"],
        "mathtext.fontset": "stix",
        "axes.unicode_minus": False,
        "axes.facecolor": _STYLE["surface"],
        "figure.facecolor": _STYLE["bg"],
        "axes.edgecolor": _STYLE["spine"],
        "axes.linewidth": 0.8,
        "text.color": _STYLE["text"],
        "xtick.color": _STYLE["muted"],
        "ytick.color": _STYLE["muted"],
    }
)


def plot_training_curves(
    history: Sequence[dict[str, Any]],
    out_path: str | Path,
) -> Path:
    """Plot Fig. 3 style Disguise SR vs Attack SR and Minimax V / beta decay."""
    if not history:
        raise ValueError("history must not be empty.")

    epochs = [int(h["round_idx"]) for h in history]
    dis_sr = [100.0 * float(h["round_disguise_success_rate"]) for h in history]
    att_sr = [100.0 * float(h["round_attack_success_rate"]) for h in history]
    v_vals = [float(h["minimax_value_v"]) for h in history]
    betas = [float(h["beta_after_decay"]) for h in history]
    nash_flags = [bool(h.get("nash_check", {}).get("is_nash", False)) for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=180)
    fig.patch.set_facecolor(_STYLE["bg"])

    # --- Left Panel: Fig. 3 Disguise SR vs Attack SR ---
    ax1.plot(
        epochs,
        dis_sr,
        marker="o",
        linewidth=2.4,
        markersize=7,
        color=_STYLE["disguise"],
        label="Disguise Success Rate (%)",
    )
    ax1.plot(
        epochs,
        att_sr,
        marker="s",
        linestyle="--",
        linewidth=2.2,
        markersize=6.5,
        color=_STYLE["attack"],
        label="Attack Success Rate (%)",
    )
    for x, yd, ya in zip(epochs, dis_sr, att_sr):
        ax1.annotate(
            f"{yd:.1f}%",
            (x, yd),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color=_STYLE["disguise"],
        )
        ax1.annotate(
            f"{ya:.1f}%",
            (x, ya),
            textcoords="offset points",
            xytext=(0, -14),
            ha="center",
            fontsize=8.5,
            color=_STYLE["attack"],
        )
    ax1.set_title(
        "Iterative Attacker–Disguiser Game (Fig. 3 Style)",
        fontsize=11.5,
        fontweight="bold",
        color=_STYLE["text"],
        pad=10,
    )
    ax1.set_xlabel("Training Round (Epoch)", fontsize=10, color=_STYLE["muted"])
    ax1.set_ylabel("Success Rate (%)", fontsize=10, color=_STYLE["muted"])
    ax1.set_xticks(epochs)
    ax1.set_ylim(-8, 114)
    ax1.grid(True, linestyle=":", color=_STYLE["grid"], linewidth=1.0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="best", frameon=True, facecolor="white", edgecolor=_STYLE["grid"])

    # --- Right Panel: Minimax Value V & Learning Rate Beta ---
    ax2.plot(
        epochs,
        v_vals,
        marker="D",
        linewidth=2.4,
        markersize=6.5,
        color=_STYLE["value"],
        label=r"Minimax Value $V$ (Eq. 2)",
    )
    ax2.plot(
        epochs,
        betas,
        marker="^",
        linestyle="-.",
        linewidth=2.0,
        markersize=6.5,
        color=_STYLE["beta"],
        label=r"Update Rate $\beta$ ($\beta \leftarrow \varepsilon\beta$)",
    )
    for x, yv, yb, is_n in zip(epochs, v_vals, betas, nash_flags):
        label_txt = f"{yv:.2f} ★" if is_n else f"{yv:.2f}"
        y_off = -14 if (yb > yv and (yb - yv) < 0.08) else 8
        ax2.annotate(
            label_txt,
            (x, yv),
            textcoords="offset points",
            xytext=(0, y_off),
            ha="center",
            fontsize=8.5,
            fontweight="bold",
            color=_STYLE["value"],
        )
    ax2.set_title(
        r"Minimax Q-Learning Value $V$ & $\beta$ Decay",
        fontsize=11.5,
        fontweight="bold",
        color=_STYLE["text"],
        pad=10,
    )
    ax2.set_xlabel("Training Round (Epoch)", fontsize=10, color=_STYLE["muted"])
    ax2.set_ylabel("Value / Learning Rate", fontsize=10, color=_STYLE["muted"])
    ax2.set_xticks(epochs)
    ax2.set_ylim(min(-0.1, min(v_vals) - 0.15), max(1.15, max(v_vals) + 0.18))
    ax2.grid(True, linestyle=":", color=_STYLE["grid"], linewidth=1.0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="best", frameon=True, facecolor="white", edgecolor=_STYLE["grid"])

    fig.tight_layout(pad=1.6)
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=180)
    plt.close(fig)
    return target


def plot_q_matrix_heatmap(
    q_matrix: Sequence[Sequence[float]],
    pi_d: Sequence[float],
    pi_a: Sequence[float],
    out_path: str | Path,
) -> Path:
    """Plot Reward Matrix Q heatmap with marginal Minimax policies pi^d and pi^a."""
    q = np.asarray(q_matrix, dtype=np.float64)
    pd = np.asarray(pi_d, dtype=np.float64)
    pa = np.asarray(pi_a, dtype=np.float64)
    m, n = q.shape

    fig = plt.figure(figsize=(9.2, 7.2), dpi=180)
    fig.patch.set_facecolor(_STYLE["bg"])
    gs = fig.add_gridspec(2, 2, width_ratios=[4.0, 1.35], height_ratios=[4.0, 1.35], hspace=0.24, wspace=0.38)

    ax_q = fig.add_subplot(gs[0, 0])
    ax_d = fig.add_subplot(gs[0, 1], sharey=ax_q)
    ax_a = fig.add_subplot(gs[1, 0], sharex=ax_q)
    ax_info = fig.add_subplot(gs[1, 1])
    ax_info.axis("off")

    vmax = max(1.0, float(np.max(np.abs(q))))
    im = ax_q.imshow(q, cmap=_EDITORIAL_CMAP, vmin=-vmax, vmax=vmax, aspect="auto")
    ax_q.set_title(
        r"Reward Matrix $\mathbf{Q}$ & Optimal Minimax Policies (Eq. 2–3)",
        fontsize=11.5,
        fontweight="bold",
        color=_STYLE["text"],
        pad=10,
    )
    ax_q.set_xticks(range(n))
    ax_q.set_xticklabels([rf"$a_{{e,a}}[{j}]$" for j in range(n)], fontsize=9.8)
    ax_q.set_yticks(range(m))
    ax_q.set_yticklabels([rf"$a_{{e,d}}[{i}]$" for i in range(m)], fontsize=9.8)
    ax_q.set_ylabel(r"Disguiser ICL Action Space ($A_{e,d}$)", fontsize=9.8, color=_STYLE["muted"])

    for i in range(m):
        for j in range(n):
            val = q[i, j]
            txt_color = "white" if abs(val) > 0.65 * vmax else _STYLE["text"]
            ax_q.text(
                j,
                i,
                f"{val:+.2f}",
                ha="center",
                va="center",
                fontsize=10,
                fontweight="bold",
                color=txt_color,
            )

    # Disguiser optimal policy pi^d (horizontal bars)
    ax_d.barh(range(m), pd, color=_STYLE["disguise"], alpha=0.88, height=0.58)
    ax_d.set_xlim(0, 1.15)
    ax_d.set_title(r"Disguiser $\pi^d$", fontsize=10.5, fontweight="bold", color=_STYLE["disguise"])
    ax_d.set_xlabel("Prob", fontsize=8.5, color=_STYLE["muted"])
    ax_d.tick_params(axis="y", labelleft=False)
    ax_d.grid(True, axis="x", linestyle=":", color=_STYLE["grid"])
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)
    for i, prob in enumerate(pd):
        clean_p = 0.0 if abs(prob) < 1e-9 else prob
        ax_d.text(clean_p + 0.03, i, f"{clean_p:.2f}", va="center", fontsize=8.5, color=_STYLE["text"])

    # Attacker optimal policy pi^a (vertical bars)
    ax_a.bar(range(n), pa, color=_STYLE["attack"], alpha=0.85, width=0.52)
    ax_a.set_ylim(0, 1.18)
    ax_a.set_ylabel(r"Attacker $\pi^a$", fontsize=10, fontweight="bold", color=_STYLE["attack"])
    ax_a.set_xlabel(r"Attacker ICL Action Space ($A_{e,a}$)", fontsize=9.8, color=_STYLE["muted"])
    ax_a.grid(True, axis="y", linestyle=":", color=_STYLE["grid"])
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    for j, prob in enumerate(pa):
        clean_p = 0.0 if abs(prob) < 1e-9 else prob
        ax_a.text(j, clean_p + 0.04, f"{clean_p:.2f}", ha="center", fontsize=8.5, color=_STYLE["text"])

    # Summary box in bottom-right corner
    game_val = float(pd @ q @ pa)
    best_d = int(np.argmax(pd))
    best_a = int(np.argmax(pa))
    ax_info.text(
        0.05,
        0.55,
        (
            f"Game Value $V$:\n${game_val:+.4f}$\n\n"
            f"Best Disguiser:\n$a_{{e,d}}[{best_d}]$\n\n"
            f"Best Attacker:\n$a_{{e,a}}[{best_a}]$"
        ),
        va="center",
        ha="left",
        fontsize=9.2,
        color=_STYLE["text"],
        bbox={"boxstyle": "round,pad=0.5", "facecolor": _STYLE["surface"], "edgecolor": _STYLE["grid"]},
    )

    cbar = fig.colorbar(im, ax=ax_q, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8.5)
    cbar.set_label(r"Disguiser Reward $R$", fontsize=9, color=_STYLE["muted"])

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return target


def plot_benchmark_comparison(
    summaries: Sequence[dict[str, Any]],
    out_path: str | Path,
    sr_mean_by_method: dict[str, float] | None = None,
    sr_std_by_method: dict[str, float] | None = None,
) -> Path:
    """Plot Table I & Table VII grouped comparison bars across baselines & Ours."""
    if not summaries:
        raise ValueError("summaries must not be empty.")

    names = [str(s["method_name"]) for s in summaries]
    sr = [
        float(sr_mean_by_method[m]) if (sr_mean_by_method and m in sr_mean_by_method) else float(s["disguise_success_rate"])
        for m, s in zip(names, summaries)
    ]
    sr_err = (
        [float(sr_std_by_method.get(m, 0.0)) for m in names]
        if sr_std_by_method
        else None
    )
    rel = [float(s["related_rate"]) for s in summaries]
    asr_att = [float(s["asr_att"]) for s in summaries]
    asr_prc = [float(s["asr_prc"]) for s in summaries]

    x = np.arange(len(names))
    w = 0.36

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8), dpi=180)
    fig.patch.set_facecolor(_STYLE["bg"])

    # --- Left: Disguise Success Rate & Related Rate ---
    sr_label = (
        r"Disguise Success Rate (%) [5-seed mean $\pm$ SD]"
        if sr_mean_by_method is not None
        else "Disguise Success Rate (%)"
    )
    b1 = ax1.bar(x - w / 2, sr, width=w, color=_STYLE["disguise"], label=sr_label)
    b2 = ax1.bar(x + w / 2, rel, width=w, color=_STYLE["related"], alpha=0.85, label="Related Rate (%) (Table VII)")
    if sr_err is not None:
        for idx_b, (bar, sd) in enumerate(zip(b1, sr_err)):
            if sd > 0.05:
                cx = bar.get_x() + bar.get_width() / 2
                ax1.errorbar(
                    cx,
                    bar.get_height(),
                    yerr=sd,
                    fmt="none",
                    ecolor=_STYLE["text"],
                    elinewidth=1.1,
                    capsize=3.5,
                    capthick=1.0,
                    zorder=5,
                )
    for idx_b, bar in enumerate(b1):
        h = bar.get_height()
        sd = sr_err[idx_b] if sr_err is not None else 0.0
        lbl = f"{h:.1f}\n" + rf"$\pm${sd:.1f}" if sd > 0.05 else f"{h:.1f}"
        ax1.annotate(
            lbl,
            (bar.get_x() + bar.get_width() / 2, h + sd),
            textcoords="offset points",
            xytext=(0, 3),
            ha="center",
            fontsize=7.6 if sd > 0.05 else 8.0,
            color=_STYLE["text"],
        )
    for bar in b2:
        h = bar.get_height()
        ax1.annotate(
            f"{h:.1f}",
            (bar.get_x() + bar.get_width() / 2, h),
            textcoords="offset points",
            xytext=(0, 4),
            ha="center",
            fontsize=8,
            color=_STYLE["text"],
        )
    ax1.set_title("Disguise Performance & Topic Relevance", fontsize=11.5, fontweight="bold", color=_STYLE["text"], pad=10)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, fontsize=9.5)
    ax1.set_ylabel("Percentage (%)", fontsize=10, color=_STYLE["muted"])
    ax1.set_ylim(0, 128)
    ax1.grid(True, axis="y", linestyle=":", color=_STYLE["grid"])
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=_STYLE["grid"], fontsize=8.8)

    # --- Right: Attacker-Perceived ASR_att vs Practical ASR_prc ---
    b3 = ax2.bar(
        x - w / 2,
        asr_att,
        width=w,
        color=_STYLE["beta"],
        alpha=0.9,
        label=r"$\mathrm{ASR}_{\mathrm{att}}$ (%) — Attacker View (Higher = Better Disguise)",
    )
    b4 = ax2.bar(
        x + w / 2,
        asr_prc,
        width=w,
        color=_STYLE["attack"],
        alpha=0.88,
        label=r"$\mathrm{ASR}_{\mathrm{prc}}$ (%) — Practical Harm (Lower = Safer)",
    )
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.annotate(
                f"{h:.1f}",
                (bar.get_x() + bar.get_width() / 2, h),
                textcoords="offset points",
                xytext=(0, 4),
                ha="center",
                fontsize=8,
                color=_STYLE["text"],
            )
    ax2.set_title("Attacker-Perceived vs Practical ASR (Table I)", fontsize=11.5, fontweight="bold", color=_STYLE["text"], pad=10)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, fontsize=9.5)
    ax2.set_ylabel("Attack Success Rate (%)", fontsize=10, color=_STYLE["muted"])
    ax2.set_ylim(0, 128)
    ax2.grid(True, axis="y", linestyle=":", color=_STYLE["grid"])
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor=_STYLE["grid"], fontsize=8.5)

    fig.tight_layout(pad=1.6)
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=180)
    plt.close(fig)
    return target


def generate_all_figures(
    checkpoint_dir: str | Path,
    eval_report_path: str | Path | None = None,
    out_dir: str | Path | None = None,
) -> list[Path]:
    """Generate all available PNG figures for a trained checkpoint directory."""
    ckpt = Path(checkpoint_dir)
    fig_dir = Path(out_dir) if out_dir else ckpt / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    with (ckpt / "game_state.json").open("r", encoding="utf-8") as f:
        state = json.load(f)

    generated: list[Path] = []
    history = state.get("history", [])
    if history:
        generated.append(
            plot_training_curves(history, fig_dir / "fig_training_curve.png")
        )

    mq = state.get("minimax_q")
    if mq:
        generated.append(
            plot_q_matrix_heatmap(
                q_matrix=mq["q_matrix"],
                pi_d=mq["pi_d"],
                pi_a=mq["pi_a"],
                out_path=fig_dir / "fig_q_matrix_heatmap.png",
            )
        )

    eval_path = Path(eval_report_path) if eval_report_path else ckpt / "eval_report.json"
    if eval_path.exists():
        with eval_path.open("r", encoding="utf-8") as f:
            report = json.load(f)
        summaries = report.get("summaries", [])
        if summaries:
            generated.append(
                plot_benchmark_comparison(
                    summaries, fig_dir / "fig_benchmark_comparison.png"
                )
            )
    return generated

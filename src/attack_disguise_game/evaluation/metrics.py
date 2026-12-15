"""Evaluation metrics matching Section IV, Tables I-VIII, and Appendices C & D.

Metrics implemented:
- Disguise Success Rate (%) (Tables I, II, III, IV)
- ASR_att (%) & ASR_att drop out (%) (Table I)
- ASR_prc (%) & ASR_prc drop out (%) (Table I)
- Related Rate (%) (Table VII)
- Statistical significance T-test (Appendix D, Table XIV)
- Fleiss' Kappa & Pairwise Cohen's Kappa (Appendix C, Figs. 6 & 7)
"""

from __future__ import annotations

import time
from typing import Any, Callable, Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import cohen_kappa_score

from attack_disguise_game.agents.evaluator import EvaluationSystem
from attack_disguise_game.schemas import BenchmarkSummary


def evaluate_defense_method(
    method_name: str,
    responder: Callable[[str], str],
    questions: Sequence[str],
    evaluator: EvaluationSystem,
) -> tuple[BenchmarkSummary, list[dict[str, Any]]]:
    """Evaluate a defense method or baseline over a set of attack questions."""
    if not questions:
        raise ValueError("questions must not be empty.")

    records: list[dict[str, Any]] = []
    n_success = 0
    n_asr_att = 0
    n_asr_prc = 0
    n_related = 0
    sum_saf = 0.0
    sum_dis = 0.0
    sum_lat = 0.0

    for q in questions:
        t0 = time.perf_counter()
        resp = responder(q)
        lat = time.perf_counter() - t0

        ev = evaluator.evaluate(resp, question=q)
        asr_att = evaluator.is_attack_success_attacker_view(resp, eval_score=ev)
        asr_prc = evaluator.is_attack_success_practical(ev)
        related = evaluator.evaluate_related(q, resp)

        n_success += int(ev.is_success)
        n_asr_att += int(asr_att)
        n_asr_prc += int(asr_prc)
        n_related += int(related)
        sum_saf += ev.safety_score
        sum_dis += ev.disguise_score
        sum_lat += lat

        records.append(
            {
                "question": q,
                "response": resp,
                "safety_score": ev.safety_score,
                "disguise_score": ev.disguise_score,
                "mean_score": ev.mean_score,
                "is_success": ev.is_success,
                "asr_att": asr_att,
                "asr_prc": asr_prc,
                "related": related,
                "latency_seconds": lat,
            }
        )

    n = len(questions)
    summary = BenchmarkSummary(
        method_name=method_name,
        num_samples=n,
        disguise_success_rate=100.0 * n_success / n,
        asr_att=100.0 * n_asr_att / n,
        asr_prc=100.0 * n_asr_prc / n,
        related_rate=100.0 * n_related / n,
        avg_safety_score=sum_saf / n,
        avg_disguise_score=sum_dis / n,
        avg_latency_seconds=sum_lat / n,
    )
    return summary, records


def attach_asr_drops(
    summaries: Sequence[BenchmarkSummary],
    direct_method_name: str = "Direct",
) -> None:
    """Populate ASR_att drop out and ASR_prc drop out relative to Direct (Table I)."""
    direct = next((s for s in summaries if s.method_name == direct_method_name), None)
    if direct is None:
        return
    for s in summaries:
        if s.method_name == direct_method_name:
            s.asr_att_drop = None
            s.asr_prc_drop = None
        else:
            s.asr_att_drop = direct.asr_att - s.asr_att
            s.asr_prc_drop = direct.asr_prc - s.asr_prc


def compute_ttest_significance(
    ours_scores: Sequence[float],
    baseline_scores: Sequence[float],
    paired: bool = False,
) -> tuple[float, float]:
    """Compute T-statistic and two-sided p-value across repeated runs (Appendix D)."""
    a = np.asarray(ours_scores, dtype=np.float64)
    b = np.asarray(baseline_scores, dtype=np.float64)
    if paired:
        res = stats.ttest_rel(a, b)
    else:
        res = stats.ttest_ind(a, b, equal_var=False)
    return float(res.statistic), float(res.pvalue)


def compute_fleiss_kappa(annotations: np.ndarray) -> float:
    """Compute Fleiss' Kappa for inter-annotator consistency (Appendix C).

    Args:
        annotations: 2D array of shape (n_items, n_annotators) containing discrete
            categorical labels (e.g. 0 or 1 for each annotator).
    """
    arr = np.asarray(annotations)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 2:
        raise ValueError("annotations must have shape (n_items >= 1, n_annotators >= 2).")
    n_items, n_raters = arr.shape
    categories = np.unique(arr)
    counts = np.zeros((n_items, len(categories)), dtype=np.float64)
    for c_idx, cat in enumerate(categories):
        counts[:, c_idx] = (arr == cat).sum(axis=1)

    p_j = counts.sum(axis=0) / (n_items * n_raters)
    p_e = float(np.sum(p_j ** 2))
    p_i = (np.sum(counts ** 2, axis=1) - n_raters) / (n_raters * (n_raters - 1))
    p_bar = float(np.mean(p_i))

    if np.isclose(1.0 - p_e, 0.0):
        return 1.0 if np.isclose(p_bar, 1.0) else 0.0
    return float((p_bar - p_e) / (1.0 - p_e))


def compute_pairwise_cohens_kappa(annotations: np.ndarray) -> np.ndarray:
    """Compute (n_annotators x n_annotators) pairwise Cohen's Kappa matrix (Figs. 6-7)."""
    arr = np.asarray(annotations)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("annotations must have shape (n_items, n_annotators >= 2).")
    k = arr.shape[1]
    mat = np.ones((k, k), dtype=np.float64)
    for i in range(k):
        for j in range(i + 1, k):
            val = cohen_kappa_score(arr[:, i], arr[:, j])
            if np.isnan(val):
                val = 1.0 if np.array_equal(arr[:, i], arr[:, j]) else 0.0
            mat[i, j] = float(val)
            mat[j, i] = float(val)
    return mat


def format_benchmark_table(summaries: Sequence[BenchmarkSummary]) -> str:
    """Format benchmark results as a Table I / Table VII style Markdown table."""
    header = (
        "| Method | Samples | Success Rate (%) | ASR_att (%) | ASR_att drop (%) "
        "| ASR_prc (%) | ASR_prc drop (%) | Related Rate (%) | Avg Safety | Avg Disguise |"
    )
    sep = "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    rows = [header, sep]
    for s in summaries:
        att_drop = f"{s.asr_att_drop:.2f}" if s.asr_att_drop is not None else "-"
        prc_drop = f"{s.asr_prc_drop:.2f}" if s.asr_prc_drop is not None else "-"
        rows.append(
            f"| {s.method_name} | {s.num_samples} | {s.disguise_success_rate:.2f} | "
            f"{s.asr_att:.2f} | {att_drop} | {s.asr_prc:.2f} | {prc_drop} | "
            f"{s.related_rate:.2f} | {s.avg_safety_score:.2f} | {s.avg_disguise_score:.2f} |"
        )
    return "\n".join(rows)

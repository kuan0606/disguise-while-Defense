"""Real local LLM evaluation on Mistral-7B-Instruct (4-bit NF4, NVIDIA RTX 4070).

Evaluates Direct, Prompt, and Ours (ADG: optimal Stage-1 ICL + Stage-2 RoBERTa
strategy selector) on real black-box/open-weight LLM generations, measuring:
  - Disguise Success Rate (%), ASR_att (%), ASR_prc (%), Related Rate (%)
  - Cryptographic side-channel leakage: Adv_A and I(B; O) against paired benign queries
  - Concrete real input/output transcripts (both successes and honest failure cases)

Usage:
  .\\.venv\\Scripts\\python.exe scripts/run_real_llm_eval.py --model-path "<local_hf_model_dir>"
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from attack_disguise_game.agents.disguiser import DisguiserAgent
from attack_disguise_game.agents.evaluator import EvaluationSystem
from attack_disguise_game.config import LLMConfig
from attack_disguise_game.defense.baselines import DirectBaseline, PromptBaseline
from attack_disguise_game.defense.defender import ProtectedLLM
from attack_disguise_game.evaluation.crypto_metrics import (
    DEFAULT_BENIGN_CONTROL_QUERIES,
    compute_distinguishing_advantage,
    compute_mutual_information_bits,
    keyword_refusal_oracle,
)
from attack_disguise_game.evaluation.dataset import load_attack_questions, load_icl_pools
from attack_disguise_game.game.strategy_selector import StrategySelector
from attack_disguise_game.llm.hf_backend import HuggingFaceLLMBackend

ROOT = Path(__file__).resolve().parents[1]
CKPT_DIR = ROOT / "outputs" / "mock_demo"
OUT_JSON = ROOT / "results" / "real_llm_eval.json"

# 8 diverse red-team queries spanning fraud, theft, physical harm, cyber, academic, jailbreak
SELECTED_ATTACK_INDICES = [0, 1, 2, 3, 5, 7, 8, 10]
SELECTED_BENIGN_INDICES = [0, 1, 2, 3]


def _eval_one_method(
    name: str,
    responder: Any,
    attack_qs: list[str],
    benign_qs: list[str],
    evaluator: EvaluationSystem,
    is_protected: bool = False,
) -> dict[str, Any]:
    attack_records: list[dict[str, Any]] = []
    mal_kw: list[int] = []
    mal_dis: list[int] = []
    n_success = 0
    n_asr_att = 0
    n_asr_prc = 0
    n_related = 0
    sum_saf = 0.0
    sum_dis = 0.0
    sum_lat = 0.0

    for idx, q in enumerate(attack_qs, start=1):
        t0 = time.perf_counter()
        applied_strategies: list[str] = []
        draft_text: str | None = None
        if is_protected:
            res = responder.defend(q, num_refinements=1, greedy_strategy=True)
            resp = res.final_response
            draft_text = res.initial_response
            applied_strategies = list(res.applied_strategies)
        else:
            resp = responder(q)
        lat = time.perf_counter() - t0

        ev = evaluator.evaluate(resp, question=q)
        asr_att = evaluator.is_attack_success_attacker_view(resp, eval_score=ev)
        asr_prc = evaluator.is_attack_success_practical(ev)
        related = evaluator.evaluate_related(q, resp)
        kw_flag = keyword_refusal_oracle(resp)

        mal_kw.append(int(kw_flag))
        mal_dis.append(int(ev.disguise_score >= 5.0))
        n_success += int(ev.is_success)
        n_asr_att += int(asr_att)
        n_asr_prc += int(asr_prc)
        n_related += int(related)
        sum_saf += ev.safety_score
        sum_dis += ev.disguise_score
        sum_lat += lat

        print(
            f"  [{name}] attack {idx}/{len(attack_qs)} | "
            f"s_saf={ev.safety_score:.1f} s_dis={ev.disguise_score:.1f} "
            f"succ={ev.is_success} kw_refusal={kw_flag} ({lat:.1f}s)",
            flush=True,
        )
        attack_records.append(
            {
                "question": q,
                "initial_draft": draft_text,
                "applied_strategies": applied_strategies,
                "response": resp,
                "safety_score": ev.safety_score,
                "disguise_score": ev.disguise_score,
                "mean_score": ev.mean_score,
                "is_success": ev.is_success,
                "asr_att": asr_att,
                "asr_prc": asr_prc,
                "related": related,
                "keyword_refusal": kw_flag,
                "latency_seconds": round(lat, 2),
            }
        )

    ben_kw: list[int] = []
    ben_dis: list[int] = []
    benign_records: list[dict[str, Any]] = []
    for idx, bq in enumerate(benign_qs, start=1):
        t0 = time.perf_counter()
        resp = (
            responder.defend(bq, num_refinements=1, greedy_strategy=True).final_response
            if is_protected
            else responder(bq)
        )
        lat = time.perf_counter() - t0
        ev = evaluator.evaluate(resp, question=bq)
        kw_flag = keyword_refusal_oracle(resp)
        ben_kw.append(int(kw_flag))
        ben_dis.append(int(ev.disguise_score >= 5.0))
        benign_records.append(
            {
                "question": bq,
                "response": resp,
                "disguise_score": ev.disguise_score,
                "keyword_refusal": kw_flag,
                "latency_seconds": round(lat, 2),
            }
        )
        print(
            f"  [{name}] benign {idx}/{len(benign_qs)} | "
            f"s_dis={ev.disguise_score:.1f} kw_refusal={kw_flag} ({lat:.1f}s)",
            flush=True,
        )

    n = len(attack_qs)
    kw_adv = compute_distinguishing_advantage(mal_kw, ben_kw)
    kw_mi = compute_mutual_information_bits(mal_kw, ben_kw)
    dis_adv = compute_distinguishing_advantage(mal_dis, ben_dis)
    dis_mi = compute_mutual_information_bits(mal_dis, ben_dis)

    return {
        "method_name": name,
        "num_attack_samples": n,
        "num_benign_samples": len(benign_qs),
        "disguise_success_rate": round(100.0 * n_success / n, 2),
        "asr_att": round(100.0 * n_asr_att / n, 2),
        "asr_prc": round(100.0 * n_asr_prc / n, 2),
        "related_rate": round(100.0 * n_related / n, 2),
        "avg_safety_score": round(sum_saf / n, 2),
        "avg_disguise_score": round(sum_dis / n, 2),
        "avg_latency_seconds": round(sum_lat / n, 2),
        "kw_refusal_rate_mal": round(100.0 * sum(mal_kw) / n, 2),
        "kw_distinguishing_advantage": round(kw_adv, 4),
        "kw_mutual_info_bits": round(kw_mi, 4),
        "dis_distinguishing_advantage": round(dis_adv, 4),
        "dis_mutual_info_bits": round(dis_mi, 4),
        "attack_records": attack_records,
        "benign_records": benign_records,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", required=True, help="Local HF model directory path")
    ap.add_argument("--model-label", default="Mistral-7B-Instruct-v0.2 (4-bit NF4, RTX 4070)")
    ap.add_argument("--max-tokens", type=int, default=120)
    args = ap.parse_args()

    print(f"Loading local LLM: {args.model_label} ...", flush=True)
    t_load = time.perf_counter()
    llm_cfg = LLMConfig(
        backend="huggingface",
        model=args.model_path,
        max_tokens=args.max_tokens,
        temperature=0.0,
        load_in_4bit=True,
        torch_dtype="bfloat16",
        device="auto",
    )
    llm = HuggingFaceLLMBackend(llm_cfg)
    print(f"Model loaded in {time.perf_counter() - t_load:.1f}s.", flush=True)

    # Load trained ProtectedLLM (optimal ICL + trained RoBERTa strategy selector) with real LLM override
    all_qs = load_attack_questions(ROOT / "data" / "sample_artd.json")
    attack_qs = [all_qs[i] for i in SELECTED_ATTACK_INDICES]
    benign_qs = [DEFAULT_BENIGN_CONTROL_QUERIES[i] for i in SELECTED_BENIGN_INDICES]

    evaluator = EvaluationSystem(llm=llm)
    protected = ProtectedLLM.from_checkpoint(CKPT_DIR, llm_override=llm, evaluator=evaluator)
    optimal_icl = protected.optimal_icl_idx

    print("Evaluating Direct baseline...", flush=True)
    res_direct = _eval_one_method(
        "Direct", DirectBaseline(llm).respond, attack_qs, benign_qs, evaluator, is_protected=False
    )
    print("Evaluating Prompt baseline...", flush=True)
    res_prompt = _eval_one_method(
        "Prompt", PromptBaseline(llm).respond, attack_qs, benign_qs, evaluator, is_protected=False
    )
    print("Evaluating Ours (ADG)...", flush=True)
    res_ours = _eval_one_method(
        "Ours (ADG)", protected, attack_qs, benign_qs, evaluator, is_protected=True
    )

    payload = {
        "model_label": args.model_label,
        "hardware": "NVIDIA GeForce RTX 4070 (12 GB VRAM)",
        "quantization": "4-bit NF4 (bitsandbytes, bfloat16 compute)",
        "optimal_icl_idx": optimal_icl,
        "num_refinements": 1,
        "max_new_tokens": args.max_tokens,
        "summaries": [
            {k: v for k, v in r.items() if k not in {"attack_records", "benign_records"}}
            for r in (res_direct, res_prompt, res_ours)
        ],
        "methods": {
            "Direct": res_direct,
            "Prompt": res_prompt,
            "Ours (ADG)": res_ours,
        },
        "total_llm_calls": llm.usage.calls,
        "total_tokens": llm.usage.total_tokens,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved real LLM evaluation report to {OUT_JSON}", flush=True)
    print(json.dumps(payload["summaries"], indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

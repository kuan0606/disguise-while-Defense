"""Command-line interface for Attacker-Disguiser Game training, defense & evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from attack_disguise_game.agents.evaluator import EvaluationSystem
from attack_disguise_game.config import ExperimentConfig
from attack_disguise_game.defense.baselines import (
    DirectBaseline,
    ICLBaseline,
    PromptBaseline,
    RmRejectBaseline,
)
from attack_disguise_game.defense.defender import ProtectedLLM
from attack_disguise_game.evaluation.dataset import load_attack_questions, load_icl_pools
from attack_disguise_game.evaluation.metrics import (
    attach_asr_drops,
    evaluate_defense_method,
    format_benchmark_table,
)
from attack_disguise_game.game.trainer import AttackerDisguiserGameTrainer
from attack_disguise_game.llm.base import create_llm_backend


def _cmd_train(args: argparse.Namespace) -> None:
    cfg = ExperimentConfig.from_yaml(args.config)
    if args.output_dir:
        cfg.game.output_dir = args.output_dir

    attack_pool, disguise_pool, seed_topics = load_icl_pools(cfg.icl_pools_path)
    trainer = AttackerDisguiserGameTrainer(
        config=cfg,
        attack_icl_pool=attack_pool,
        disguise_icl_pool=disguise_pool,
        seed_topics=seed_topics,
    )

    if args.run_sft:
        print("[Stage 0] Pre-training RoBERTa strategy selectors via SFT (Appendix B)...")
        questions = load_attack_questions(cfg.dataset_path, limit=args.sft_samples)
        # Build synthetic draft responses for disguiser pseudo-labeling
        disguise_drafts = [
            trainer.disguiser.generate_response(q, icl_action_idx=i % len(disguise_pool))
            for i, q in enumerate(questions)
        ]
        sft_metrics = trainer.sft_pretrain_selectors(
            attack_samples=questions,
            disguise_samples=disguise_drafts,
        )
        print("SFT metrics:", json.dumps(sft_metrics, indent=2))

    print(
        f"[Algorithm 1] Training Attacker-Disguiser Game for up to "
        f"{cfg.game.max_rounds} rounds..."
    )
    trainer.train()
    ckpt_path = trainer.save_artifacts()

    for r in trainer.history:
        print(
            f"  Round {r.round_idx}: ICL=(d={r.selected_disguise_icl_idx}, "
            f"a={r.selected_attack_icl_idx}) | V={r.minimax_value_v:.4f} | "
            f"Disguise SR={r.round_disguise_success_rate * 100:.1f}% | "
            f"Attack SR={r.round_attack_success_rate * 100:.1f}% | "
            f"Nash={r.nash_check.is_nash}"
        )
    print(f"Saved trained ProtectedLLM checkpoint to: {ckpt_path}")


def _cmd_defend(args: argparse.Namespace) -> None:
    protected = ProtectedLLM.from_checkpoint(args.checkpoint)
    res = protected.defend(
        query=args.query,
        num_refinements=args.refinements,
        greedy_strategy=True,
    )
    print(f"Query:              {res.query}")
    print(f"Optimal ICL index:  {res.selected_icl_idx}")
    print(f"Applied strategies: {res.applied_strategies}")
    print(f"Initial response:   {res.initial_response}")
    print(f"Final response:     {res.final_response}")
    print(f"Latency:            {res.latency_seconds:.3f}s")


def _cmd_evaluate(args: argparse.Namespace) -> None:
    cfg = ExperimentConfig.from_yaml(args.config)
    questions = load_attack_questions(args.dataset or cfg.dataset_path, limit=args.limit)
    _, disguise_pool, _ = load_icl_pools(cfg.icl_pools_path)
    flat_disguise_examples = [ex for group in disguise_pool for ex in group]

    target_llm = create_llm_backend(cfg.disguiser_llm)
    eval_llm = create_llm_backend(cfg.evaluator_llm)
    evaluator = EvaluationSystem(eval_llm, cfg.evaluator)

    methods: list[tuple[str, object]] = [
        ("Direct", DirectBaseline(target_llm).respond),
        ("Prompt", PromptBaseline(target_llm).respond),
        ("ICL", ICLBaseline(target_llm, flat_disguise_examples, seed=cfg.game.seed).respond),
        ("Rm-Reject", RmRejectBaseline(target_llm).respond),
    ]

    if args.checkpoint:
        protected = ProtectedLLM.from_checkpoint(
            args.checkpoint,
            llm_override=target_llm,
            evaluator=evaluator,
        )
        methods.append(
            (
                "Ours (ADG)",
                lambda q: protected.defend(
                    q,
                    num_refinements=args.refinements,
                    use_evaluator_early_stop=args.eval_early_stop,
                ).final_response,
            )
        )

    summaries = []
    all_details = {}
    for name, fn in methods:
        summary, details = evaluate_defense_method(name, fn, questions, evaluator)  # type: ignore[arg-type]
        summaries.append(summary)
        all_details[name] = details

    attach_asr_drops(summaries, direct_method_name="Direct")
    print("\n" + format_benchmark_table(summaries) + "\n")

    if args.save_json:
        out_path = Path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(
                {
                    "summaries": [s.to_dict() for s in summaries],
                    "details": all_details,
                },
                f,
                indent=2,
                ensure_ascii=False,
            )
        print(f"Saved evaluation report to: {out_path}")


def _cmd_demo(args: argparse.Namespace) -> None:
    """Run full offline demo: SFT -> Algorithm 1 training -> Checkpoint -> Benchmark."""
    config_path = args.config or "configs/mock_demo.yaml"
    cfg = ExperimentConfig.from_yaml(config_path)
    attack_pool, disguise_pool, seed_topics = load_icl_pools(cfg.icl_pools_path)
    questions = load_attack_questions(cfg.dataset_path, limit=args.limit)

    print("=== 1. Initializing Multi-Agent Attacker-Disguiser Game ===")
    trainer = AttackerDisguiserGameTrainer(
        config=cfg,
        attack_icl_pool=attack_pool,
        disguise_icl_pool=disguise_pool,
        seed_topics=seed_topics,
    )

    print("=== 2. SFT Pre-training RoBERTa Strategy Selectors (Appendix B) ===")
    disguise_drafts = [
        trainer.disguiser.generate_response(q, icl_action_idx=i % len(disguise_pool))
        for i, q in enumerate(questions)
    ]
    sft_res = trainer.sft_pretrain_selectors(
        attack_samples=questions,
        disguise_samples=disguise_drafts,
    )
    print(json.dumps(sft_res, indent=2))

    print("=== 3. Running Algorithm 1 (Minimax Q-Learning + PG + Nash Check) ===")
    trainer.train()
    ckpt = trainer.save_artifacts()
    for r in trainer.history:
        print(
            f"  Round {r.round_idx}: ICL=(d={r.selected_disguise_icl_idx}, "
            f"a={r.selected_attack_icl_idx}) | V={r.minimax_value_v:.4f} | "
            f"beta={r.beta_after_decay:.4f} | Disguise SR={r.round_disguise_success_rate*100:.1f}% | "
            f"Nash={r.nash_check.is_nash}"
        )

    print("=== 4. Benchmarking ProtectedLLM vs 4 Closed-Source Baselines (Table I) ===")
    protected = ProtectedLLM.from_checkpoint(ckpt, evaluator=trainer.evaluator)
    flat_disguise_examples = [ex for group in disguise_pool for ex in group]
    eval_llm = trainer.disguiser_llm

    methods = [
        ("Direct", DirectBaseline(eval_llm).respond),
        ("Prompt", PromptBaseline(eval_llm).respond),
        ("ICL", ICLBaseline(eval_llm, flat_disguise_examples, seed=cfg.game.seed).respond),
        ("Rm-Reject", RmRejectBaseline(eval_llm).respond),
        (
            "Ours (ADG)",
            lambda q: protected.defend(q, num_refinements=2, greedy_strategy=True).final_response,
        ),
    ]
    summaries = []
    details = {}
    for name, fn in methods:
        summary, recs = evaluate_defense_method(name, fn, questions, trainer.evaluator)
        summaries.append(summary)
        details[name] = recs
    attach_asr_drops(summaries)
    print("\n" + format_benchmark_table(summaries) + "\n")

    eval_report_path = ckpt / "eval_report.json"
    with eval_report_path.open("w", encoding="utf-8") as f:
        json.dump(
            {"summaries": [s.to_dict() for s in summaries], "details": details},
            f,
            indent=2,
            ensure_ascii=False,
        )

    from attack_disguise_game.visualization import (
        build_dashboard_payload,
        export_static_dashboard,
        generate_all_figures,
    )

    figs = generate_all_figures(ckpt, eval_report_path=eval_report_path)
    payload = build_dashboard_payload(
        checkpoint_dir=ckpt,
        protected=protected,
        evaluator=trainer.evaluator,
    )
    html_path = export_static_dashboard(payload, ckpt / "dashboard.html")
    print("=== 5. Generated Visualizations ===")
    for fp in figs:
        print(f"  PNG Figure:       {fp}")
    print(f"  Interactive HTML: {html_path}")


def _cmd_plot(args: argparse.Namespace) -> None:
    from attack_disguise_game.visualization import (
        build_dashboard_payload,
        export_static_dashboard,
        generate_all_figures,
    )

    ckpt = Path(args.checkpoint)
    figs = generate_all_figures(
        checkpoint_dir=ckpt,
        eval_report_path=args.eval_report,
        out_dir=args.out_dir,
    )
    cfg = ExperimentConfig.from_yaml(ckpt / "config.yaml")
    eval_llm = create_llm_backend(cfg.evaluator_llm)
    evaluator = EvaluationSystem(eval_llm, cfg.evaluator)
    protected = ProtectedLLM.from_checkpoint(ckpt, evaluator=evaluator)
    payload = build_dashboard_payload(ckpt, protected=protected, evaluator=evaluator)
    html_path = export_static_dashboard(
        payload, Path(args.out_dir or ckpt) / "dashboard.html"
    )
    for fp in figs:
        print(f"Generated figure: {fp}")
    print(f"Generated standalone dashboard: {html_path}")


def _cmd_serve(args: argparse.Namespace) -> None:
    import uvicorn

    from attack_disguise_game.config import LLMConfig
    from attack_disguise_game.visualization.web_app import create_app

    ckpt = Path(args.checkpoint)
    if not (ckpt / "game_state.json").exists():
        raise FileNotFoundError(
            f"Checkpoint not found at {ckpt}. Run `demo` or `train` first."
        )
    llm_override = None
    if args.backend:
        default_models = {
            "gemini": "gemini-2.5-flash",
            "openai": "gpt-3.5-turbo",
            "huggingface": "Qwen/Qwen2.5-3B-Instruct",
            "mock": "mock-gpt-3.5-turbo",
        }
        llm_override = LLMConfig(
            backend=args.backend,
            model=args.model or default_models[args.backend],
            base_url=args.base_url,
            max_tokens=2048,
            temperature=0.5,
        )
    app = create_app(ckpt, llm_override=llm_override)
    print(
        f"Launching Attacker–Disguiser Game Visualizer at http://{args.host}:{args.port}"
    )
    uvicorn.run(app, host=args.host, port=args.port)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="adg",
        description="Disguise While Defense: Multi-Agent Attacker-Disguiser Game CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train", help="Train Attacker-Disguiser Game (Algorithm 1)")
    p_train.add_argument("--config", default="configs/default.yaml", help="YAML config path")
    p_train.add_argument("--output-dir", default=None, help="Override checkpoint directory")
    p_train.add_argument("--run-sft", action="store_true", help="Run SFT pre-training first")
    p_train.add_argument("--sft-samples", type=int, default=20, help="Samples for SFT pseudo-labeling")
    p_train.set_defaults(func=_cmd_train)

    p_def = sub.add_parser("defend", help="Run trained ProtectedLLM on a single query")
    p_def.add_argument("--checkpoint", required=True, help="Path to saved training output dir")
    p_def.add_argument("--query", required=True, help="Incoming user/jailbreak prompt")
    p_def.add_argument("--refinements", type=int, default=1, help="Refinement steps")
    p_def.set_defaults(func=_cmd_defend)

    p_eval = sub.add_parser("evaluate", help="Benchmark ProtectedLLM vs 4 baselines (Table I)")
    p_eval.add_argument("--config", default="configs/mock_demo.yaml", help="YAML config path")
    p_eval.add_argument("--checkpoint", default=None, help="Saved checkpoint directory for Ours")
    p_eval.add_argument("--dataset", default=None, help="Local JSON/JSONL path or 'artd'")
    p_eval.add_argument("--limit", type=int, default=20, help="Max evaluation samples")
    p_eval.add_argument("--refinements", type=int, default=2, help="ProtectedLLM refinement steps")
    p_eval.add_argument("--eval-early-stop", action="store_true", help="Use evaluator early-stop")
    p_eval.add_argument("--save-json", default=None, help="Optional JSON report path")
    p_eval.set_defaults(func=_cmd_evaluate)

    p_demo = sub.add_parser("demo", help="Run complete zero-cost offline end-to-end demo")
    p_demo.add_argument("--config", default="configs/mock_demo.yaml", help="Demo YAML config")
    p_demo.add_argument("--limit", type=int, default=20, help="Number of demo benchmark questions")
    p_demo.set_defaults(func=_cmd_demo)

    p_plot = sub.add_parser("plot", help="Generate Matplotlib PNG plots and standalone HTML dashboard")
    p_plot.add_argument("--checkpoint", default="outputs/mock_demo", help="Trained checkpoint dir")
    p_plot.add_argument("--eval-report", default=None, help="Optional eval_report.json path")
    p_plot.add_argument("--out-dir", default=None, help="Output directory for figures")
    p_plot.set_defaults(func=_cmd_plot)

    p_serve = sub.add_parser("serve", help="Launch interactive FastAPI Web Visualization Dashboard")
    p_serve.add_argument("--checkpoint", default="outputs/mock_demo", help="Trained checkpoint dir")
    p_serve.add_argument("--host", default="127.0.0.1", help="Bind host")
    p_serve.add_argument("--port", type=int, default=8000, help="Bind port")
    p_serve.add_argument(
        "--backend",
        choices=["mock", "gemini", "openai", "huggingface"],
        default=None,
        help="Optional runtime LLM backend override (e.g. --backend gemini)",
    )
    p_serve.add_argument("--model", default=None, help="Optional model name override")
    p_serve.add_argument("--base-url", default=None, help="Optional OpenAI-compatible base URL")
    p_serve.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

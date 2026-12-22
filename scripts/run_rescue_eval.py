"""Run the rescue-heuristic evaluation harness."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.eval.harness import EvalConfig, run_evaluation


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", action="append", required=True)
    parser.add_argument(
        "--mode",
        action="append",
        choices=["classic", "atalanta", "ai_only", "rescue", "tandem"],
        required=True,
    )
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--classic-timeout", type=float, default=10.0)
    parser.add_argument("--ai-timeout", type=float, default=5.0)
    parser.add_argument("--max-backtracks", type=int, default=5000)
    parser.add_argument("--max-faults", type=int, default=None)
    parser.add_argument("--seed", action="append", type=int)
    parser.add_argument("--model", default="checkpoints/reconv_solver_fix_20260511/best_model.pth")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split-config", default=None)
    parser.add_argument("--use-deepgate", action="store_true")
    parser.add_argument("--enable-rl", action="store_true")
    parser.add_argument("--single-path", action="store_true")
    parser.add_argument("--disable-sat-head", action="store_true")
    parser.add_argument("--random-init", action="store_true")
    args = parser.parse_args()

    config = EvalConfig(
        benches=args.bench,
        modes=args.mode,
        out_dir=args.out_dir,
        classic_timeout_s=args.classic_timeout,
        ai_timeout_s=args.ai_timeout,
        max_backtracks=args.max_backtracks,
        max_faults=args.max_faults,
        seeds=args.seed or [0],
        model_path=args.model,
        random_init=args.random_init,
        device=args.device,
        use_deepgate=args.use_deepgate,
        enable_rl=args.enable_rl,
        multi_path=not args.single_path,
        sat_head=not args.disable_sat_head,
        split_config=args.split_config,
    )
    result = run_evaluation(config)
    label = "RANDOM-INIT" if result["random_init"] else "CHECKPOINT"
    print(f"[{label}] wrote {args.out_dir}")
    print(json.dumps(result["summaries"], indent=2))


if __name__ == "__main__":
    main()

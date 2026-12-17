#!/usr/bin/env python3
"""Run Phase 4 in a dedicated, resumable output directory."""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["xgboost", "mlp", "dkvmn", "sakt", "akt"])
    parser.add_argument("--experiment", choices=["EXP02", "EXP04", "EXP05"])
    parser.add_argument("--output", type=Path, default=HERE / "outputs")
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--budget-minutes", type=float, default=0)
    parser.add_argument("--resume", action="store_true", help="Explicit resume; checkpoint reuse is also the default.")
    exclusive = parser.add_mutually_exclusive_group()
    exclusive.add_argument("--train-only", action="store_true")
    exclusive.add_argument("--summary-only", action="store_true")
    parser.add_argument("--zip", type=Path)
    args = parser.parse_args()
    if args.experiment and args.model not in (None, "xgboost", "mlp"):
        parser.error("--experiment selects a tabular run")
    if args.budget_minutes < 0:
        parser.error("--budget-minutes must be nonnegative")
    import json
    cfg = json.loads(args.config.read_text())
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = str(cfg["threads"])
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/edubrain-phase4-mpl")
    import traceback

    import torch
    from threadpoolctl import threadpool_limits

    from core import RUNS, Context, Control, Pause, dump, load, require, verified_fit
    from common import lock, now
    from train_kt import train_kt
    from train_tabular import train_tabular

    resolved = args.output.resolve()
    root = HERE.parents[1]
    require(resolved != HERE and (not resolved.is_relative_to(root) or resolved.is_relative_to(HERE / "outputs")
                                or resolved.is_relative_to(HERE / "runs")), "Use Phase 4 outputs/ or runs/ or a dedicated external directory")
    control = Control(args.budget_minutes)
    torch.set_num_threads(cfg["threads"])
    torch.set_num_interop_threads(1)
    # PyTorch 2.5 embeds this string subclass in the recorded runtime contract.
    with (lock(resolved), threadpool_limits(limits=cfg["threads"]),
          torch.serialization.safe_globals([torch.torch_version.TorchVersion])):
        ctx = Context(resolved, args.config)
        run_state = resolved / "results" / "JOB_STATUS.json"
        states = load(run_state) if run_state.exists() else {}
        if not args.summary_only:
            stop = False
            for model, experiments in RUNS.items():
                for exp in experiments:
                    if stop or (args.model and args.model != model) or (args.experiment and args.experiment != exp):
                        continue
                    key = f"{model}/{exp}"
                    try:
                        if verified_fit(ctx, model, exp):
                            ctx.log(f"SKIP VERIFIED {model} {exp}")
                            states[key] = {"status": "FITTED", "updated_at": now()}
                            continue
                        control.check()
                        states[key] = {"status": "RUNNING", "updated_at": now()}
                        dump(run_state, states)
                        ctx.log(f"START {model} {exp}")
                        (train_tabular if model in ("xgboost", "mlp") else train_kt)(ctx, model, exp, control)
                        states[key] = {"status": "FITTED", "updated_at": now()}
                    except Pause as exc:
                        ctx.log(f"PAUSED {model} {exp}: {exc}")
                        states[key] = {"status": "PARTIAL", "reason": str(exc), "updated_at": now()}
                        stop = True
                    except Exception as exc:
                        states[key] = {"status": "FAILED", "reason": type(exc).__name__, "updated_at": now()}
                        ctx.log(f"FAILED {model} {exp}: {type(exc).__name__}")
                        traceback.print_exc()
                    finally:
                        dump(run_state, states)
        if args.train_only:
            fits = sum(state["status"] == "FITTED" for state in states.values())
            ctx.log(f"TRAIN-ONLY {fits}/9 fits recorded. Benchmark evaluation pending.")
            return 0 if fits == 9 else 2
        from evaluation import evaluate
        from summarize_results import summarize
        from validate_phase4 import validate
        entries = evaluate(ctx)
        verification = validate(ctx, entries)
        bundle = args.zip or (root / "EduBrain_Phase4_Review.zip" if resolved == HERE / "outputs"
                              else resolved / "EduBrain_Phase4_Review.zip")
        bundle = bundle.resolve()
        require(bundle == root / "EduBrain_Phase4_Review.zip"
                or (bundle.suffix == ".zip" and bundle.is_relative_to(resolved)),
                "Review ZIP must be the standard project ZIP or inside the selected output directory")
        status = summarize(ctx, entries, verification, bundle)
        ctx.log(f"PHASE 4 {status}")
        return 0 if status == "COMPLETE" else 2


if __name__ == "__main__":
    sys.exit(main())

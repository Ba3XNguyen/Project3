#!/usr/bin/env python3
"""Resume the sequential training, evaluation, validation and reporting workflow."""
import argparse
import traceback
from pathlib import Path

from analyze_features import analyze
from common import DEFAULT_CONFIG, HERE, Run, dump, load, lock, now
from evaluate import evaluate
from plot_results import plots
from reports import reports
from train_models import train
from validate_phase2 import validate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    run = Run(args.out, args.config)
    try:
        if args.validate_only:
            with lock(run.out):
                validate(run)
            return 0
        completed = run.results / "PHASE2_RESULTS.json"
        if completed.exists() and load(completed).get("status") == "COMPLETE":
            with lock(run.out):
                validate(run)
            return 0
        train(run)
        evaluate(run)
        with lock(run.out):
            verification = validate(run)
            analyze(run)
            plots(run)
            reports(run, verification)
        run.log("Phase 2 COMPLETE")
        return 0
    except Exception as error:
        run.logs.mkdir(parents=True, exist_ok=True)
        with (run.logs / "error.log").open("a", encoding="utf-8") as stream:
            stream.write(traceback.format_exc())
        if not args.validate_only:
            fits = sorted((run.results / "fits").glob("*.json"))
            dump(run.results / "PHASE2_RESULTS.json", {
                "status": "PARTIAL" if fits else "FAILED", "timestamp": now(),
                "successful_fit_ids": [p.stem for p in fits], "error": str(error),
            })
        run.log(f"Phase 2 error: {error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

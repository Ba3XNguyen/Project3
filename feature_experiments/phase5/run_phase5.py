#!/usr/bin/env python3
"""Run validated Non-Skill Builder fits, Skill Builder seed replicates and reporting."""
import argparse
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="all", choices=("all", "prepare", "non-skill", "multi-seed", "bootstrap",
                                                         "calibration", "evaluate", "validate", "summarize"))
    parser.add_argument("--output", type=Path, default=HERE / "outputs")
    parser.add_argument("--config", type=Path, default=HERE / "config.json")
    parser.add_argument("--model", choices=("LR", "RF", "xgboost", "mlp"))
    parser.add_argument("--experiment", choices=("EXP02", "EXP05"))
    parser.add_argument("--seed", type=int, choices=(42, 43, 44))
    parser.add_argument("--budget-minutes", type=float, default=0)
    parser.add_argument("--resume", action="store_true", help="Resume is enabled by default.")
    args = parser.parse_args(argv)
    root = HERE.parents[1]
    output = args.output.resolve()
    if output.is_relative_to(root) and not (output.is_relative_to(HERE / "outputs")
                                          or output.is_relative_to(HERE / "runs")):
        parser.error("Choose Phase 5 outputs/ or runs/ or a dedicated external directory")
    if args.budget_minutes < 0:
        parser.error("Budget must be nonnegative")
    if args.task not in ("all", "non-skill", "multi-seed") and any((args.model, args.experiment, args.seed)):
        parser.error("Fit filters require a training task")

    import json
    from traceback import print_exc

    n = json.loads(args.config.read_text())["threads"]
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[key] = str(n)
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/edubrain-phase5-mpl")
    sys.dont_write_bytecode = True

    import torch
    from threadpoolctl import threadpool_limits

    from phase5_core import NON, SKILL, Control, Pause, Workspace, dump, load, require, sha
    from common import lock
    from core import verified_fit
    from prepare_non_skill import prepare
    from train_phase5 import fit

    control = Control(args.budget_minutes)
    torch.set_num_threads(n)
    torch.set_num_interop_threads(1)
    with (lock(output), threadpool_limits(limits=n),
          torch.serialization.safe_globals([torch.torch_version.TorchVersion])):
        ws = Workspace(output, args.config)
        if args.task in ("all", "prepare", "non-skill"):
            prepare(ws.ns, ws.log)
        if args.task == "prepare":
            return 0
        statefile = ws.results / "JOB_STATUS.json"
        statuses = load(statefile) if statefile.exists() else {}
        if args.task in ("all", "non-skill", "multi-seed"):
            probe = args.task == "all" and not any((args.model, args.experiment, args.seed))
            before = {}
            skipped = 0
            if probe:
                tracked = sorted([*(output / "models").glob("*/*"), *(output / "predictions").glob("*/*.csv.gz")])
                before = {str(path.relative_to(output)): sha(path) for path in tracked if path.is_file()}
            for item in ws.fit_plan:
                cohort, model, exp, seed = item
                if (args.task == "non-skill" and cohort != NON or args.task == "multi-seed" and cohort != SKILL
                        or args.model and model != args.model or args.experiment and exp != args.experiment
                        or args.seed and seed != args.seed):
                    continue
                job = ws.job(*item)
                try:
                    if verified_fit(job, model, exp):
                        ws.log(f"SKIP VERIFIED {job.id}")
                        statuses[job.id] = "FITTED"
                        skipped += 1
                        continue
                    control.check()
                    statuses[job.id] = "RUNNING"
                    dump(statefile, statuses)
                    ws.log(f"START {job.id}")
                    fit(job, control)
                    statuses[job.id] = "FITTED"
                except Pause as exc:
                    statuses[job.id] = "PARTIAL"
                    ws.log(f"PAUSED {job.id} {exc}")
                    break
                except Exception as exc:
                    statuses[job.id] = "FAILED"
                    ws.log(f"FAILED {job.id} {type(exc).__name__}")
                    print_exc()
                finally:
                    dump(statefile, statuses)
            if probe and skipped == len(ws.fit_plan):
                after = {name: sha(output / name) for name in before}
                require(before == after, "Resume changed a protected fit or prediction")
                dump(ws.results / "RESUME_VERIFICATION.json",
                     {"status": "PASSED", "verified_skips": skipped, "files": len(after), "sha256": after})
                ws.log(f"RESUME VERIFIED {skipped} fits {len(after)} unchanged files")
            if args.task != "all":
                return 0 if all(statuses.get(ws.job(*item).id) == "FITTED" for item in ws.fit_plan
                                if (item[0] == (NON if args.task == "non-skill" else SKILL))
                                and (not args.model or item[1] == args.model)
                                and (not args.experiment or item[2] == args.experiment)
                                and (not args.seed or item[3] == args.seed)) else 2

        from evaluate_phase5 import evaluate
        from robustness import analyze
        from report_phase5 import summarize
        from validate_phase5 import validate

        if args.task in ("bootstrap", "calibration"):
            analyze(ws, args.task)
            return 0
        entries = evaluate(ws)
        if args.task == "evaluate":
            return 0 if len(entries["fits"]) == len(ws.fit_plan) else 2
        analyze(ws, "both")
        verification = validate(ws, entries, full=args.task in ("all", "validate"))
        status = summarize(ws, entries, verification)
        ws.log(f"PHASE 5 {status}")
        return 0 if status == "COMPLETE" else 2


if __name__ == "__main__":
    sys.exit(main())

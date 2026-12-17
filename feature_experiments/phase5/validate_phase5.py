#!/usr/bin/env python3
"""Rebuild Phase 5 evidence and validate trained checkpoints and diagnostics."""
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
import torch

from phase5_core import METRICS, NON, SKILL, load, require, sha
from prepare_non_skill import check_prepared


def verify_fit(job, fit):
    from evaluate_phase5 import check_prediction, load_predict, same_metrics
    from train_phase5 import Phase5Tabular

    name, exp = fit["model"], fit["experiment"]
    task = Phase5Tabular(job, "mlp" if name == "LR" else name, exp)
    prep, steps = fit["preprocessing"], fit["history"]
    require(task.policy == prep and hashlib.sha256(json.dumps(prep, sort_keys=True).encode()).hexdigest()
            == fit["preprocessing_sha256"], "Train-only preprocessing did not reproduce")
    require(all(v["n_train"] == len(job.targets["train"]) for v in prep["transform"]["stats"].values()),
            "Scaler sample size differs from train")
    width = (169 if job.cohort == NON else 101) + (10 if exp == "EXP02" else 24)
    require(len(prep["encoded_features"]) == width and not {"user_id", "order_id", "event_id", "correct"}
            & set(prep["transform"]["predictors"]), "Invalid feature width or target leakage")
    if name in ("xgboost", "mlp"):
        require(min(steps, key=lambda row: (-row["val_auc"], row["val_log_loss"], row["step"]))["step"]
                == fit["best_step"], "Checkpoint not selected by validation")
        folder = job.run_folder(name, exp)
        if name == "xgboost":
            from xgboost import Booster

            state = joblib.load(folder / "latest.joblib")
            booster = Booster(model_file=state["raw"], params={"nthread": job.cfg["threads"]})
            require(booster.num_boosted_rounds() == fit["steps"], "Latest XGBoost rounds differ")
        else:
            state = torch.load(folder / "latest.pt", weights_only=True)
            require(state["optimizer"]["param_groups"] and isinstance(state["rng"], torch.Tensor)
                    and state["batch_cursor"] == 0 and state["epoch"] == fit["steps"] + 1,
                    "Latest neural checkpoint cannot resume")
        require(state["complete"] and state["contract"] == fit["contract"] and state["preprocessing"] == prep
                and state["best_step"] == fit["best_step"] and state["history"] == steps, "Latest artifact differs")
    measured, stored = check_prediction(job, "validation", fit["validation_sha256"])
    restored, _ = load_predict(job, fit, "validation")
    np.testing.assert_allclose(stored, restored, rtol=0, atol=1e-7)
    same_metrics(measured, fit["validation"], job.id, epsilon=1e-12)


def check_table(path, expected):
    disk = pd.read_csv(path, float_precision="round_trip")
    pd.testing.assert_frame_equal(disk, pd.DataFrame(expected), check_dtype=False, rtol=1e-12, atol=1e-12)


def validate(ws, entries, full=False):
    from evaluate_phase5 import check_prediction, digest, load_predict
    from robustness import bootstrap, calibration

    ws.recheck()
    prepared = check_prepared(ws.ns, full=full) if ws.ns.exists() else None
    resume = ws.results / "RESUME_VERIFICATION.json"
    if resume.exists():
        receipt = load(resume)
        require(receipt["status"] == "PASSED"
                and all(sha(ws.out / name) == expected for name, expected in receipt["sha256"].items()),
                "Resume checksum evidence differs")
    for key, (item, batch) in entries["chosen"].items():
        cohort = batch["cohort"]
        fit = entries["fits"][key]
        job = ws.job(cohort, item["model"], item["experiment"], item["seed"])
        gate = entries["gate"][key]
        require(batch["frozen_at"] < gate["started_at"] < gate["finished_at"]
                and gate["selection_sha256"] == sha(ws.results / f"selection_{cohort}.json")
                and gate["entry_sha256"] == digest(item), "Test freeze evidence differs")
        measured, p = check_prediction(job, "test", gate["prediction_sha256"])
        restored, _ = load_predict(job, fit, "test")
        np.testing.assert_allclose(p, restored, rtol=0, atol=1e-7)
        row = next(row for row in entries["runs"] if row["run_id"] == key)
        require(all(abs(measured[field] - row["test"][field]) < 1e-12 for field in METRICS), "Test metric differs")
    checks = {"protected_files": len(ws.protected), "prepared": prepared is not None,
              "independent_full_causal_replay": bool(prepared and full),
              "checkpoint_validation_runs": len(entries["fits"]), "checkpoint_test_runs": len(entries["chosen"]),
              "historical_skill_models": len(entries["skill"]),
              "historical_non_skill_models": sum(r["origin"] == "historical" for r in entries["non"]),
              "bootstrap_contrasts": 0, "calibration_rows": 0, "calibration_bins": 0,
              "resume_reuse": load(resume)["verified_skips"] if resume.exists() else None}
    b = ws.results / "BOOTSTRAP_COMPARISON.csv"
    c = ws.results / "CALIBRATION_METRICS.csv"
    if b.exists():
        expected = bootstrap(ws, validate_reference=True)
        check_table(b, expected)
        checks["bootstrap_contrasts"] = len(expected)
    if c.exists():
        expected, bins = calibration(ws, validate_reference=True)
        check_table(c, expected)
        check_table(ws.results / "CALIBRATION_BINS.csv", bins)
        checks.update(calibration_rows=len(expected), calibration_bins=len(bins))
    complete = (checks["prepared"] and checks["checkpoint_validation_runs"] == 14
                and checks["checkpoint_test_runs"] == 8 and checks["historical_skill_models"] == 10
                and checks["historical_non_skill_models"] == 3 and checks["bootstrap_contrasts"] == 5
                and checks["calibration_rows"] == 9 and not entries["rejected"])
    return {"status": "PASSED" if complete else "PARTIAL", "checks": checks, "rejected": entries["rejected"]}


if __name__ == "__main__":
    import sys

    from run_phase5 import main

    sys.exit(main(["--task", "validate", *sys.argv[1:]]))

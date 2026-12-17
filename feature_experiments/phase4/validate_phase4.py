#!/usr/bin/env python3
"""Independent Phase 4 verification using frozen data, saved predictions and checkpoints."""
import hashlib
import json

import joblib
import numpy as np
import torch

from core import EXPS, META, RUNS, compare_targets, input_hashes, load, metrics, read_csv, require, sha
from model_adapters import sequence_smoke
from sequence_dataset import Sequences
from train_tabular import TabularTask


def validate_prediction(ctx, fit, split, tolerance=1e-7):
    from evaluation import checkpoint_predict, same_metrics

    name, exp = fit["model"], fit["experiment"]
    frame = read_csv(ctx.pred_path(name, exp, split))
    expected = ctx.targets[split]
    compare_targets(frame, expected)
    p = frame.p_correct.to_numpy()
    actual = metrics(expected.correct.to_numpy(), p, ctx.cfg)
    require((frame.predicted_label == (p >= ctx.cfg["threshold"]).astype(int)).all()
            and frame.model_name.eq(name).all() and frame.experiment_id.eq(exp).all() and frame.split.eq(split).all(),
            f"Prediction file metadata or threshold mismatch: {name}/{exp}/{split}")
    calculated, _ = checkpoint_predict(ctx, fit, split)
    np.testing.assert_allclose(p, calculated, rtol=0, atol=tolerance)
    if split == "validation":
        same_metrics(actual, fit[split], f"{name}/{exp}/{split}", epsilon=1e-12)
    return actual


def validate_latest(ctx, fit):
    name, exp = fit["model"], fit["experiment"]
    folder = ctx.run_folder(name, exp)
    if name == "xgboost":
        from xgboost import Booster

        state = joblib.load(folder / "latest.joblib")
        full = Booster(model_file=state["raw"], params={"nthread": ctx.cfg["threads"]})
        require(full.num_boosted_rounds() == fit["steps"], "Latest booster round count differs")
    else:
        state = torch.load(folder / "latest.pt", weights_only=True)
        require(state["epoch"] == fit["steps"] + 1 and state["batch_cursor"] == 0
                and isinstance(state["rng"], torch.Tensor) and state["optimizer"]["param_groups"],
                "Latest neural state lacks resume evidence")
        best = torch.load(folder / fit["checkpoint"], weights_only=True)
        require(all(torch.equal(value, best["model"][key]) for key, value in state["best_model"].items()),
                "Latest checkpoint and inference best tensors differ")
    require(state["complete"] and state["contract"] == ctx.job_contract(name, exp)
            and state["preprocessing"] == fit["preprocessing"] and state["history"] == fit["history"]
            and state["best_step"] == fit["best_step"], "Latest checkpoint resume metadata differs")


def validate_fit(ctx, fit):
    name, exp = fit["model"], fit["experiment"]
    prep = fit["preprocessing"]
    require(hashlib.sha256(json.dumps(prep, sort_keys=True).encode()).hexdigest() == fit["preprocessing_sha256"],
            "Preprocessing hash mismatch")
    if name in ("xgboost", "mlp"):
        count = dict(zip(EXPS, (111, 121, 125)))[exp]
        from_train = TabularTask(ctx, name, exp)
        require(prep == from_train.policy and len(prep["encoded_features"]) == count
                and not set(META) & set(prep["transform"]["predictors"]), "Invalid train-only preprocessing")
        require(all(v["n_train"] == ctx.statistics["train"]["targets"]
                    for v in prep["transform"]["stats"].values()), "Scaling sample size differs")
    else:
        smoke = load(ctx.run_folder(name, exp) / "smoke.json")
        require(smoke["status"] == "PASSED" and len(smoke["checks"]) == 10
                and all(smoke["targets"][s] == ctx.statistics[s]["targets"] for s in smoke["targets"]),
                "Smoke-test evidence missing")
        repeats = sequence_smoke(ctx, name, Sequences(ctx, name))
        require(repeats == smoke, "Reproduced causal smoke tests differ")
    history = fit["history"]
    require(len(history) == fit["steps"] and [row["step"] for row in history] == list(range(1, fit["steps"] + 1)),
            "Checkpoint training history differs")
    highest = min(history, key=lambda row: (-row["val_auc"], row["val_log_loss"], row["step"]))
    require(highest["step"] == fit["best_step"] and abs(highest["val_auc"] - fit["validation"]["auc"]) < 1e-6,
            "Checkpoint epoch was not selected on validation AUC")
    validate_latest(ctx, fit)
    validate_prediction(ctx, fit, "validation")


def validate(ctx, entries):
    from evaluation import NAMES, digest, fit_rank, same_metrics, selection_entry

    guard = input_hashes()
    require(guard == ctx.sources, "Historical artifacts changed during execution")
    status = {"checks": {"protected_source_checksums": len(guard), "learner_disjoint_splits": True,
                         "skill_mapping_train_only": len(ctx.skill),
                         "validation_checkpoint_predictions": len(entries["fits"]),
                         "latest_resume_checkpoint_metadata": len(entries["fits"]),
                         "historical_predictions_both_splits": 5},
              "tests": {}, "rejected": entries["rejected"]}
    for name, (batch, item, fit) in entries["selected"].items():
        predeclared = min((entries["fits"][name, exp] for exp in RUNS[name]), key=fit_rank)
        require(item == selection_entry(ctx, predeclared), "Dirty selection rank")
        exp = fit["experiment"]
        gate = entries["gate"][f"{name}/{exp}"]
        snapshot = ctx.results / f"selection_freeze_{batch['batch']:02d}.json"
        require(batch["frozen_at"] < gate["started_at"] < gate["finished_at"]
                and load(snapshot) == batch and sha(snapshot) == gate["selection_sha256"]
                and digest(item) == gate["selection_entry_sha256"]
                and sha(ctx.pred_path(name, exp, "test")) == gate["prediction_sha256"], "Invalid test gate evidence")
        actual = validate_prediction(ctx, fit, "test")
        measured = next(row["test"] for row in entries["rows"] if row["model_name"] == NAMES[name])
        same_metrics(actual, measured, name, epsilon=1e-12)
        status["tests"][name] = {"targets": actual["targets"], "checkpoint_probability_atol": 1e-7,
                                 "selection_preceded_test": True, "metrics_recomputed": True}
    complete = not entries["rejected"] and len(entries["fits"]) == 9 and len(status["tests"]) == 5
    return {**status, "status": "PASSED" if complete else "PARTIAL"}


if __name__ == "__main__":
    import sys
    from run_phase4 import main

    sys.argv.append("--summary-only")
    sys.exit(main())

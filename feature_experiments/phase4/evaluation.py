"""Bind test evaluation to immutable validation selections."""
import hashlib
import json
import time
from types import SimpleNamespace

import joblib
import torch

from common import CORRECTED, LEGACY, MAIN_METRICS
from core import P2, RUNS, compare_targets, dump, load, metrics, now, read_csv, require, sha, verified_fit, write_csv
from evaluate import evaluate_historical
from train_kt import KTTask
from train_tabular import TabularTask

NAMES = {"xgboost": "XGBoost", "mlp": "MLP", "dkvmn": "DKVMN", "sakt": "SAKT", "akt": "AKT"}
NEW = {name: ("Tabular" if key in ("xgboost", "mlp") else "KT") for key, name in NAMES.items()}
METRICS = (*MAIN_METRICS, "average_precision")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def same_metrics(actual, expected, name, epsilon=2e-7):
    require(all(abs(actual[key] - expected[key]) < epsilon for key in METRICS if key in expected)
            and actual["targets"] == expected["targets"], f"Recomputed metrics disagree: {name}")


def checkpoint_predict(ctx, fit, split):
    name, exp = fit["model"], fit["experiment"]
    path = ctx.run_folder(name, exp) / fit["checkpoint"]
    require(sha(path) == fit["checkpoint_sha256"], "Checkpoint checksum mismatch")
    if name == "xgboost":
        from xgboost import Booster
        state = joblib.load(path)
        booster = Booster(model_file=state["raw"], params={"nthread": ctx.cfg["threads"]})
        task = TabularTask(ctx, name, exp, fit["preprocessing"])
        require(state["classes"] == [0, 1] and booster.num_boosted_rounds() == fit["best_step"],
                "Invalid XGBoost class mapping or trimmed booster")
        matrix, _ = task.matrix(split)

        def inference():
            return booster.inplace_predict(matrix)
    else:
        state = torch.load(path, weights_only=True)
        task = TabularTask(ctx, name, exp, fit["preprocessing"]) if name == "mlp" else KTTask(ctx, name)
        if name != "mlp":
            require(task.data.policy == fit["preprocessing"], "Restored sequence policy differs")
            task.data.windows(split)
        else:
            task.matrix(split)
        model = task.create()
        model.load_state_dict(state["model"])

        def inference():
            return task.predict(model, split)
    require(state["contract"] == fit["contract"] and state["preprocessing"] == fit["preprocessing"]
            and state["step"] == fit["best_step"], "Checkpoint metadata mismatch")
    tick = time.perf_counter()
    probability = inference()
    return probability, time.perf_counter() - tick


def fit_rank(fit):
    return (-fit["validation"]["auc"], fit["validation"]["log_loss"],
            len(fit["preprocessing"].get("encoded_features", [])), fit["experiment"])


def selection_entry(ctx, winner):
    name, exp = winner["model"], winner["experiment"]
    folder = ctx.run_folder(name, exp)
    prep = winner["preprocessing"]
    return {"model": name, "experiment": exp,
            "inputs": prep.get("groups", {k: prep[k] for k in ("predictors", "context", "overlap", "padding_token")
                                          if k in prep and "groups" not in prep}),
            "hyperparameters": winner["contract"]["params"], "seed": ctx.cfg["seed"],
            "validation": winner["validation"], "best_step": winner["best_step"],
            "fit_sha256": sha(folder / "fit.json"), "checkpoint_sha256": winner["checkpoint_sha256"],
            "preprocessing_sha256": winner["preprocessing_sha256"], "validation_sha256": winner["validation_sha256"],
            "dataset_manifest_sha256": sha(ctx.results / "RUN_MANIFEST.json")}


def freeze(ctx, fits):
    path = ctx.results / "SELECTION_MANIFEST.json"
    archive = load(path) if path.exists() else {"selection_rule": ctx.cfg["selection_rule"], "batches": []}
    selected = {}
    for batch in archive["batches"]:
        snapshot = ctx.results / f"selection_freeze_{batch['batch']:02d}.json"
        require(load(snapshot) == batch and batch["selection_rule"] == ctx.cfg["selection_rule"],
                "Selection snapshot differs")
        for entry in batch["entries"]:
            name = entry["model"]
            require(name not in selected and all((name, exp) in fits for exp in RUNS[name]), "Frozen family differs")
            winner = min((fits[name, exp] for exp in RUNS[name]), key=fit_rank)
            require(entry == selection_entry(ctx, winner), "Frozen validation evidence changed")
            selected[name] = (batch, entry, winner)
    next_entries = []
    for name, exps in RUNS.items():
        if name not in selected and all((name, exp) in fits for exp in exps):
            winner = min((fits[name, exp] for exp in exps), key=fit_rank)
            next_entries.append(selection_entry(ctx, winner))
    if next_entries:
        batch = {"batch": len(archive["batches"]) + 1, "frozen_at": now(),
                 "selection_rule": ctx.cfg["selection_rule"], "entries": next_entries}
        snapshot = ctx.results / f"selection_freeze_{batch['batch']:02d}.json"
        if snapshot.exists():
            saved = load(snapshot)
            require({k:v for k,v in saved.items() if k != "frozen_at"}
                    == {k:v for k,v in batch.items() if k != "frozen_at"}, "Orphan freeze differs")
            batch = saved
        else:
            dump(snapshot, batch)
        archive["batches"].append(batch)
        dump(path, archive)
        for entry in next_entries:
            name, exp = entry["model"], entry["experiment"]
            selected[name] = (batch, entry, fits[name, exp])
        ctx.log("FROZEN validation winners " + ", ".join(f"{e['model']}/{e['experiment']}" for e in next_entries))
    elif not path.exists():
        dump(path, archive)
    return selected


def aligned(ctx, path, split):
    expected = ctx.targets[split]
    frame = read_csv(path).rename(columns={"label": "correct", "probability": "p_correct"})
    if "order_id" not in frame:
        frame["order_id"] = frame.event_id.map(expected.set_index("event_id").order_id)
    compare_targets(frame, expected, ordered=False)
    return frame.set_index("event_id").loc[expected.event_id].p_correct.to_numpy()


def historical(ctx):
    # Retrace the archived selections and recompute from their stored probabilities.
    corrected = load(CORRECTED / "metrics.json")
    seed = corrected["selected_seed"]
    dkt = next(r for r in corrected["dkt_seed_runs"] if r["seed"] == seed)
    baseline = load(LEGACY / "metrics.json")["metrics"]
    old_freeze = load(P2 / "results/SELECTION_MANIFEST.json")
    old_gate = load(P2 / "results/TEST_EVALUATION.json")
    require(old_gate["selection_manifest_sha256"] == sha(P2 / "results/SELECTION_MANIFEST.json"),
            "Historical tabular selection changed")
    _, probs = evaluate_historical(SimpleNamespace(config=ctx.cfg), ctx.targets["test"])
    ref = [
        ("Skill-frequency", "Phase 2B run3", "Baseline", LEGACY / "predictions_baseline_validation.csv",
         baseline["baseline_validation"], None, None, None),
        ("BKT corrected", "Phase 2C", "KT", CORRECTED / "predictions_bkt_validation.csv",
         corrected["bkt"]["validation"], CORRECTED / "bkt_parameters.csv", None, None),
        ("DKT-LSTM", f"Phase 2C seed {seed}", "KT", CORRECTED / f"predictions_dkt_seed{seed}_validation.csv",
         dkt["validation"], CORRECTED / f"dkt_seed{seed}.ckpt", dkt["runtime_seconds"], dkt["best_epoch"]),
    ]
    for family, name in (("LR", "Logistic Regression"), ("RF", "Random Forest")):
        picked = old_freeze["winners_by_family"][family]
        run = picked["fit_run_id"]
        record = load(P2 / "results/fits" / f"{run}.json")
        score = old_gate["predictions"][run]
        test_path = P2 / score["path"]
        val_path = P2 / record["predictions_path"]
        checkpoint = P2 / record["model_path"]
        require(sha(test_path) == score["sha256"] and sha(val_path) == record["predictions_sha256"]
                and sha(checkpoint) == record["model_sha256"], "Historical tabular checksums differ")
        p = aligned(ctx, test_path, "test")
        ref.append((name, picked["experiment_id"], "Tabular", val_path, picked, checkpoint, picked["fit_seconds"], None))
        probs[name] = p
        reported = read_csv(P2 / "results/TEST_METRICS.csv")
        selected = reported[(reported.model_name == family) & (reported.experiment_id == picked["experiment_id"])].iloc[0]
        same_metrics(metrics(ctx.targets["test"].correct.to_numpy(), p, ctx.cfg), selected, name)
    rows = []
    for name, exp, group, path, val, checkpoint, runtime, best in ref:
        validation = metrics(ctx.targets["validation"].correct.to_numpy(), aligned(ctx, path, "validation"), ctx.cfg)
        same_metrics(validation, val, name)
        test = metrics(ctx.targets["test"].correct.to_numpy(), probs[name], ctx.cfg)
        rows.append({"model_name": name, "experiment": exp, "group": group, "origin": "historical",
                     "status": "VERIFIED", "validation": validation, "test": test, "fit_seconds": runtime,
                     "checkpoint_bytes": checkpoint.stat().st_size if checkpoint else None,
                     "best_step": best, "inference_seconds": None})
    return rows, probs


def evaluate(ctx):
    from validate_phase4 import validate_fit

    fits, rejected = {}, {}
    states_path = ctx.results / "JOB_STATUS.json"
    states = load(states_path) if states_path.exists() else {}
    for name, exps in RUNS.items():
        for exp in exps:
            try:
                if fit := verified_fit(ctx, name, exp):
                    validate_fit(ctx, fit)
                    fits[name, exp] = fit
            except Exception as exc:
                rejected[f"{name}/{exp}"] = str(exc)
                ctx.log(f"VALIDATOR REJECTED {name} {exp}: {type(exc).__name__}")
    selected = freeze(ctx, fits)
    gate_path = ctx.results / "TEST_GATE.json"
    gate = load(gate_path) if gate_path.exists() else {}
    new_rows, new_probs = [], {}
    for name, label in NAMES.items():
        base = {"model_name": label, "group": NEW[label], "origin": "Phase 4"}
        if name not in selected:
            failures = [key for key in rejected if key.startswith(f"{name}/")]
            new_rows.append({**base, "experiment": None, "status": "FAILED" if failures else "PARTIAL",
                             "validation": None, "test": None})
            continue
        batch, entry, fit = selected[name]
        exp = fit["experiment"]
        snapshot = ctx.results / f"selection_freeze_{batch['batch']:02d}.json"
        key = f"{name}/{exp}"
        path = ctx.pred_path(name, exp, "test")
        if key not in gate:
            gate[key] = {"started_at": now(), "selection_sha256": sha(snapshot), "state": "STARTED",
                         "selection_entry_sha256": digest(entry)}
            dump(gate_path, gate)
        record = gate[key]
        require(record["started_at"] > batch["frozen_at"] and record["selection_sha256"] == sha(snapshot)
                and record["selection_entry_sha256"] == digest(entry), "Test gate invalid")
        if record["state"] == "COMPLETE":
            require(sha(path) == record["prediction_sha256"], "Test prediction checksum mismatch")
            p = aligned(ctx, path, "test")
        else:
            p, seconds = checkpoint_predict(ctx, fit, "test")
            _, checksum = ctx.predictions(name, exp, "test", p)
            record.update(state="COMPLETE", prediction_sha256=checksum, inference_seconds=seconds, finished_at=now())
            dump(gate_path, gate)
            ctx.log(f"TEST {name} {exp} on {len(p)} frozen targets")
        test = metrics(ctx.targets["test"].correct.to_numpy(), p, ctx.cfg)
        new_rows.append({**base, "experiment": exp, "status": "VERIFIED", "validation": fit["validation"],
                         "test": test, "fit_seconds": fit["fit_seconds"], "checkpoint_bytes": fit["checkpoint_bytes"],
                         "best_step": fit["best_step"], "steps": fit["steps"],
                         "inference_seconds": record["inference_seconds"], "device": fit["device"]})
        new_probs[label] = p
    history, probs = historical(ctx)
    return {"fits": fits, "rejected": rejected, "states": states, "selected": selected, "gate": gate,
            "rows": history + new_rows, "test_probabilities": {**probs, **new_probs}}

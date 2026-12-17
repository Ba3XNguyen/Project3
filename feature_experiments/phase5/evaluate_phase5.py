"""Validate fit evidence and gate each new test evaluation on a frozen plan."""
import time
from types import SimpleNamespace

import joblib
import numpy as np
import torch

from core import verified_fit
from evaluation import aligned, digest, historical as phase4_historical, same_metrics
from phase5_core import (EXPS, FAMILIES, METRICS, NAMES, NON, P4O, SKILL, compare_targets, dump, load,
                         metrics, now, read_csv, require, sha, tag)
from prepare_non_skill import ARCHIVE
from train_phase5 import Phase5Tabular

P4_NAMES = {"xgboost": "XGBoost", "mlp": "MLP", "dkvmn": "DKVMN", "sakt": "SAKT", "akt": "AKT"}


def load_predict(job, fit, split):
    name, exp = job.model, job.exp
    path = job.run_folder(name, exp) / fit["checkpoint"]
    require(sha(path) == fit["checkpoint_sha256"], "Best checkpoint checksum differs")
    task = Phase5Tabular(job, "mlp" if name == "LR" else name, exp, fit["preprocessing"])
    if name in ("LR", "RF"):
        state = joblib.load(path)
        estimator = state["model"]
        require(list(estimator.classes_) == [0, 1], "Class order differs")
        matrix = task.prep.transform(task.frame(split))

        def predict():
            return estimator.predict_proba(matrix)[:, 1]
    elif name == "xgboost":
        from xgboost import Booster

        state = joblib.load(path)
        estimator = Booster(model_file=state["raw"], params={"nthread": job.cfg["threads"]})
        require(state["classes"] == [0, 1] and estimator.num_boosted_rounds() == fit["best_step"],
                "XGBoost class order or best iteration differs")
        matrix, _ = task.matrix(split)

        def predict():
            return estimator.inplace_predict(matrix)
    else:
        state = torch.load(path, weights_only=True)
        estimator = task.create()
        estimator.load_state_dict(state["model"])
        task.matrix(split)

        def predict():
            return task.predict(estimator, split)
    require(state["contract"] == fit["contract"] and state["preprocessing"] == fit["preprocessing"]
            and state["step"] == fit["best_step"], "Checkpoint contract differs")
    tick = time.perf_counter()
    p = predict()
    return p, time.perf_counter() - tick


def check_prediction(job, split, expected_checksums=None):
    path = job.pred_path(job.model, job.exp, split)
    if expected_checksums:
        require(sha(path) == expected_checksums, "Stored prediction checksum differs")
    saved = read_csv(path)
    expected = job.targets[split]
    compare_targets(saved, expected)
    p = saved.p_correct.to_numpy()
    require(saved.dataset.eq(job.cohort).all() and saved.seed.eq(job.seed).all()
            and saved.model_name.eq(job.model).all() and saved.experiment_id.eq(job.exp).all()
            and saved.split.eq(split).all() and saved.predicted_label.eq(p >= job.cfg["threshold"]).all(),
            "Prediction provenance or threshold mismatch")
    return metrics(expected.correct.to_numpy(), p, job.cfg), p


def fit_rank(fit):
    return (-fit["validation"]["auc"], fit["validation"]["log_loss"],
            len(fit["preprocessing"]["encoded_features"]), fit["experiment"])


def selection(ws, fits):
    path = ws.results / "SELECTION_MANIFEST.json"
    archive = load(path) if path.exists() else {"selection_rule": ws.config["selection_rule"], "batches": []}
    require(archive["selection_rule"] == ws.config["selection_rule"], "Selection rule differs")
    entries = {}
    seed = ws.config["non_skill_seed"]
    ns = [tag(NON, m, e, seed) for m in FAMILIES for e in EXPS]
    sb = [tag(*item) for item in ws.fit_plan if item[0] == SKILL]
    ready = {}
    if all(key in fits for key in ns):
        ready[NON] = [min((fits[tag(NON, m, e, seed)] for e in EXPS), key=fit_rank) for m in FAMILIES]
    if all(key in fits for key in sb):
        ready[SKILL] = [fits[key] for key in sb
                       if fits[key]["experiment"] in ws.config["skill_test_plan"][fits[key]["model"]]]

    def plan(records):
        return [{"run_id": f["contract"]["run_id"], "model": f["model"], "experiment": f["experiment"],
                 "seed": f["contract"]["seed"], "hyperparameters": f["contract"]["params"],
                 "fit_sha256": sha(ws.out / "models" / f["contract"]["run_id"] / "fit.json"),
                 "checkpoint_sha256": f["checkpoint_sha256"], "preprocessing_sha256": f["preprocessing_sha256"],
                 "validation_sha256": f["validation_sha256"], "validation": f["validation"],
                 "best_step": f["best_step"], "prepared_manifest_sha256": f["contract"]["prepared_manifest_sha256"]}
                for f in records]

    for batch in archive["batches"]:
        cohort = batch["cohort"]
        snap = ws.results / f"selection_{cohort}.json"
        require(cohort in ready and load(snap) == batch and batch["entries"] == plan(ready[cohort]),
                "Frozen selection or underlying fits differ")
        require(not any(e["run_id"] in entries for e in batch["entries"]), "Duplicate selection")
        entries.update({e["run_id"]: (e, batch) for e in batch["entries"]})
        del ready[cohort]
    for cohort, records in ready.items():
        item = {"cohort": cohort, "frozen_at": now(), "rule": ws.config["selection_rule"], "entries": plan(records),
                "phase4_selection_sha256": sha(P4O / "results/SELECTION_MANIFEST.json")}
        snap = ws.results / f"selection_{cohort}.json"
        if snap.exists():
            orphan = load(snap)
            require({k: v for k, v in orphan.items() if k != "frozen_at"}
                    == {k: v for k, v in item.items() if k != "frozen_at"}, "Orphaned selection mismatch")
            item = orphan
        else:
            dump(snap, item)
        archive["batches"].append(item)
        dump(path, archive)
        entries.update({e["run_id"]: (e, item) for e in item["entries"]})
        ws.log(f"FROZEN {cohort} {len(records)} runs")
    if not path.exists():
        dump(path, archive)
    return entries


def test_selected(ws, selected, fits):
    path = ws.results / "TEST_GATE.json"
    gate = load(path) if path.exists() else {}
    require(set(gate).issubset(selected), "Unexpected historical test entry in Phase 5 gate")
    scores = {}
    for run_id, (entry, batch) in selected.items():
        fit = fits[run_id]
        name, exp = fit["model"], fit["experiment"]
        cohort, seed = batch["cohort"], entry["seed"]
        job = ws.job(cohort, name, exp, seed)
        snap = ws.results / f"selection_{cohort}.json"
        if run_id not in gate:
            gate[run_id] = {"started_at": now(), "selection_sha256": sha(snap), "entry_sha256": digest(entry),
                            "state": "STARTED"}
            dump(path, gate)
        item = gate[run_id]
        require(item["started_at"] > batch["frozen_at"] and item["selection_sha256"] == sha(snap)
                and item["entry_sha256"] == digest(entry), "Test evaluation lacks prior selection freeze")
        if item["state"] == "COMPLETE":
            require(item["finished_at"] > item["started_at"], "Invalid test timing")
            score, _ = check_prediction(job, "test", item["prediction_sha256"])
        else:
            p, infer = load_predict(job, fit, "test")
            score, checksum = job.predictions(name, exp, "test", p)
            item.update(state="COMPLETE", finished_at=now(), prediction_sha256=checksum, inference_seconds=infer)
            dump(path, gate)
            ws.log(f"TEST {run_id} {score['targets']} targets")
        scores[run_id] = score
    if not path.exists():
        dump(path, gate)
    return scores, gate


def non_skill_historical(ws):
    _, _, targets, _, _ = ws.dataset(NON)
    original = load(ARCHIVE / "metrics.json")
    seed = original["selected_seed"]
    best = max(original["dkt_seed_runs"], key=lambda run: run["validation"]["auc"])
    require(best["seed"] == seed and sha(ARCHIVE / f"dkt_seed{seed}.ckpt") == best["checkpoint_sha256"],
            "Historical Non-Skill Builder DKT selection differs")
    models = (("Skill-frequency", "baseline", None, "baseline_statistics.csv", None),
              ("BKT", "bkt", original["bkt_convergence"]["runtime_seconds"], "bkt_parameters.csv", None),
              ("DKT-LSTM", f"dkt_seed{seed}", best["runtime_seconds"], f"dkt_seed{seed}.ckpt", best["best_epoch"]))
    rows = []
    for label, key, seconds, model_file, best_step in models:
        measured = {}
        for split in ("validation", "test"):
            expected = next(x for x in original["rows"] if x["model"] == key and x["split"] == split)
            p = aligned(SimpleNamespace(targets=targets), ARCHIVE / f"predictions_{key}_{split}.csv", split)
            measured[split] = metrics(targets[split].correct.to_numpy(), p, ws.p4cfg)
            same_metrics(measured[split], expected, f"Non-Skill Builder {label}/{split}")
        rows.append({"dataset": NON, "model_name": label, "experiment": key, "origin": "historical",
                     "seed": seed if key.startswith("dkt") else None, "fit_seconds": seconds, "best_step": best_step,
                     "checkpoint_bytes": (ARCHIVE / model_file).stat().st_size, **measured})
    return rows


def skill_historical(ws):
    _, _, targets, _, _ = ws.dataset(SKILL)
    ctx = SimpleNamespace(cfg=ws.p4cfg, targets=targets)
    shared, _ = phase4_historical(ctx)
    p4_rows = {x["model_name"]: x for x in load(P4O / "results/PHASE4_RESULTS.json")["benchmark"]}
    gate = load(P4O / "results/TEST_GATE.json")
    plan = load(P4O / "results/SELECTION_MANIFEST.json")["batches"]
    records = [item for batch in plan for item in batch["entries"]]
    for item in records:
        name, exp = item["model"], item["experiment"]
        label = P4_NAMES[name]
        stored = p4_rows[label]
        require(stored["experiment"] == exp, "Phase 4 result differs from selection")
        status = gate[f"{name}/{exp}"]
        require(status["selection_entry_sha256"] == digest(item), "Phase 4 gate selection differs")
        for split in ("validation", "test"):
            path = P4O / "predictions" / split / f"{name}_{exp}.csv.gz"
            require(sha(path) == (status["prediction_sha256"] if split == "test" else item["validation_sha256"]),
                    "Historical selected prediction differs")
            actual = metrics(targets[split].correct.to_numpy(), aligned(ctx, path, split), ctx.cfg)
            same_metrics(actual, stored[split], label)
        shared.append({**stored, "origin": "Phase 4 (seed 42)", "seed": 42})
    require(len(shared) == 10, "Skill Builder benchmark must have 10 verified methods")
    return [{"dataset": SKILL, **row} for row in shared]


def aggregate_row(fit, score, gate=None):
    data = fit["contract"]
    policy = {"LR": "CSR float64", "RF": "dense float32", "xgboost": "dense float32",
              "mlp": "dense float32"}[fit["model"]]
    return {"run_id": data["run_id"], "dataset": data["dataset"], "model_name": NAMES[fit["model"]],
            "experiment": fit["experiment"], "seed": data["seed"], "origin": "Phase 5",
            "encoded_features": len(fit["preprocessing"]["encoded_features"]), "effective_matrix": policy,
            "fit_seconds": fit["fit_seconds"], "checkpoint_bytes": fit["checkpoint_bytes"],
            "best_step": fit["best_step"], "inference_seconds": gate["inference_seconds"] if gate else None,
            "validation": fit["validation"], "test": score}


def evaluate(ws):
    from validate_phase5 import verify_fit

    fits, rejected = {}, {}
    for item in ws.fit_plan:
        if item[0] == NON and not ws.ns.exists():
            continue
        job = ws.job(*item)
        try:
            fit = verified_fit(job, job.model, job.exp)
            if fit:
                verify_fit(job, fit)
                fits[job.id] = fit
        except Exception as exc:
            rejected[job.id] = str(exc)
            ws.log(f"REJECTED {job.id} {type(exc).__name__}")
    chosen = selection(ws, fits)
    test, gate = test_selected(ws, chosen, fits)
    skill = skill_historical(ws)
    non = non_skill_historical(ws) if ws.ns.exists() else []
    for model in FAMILIES:
        winners = [key for key, fit in fits.items() if key in chosen and fit["contract"]["dataset"] == NON
                   and fit["model"] == model]
        if winners:
            key = winners[0]
            non.append(aggregate_row(fits[key], test[key], gate[key]))
        else:
            non.append({"dataset": NON, "model_name": NAMES[model], "origin": "Phase 5",
                        "experiment": None, "validation": None, "test": None})
    rows = [aggregate_row(fit, test.get(key), gate.get(key)) for key, fit in fits.items()]
    return {"skill": skill, "non": non, "runs": rows, "fits": fits, "chosen": chosen, "gate": gate,
            "rejected": rejected}

#!/usr/bin/env python3
"""Evaluate the frozen test plan and recompute historical metrics from predictions."""
import time

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from common import (
    CORRECTED, LEGACY, MAIN_METRICS, compare_targets, dump, load, lock, metrics, now,
    prediction_frame, read_csv, require, sha, write_csv,
)
from preprocess import probability


def frozen_selection(run):
    selection = load(run.freeze_path)
    require(selection["config_sha256"] == sha(run.config_path)
            and selection["run_manifest_sha256"] == sha(run.manifest_path)
            and selection["validation_sha256"] == sha(run.results / "VALIDATION_METRICS.csv"),
            "Frozen selection provenance differs")
    manifest = load(run.manifest_path)
    require(manifest["status"] == "FROZEN" and manifest["provenance"] == run.provenance(),
            "Config, code, environment or source changed after the freeze")
    entries = selection["test_plan"]
    require(len(entries) == 2 * len(run.contract["experiments"])
            and {(e["model_name"], e["experiment_id"]) for e in entries}
            == {(m, exp) for m in ("LR", "RF") for exp in run.contract["experiments"]},
            "Frozen test plan coverage invalid")
    for entry in entries:
        journal = run.results / "fits" / f"{entry['fit_run_id']}.json"
        require(sha(run.out / entry["model_path"]) == entry["model_sha256"]
                and sha(journal) == entry["fit_journal_sha256"],
                "Frozen checkpoint or journal checksum mismatch")
    return selection


def evaluate_historical(run, test):
    archived = load(CORRECTED / "metrics.json")
    seed = archived["selected_seed"]
    candidates = [r for r in archived["rows"] if r["split"] == "validation" and r["model"].startswith("dkt_seed")]
    require(max(candidates, key=lambda r: r["auc"])["model"] == f"dkt_seed{seed}", "Historical DKT selection differs")
    seed_info = next(item for item in archived["dkt_seed_runs"] if item["seed"] == seed)
    require(sha(CORRECTED / f"dkt_seed{seed}.ckpt") == seed_info["checkpoint_sha256"],
            "Historical DKT checkpoint hash differs")
    saved_baseline = load(LEGACY / "metrics.json")["metrics"]["baseline_test"]
    references = [
        ("Skill-frequency", LEGACY / "predictions_baseline_test.csv", saved_baseline, "Phase 2B run3"),
        ("BKT corrected", CORRECTED / "predictions_bkt_test.csv", archived["bkt"]["test"], "Phase 2C corrected"),
        ("DKT-LSTM", CORRECTED / f"predictions_dkt_seed{seed}_test.csv", seed_info["test"], f"Phase 2C seed {seed}"),
    ]
    outputs, probabilities = [], {}
    for name, source, stored, label in references:
        archive = read_csv(source).rename(columns={"label": "correct", "probability": "p_correct"})
        if "order_id" not in archive:
            archive["order_id"] = archive.event_id.map(test.set_index("event_id").order_id).astype("int64")
        compare_targets(archive, test, ordered=False)
        ordered = archive.set_index("event_id").loc[test.event_id]
        p = ordered.p_correct.to_numpy()
        result = metrics(test.correct.to_numpy(), p, run.config)
        for field in MAIN_METRICS:
            require(abs(result[field] - stored[field]) < 2e-7, f"Historical metric mismatch: {name}/{field}")
        probabilities[name] = p
        outputs.append({"model_name": name, "experiment_id": label, "selection_role": "historical",
                        "split": "test", **result})
    return outputs, probabilities


def bootstrap(test, predictions, config):
    """Reuse identical learner resamples for all AUC contrasts."""
    generator = np.random.default_rng(config["seed"])
    learners, membership = np.unique(test.user_id, return_inverse=True)
    y = test.correct.to_numpy()
    deltas = {name: [] for name in ("BKT corrected", "DKT-LSTM")}
    for _ in range(config["replicates"]):
        weights = np.bincount(generator.integers(len(learners), size=len(learners)),
                              minlength=len(learners))[membership]
        if not np.any(weights[y == 0]) or not np.any(weights[y == 1]):
            continue
        winner_auc = roc_auc_score(y, predictions["winner"], sample_weight=weights)
        for name in deltas:
            deltas[name].append(winner_auc - roc_auc_score(y, predictions[name], sample_weight=weights))
    return [{"compared_with": name, "replicates": config["replicates"], "valid_replicates": len(samples),
             "learner_clusters": len(learners), "seed": config["seed"],
             "point_delta_auc": float(roc_auc_score(y, predictions["winner"]) - roc_auc_score(y, predictions[name])),
             "ci95_low": float(np.quantile(samples, .025)), "ci95_high": float(np.quantile(samples, .975))}
            for name, samples in deltas.items()]


def evaluate(run):
    with lock(run.out), threadpool_limits(limits=run.config["threads"]):
        selection = frozen_selection(run)
        freeze_sha = sha(run.freeze_path)
        gate = load(run.test_gate_path) if run.test_gate_path.exists() else {
            "started_at": now(), "selection_manifest_sha256": freeze_sha,
            "scope": "descriptive historical test after validation selection freeze",
            "predictions": {}, "status": "RUNNING",
        }
        require(gate["selection_manifest_sha256"] == freeze_sha and gate["started_at"] > selection["frozen_at"],
                "Test gate lacks a prior valid freeze")
        if gate["status"] == "COMPLETE":
            run.log("Test evaluation is already complete.")
            return
        dump(run.test_gate_path, gate)
        run.log("Started test evaluation after validation freeze")
        started = time.perf_counter()
        test = run.frame("test")
        y = test.correct.to_numpy()
        scores, by_fit = [], {}
        for entry in selection["test_plan"]:
            family, experiment, fit_id = entry["model_name"], entry["experiment_id"], entry["fit_run_id"]
            if fit_id not in by_fit:
                path = run.predictions / "test" / f"{fit_id}.csv.gz"
                if fit_id in gate["predictions"]:
                    require(sha(path) == gate["predictions"][fit_id]["sha256"], "Resume test prediction mismatch")
                    pred = read_csv(path)
                    compare_targets(pred, test)
                    by_fit[fit_id] = metrics(y, pred.p_correct.to_numpy(), run.config)
                else:
                    bundle = joblib.load(run.out / entry["model_path"])
                    p = probability(bundle, test)
                    by_fit[fit_id] = metrics(y, p, run.config)
                    write_csv(path, prediction_frame(test, p, run.config, family, experiment, "test"))
                    gate["predictions"][fit_id] = {"path": run.relative(path), "sha256": sha(path)}
                    dump(run.test_gate_path, gate)
            roles = []
            if experiment == selection["winners_by_family"][family]["experiment_id"]:
                roles.append("selected_by_validation")
            if experiment == "EXP05":
                roles.append("all_features")
            scores.append({"model_name": family, "experiment_id": experiment, "split": "test",
                           "fit_run_id": fit_id, "alias_of": entry["alias_of"],
                           "selection_role": "+".join(roles) or "descriptive_historical_test",
                           **by_fit[fit_id]})
        write_csv(run.results / "TEST_METRICS.csv", scores)
        historic_rows, historic_probabilities = evaluate_historical(run, test)
        comparisons = historic_rows + [r for r in scores if r["selection_role"] != "descriptive_historical_test"]
        write_csv(run.results / "MODEL_COMPARISON.csv", comparisons)
        overall = selection["overall_winner"]
        winner_path = run.out / gate["predictions"][overall["fit_run_id"]]["path"]
        historic_probabilities["winner"] = read_csv(winner_path).p_correct.to_numpy()
        intervals = bootstrap(test, historic_probabilities, run.config["bootstrap"])
        write_csv(run.results / "PAIRED_AUC_BOOTSTRAP.csv", intervals)
        gate.update(completed_at=now(), status="COMPLETE", elapsed_seconds=time.perf_counter() - started,
                    result_hashes={name: sha(run.results / name) for name in ("TEST_METRICS.csv", "MODEL_COMPARISON.csv",
                                                                             "PAIRED_AUC_BOOTSTRAP.csv")})
        dump(run.test_gate_path, gate)
        run.log(f"Test complete on {len(test)} targets, {len(by_fit)} distinct model predictions")

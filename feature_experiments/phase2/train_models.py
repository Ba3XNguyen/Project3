#!/usr/bin/env python3
"""Run preflight, small validation pilots, cumulative fits and ablations, then freeze."""
import argparse
import sys
import time
import traceback
import warnings
from dataclasses import asdict

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from common import (
    DEFAULT_CONFIG, HERE, HIST, METADATA, SPLITS, Run, compare_targets, dump, load, lock, metrics, now,
    prediction_frame, read_csv, require, resources, sha, staged, write_csv,
)
from preprocess import Preprocessor, probability


def preflight(run):
    verdict = load(run.dataset / "validation.json")
    summary = load(run.phase1 / "DATASET_SUMMARY.json")
    require(verdict["status"] == summary["status"] == "READY", "Phase 1 is not READY")
    require(run.contract == load(run.phase1 / "FEATURE_GROUPS.json"), "Phase 1 feature contracts disagree")
    lineage = read_csv(HIST / "target_eligibility.csv")
    partition = load(HIST / "split_manifest.json")
    mapping = load(HIST / "skill_mapping.json")
    require(partition["seed"] == summary["seed"] == run.config["seed"], "Historical split seed differs")
    require(mapping["fitted_on"] == "train" and sorted(mapping["skill_to_idx"].values()) == run.prep["skill_categories"],
            "Skill one-hot catalogue differs")
    train_skills = set(lineage.loc[lineage.split.eq("train"), "skill_id"].astype(str))
    require(train_skills == set(mapping["skill_to_idx"]), "Historical mapping includes a skill outside train")
    require(run.prep["fit_split"] == "train"
            and run.prep["fit_table_sha256"] == run.phase1_manifest["tables"]["train"]["sha256"],
            "Imputation provenance differs")
    source_columns = [col for group in run.contract["groups"].values() for col in group]
    dictionary = read_csv(run.phase1 / "FEATURE_DICTIONARY.csv")
    daotao_mapping = read_csv(run.phase1 / "DAOTAO_FEATURE_MAPPING.csv")
    require(dictionary.feature.tolist() == daotao_mapping.feature.tolist() == source_columns,
            "Feature catalogues differ")
    require(len(source_columns) == len(set(source_columns)) and not set(source_columns) & {*METADATA, "correct"}
            and run.phase1_manifest["columns"] == [*METADATA, "correct", *source_columns],
            "Metadata/label exposure or schema mismatch")
    experiments = run.contract["experiments"]
    require(set(experiments) == {*(f"EXP{i:02}" for i in range(1, 6)),
                                 *(f"EXP05_without_F{i}" for i in range(1, 6))}, "Experiment contract changed")
    for name, spec in experiments.items():
        groups = list(run.contract["groups"])
        groups = [group for group in groups if group != name[-2:]] if "_without_" in name else groups[:int(name[-2:])]
        require(spec["groups"] == groups and spec["predictors"] ==
                [col for group in groups for col in run.contract["groups"][group]], f"Wrong predictor allowlist: {name}")
    require(experiments["EXP04"]["predictors"] == experiments["EXP05_without_F5"]["predictors"],
            "EXP04/F5 alias no longer valid")
    sys.path.insert(0, str(run.phase1))
    from model_inputs import load_split

    stats, learners = {}, {}
    frames = {}
    names_reference = None
    for split in SPLITS:
        frame = run.frame(split)
        eligible = lineage[(lineage.split == split) & (lineage.common_target == 1)]
        compare_targets(frame, eligible, ordered=True)
        require(np.array_equal(frame.target_skill_idx, eligible.skill_idx), "Target skill alignment mismatch")
        labels = frame.correct.value_counts().to_dict()
        learners[split] = set(frame.user_id)
        context = lineage[lineage.split == split]
        require(set(context.user_id) == set(partition["users"][split]), f"Learner manifest mismatch: {split}")
        stats[split] = {"learners": len(set(context.user_id)), "targets": len(frame),
                        "interactions": len(context), "target_learners": len(learners[split]),
                        "positive": labels[1], "negative": labels[0]}
        actual, y, meta, names = load_split(run.dataset, split, "EXP05")
        reference = Preprocessor.fit("RF", source_columns, frame, run.prep)
        checked = reference.transform(frame)
        require(np.isfinite(actual.data).all() and np.array_equal(actual.toarray().astype("float32"), checked)
                and np.array_equal(y, frame.correct) and meta.equals(frame[METADATA]) and names == reference.names(),
                f"Phase 1 model_inputs.py alignment mismatch: {split}")
        require(names_reference is None or names_reference == names, "Encoded feature order varies by split")
        names_reference = names
        if split in SPLITS[:2]:
            frames[split] = frame
        del checked, actual
    require(all(not learners[a] & learners[b] for a in SPLITS for b in SPLITS if a != b), "Learner split overlap")
    require(len(frames["train"]) == run.prep["fit_rows"] and all(
        np.isclose(float(frames["train"][col].median()), value, rtol=1e-12, atol=1e-12)
        for col, value in run.prep["medians"].items()), "Median values differ from train")
    return frames, stats


def stable_record(run, family, experiment, candidate, parameters, prep, manifest):
    return {"family": family, "experiment": experiment, "candidate": candidate, "parameters": parameters,
            "config_sha256": manifest["provenance"]["config_sha256"],
            "fit_code_sha256": manifest["provenance"]["fit_code_sha256"],
            "train_sha256": run.phase1_manifest["tables"]["train"]["sha256"],
            "validation_sha256": run.phase1_manifest["tables"]["validation"]["sha256"],
            "preprocessing": asdict(prep), "feature_names": prep.names(),
            "fit_split": "train", "fit_rows": run.prep["fit_rows"]}


def fit_one(run, manifest, frames, family, experiment, candidate, parameters):
    run_id = f"{family}_{experiment}_{candidate}" if candidate else f"{family}_{experiment}"
    train, validation = frames["train"], frames["validation"]
    prep = Preprocessor.fit(family, run.contract["experiments"][experiment]["predictors"], train, run.prep)
    record = stable_record(run, family, experiment, candidate, parameters, prep, manifest)
    model_path = run.models / f"{run_id}.joblib"
    pred_path = run.predictions / "validation" / f"{run_id}.csv.gz"
    journal = run.results / "fits" / f"{run_id}.json"
    if journal.exists():
        saved = load(journal)
        require(saved["contract"] == record and sha(model_path) == saved["model_sha256"]
                and sha(pred_path) == saved["predictions_sha256"], f"Resume integrity mismatch: {run_id}")
        bundle = joblib.load(model_path)
        require(bundle["contract"] == record and asdict(bundle["preprocessing"]) == record["preprocessing"],
                f"Resume preprocessing mismatch: {run_id}")
        run.log(f"Resume {run_id}")
        return saved

    X = prep.transform(train)
    y = train.correct.to_numpy()
    run.log(f"Fit {run_id} on {X.shape} with {parameters}")
    started = time.perf_counter()
    realized = dict(parameters)
    warning_records = []
    for attempt in range(2 if family == "LR" else 1):
        model = LogisticRegression(**realized) if family == "LR" else RandomForestClassifier(**realized)
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter("always")
            model.fit(X, y)
        warning_records.extend({"attempt": attempt + 1, "category": w.category.__name__, "message": str(w.message)}
                               for w in captured)
        if not any(issubclass(w.category, ConvergenceWarning) for w in captured):
            break
        if attempt == 0 and family == "LR":
            run.log(f"Convergence warning for {run_id}. Retry with higher iteration limit.")
            realized["max_iter"] = run.config["lr"]["max_iter_retry"]
        else:
            dump(run.logs / f"{run_id}_warnings.json", warning_records)
            raise RuntimeError(f"Convergence failed for {run_id}")
    fit_seconds = time.perf_counter() - started
    del X
    bundle = {"contract": record, "preprocessing": prep, "model": model, "realized": realized}
    p = probability(bundle, validation)
    validation_metrics = metrics(validation.correct.to_numpy(), p, run.config)
    with staged(model_path) as temp:
        joblib.dump(bundle, temp, compress=3)
    write_csv(pred_path, prediction_frame(validation, p, run.config, family, experiment, "validation"))
    saved = {"run_id": run_id, "contract": record, "realized": realized, "metrics": validation_metrics,
             "fit_seconds": fit_seconds, "completed_at": now(), "converged": True, "warnings": warning_records,
             "iterations": model.n_iter_.tolist() if family == "LR" else len(model.estimators_),
             "model_path": run.relative(model_path), "model_sha256": sha(model_path),
             "predictions_path": run.relative(pred_path), "predictions_sha256": sha(pred_path)}
    if warning_records:
        dump(run.logs / f"{run_id}_warnings.json", warning_records)
    dump(journal, saved)
    run.log(f"Saved {run_id}, fit {fit_seconds:.2f}s, validation AUC {validation_metrics['auc']:.6f}")
    return saved


def ranking(run, row):
    digits = run.config["selection"]["metric_decimals_for_ties"]
    return (-round(row["auc"], digits), round(row["log_loss"], digits), row["encoded_features"],
            row["model_name"] != "LR", row["experiment_id"])


def row_from_fit(family, experiment, fit, alias=""):
    return {"model_name": family, "experiment_id": experiment, "split": "validation",
            "fit_run_id": fit["run_id"], "alias_of": alias,
            "encoded_features": len(fit["contract"]["feature_names"]),
            "fit_seconds": 0 if alias else fit["fit_seconds"], **fit["metrics"]}


def train(run):
    with lock(run.out), threadpool_limits(limits=run.config["threads"]):
        existing = load(run.manifest_path) if run.manifest_path.exists() else None
        provenance = run.provenance()
        if existing:
            require(existing["provenance"] == provenance, "Resume config, code, environment or data checksum differs")
            if run.freeze_path.exists():
                run.log("Validation selection is already frozen.")
                return
        started = now()
        capacity = resources(run)
        require(capacity["free_disk_bytes"] >= 1_000_000_000 and capacity["MemAvailable_KiB"] >= 650_000
                and 0 < run.config["threads"] <= capacity["logical_cpu_affinity"],
                f"Insufficient resources for configured experiment: {capacity}")
        frames, split_stats = preflight(run)
        manifest = existing or {"started_at": started, "provenance": provenance, "preflight": split_stats,
                                "resources_start": capacity, "model_training": [],
                                "protocol": "train-only fits, frozen Phase 1 targets, no resampling",
                                "selection_rule": run.config["selection"]}
        dump(run.manifest_path, manifest)
        dump(run.logs / "environment.json", {"versions": provenance["environment"], **capacity})
        run.log(f"Preflight PASS; split counts {split_stats}")
        chosen = {}
        records = {}
        try:
            for family in ("LR", "RF"):
                spec = run.config[family.lower()]
                pilots = [fit_one(run, manifest, frames, family, "EXP05", f"pilot{i + 1:02}",
                                  spec["base"] | override) for i, override in enumerate(spec["candidates"])]
                # Stable candidate order declares preference for smaller C or shallower RF on ties.
                best = min(pilots, key=lambda item: ranking(run, row_from_fit(family, "EXP05", item)))
                chosen[family] = best
                records[(family, "EXP05")] = best
            for order in ([f"EXP{i:02}" for i in range(1, 5)], [f"EXP05_without_F{i}" for i in range(1, 5)]):
                for family, best in chosen.items():
                    for experiment in order:
                        records[family, experiment] = fit_one(run, manifest, frames, family, experiment, "",
                                                               best["realized"])
            for family in chosen:
                records[family, "EXP05_without_F5"] = records[family, "EXP04"]
            logical = [row_from_fit(family, exp, records[family, exp], "EXP04" if exp.endswith("without_F5") else "")
                       for family in chosen for exp in run.contract["experiments"]]
            write_csv(run.results / "VALIDATION_METRICS.csv", logical)
            winners = {family: min((row for row in logical if row["model_name"] == family),
                                   key=lambda row: ranking(run, row)) for family in chosen}
            winner = min(winners.values(), key=lambda row: ranking(run, row))
            fits = [load(path) for path in sorted((run.results / "fits").glob("*.json"))]
            runtime = [{k: fit[k] for k in ("run_id", "fit_seconds", "converged", "completed_at", "iterations")}
                       | {"model": fit["contract"]["family"], "experiment": fit["contract"]["experiment"],
                          "candidate": fit["contract"]["candidate"]} for fit in fits]
            write_csv(run.logs / "RUNTIME.csv", runtime)
            manifest.update(model_training=runtime, failed_fits=0, successful_fits=len(fits),
                            total_fit_seconds=sum(f["fit_seconds"] for f in fits), status="FROZEN")
            dump(run.manifest_path, manifest)
            entries = [{"model_name": fam, "experiment_id": exp, "fit_run_id": fit["run_id"],
                        "alias_of": "EXP04" if exp.endswith("without_F5") else "",
                        "model_path": fit["model_path"], "model_sha256": fit["model_sha256"],
                        "fit_journal_sha256": sha(run.results / "fits" / f"{fit['run_id']}.json")}
                       for (fam, exp), fit in records.items()]
            require(not run.test_gate_path.exists() and not (run.results / "TEST_METRICS.csv").exists(),
                    "Test output exists before selection freeze")
            dump(run.freeze_path, {
                "frozen_at": now(), "config_sha256": provenance["config_sha256"],
                "validation_sha256": sha(run.results / "VALIDATION_METRICS.csv"),
                "run_manifest_sha256": sha(run.manifest_path), "rule": run.config["selection"],
                "chosen_hyperparameters": {family: best["realized"] for family, best in chosen.items()},
                "chosen_pilot_ids": {family: best["run_id"] for family, best in chosen.items()},
                "winners_by_family": winners, "overall_winner": winner, "test_plan": entries,
            })
            run.log(f"Selection frozen: {winner['model_name']} {winner['experiment_id']}")
        except Exception:
            manifest["status"] = "PARTIAL"
            dump(run.manifest_path, manifest)
            (run.logs / "error.log").open("a", encoding="utf-8").write(traceback.format_exc())
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=__import__("pathlib").Path, default=HERE)
    parser.add_argument("--config", type=__import__("pathlib").Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()
    train(Run(args.out, args.config))


if __name__ == "__main__":
    main()

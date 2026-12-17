#!/usr/bin/env python3
"""Independently validate fit provenance, prediction artefacts and freeze chronology."""
from dataclasses import asdict

import joblib
import numpy as np
from sklearn.utils.validation import check_X_y
from threadpoolctl import threadpool_limits

from common import (
    MAIN_METRICS, compare_targets, dump, load, metrics, now, read_csv, require, sha,
)
from evaluate import evaluate_historical, frozen_selection
from preprocess import LOG_FEATURES, probability
from train_models import ranking, row_from_fit


def check_metrics(expected, actual):
    require(all(np.isclose(expected[k], actual[k], rtol=0, atol=1e-12) for k in expected),
            "Saved metrics differ from recomputation")


def check_preprocessing(run, train, bundle, family, exp):
    prep = bundle["preprocessing"]
    spec = run.contract["experiments"][exp]["predictors"]
    require(prep.family == family and prep.predictors == spec and prep.names() == bundle["contract"]["feature_names"],
            "Feature order or allowlist differs from frozen contract")
    require(prep.categories == run.prep["skill_categories"] and set(prep.medians) ==
            set(spec).intersection(run.prep["medians"]), "One-hot categories or median columns differ")
    expected_scaled = {k for k in spec if family == "LR" and k not in {"target_skill_idx", "previous_correct"}
                       and not k.endswith("_missing")}
    require(set(prep.stats) == expected_scaled and prep.names() and
            len(prep.names()) == run.contract["experiments"][exp]["encoded_feature_count"],
            "Wrong scaler columns or output dimension")
    for col, median in prep.medians.items():
        require(np.isclose(median, train[col].median(), rtol=1e-12, atol=1e-12), "Median not derived from train")
    for col, stats in prep.stats.items():
        raw = train[col].to_numpy(dtype=float, copy=True)
        if col in prep.medians:
            raw[np.isnan(raw)] = prep.medians[col]
        if col in LOG_FEATURES:
            require((raw >= 0).all(), "Invalid domain for log1p")
            raw = np.log1p(raw)
        require(stats["n_train"] == len(train) and stats["log1p"] == (col in LOG_FEATURES)
                and np.isclose(stats["mean"], np.mean(raw), rtol=1e-12, atol=1e-12)
                and np.isclose(stats["scale"], np.std(raw) or 1, rtol=1e-12, atol=1e-12),
                "Scaler stats differ from independently calculated train statistics")


def check_prediction(run, pred, source, p, family, exp, split):
    compare_targets(pred, source)
    require(pred.model_name.eq(family).all() and pred.experiment_id.eq(exp).all() and pred.split.eq(split).all(),
            "Wrong prediction provenance metadata")
    require(np.max(np.abs(pred.p_correct.to_numpy() - p)) <= 1e-12,
            "Checkpoint reload does not reproduce saved probabilities")
    require(np.array_equal(pred.predicted_label.to_numpy(), (pred.p_correct >= run.config["threshold"]).astype(int)),
            "Predicted labels differ from fixed threshold")
    return metrics(pred.correct.to_numpy(), pred.p_correct.to_numpy(), run.config)


def validate(run):
    with threadpool_limits(limits=run.config["threads"]):
        selection = frozen_selection(run)
        manifest = load(run.manifest_path)
        gate = load(run.test_gate_path)
        require(gate["status"] == "COMPLETE" and gate["started_at"] > selection["frozen_at"]
                and gate["completed_at"] > gate["started_at"]
                and gate["selection_manifest_sha256"] == sha(run.freeze_path),
                "Test chronology or freeze mismatch")
        for name, checksum in gate["result_hashes"].items():
            require(sha(run.results / name) == checksum, f"Test result checksum differs: {name}")
        frames = {s: run.frame(s) for s in ("train", "validation", "test")}
        users = {s: set(f.user_id) for s, f in frames.items()}
        require(all(not users[a] & users[b] for a in users for b in users if a != b), "Learner leakage")
        for s, frame in frames.items():
            info = manifest["preflight"][s]
            require(len(frame) == info["targets"] and int(frame.correct.sum()) == info["positive"]
                    and frame.event_id.is_unique, f"Target counts or label distribution differ: {s}")
        train, validation, test = (frames[s] for s in ("train", "validation", "test"))
        test_rows = read_csv(run.results / "TEST_METRICS.csv", keep_default_na=False)
        val_rows = read_csv(run.results / "VALIDATION_METRICS.csv", keep_default_na=False)
        plan = {(row["model_name"], row["experiment_id"]): row for row in selection["test_plan"]}
        require(len(val_rows) == len(test_rows) == 20 and len(plan) == 20
                and set(zip(val_rows.model_name, val_rows.experiment_id)) == set(plan)
                and set(zip(test_rows.model_name, test_rows.experiment_id)) == set(plan),
                "Duplicate or missing logical experiments in result table")
        require(len({e["fit_run_id"] for e in plan.values()}) == 18 and len(gate["predictions"]) == 18,
                "Alias resolution or test artefact coverage differs")
        for family in ("LR", "RF"):
            alias, parent = (plan[(family, exp)] for exp in ("EXP05_without_F5", "EXP04"))
            require(alias["alias_of"] == "EXP04" and alias["fit_run_id"] == parent["fit_run_id"]
                    and alias["model_sha256"] == parent["model_sha256"], "EXP04/F5 alias differs")
            winner = min(val_rows[val_rows.model_name.eq(family)].to_dict("records"), key=lambda r: ranking(run, r))
            require(winner["experiment_id"] == selection["winners_by_family"][family]["experiment_id"],
                    "Family selection differs from validation rule")
        best = min(selection["winners_by_family"].values(), key=lambda r: ranking(run, r))
        require(best == selection["overall_winner"], "Overall selection differs from validation rule")

        checked_val, checked_test, pilots = {}, {}, {"LR": [], "RF": []}
        journals = sorted((run.results / "fits").glob("*.json"))
        require(len(journals) == manifest["successful_fits"] == 21, "Fit coverage mismatch")
        for path in journals:
            record = load(path)
            contract = record["contract"]
            fit_id, family, exp = record["run_id"], contract["family"], contract["experiment"]
            filename = run.out / record["model_path"]
            require(record["converged"] and sha(filename) == record["model_sha256"]
                    and sha(run.out / record["predictions_path"]) == record["predictions_sha256"]
                    and record["completed_at"] < selection["frozen_at"], "Fit artefact hash or timestamp differs")
            require(contract["fit_split"] == "train" and contract["fit_rows"] == len(train)
                    and contract["train_sha256"] == run.phase1_manifest["tables"]["train"]["sha256"]
                    and contract["validation_sha256"] == run.phase1_manifest["tables"]["validation"]["sha256"]
                    and contract["config_sha256"] == selection["config_sha256"],
                    "Fit metadata does not identify only the frozen train table")
            bundle = joblib.load(filename)
            require(bundle["contract"] == contract and asdict(bundle["preprocessing"]) == contract["preprocessing"]
                    and bundle["model"].n_features_in_ == len(contract["feature_names"]),
                    "Checkpoint does not contain the expected estimator and transforms")
            check_preprocessing(run, train, bundle, family, exp)
            if contract["candidate"]:
                pilots[family].append(record)
            else:
                require(record["realized"] == selection["chosen_hyperparameters"][family],
                        "A non-pilot fit used different hyperparameters")
            prep = bundle["preprocessing"]
            for split, frame in (("validation", validation), ("test", test)):
                if split == "test" and fit_id not in gate["predictions"]:
                    continue
                X, y = check_X_y(prep.transform(frame), frame.correct.to_numpy(), accept_sparse="csr")
                require(X.shape == (len(y), len(prep.names())) and np.array_equal(y, frame.correct), "Matrix alignment")
                del X
                p = probability(bundle, frame)
                filename = run.out / (record["predictions_path"] if split == "validation" else
                                       gate["predictions"][fit_id]["path"])
                if split == "test":
                    require(sha(filename) == gate["predictions"][fit_id]["sha256"], "Test artifact checksum differs")
                recalculated = check_prediction(run, read_csv(filename), frame, p, family, exp, split)
                (checked_val if split == "validation" else checked_test)[fit_id] = recalculated
                if split == "validation":
                    check_metrics(record["metrics"], recalculated)
        for family, records in pilots.items():
            require(len(records) == len(run.config[family.lower()]["candidates"]), "Missing pilot candidate")
            candidate = min(records, key=lambda f: ranking(run, row_from_fit(family, "EXP05", f)))
            require(candidate["run_id"] == selection["chosen_pilot_ids"][family]
                    and candidate["realized"] == selection["chosen_hyperparameters"][family],
                    "Selected hyperparameters differ from validation pilot rule")
        for rows, references in ((val_rows, checked_val), (test_rows, checked_test)):
            for row in rows.to_dict("records"):
                entry = plan[(row["model_name"], row["experiment_id"])]
                require(row["fit_run_id"] == entry["fit_run_id"] and row["alias_of"] == entry["alias_of"],
                        "Result row points to wrong fit")
                check_metrics(references[row["fit_run_id"]], row)
        historical, _ = evaluate_historical(run, test)
        comparison = read_csv(run.results / "MODEL_COMPARISON.csv", keep_default_na=False)
        historic_metrics = {r["model_name"]: r for r in historical}
        for row in comparison.to_dict("records"):
            ref = historic_metrics.get(row["model_name"])
            if ref is None:
                ref = checked_test[plan[(row["model_name"], row["experiment_id"])]["fit_run_id"]]
            check_metrics({k: ref[k] for k in (*MAIN_METRICS, "targets")}, row)
        require(run.provenance() == manifest["provenance"], "Source or Phase 1 changed during validation")
    result = {
        "status": "PASS", "completed_at": now(), "validation_checkpoints_reloaded": len(checked_val),
        "test_checkpoints_reloaded": len(checked_test), "prediction_tolerance": 1e-12,
        "historical_models_verified": len(historical),
        "checks": [
            "Checksum Phase 1, source, config, benchmark và checkpoint đã được đối chiếu.",
            "Learner rời nhau giữa ba split. Mọi prediction giữ target ID, learner, thứ tự và nhãn.",
            "Đã tính lại median, mean và độ lệch chuẩn từ train. Predictor, one-hot và thứ tự cột khớp manifest.",
            "Các ma trận hữu hạn và đúng kích thước. Đã tải lại checkpoint và so từng xác suất với file lưu.",
            "Đã tính lại metric validation, test và benchmark lịch sử. Ngưỡng Accuracy cố định ở 0.5.",
            "Alias EXP04/F5 dùng cùng fit. Selection manifest và checksum có trước test gate.",
        ],
    }
    dump(run.results / "VALIDATION_STATUS.json", result)
    run.log(f"Validator PASS: {len(checked_val)} validation and {len(checked_test)} test checkpoint reloads")
    return result

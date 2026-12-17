#!/usr/bin/env python3
"""Phase 3 analysis of existing predictions only."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss, log_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
FEATURES = HERE.parent
ROOT = FEATURES.parent
P2 = FEATURES / "phase2"
RESULTS = P2 / "results"
HIST = ROOT / "results/assist2009_phase2a"
DESIGN = ROOT / "dataset_design"
SPLITS = ("train", "validation", "test")
FAMILIES = ("LR", "RF")
MINIMAL = ("EXP02", "EXP04", "EXP05")
CAL_MODELS = (("LR", "EXP05"), ("RF", "EXP04"), ("LR", "EXP02"), ("RF", "EXP02"))
SEED = 42
REPLICATES = 1000
META = ["event_id", "user_id", "order_id", "correct"]
CORE_ASSIST = ["user_id", "order_id", "skill_id", "correct"]
CORE_DAOTAO = [
    "learner_id", "course_id", "input_id", "question_id", "attempt_id", "timestamp",
    "prediction_at", "content_version", "skill_id", "correct", "graded_at", "grading_status",
]
BEHAVIOR = {"EXP02": [], "EXP04": ["attempt_count", "hint_count"],
            "EXP05": ["attempt_count", "hint_count", "ms_first_response"]}
METRICS = ("auc", "accuracy", "log_loss", "brier")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path, **kwargs):
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, records):
    pd.DataFrame(records).to_csv(path, index=False, float_format="%.17g")


def protection_paths():
    # The independent output is separate from all Phase 1, Phase 2 and historical inputs.
    frozen = read_json(RESULTS / "RUN_MANIFEST.json")
    paths = {ROOT / name for name in frozen["provenance"]["input_sha256"]}
    paths.update(p for p in FEATURES.iterdir() if p.is_file())
    for folder in (FEATURES / "outputs", P2):
        paths.update(p for p in folder.rglob("*") if p.is_file() and "__pycache__" not in p.parts
                     and p.name != ".phase2.lock")
    paths.update(DESIGN / name for name in ("TARGET_DATASET_SCHEMA.csv", "DAOTAO_FIELD_SELECTION.csv",
                                          "REQUIRED_NEW_FIELDS.csv", "DATASET_READINESS.md", "outputs/SUMMARY.json"))
    return paths


def cohort():
    manifest = read_json(HIST / "split_manifest.json")
    rows = read_csv(HIST / "target_eligibility.csv")
    eligible = read_json(HIST / "target_eligibility.json")["splits"]
    require(rows.event_id.is_unique and set(rows.split) == set(SPLITS), "Invalid eligibility rows")
    require(set(rows.common_target) <= {0, 1} and set(rows.correct) == {0, 1}, "Invalid target flags/labels")
    counts, frames, learner_sets = {}, {}, {}
    for split in SPLITS:
        source = rows[rows.split.eq(split)].set_index("event_id", drop=False)
        reference = {r.event_id: (r.user_id, r.order_id, r.correct, r.common_target)
                     for r in source.itertuples()}
        ids, observed, target_counts, context_only = set(), set(), set(), 0
        with (HIST / split / "histories.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                record = json.loads(line)
                uid, history = record["uid"], record["events"]
                require(uid not in ids and history, f"Invalid learner history {split}")
                ids.add(uid)
                previous_order = -1
                for i, e in enumerate(history):
                    event_id = e["event_id"]
                    require(e["user_id"] == uid and e["split"] == split and e["order_id"] > previous_order
                            and e["model_position"] == i and e["common_target"] == int(i > 0),
                            f"Invalid chronological target mask in {split}")
                    require(event_id not in observed, f"Duplicate event in history {split}")
                    require(reference.get(event_id) == (uid, e["order_id"], e["correct"], e["common_target"]),
                            f"Eligibility differs at source history event: {split}/{event_id}")
                    observed.add(event_id)
                    previous_order = e["order_id"]
                if len(history) == 1:
                    context_only += 1
                else:
                    target_counts.add(uid)
        require(ids == set(manifest["users"][split]) and observed == set(source.event_id),
                f"History coverage differs from historical manifests: {split}")
        masks = source.groupby("user_id").common_target.agg(["size", "sum"])
        require((masks["sum"] == masks["size"] - 1).all(), f"Target eligibility differs from history: {split}")
        target = source.loc[source.common_target.eq(1), META].reset_index(drop=True)
        require(set(target.user_id) == target_counts and len(target) == eligible[split]["count"]
                and len(ids) - len(target_counts) == context_only, f"Target learner mismatch: {split}")
        table = read_csv(FEATURES / "outputs" / f"{split}.csv.gz", usecols=META)[META]
        require(table.equals(target), f"Phase 1 target order/labels mismatch: {split}")
        frames[split], learner_sets[split] = target, ids
        counts[split] = {"learners_history": len(ids), "learners_target": len(target_counts),
                         "learners_context_only": context_only, "interactions_history": len(source),
                         "targets": len(target), "positive_targets": int(target.correct.sum())}
    require(sum(map(len, learner_sets.values())) == len(set.union(*learner_sets.values())),
            "Learner overlap across splits")
    return counts, frames


def metrics(y, p):
    return {"auc": roc_auc_score(y, p), "accuracy": accuracy_score(y, p >= .5),
            "log_loss": log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1]),
            "brier": brier_score_loss(y, p), "average_precision": average_precision_score(y, p)}


def load_predictions(frames):
    frozen = read_json(RESULTS / "SELECTION_MANIFEST.json")
    test_gate = read_json(RESULTS / "TEST_EVALUATION.json")
    require(read_json(RESULTS / "PHASE2_RESULTS.json")["status"] == "COMPLETE"
            and read_json(RESULTS / "VALIDATION_STATUS.json")["status"] == "PASS"
            and test_gate["status"] == "COMPLETE", "Phase 2 is not verified complete")
    require(frozen["overall_winner"]["model_name"] == "RF" and frozen["overall_winner"]["experiment_id"] == "EXP04",
            "Unexpected frozen model selection")
    require(test_gate["selection_manifest_sha256"] == sha(RESULTS / "SELECTION_MANIFEST.json")
            and frozen["validation_sha256"] == sha(RESULTS / "VALIDATION_METRICS.csv")
            and frozen["run_manifest_sha256"] == sha(RESULTS / "RUN_MANIFEST.json")
            and test_gate["started_at"] > frozen["frozen_at"], "Selection provenance mismatch")
    for name, digest in test_gate["result_hashes"].items():
        require(sha(RESULTS / name) == digest, f"Test result hash mismatch: {name}")
    fits = {p.stem: read_json(p) for p in sorted((RESULTS / "fits").glob("*.json"))}
    for e in frozen["test_plan"]:
        identifier = e["fit_run_id"]
        require(sha(RESULTS / "fits" / f"{identifier}.json") == e["fit_journal_sha256"]
                and fits[identifier]["model_sha256"] == e["model_sha256"]
                and sha(P2 / e["model_path"]) == e["model_sha256"], f"Frozen journal/checkpoint mismatch: {identifier}")
    cached, actual = {}, {}
    for split in ("validation", "test"):
        if split == "validation":
            entries = {name: {"path": fit["predictions_path"], "sha256": fit["predictions_sha256"]}
                       for name, fit in fits.items()}
        else:
            entries = test_gate["predictions"]
        expected = set((P2 / "predictions" / split).glob("*.csv.gz"))
        require({P2 / e["path"] for e in entries.values()} == expected, f"Incomplete prediction inventory: {split}")
        for ident, e in entries.items():
            path = P2 / e["path"]
            require(sha(path) == e["sha256"], f"Prediction checksum mismatch: {split}/{ident}")
            frame = read_csv(path)
            require(frame[META].equals(frames[split]) and frame.event_id.is_unique
                    and frame.split.eq(split).all(), f"Target alignment mismatch: {split}/{ident}")
            require(frame.model_name.eq(fits[ident]["contract"]["family"]).all()
                    and frame.experiment_id.eq(fits[ident]["contract"]["experiment"]).all(),
                    f"Prediction metadata mismatch: {split}/{ident}")
            p = frame.p_correct.to_numpy()
            y = frame.correct.to_numpy()
            require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
                    and np.array_equal(frame.predicted_label, p >= .5),
                    f"Invalid stored probabilities or prediction threshold: {split}/{ident}")
            measured = metrics(y, p)
            if split == "validation":
                require(all(abs(value - fits[ident]["metrics"][k]) < 1e-12 for k, value in measured.items()),
                        f"Validation journal metric mismatch: {ident}")
            cached[split, ident], actual[split, ident] = p, measured

    logical, fits_by_exp = {}, {}
    for split in ("validation", "test"):
        table = read_csv(RESULTS / f"{split.upper()}_METRICS.csv", keep_default_na=False)
        plan = {(r["model_name"], r["experiment_id"]): r for r in frozen["test_plan"]}
        require(len(table) == len(plan) == 20, f"Unexpected experiment count: {split}")
        for row in table.to_dict("records"):
            family, exp, ident = row["model_name"], row["experiment_id"], row["fit_run_id"]
            entry = plan[family, exp]
            require(entry["fit_run_id"] == ident and entry["alias_of"] == row["alias_of"],
                    f"Experiment alias differs: {split}/{family}/{exp}")
            require(all(abs(row[k] - value) < 1e-12 for k, value in actual[split, ident].items()),
                    f"Logical metric mismatch: {split}/{family}/{exp}")
            logical[split, family, exp] = cached[split, ident]
            fits_by_exp[family, exp] = fits[ident]
    return frozen, logical, fits_by_exp, len(cached)


def auc_kernel(y, p):
    """Compress fixed scores into ordered tie groups for weighted Mann–Whitney AUC."""
    order = np.argsort(p, kind="stable")
    ordered = p[order]
    starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
    positive = y[order].astype(bool)
    return order, starts, positive


def weighted_auc(kernel, weights):
    order, starts, positive = kernel
    ordered = weights[order]
    pos = np.add.reduceat(ordered * positive, starts)
    neg = np.add.reduceat(ordered * ~positive, starts)
    return np.dot(pos, np.cumsum(neg, dtype=float) - .5 * neg) / (float(pos.sum()) * neg.sum())


def bootstrap(frame, predictions):
    y = frame.correct.to_numpy()
    users, inverse = np.unique(frame.user_id, return_inverse=True)
    rng = np.random.default_rng(SEED)
    # Each row is the multiplicity of each learner in a single sample of n learners.
    counts = np.stack([np.bincount(rng.integers(len(users), size=len(users)), minlength=len(users))
                       for _ in range(REPLICATES)])
    comparisons = []
    for family in FAMILIES:
        comparisons.extend(("ablation", family, f"F{i}", "EXP05", f"EXP05_without_F{i}") for i in range(1, 6))
        comparisons.extend(("minimal", family, "", high, low) for high, low in (
            ("EXP04", "EXP02"), ("EXP05", "EXP02"), ("EXP05", "EXP04")))
    wanted = {(family, exp) for _, family, _, a, b in comparisons for exp in (a, b)}
    scores = {(family, exp): predictions["validation", family, exp] for family, exp in sorted(wanted)}
    kernels = {key: auc_kernel(y, p) for key, p in scores.items()}
    points = {key: roc_auc_score(y, p) for key, p in scores.items()}
    unit_weights = np.ones(len(y), dtype=np.int64)
    require(all(abs(weighted_auc(kernels[k], unit_weights) - v) < 1e-12 for k, v in points.items()),
            "Weighted AUC kernel disagrees with sklearn")
    sampled_auc = {key: [] for key in scores}
    valid, cross_checks = 0, 0
    for learner_counts in counts:
        weights = learner_counts[inverse]
        if not weights[y == 0].any() or not weights[y == 1].any():
            continue
        for key, kernel in kernels.items():
            auc = weighted_auc(kernel, weights)
            if valid < 4:
                require(abs(auc - roc_auc_score(y, scores[key], sample_weight=weights)) < 1e-12,
                        "Weighted AUC differs from sklearn on learner resample")
                cross_checks += 1
            sampled_auc[key].append(auc)
        valid += 1
    require(valid > 0, "No valid bootstrap replicates")
    rows = []
    for method, family, group, full, reduced in comparisons:
        delta = np.array(sampled_auc[family, full]) - np.array(sampled_auc[family, reduced])
        lo, hi = np.quantile(delta, [.025, .975])
        rows.append({"analysis": method, "split": "validation", "model": family, "feature_group": group,
                     "experiment_a": full, "experiment_b": reduced,
                     "delta_auc": points[family, full] - points[family, reduced],
                     "ci95_low": lo, "ci95_high": hi, "replicates": REPLICATES, "valid_replicates": valid,
                     "target_learners": len(users), "seed": SEED, "method": "paired learner percentile bootstrap"})
    audit = {"learner_draw_sha256": hashlib.sha256(counts.astype("<i8").tobytes()).hexdigest(),
             "weighted_auc_reference_checks": cross_checks, "invalid_replicates": REPLICATES - valid}
    return rows, audit


def minimal_comparison(frames, predictions, fits, bootstrap_rows):
    contract = read_json(FEATURES / "FEATURE_GROUPS.json")["experiments"]
    intervals = {(r["model"], r["experiment_a"], r["experiment_b"]): r
                 for r in bootstrap_rows if r["analysis"] == "minimal"}
    output = []
    for split in ("validation", "test"):
        y = frames[split].correct.to_numpy()
        for family in FAMILIES:
            base = metrics(y, predictions[split, family, "EXP02"])
            for exp in MINIMAL:
                result = metrics(y, predictions[split, family, exp])
                behavior = BEHAVIOR[exp]
                interval = intervals.get((family, exp, "EXP02"), {}) if split == "validation" else {}
                output.append({
                    "split": split, "model": family, "experiment": exp, "targets": len(y),
                    **{k: result[k] for k in METRICS},
                    "feature_columns": contract[exp]["stored_feature_count"],
                    "encoded_features": contract[exp]["encoded_feature_count"],
                    "source_fields_assist_count": len(CORE_ASSIST) + len(behavior),
                    "source_fields_assist": "+".join(CORE_ASSIST + behavior),
                    "proposed_core_daotao_count": len(CORE_DAOTAO) + len(behavior),
                    "proposed_core_daotao_fields": "+".join(CORE_DAOTAO + [
                        "response_time_ms" if k == "ms_first_response" else k for k in behavior]),
                    "fit_seconds_phase2": fits[family, exp]["fit_seconds"],
                    "delta_auc_vs_exp02": result["auc"] - base["auc"],
                    "delta_accuracy_vs_exp02": result["accuracy"] - base["accuracy"],
                    "log_loss_improvement_vs_exp02": base["log_loss"] - result["log_loss"],
                    "brier_improvement_vs_exp02": base["brier"] - result["brier"],
                    "validation_ci95_low_vs_exp02": interval.get("ci95_low"),
                    "validation_ci95_high_vs_exp02": interval.get("ci95_high"),
                    "validation_ci_valid_replicates": interval.get("valid_replicates"),
                })
    return output


def calibration(frames, predictions):
    edges = np.linspace(0, 1, 11)
    summaries, bins = [], []
    for split in ("validation", "test"):
        y = frames[split].correct.to_numpy()
        for family, exp in CAL_MODELS:
            p = predictions[split, family, exp]
            methods = {"split": split, "model": family, "experiment": exp}
            group = np.minimum(np.searchsorted(edges, p, side="right") - 1, 9)
            counts = np.bincount(group, minlength=10)
            sums_p = np.bincount(group, weights=p, minlength=10)
            sums_y = np.bincount(group, weights=y, minlength=10)
            ece = np.abs(sums_p - sums_y).sum() / len(y)
            summaries.append({**methods, "targets": len(y), "bin_count": 10, "nonempty_bins": int((counts > 0).sum()),
                              "ece": ece, "brier": brier_score_loss(y, p), "auc": roc_auc_score(y, p),
                              "mean_probability": p.mean(), "observed_correct_rate": y.mean(),
                              "mean_probability_minus_observed": p.mean() - y.mean(),
                              "binning": "equal-width [lower, upper), last bin includes 1"})
            for i, n in enumerate(counts):
                bins.append({**methods, "bin": i + 1, "lower": edges[i], "upper": edges[i + 1],
                             "upper_inclusive": i == 9, "count": n, "correct_count": sums_y[i],
                             "mean_probability": sums_p[i] / n if n else None,
                             "observed_correct_rate": sums_y[i] / n if n else None})
    return summaries, bins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    out = parser.parse_args().output.resolve()
    require(out == HERE or out.is_relative_to(HERE / "runs"), "Use phase3 or a child under phase3/runs")
    out.mkdir(parents=True, exist_ok=True)
    before = {str(p.relative_to(ROOT)): sha(p) for p in sorted(protection_paths())}
    run_manifest = read_json(RESULTS / "RUN_MANIFEST.json")
    require(all(before.get(name) == digest for name, digest in run_manifest["provenance"]["input_sha256"].items()),
            "Protected Phase 1/benchmark inputs differ from Phase 2 manifest")
    counts, frames = cohort()
    frozen, predictions, fits, checked_files = load_predictions(frames)
    boot, audit = bootstrap(frames["validation"], predictions)
    minimal = minimal_comparison(frames, predictions, fits, boot)
    calib, bins = calibration(frames, predictions)
    from recommendations import recommend
    from render_phase3 import render
    recs = recommend(boot)
    write_csv(out / "FEATURE_BOOTSTRAP.csv", [r for r in boot if r["analysis"] == "ablation"])
    write_csv(out / "MINIMAL_FEATURE_AUC_CI.csv", [r for r in boot if r["analysis"] == "minimal"])
    write_csv(out / "MINIMAL_FEATURE_COMPARISON.csv", minimal)
    write_csv(out / "CALIBRATION_METRICS.csv", calib)
    write_csv(out / "CALIBRATION_BINS.csv", bins)
    write_csv(out / "LEARNER_COUNTS.csv", [{"split": split, **d} for split, d in counts.items()])
    write_csv(out / "FINAL_DATASET_RECOMMENDATION.csv", recs)
    render(out, boot, minimal, calib, bins, counts, frozen)
    require(before == {str(p.relative_to(ROOT)): sha(p) for p in sorted(protection_paths())},
            "Protected files changed during analysis")
    write_json(out / "ANALYSIS_MANIFEST.json", {
        "status": "PENDING_VALIDATION", "protected_sha256": before, "bootstrap": audit,
        "prediction_files_checked": checked_files, "frozen_model": "RF EXP04", "training_run": False,
        "outputs_sha256": {str(p.relative_to(out)): sha(p) for p in [
            *out.glob("*.csv"), out / "PHASE3_SUMMARY.md", *(out / "figures").glob("*.png")]},
    })
    print(f"Analyzed {checked_files} existing prediction files, {len(boot)} contrasts, {len(calib)} calibration series")


if __name__ == "__main__":
    main()

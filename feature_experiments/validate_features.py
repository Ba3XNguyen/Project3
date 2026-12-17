#!/usr/bin/env python3
"""Check historical parity, causality and LR/RF matrices without training."""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

from build_features import (
    HERE, LEGACY, CORRECTED, SKILL, SPLITS, Prefix, causal_rows, csv_rows, hashes,
    load_json, numeric, require, sha, source_paths, write_json,
)
from feature_spec import BEHAVIOR, COLUMNS, GROUPS, METADATA, NULLABLE, PREDICTORS
from model_inputs import load_split


def unique_rows(rows, keys):
    result = {}
    for row in rows:
        ident = row["event_id"]
        require(ident not in result, f"Duplicate event_id: {ident}")
        result[ident] = tuple(row[key] for key in keys)
    return result


def equal_number(actual, expected, message):
    if expected is None:
        require(actual in (None, ""), message)
    else:
        require(actual not in (None, "") and math.isclose(float(actual), expected, abs_tol=1e-12, rel_tol=1e-12),
                message)


def hand_checks():
    # Hypothetical unit-test inputs, never exported.
    def row(user, order, skill, correct, a, h, ms, idx, common, position):
        return dict(event_id=f"assist2009:{order}", user_id=str(user), order_id=str(order), skill_id=skill,
                    correct=str(correct), split="train", skill_idx=idx, common_target=common,
                    model_position=str(position), attempt_count=a, hint_count=h, ms_first_response=ms)

    seq = [
        row(1, 1, "A", 1, 2, 0, 100, 0, "0", 0),
        row(1, 2, "B", 0, None, 2, None, 1, "1", 1),
        row(1, 3, "X", 1, 99, 99, 999, "", "0", -1),
        row(1, 4, "A", 1, 4, None, 400, 0, "1", 2),
        row(1, 5, "A", 0, 1, 1, 500, 0, "1", 3),
        row(2, 6, "B", 0, 0, 1, 0, 1, "0", 0),
        row(2, 7, "A", 1, 5, 5, 900, 0, "1", 1),
    ]

    def evaluate(sequence):
        stats = {"train": Counter()}
        values = {r["order_id"]: r for _, r in causal_rows(sequence, {1: "train", 2: "train"},
                                                          {"A": 0, "B": 1}, stats)}
        require(stats["train"]["oov_excluded"] == 1 and set(values) == {2, 4, 5, 7},
                "Historical context/OOV/target policy failed")
        return values

    base = evaluate(seq)
    expected = {
        "target_skill_idx": 0, "prior_interaction_count": 2, "prior_correct_rate": .5,
        "prior_skill_attempts": 1, "prior_skill_correct_rate": 1, "recent_correct_rate": .5,
        "previous_correct": 0, "previous_attempt_count": None, "prior_mean_attempt_count": 2,
        "previous_hint_count": 2, "prior_mean_hint_count": 1, "prior_hint_usage_rate": .5,
        "previous_response_time_ms": None, "prior_mean_response_time_ms": 100,
    }
    for field, value in expected.items():
        equal_number(base[4][field], value, f"Hand-computed sequence diverged: {field}")
        if field in NULLABLE:
            require(base[4][field + "_missing"] == int(value is None), "Hand-computed missing flag diverged")
    require(base[2]["prior_skill_attempts"] == 0 and base[2]["prior_skill_correct_rate"] is None,
            "New skill cold start failed")
    require(base[7]["prior_interaction_count"] == 1 and base[7]["prior_correct_rate"] == 0
            and base[7]["previous_attempt_count"] == base[7]["previous_response_time_ms"] == 0,
            "Learner state leaked or observed zeros lost")
    cold = Prefix().features(0)
    require(cold["prior_interaction_count"] == 0 and cold["prior_correct_rate"] is None,
            "Empty history should have zero count and null rate")
    for field in ("correct", *BEHAVIOR):
        for orders in ({"4"}, {"5"}):
            changed = [e.copy() for e in seq]
            for event in changed:
                if event["order_id"] in orders:
                    event[field] = str(1 - int(event[field])) if field == "correct" else 33
            altered = evaluate(changed)
            require(all(altered[4][col] == base[4][col] for col in PREDICTORS), f"Leakage from {field} at {orders}")
            if "4" in orders:
                require(any(altered[5][col] != base[5][col] for col in PREDICTORS),
                        f"Mutation {field} failed to exercise the update")
    for token, rule in (("-1", "negative"), ("inf", "nonfinite"), ("nan", "missing"),
                        ("", "missing"), ("bad", "invalid"), ("1.2", "noninteger")):
        require(numeric(token, integer=True) == (None, rule), f"Invalid numeric rule failed: {rule}")
    require(numeric("0") == (0.0, "valid"), "Observed zero changed")
    history = Prefix()
    for label in (1, 1, 0, 0, 0, 0, 0):
        history.update(dict.fromkeys(BEHAVIOR), 0, label)
    require(history.features(0)["recent_correct_rate"] == 0, "Recent window must contain at most five events")


def reference_prefix(prefix, skill, raw_behavior):
    """Direct aggregation over a known prefix, independent of the online accumulator."""
    labels = [int(event["correct"]) for event in prefix]
    same_skill = [int(e["correct"]) for e in prefix if int(e["skill_idx"]) == skill]
    values = dict(target_skill_idx=skill, prior_interaction_count=len(prefix),
                  prior_correct_rate=sum(labels) / len(labels), prior_skill_attempts=len(same_skill),
                  prior_skill_correct_rate=sum(same_skill) / len(same_skill) if same_skill else None,
                  recent_correct_rate=sum(labels[-5:]) / len(labels[-5:]), previous_correct=labels[-1])
    for field, previous, mean in (
        ("attempt_count", "previous_attempt_count", "prior_mean_attempt_count"),
        ("hint_count", "previous_hint_count", "prior_mean_hint_count"),
        ("ms_first_response", "previous_response_time_ms", "prior_mean_response_time_ms"),
    ):
        numbers = [raw_behavior[e["event_id"]][field] for e in prefix]
        values[previous] = numbers[-1]
        valid = [n for n in numbers if n is not None]
        values[mean] = sum(valid) / len(valid) if valid else None
        if field == "hint_count":
            values["prior_hint_usage_rate"] = sum(n > 0 for n in valid) / len(valid) if valid else None
    return values


def validate(out, passed):
    import numpy as np
    import pandas as pd
    from sklearn.utils.validation import check_X_y

    def record(message):
        passed.append(message)
        print("PASS", message, flush=True)

    manifest = load_json(out / "manifest.json")
    raw, paths = source_paths()
    source_hashes = hashes(paths)
    require(source_hashes == manifest["source_hashes_before"] == manifest["source_hashes_after"],
            "Source artifact hash mismatch")
    require(manifest["build_script_sha256"] == sha(HERE / "build_features.py")
            and manifest["feature_spec_sha256"] == sha(HERE / "feature_spec.py"), "Builder/spec hash mismatch")
    for entry in manifest["tables"].values():
        require(sha(out / entry["file"]) == entry["sha256"], f"Table checksum differs: {entry['file']}")
    record("Checksum nguồn, artifact lịch sử và ba bảng feature khớp.")

    prepared = SKILL.prepared
    events = list(csv_rows(prepared / "events.csv"))
    keys = ("user_id", "order_id", "source_record", "problem_id", "skill_id", "correct", "split",
            "skill_idx", "common_target", "model_position")
    frozen = unique_rows(events, keys)
    require(frozen == unique_rows(csv_rows(prepared / "target_eligibility.csv"), keys),
            "events and eligibility disagree")
    targets = {s: {} for s in SPLITS}
    users = {s: set() for s in SPLITS}
    partition = load_json(prepared / "split_manifest.json")
    declared = load_json(prepared / "target_eligibility.json")
    skills = load_json(prepared / "skill_mapping.json")
    for e in events:
        users[e["split"]].add(int(e["user_id"]))
        if e["common_target"] == "1":
            targets[e["split"]][e["event_id"]] = (e["user_id"], e["order_id"], e["correct"])
    for s in SPLITS:
        require(users[s] == set(partition["users"][s]), f"Split learner mismatch: {s}")
        require(all(not users[s] & users[t] for t in SPLITS if t != s), "Learner overlap across splits")
        require(len(targets[s]) == declared["splits"][s]["count"], f"Legacy target count mismatch: {s}")
        require(dict(Counter(y[-1] for y in targets[s].values())) == declared["splits"][s]["label_counts"],
                f"Legacy target class counts mismatch: {s}")
    require(skills["fitted_on"] == "train"
            and skills["skill_to_idx"] == {s: i for i, s in enumerate(sorted(
                {e["skill_id"] for e in events if e["split"] == "train"}, key=int))},
            "Train-only skill mapping differs from historical mapping")
    record("Split khớp manifest và rời nhau theo learner. Mapping xác minh lại từ train.")

    lineages = {int(e["source_record"]): e for e in events}
    raw_behavior = {}
    for n, row in enumerate(csv_rows(raw, SKILL.encoding), 1):
        e = lineages.get(n)
        if e:
            require(all(row[k].strip() == e[k] for k in ("order_id", "user_id", "problem_id",
                                                         "skill_id", "correct", "original")),
                    f"Raw lineage mismatch at record {n}")
            raw_behavior[e["event_id"]] = {
                field: numeric(row[field], integer=field != "ms_first_response")[0] for field in BEHAVIOR
            }
    require(set(raw_behavior) == set(frozen), "Incomplete raw lineage coverage")
    record(f"Đối chiếu lineage và nhãn nguồn cho toàn bộ {len(frozen):,} event đã lọc.")

    contract = load_json(out / "FEATURE_GROUPS.json")
    require(contract["groups"] == GROUPS and contract["metadata_only"] == METADATA
            and contract["label"] == "correct", "Feature group contract mismatch")
    require(len(set(PREDICTORS)) == len(PREDICTORS) and not set(PREDICTORS).intersection(
        [*METADATA, "correct", "skill_id", "answer_text", "problem_id", *BEHAVIOR, "hint_total", "answer_type"]
    ), "Predictor allowlist includes forbidden columns")
    require(set(contract["experiments"]) == {*(f"EXP{i:02}" for i in range(1, 6)),
                                              *(f"EXP05_without_{g}" for g in GROUPS)}, "Missing experiments")
    for name, exp in contract["experiments"].items():
        expected = ([g for g in GROUPS if g != name[-2:]] if "_without_" in name
                    else list(GROUPS)[:int(name[-2:])])
        require(exp["groups"] == expected and exp["predictors"] == [c for g in expected for c in GROUPS[g]]
                and len(exp["predictors"]) == exp["stored_feature_count"], f"Invalid feature selection: {name}")
    hand_checks()
    record("Chuỗi tính tay, reset learner, cold-start, OOV, missing, số 0, cửa sổ 5 và can thiệp hiện tại/tương lai.")

    summary = load_json(out / "build_summary.json")
    prep = load_json(out / "train_preprocessing.json")
    require(prep["fit_split"] == "train" and prep["fit_table_sha256"] == manifest["tables"]["train"]["sha256"]
            and prep["fit_rows"] == len(targets["train"]) and set(prep["medians"]) == NULLABLE
            and prep["skill_categories"] == sorted(skills["skill_to_idx"].values()), "Transform provenance invalid")
    checked_refs, prediction_files, matrix_checks = 0, 0, 0
    for s in SPLITS:
        table = out / f"{s}.csv.gz"
        result = list(csv_rows(table))
        require(list(result[0]) == COLUMNS == manifest["columns"], f"CSV header mismatch: {s}")
        actual = unique_rows(result, ("user_id", "order_id", "correct"))
        require(actual == targets[s], f"Feature target identities/labels differ: {s}")
        require(all(r["target_skill_idx"] == frozen[r["event_id"]][7] for r in result), f"Target skill mismatch: {s}")
        rows_by_id = {r["event_id"]: r for r in result}
        for field in NULLABLE:
            flags = [int(row[field] == "") for row in result]
            require(all(int(row[field + "_missing"]) == flag for row, flag in zip(result, flags)),
                    f"Missing flags differ: {s}/{field}")
            require(sum(flags) == summary["feature_missing_counts"][s][field], f"Missing counts differ: {s}/{field}")
        checked, seen_history = set(), set()
        with (prepared / s / "histories.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                data = json.loads(line)
                history, uid = data["events"], int(data["uid"])
                require(uid in users[s], f"Unexpected history learner: {s}")
                require(all(int(a["order_id"]) < int(b["order_id"]) for a, b in zip(history, history[1:])),
                        "Legacy history is not strictly ordered")
                for pos, event in enumerate(history):
                    ident = event["event_id"]
                    require(ident not in seen_history and tuple(str(event[k]) for k in keys) == frozen[ident],
                            f"History content/uniqueness differs: {ident}")
                    seen_history.add(ident)
                    require(int(event["user_id"]) == uid and int(event["common_target"]) == int(pos > 0),
                            "History learner or target mask differs")
                    if pos:
                        checked.add(ident)
                    if pos and pos in {1, min(5, len(history) - 1), len(history) // 2, len(history) - 1}:
                        expected = reference_prefix(history[:pos], int(event["skill_idx"]), raw_behavior)
                        for col, value in expected.items():
                            equal_number(rows_by_id[ident][col], value, f"Independent prefix mismatch {s} {col} {ident}")
                        checked_refs += 1
        require(checked == set(targets[s]) and seen_history == {k for k,v in frozen.items() if v[6] == s},
                f"Historical history coverage differs: {s}")
        frame = pd.read_csv(table)
        if s == "train":
            for col, median in prep["medians"].items():
                equal_number(median, float(frame[col].median()), "Stored imputer differs from train-only median")
        expected_ids = [r["event_id"] for r in result]
        for name, exp in contract["experiments"].items():
            X, y, meta, names = load_split(out, s, name)
            clean, checked_y = check_X_y(X, y, accept_sparse="csr", dtype="numeric")
            require(clean.shape == (len(targets[s]), exp["encoded_feature_count"])
                    and len(names) == len(set(names)) == clean.shape[1], f"Invalid matrix shape: {s}/{name}")
            require(np.array_equal(y, checked_y) and set(y) == {0, 1}
                    and meta["event_id"].tolist() == expected_ids
                    and np.array_equal(y, frame["correct"].to_numpy()), f"LR/RF target alignment failed: {s}/{name}")
            require(all(n.split("=")[0] in exp["predictors"] for n in names), "Matrix has an unexpected predictor")
            matrix_checks += 1
        if s != "train":
            predictions = [LEGACY / f"predictions_{m}_{s}.csv" for m in ("baseline", "bkt", "dkt")]
            predictions += [CORRECTED / f"predictions_bkt_{s}.csv",
                            *sorted(CORRECTED.glob(f"predictions_dkt_seed*_{s}.csv"))]
            require(len(predictions) > 4, "Corrected DKT predictions not found")
            expected = {i: (u, y) for i, (u, _, y) in targets[s].items()}
            for path in predictions:
                require(unique_rows(csv_rows(path), ("user_id", "label")) == expected,
                        f"Legacy predictions use a different target or label: {path}")
                prediction_files += 1
        record(f"{s} khớp {len(actual):,} target ID, learner, order và nhãn. Cả 10 matrix giữ nguyên target.")
    record(f"So sánh trực tiếp {checked_refs:,} prefix thật và {prediction_files} file prediction lịch sử.")
    require(hashes(paths) == source_hashes, "Source changed during validation")
    return {"status": "READY", "checks": passed, "independent_prefix_targets": checked_refs,
            "historical_prediction_files_matched": prediction_files,
            "split_experiment_matrices_checked": matrix_checks, "training_run": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "outputs")
    out = parser.parse_args().output.resolve()
    require(out.parent == HERE and (out.name == "outputs" or out.name.startswith("outputs_")) and out.is_dir(),
            "Choose an existing local outputs directory")
    passed = []
    try:
        validation = validate(out, passed)
    except Exception as error:
        validation = {"status": "NOT READY", "checks": passed, "failure": str(error), "training_run": False}
        print(f"NOT READY: {error}", file=sys.stderr)
    write_json(out / "validation.json", validation)
    summary = load_json(out / "build_summary.json")
    summary.update(status=validation["status"], validation=validation)
    write_json(out / "dataset_summary.json", summary)
    if out == HERE / "outputs":
        write_json(HERE / "DATASET_SUMMARY.json", summary)
        write_json(HERE / "FEATURE_GROUPS.json", load_json(out / "FEATURE_GROUPS.json"))
        write_json(HERE / "environment.json", load_json(out / "environment.json"))
        lines = ["# Kiểm chứng Phase 1", "", f"**{validation['status']} — ASSISTments Skill Builder.**", ""]
        lines.extend(f"- {line}" for line in passed)
        if validation["status"] == "READY":
            lines.extend(["", f"Ma trận đầu vào CSR hợp lệ qua scikit-learn cho "
                          f"{validation['split_experiment_matrices_checked']} cặp split/thí nghiệm."])
        else:
            lines += ["", "Lỗi kiểm chứng", "", validation["failure"]]
        (HERE / "VALIDATION_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(validation["status"])
    return 0 if validation["status"] == "READY" else 1


if __name__ == "__main__":
    raise SystemExit(main())

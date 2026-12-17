"""Read the frozen Non-Skill Builder lineage with the Phase 1 feature definitions."""
import csv
import json
import os
import sys
import tempfile
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FEATURES = HERE.parent
ROOT = FEATURES.parent
PREP = ROOT / "results/assist2009_non_skill"
ARCHIVE = ROOT / "results/assist2009_non_skill_training"
sys.path.insert(0, str(FEATURES))

from build_features import (Cohort, SPLITS, causal_rows, csv_rows, feature_groups, hashes, load_json,
                            require, restore_behavior)
from feature_spec import BEHAVIOR, COLUMNS, NULLABLE

COHORT = Cohort("ASSISTments 2009–2010 Non-Skill Builder", PREP, "utf-8-sig", "non_skill")
RAW = ROOT / load_json(PREP / "dataset_manifest.json")["raw"]["path"]
PHASE2A = ROOT / "results/assist2009_phase2a"
KEYS = COLUMNS[:4]
COUNTS = {"train": (5483, 223637, 218154), "validation": (1175, 45987, 44812),
          "test": (1176, 47640, 46464)}


def sources():
    expected = {str(RAW.relative_to(ROOT)): load_json(PREP / "dataset_manifest.json")["raw"]["sha256"]}
    for directory in (PREP, ARCHIVE):
        manifest = directory / "artifact_manifest.json"
        for name, item in load_json(manifest)["files"].items():
            expected[str((directory / name).relative_to(ROOT))] = item["sha256"]
    actual = hashes(ROOT / name for name in expected)
    for name, checksum in expected.items():
        require(actual[name] == checksum, f"Historical Non-Skill Builder checksum differs: {name}")
    require(load_json(PREP / "integrity_report.json")["status"] == "PASS", "Frozen cohort not validated")
    actual.update(hashes((PREP / "artifact_manifest.json", ARCHIVE / "artifact_manifest.json")))
    return actual


def frozen():
    users = load_json(PREP / "split_manifest.json")["users"]
    members = {user: split for split, learners in users.items() for user in learners}
    require(len(members) == sum(map(len, users.values())) == 7834, "Learner split overlap")
    skill = load_json(PREP / "skill_mapping.json")
    mapping = skill["skill_to_idx"]
    require(skill["fitted_on"] == "train" and set(mapping.values()) == set(range(169)),
            "Frozen train-only skill mapping differs")
    events = pd.read_csv(PREP / "events.csv", dtype={"skill_id": str})
    eligible = pd.read_csv(PREP / "target_eligibility.csv")
    eligibility_columns = ["event_id", "split", "common_target", "correct"]
    require(events.event_id.is_unique and events.order_id.is_unique and set(events.correct) == {0, 1}
            and events[eligibility_columns].equals(eligible[eligibility_columns]), "Frozen eligibility differs")
    require(events.user_id.map(members).equals(events.split)
            and set(events.user_id) == set(members)
            and set(events.loc[events.split.eq("train"), "skill_id"]) == set(mapping)
            and events.skill_id.map(mapping).equals(events.skill_idx),
            "Frozen membership or skill mapping differs")
    targets, statistics = {}, {}
    for split, (learners, interactions, count) in COUNTS.items():
        part = events[events.split.eq(split)]
        target = part.loc[part.common_target.eq(1), KEYS]
        require((part.user_id.nunique(), len(part), len(target)) == (learners, interactions, count), "Unexpected cohort count")
        statistics[split] = {"learners": learners, "interactions": interactions, "targets": count,
                             "target_learners": int(target.user_id.nunique())}
        targets[split] = target.sort_values(["user_id", "order_id"]).reset_index(drop=True)
    return events, targets, statistics, members, mapping


def check_histories(events):
    fields = list(events.columns)
    for split in SPLITS:
        expected = events[events.split.eq(split)].sort_values(["user_id", "order_id"])
        rows = iter(expected[fields].itertuples(index=False, name=None))
        learners = set()
        with (PREP / split / "histories.jsonl").open() as stream:
            for text in stream:
                history = json.loads(text)
                uid = history["uid"]
                require(uid not in learners, "Duplicate frozen learner history")
                learners.add(uid)
                for index, event in enumerate(history["events"]):
                    require(event["user_id"] == uid and event["common_target"] == int(index > 0)
                            and tuple(event[k] for k in fields) == next(rows, None),
                            "Frozen history has an identity/order/eligibility mismatch")
        require(next(rows, None) is None and len(learners) == expected.user_id.nunique(), "Incomplete history")


def write_features(stage, rows, members, mapping):
    import gzip

    counters = {split: Counter() for split in SPLITS}
    feature_counts = {split: Counter() for split in SPLITS}
    with ExitStack() as stack:
        writers = {}
        for split in SPLITS:
            stream = stack.enter_context(gzip.open(stage / f"{split}.csv.gz", "wt", encoding="utf-8", newline="",
                                                  compresslevel=3))
            writers[split] = csv.DictWriter(stream, fieldnames=COLUMNS)
            writers[split].writeheader()
        for split, row in causal_rows(rows, members, mapping, counters, COHORT):
            writers[split].writerow(row)
            feature_counts[split].update(name for name in NULLABLE if row[name] is None)
    return {s: dict(feature_counts[s]) for s in SPLITS}


def independent_features(rows):
    """Compute all predictors with vectorized strict prefixes independently of Prefix."""
    fields = [*KEYS, "skill_idx", "common_target", "split", *BEHAVIOR]
    frame = pd.DataFrame.from_records(({key: row[key] for key in fields} for row in rows), columns=fields)
    for key in ("user_id", "order_id", "correct", "skill_idx", "common_target"):
        frame[key] = frame[key].astype("int64")
    frame = frame.sort_values(["user_id", "order_id"]).reset_index(drop=True)
    user = frame.user_id
    by_user = frame.groupby("user_id", sort=False)
    by_skill = frame.groupby(["user_id", "skill_idx"], sort=False)
    n = by_user.cumcount()
    k = by_skill.cumcount()
    features = {
        "target_skill_idx": frame.skill_idx, "prior_interaction_count": n,
        "prior_skill_attempts": k,
        "prior_correct_rate": (by_user.correct.cumsum() - frame.correct) / n.where(n.ne(0)),
        "prior_skill_correct_rate": (by_skill.correct.cumsum() - frame.correct) / k.where(k.ne(0)),
        "recent_correct_rate": by_user.correct.shift().groupby(user, sort=False).rolling(5, min_periods=1).mean()
            .reset_index(level=0, drop=True).reindex(frame.index),
        "previous_correct": by_user.correct.shift(),
    }
    aliases = {"attempt_count": "attempt_count", "hint_count": "hint_count", "ms_first_response": "response_time_ms"}
    for source, name in aliases.items():
        values = frame[source].astype(float)
        observed = values.notna().astype(int)
        value = values.fillna(0)
        count = observed.groupby(user, sort=False).cumsum() - observed
        count = count.where(count.ne(0))
        features[f"previous_{name}"] = values.groupby(user, sort=False).shift()
        features[f"prior_mean_{name}"] = (value.groupby(user, sort=False).cumsum() - value) / count
        if source == "hint_count":
            used = value.gt(0).astype(int)
            features["prior_hint_usage_rate"] = (used.groupby(user, sort=False).cumsum() - used) / count
    features.update({name + "_missing": features[name].isna().astype(int) for name in NULLABLE})
    return frame.assign(**features)


def check_tables(out, targets, reference):
    medians, missing = None, {}
    for split, target in targets.items():
        frame = pd.read_csv(out / f"{split}.csv.gz", float_precision="round_trip")
        expected = reference.loc[reference.split.eq(split) & reference.common_target.eq(1), COLUMNS].reset_index(drop=True)
        require(list(frame.columns) == COLUMNS and frame[KEYS].equals(target) and expected[KEYS].equals(target),
                "Missing, extra or misaligned targets")
        np.testing.assert_allclose(frame[COLUMNS[4:]], expected[COLUMNS[4:]], rtol=1e-12, atol=1e-12, equal_nan=True)
        require(np.isfinite(frame[COLUMNS[4:]].fillna(0)).all().all(), "Non-finite encoded feature")
        missing[split] = {name: int(frame[name].isna().sum()) for name in sorted(NULLABLE)}
        if split == "train":
            medians = {name: float(frame[name].median()) for name in sorted(NULLABLE)}
            require(np.isfinite(list(medians.values())).all(), "Missing train median")
    return medians, missing


def overlap(ns_events):
    skill = pd.read_csv(PHASE2A / "events.csv", usecols=["order_id", "user_id", "problem_id", "correct"])
    left = pd.MultiIndex.from_frame(ns_events[["order_id", "user_id", "problem_id", "correct"]])
    right = pd.MultiIndex.from_frame(skill)
    return {"shared_user_ids": len(set(ns_events.user_id) & set(skill.user_id)),
            "exact_shared_order_user_problem_label": len(left.intersection(right)),
            "purpose": "descriptive identity overlap only; no cross-cohort training"}


def check_prepared(out, full=False):
    from common import load, sha

    manifest = load(out / "manifest.json")
    require(manifest["builder_sha256"] == sha(Path(__file__)) and manifest["source_sha256"] == sources(),
            "Prepared dataset source/input manifest changed")
    for name, checksum in manifest["outputs"].items():
        require(sha(out / name) == checksum, f"Prepared file checksum changed: {name}")
    if full:
        events, targets, _, _, _ = frozen()
        check_histories(events)
        rows = list(csv_rows(PREP / "events.csv"))
        join = restore_behavior(RAW, rows, COHORT)
        reference = independent_features(rows)
        medians, missing = check_tables(out, targets, reference)
        require(medians == load(out / "train_preprocessing.json")["medians"]
                and missing == manifest["missing"] and join == manifest["lineage"],
                "Replayed raw lineage, missing counts or train-only medians differ")
    return manifest


def prepare(out, log):
    from common import dump, sha

    if out.exists():
        manifest = check_prepared(out)
        log("PREPARE SKIP validated Non-Skill Builder feature tables")
        return manifest
    source = sources()
    events, targets, statistics, members, mapping = frozen()
    check_histories(events)
    shared = overlap(events)
    del events
    rows = list(csv_rows(PREP / "events.csv"))
    join = restore_behavior(RAW, rows, COHORT)
    log(f"LINEAGE {join['matched']} matched Non-Skill Builder events")
    with tempfile.TemporaryDirectory(dir=out.parent, prefix="non-skill-stage-") as temp:
        stage = Path(temp) / "tables"
        stage.mkdir()
        write_features(stage, rows, members, mapping)
        reference = independent_features(rows)
        del rows
        medians, missing = check_tables(stage, targets, reference)
        dump(stage / "FEATURE_GROUPS.json", feature_groups(len(mapping)))
        dump(stage / "train_preprocessing.json", {"medians": medians, "skill_categories": sorted(mapping.values()),
                                                  "fit_split": "train", "fit_rows": len(targets["train"]),
                                                  "fit_table_sha256": sha(stage / "train.csv.gz")})
        require(sources() == source, "Source checksum changed during preprocessing")
        manifest = {"status": "PASSED", "statistics": statistics, "lineage": join, "missing": missing,
                    "skill_count": len(mapping), "cohort_overlap": shared, "builder_sha256": sha(Path(__file__)),
                    "source_sha256": source, "outputs": {p.name: sha(p) for p in stage.iterdir()}}
        dump(stage / "manifest.json", manifest)
        os.rename(stage, out)
    log(f"PREPARE PASSED {sum(r['targets'] for r in statistics.values())} validated common targets")
    return manifest

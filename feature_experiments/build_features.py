#!/usr/bin/env python3
"""Build causal tabular features over the frozen ASSISTments Skill Builder cohort."""
import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import os
import platform
import statistics
import sys
import tempfile
from collections import Counter, defaultdict, deque
from contextlib import ExitStack
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from itertools import groupby
from pathlib import Path

from feature_spec import BEHAVIOR, COLUMNS, FEATURES, GROUPS, NULLABLE, PREDICTORS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SPLITS = ("train", "validation", "test")
MISSING = {"", "na", "nan", "null", "none"}


@dataclass(frozen=True)
class Cohort:
    name: str
    prepared: Path
    encoding: str
    event_prefix: str


# Additional cohorts can supply their own directory, encoding and event namespace.
SKILL = Cohort("ASSISTments 2009–2010 Skill Builder corrected",
               ROOT / "results/assist2009_phase2a", "cp1252", "assist2009")
LEGACY = ROOT / "results/assist2009_phase2b_run3"
CORRECTED = ROOT / "results/assist2009_phase2c"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def csv_rows(path, encoding="utf-8-sig"):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding=encoding, newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        require(reader.fieldnames and len(set(reader.fieldnames)) == len(reader.fieldnames),
                f"Invalid CSV header: {path.name}")
        for record, row in enumerate(reader, 1):
            require(None not in row and None not in row.values(),
                    f"CSV width mismatch: {path.name} record {record}")
            yield row


def source_paths(cohort=SKILL):
    prepared = cohort.prepared
    raw = ROOT / load_json(prepared / "dataset_manifest.json")["raw"]["path"]
    paths = [raw, *(prepared / name for name in (
        "dataset_manifest.json", "resolved_config.json", "events.csv", "target_eligibility.csv",
        "target_eligibility.json", "skill_mapping.json", "split_manifest.json", "evaluation_protocol.json",
    ))]
    paths.extend(prepared / split / "histories.jsonl" for split in SPLITS)
    if cohort == SKILL:
        paths.extend([LEGACY / "metrics.json", CORRECTED / "metrics.json"])
        for split in SPLITS[1:]:
            paths.extend(LEGACY / f"predictions_{model}_{split}.csv" for model in ("baseline", "bkt", "dkt"))
            paths.append(CORRECTED / f"predictions_bkt_{split}.csv")
            paths.extend(sorted(CORRECTED.glob(f"predictions_dkt_seed*_{split}.csv")))
    return raw, paths


def hashes(paths):
    return {str(path.relative_to(ROOT)): sha(path) for path in paths}


def numeric(value, integer=False):
    """Return cleaned value and reason. Observed zero remains a valid number."""
    token = value.strip()
    if token.casefold() in MISSING:
        return None, "missing"
    try:
        parsed = float(token)
    except ValueError:
        return None, "invalid"
    if not math.isfinite(parsed):
        return None, "nonfinite"
    if parsed < 0:
        return None, "negative"
    if integer and not parsed.is_integer():
        return None, "noninteger"
    return (int(parsed) if integer else parsed), "valid"


def restore_behavior(raw, events, cohort=SKILL):
    by_order = {int(e["order_id"]): e for e in events}
    require(len(by_order) == len(events), "Duplicate prepared order_id")
    seen = set()
    raw_stats = {field: Counter() for field in (*BEHAVIOR, "hint_total")}
    matched_stats = {field: Counter() for field in raw_stats}
    answer_types, exceptions = Counter(), Counter()
    extrema = {field: {"min": None, "max": None} for field in raw_stats}
    matched = 0
    for source_record, row in enumerate(csv_rows(raw, cohort.encoding), 1):
        order = int(row["order_id"].strip())
        require(order not in seen, f"Duplicate raw order_id at source_record {source_record}")
        seen.add(order)
        event = by_order.get(order)
        for field in raw_stats:
            value, status = numeric(row[field], integer=field != "ms_first_response")
            raw_stats[field][status] += 1
            raw_stats[field]["observed_zero"] += value == 0
            if event is not None:
                event[field] = value
                matched_stats[field][status] += 1
                matched_stats[field]["observed_zero"] += value == 0
                if value is not None:
                    limits = extrema[field]
                    limits["min"] = value if limits["min"] is None else min(limits["min"], value)
                    limits["max"] = value if limits["max"] is None else max(limits["max"], value)
        if event is None:
            continue
        matched += 1
        require(source_record == int(event["source_record"]), f"Source-record mismatch for event {event['event_id']}")
        for field in ("user_id", "problem_id", "skill_id", "correct", "original"):
            require(row[field].strip() == event[field], f"Raw/prepared {field} mismatch for {event['event_id']}")
        answer_type = row["answer_type"].strip()
        answer_types[answer_type if answer_type.casefold() not in MISSING else "<missing>"] += 1
        hint_count, hint_total = event["hint_count"], event["hint_total"]
        exceptions["hint_count_gt_hint_total"] += (
            hint_count is not None and hint_total is not None and hint_count > hint_total
        )
        exceptions["correct1_attempt_count_not1"] += event["correct"] == "1" and event["attempt_count"] != 1
        exceptions["correct1_hint_count_positive"] += (
            event["correct"] == "1" and hint_count is not None and hint_count > 0
        )
    require(matched == len(events), f"Unmatched prepared rows: {len(events) - matched}")
    return {
        "raw_rows": len(seen), "matched": matched, "unmatched_prepared": len(events) - matched,
        "raw_outside_historical_cohort": len(seen) - matched, "duplicate_order_id": 0,
        "lineage_mismatches": 0, "raw_field_quality": raw_stats, "retained_field_quality": matched_stats,
        "retained_valid_ranges": extrema, "retained_answer_type_counts": answer_types,
        "retained_exceptions": exceptions,
    }


class Prefix:
    """A learner's observed history. Take a feature snapshot before update."""

    def __init__(self):
        self.count = self.right = self.hint_used = 0
        self.recent = deque(maxlen=5)
        self.skill_count, self.skill_right = Counter(), Counter()
        self.totals, self.numerics = Counter(), Counter()
        self.previous = {}

    def mean(self, name):
        return self.totals[name] / self.numerics[name] if self.numerics[name] else None

    def features(self, target_skill):
        seen = self.skill_count[target_skill]
        hint_n = self.numerics["hint_count"]
        result = {
            "target_skill_idx": target_skill,
            "prior_interaction_count": self.count,
            "prior_correct_rate": self.right / self.count if self.count else None,
            "prior_skill_attempts": seen,
            "prior_skill_correct_rate": self.skill_right[target_skill] / seen if seen else None,
            "recent_correct_rate": sum(self.recent) / len(self.recent) if self.recent else None,
            "previous_correct": self.previous.get("correct"),
            "previous_attempt_count": self.previous.get("attempt_count"),
            "prior_mean_attempt_count": self.mean("attempt_count"),
            "previous_hint_count": self.previous.get("hint_count"),
            "prior_mean_hint_count": self.mean("hint_count"),
            "prior_hint_usage_rate": self.hint_used / hint_n if hint_n else None,
            "previous_response_time_ms": self.previous.get("ms_first_response"),
            "prior_mean_response_time_ms": self.mean("ms_first_response"),
        }
        result.update({k + "_missing": int(result[k] is None) for k in NULLABLE})
        return result

    def update(self, event, skill, correct):
        self.count += 1
        self.right += correct
        self.skill_count[skill] += 1
        self.skill_right[skill] += correct
        self.recent.append(correct)
        for field in BEHAVIOR:
            value = event[field]
            if value is not None:
                self.totals[field] += value
                self.numerics[field] += 1
        self.hint_used += event["hint_count"] is not None and event["hint_count"] > 0
        self.previous = {"correct": correct, **{k: event[k] for k in BEHAVIOR}}


def causal_rows(events, split_users, skill_map, stats, cohort=SKILL):
    """Preserve the legacy OOV mask and first-known-event context semantics."""
    ordered = sorted(events, key=lambda e: (int(e["user_id"]), int(e["order_id"])))
    for user, history in groupby(ordered, key=lambda e: int(e["user_id"])):
        state = Prefix()
        split = split_users[user]
        previous_order = -1
        for event in history:
            row_id, order = event["event_id"], int(event["order_id"])
            require(event["split"] == split and row_id == f"{cohort.event_prefix}:{order}",
                    f"Split or event identity mismatch: {row_id}")
            require(order > previous_order, f"Non-monotone learner history: {row_id}")
            previous_order = order
            correct = int(event["correct"])
            require(correct in (0, 1), f"Non-binary benchmark label: {row_id}")
            stats[split]["interactions"] += 1
            skill = skill_map.get(event["skill_id"])
            if skill is None:
                require(event["common_target"] == "0" and event["skill_idx"] == "",
                        f"OOV must be excluded from targets: {row_id}")
                stats[split]["oov_excluded"] += 1
                continue
            require(int(event["skill_idx"]) == skill, f"Skill index mismatch: {row_id}")
            require(event["common_target"] == str(int(state.count > 0)), f"Unexpected common mask: {row_id}")
            if "model_position" in event:
                require(int(event["model_position"]) == state.count, f"History position mismatch: {row_id}")
            if state.count:
                features = state.features(skill)
                yield split, {"event_id": row_id, "user_id": user, "order_id": order, "correct": correct, **features}
            else:
                stats[split]["context_only_first"] += 1
            state.update(event, skill, correct)


def feature_groups(skill_count):
    definitions = {}
    for index in range(1, len(GROUPS) + 1):
        definitions[f"EXP{index:02}"] = list(GROUPS)[:index]
    for group in GROUPS:
        definitions[f"EXP05_without_{group}"] = [other for other in GROUPS if other != group]
    experiments = {}
    for name, groups in definitions.items():
        predictors = [column for group in groups for column in GROUPS[group]]
        experiments[name] = {
            "groups": groups, "predictors": predictors, "stored_feature_count": len(predictors),
            "encoded_feature_count": len(predictors) + (skill_count - 1 if "F1" in groups else 0),
            "split_policy": "Identical historical common target rows in each split",
        }
    return {"label": "correct", "metadata_only": COLUMNS[:3], "groups": GROUPS,
            "skill_encoding": "fixed one-hot train catalog; handle_unknown=error at model matrix boundary",
            "experiments": experiments}


def environment():
    packages = {}
    for name in ("pandas", "numpy", "scipy", "scikit-learn", "joblib"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {"python": platform.python_version(), "executable": sys.executable,
            "platform": platform.platform(), "packages": packages}


def write_tables(out, events, split_users, skill_map):
    stats = {split: Counter() for split in SPLITS}
    missing = {split: Counter() for split in SPLITS}
    samples = defaultdict(list)
    with ExitStack() as stack:
        writers = {}
        for split in SPLITS:
            binary = stack.enter_context((out / f"{split}.csv.gz").open("wb"))
            gz = stack.enter_context(gzip.GzipFile(filename="", mode="wb", fileobj=binary, compresslevel=6, mtime=0))
            stream = stack.enter_context(io.TextIOWrapper(gz, encoding="utf-8", newline=""))
            writers[split] = csv.DictWriter(stream, fieldnames=COLUMNS)
            writers[split].writeheader()
        for split, row in causal_rows(events, split_users, skill_map, stats):
            writers[split].writerow(row)
            stats[split]["targets"] += 1
            stats[split][f"correct_{row['correct']}"] += 1
            for field in NULLABLE:
                if row[field] is None:
                    missing[split][field] += 1
                elif split == "train":
                    samples[field].append(row[field])
    require(all(samples[field] for field in NULLABLE), "Train has a nullable column with no valid observations")
    return stats, missing, {field: statistics.median(samples[field]) for field in sorted(NULLABLE)}


def build(out):
    require(not out.exists(), f"Choose an unused output path: {out}")
    raw, paths = source_paths()
    before = hashes(paths)
    historic = load_json(SKILL.prepared / "dataset_manifest.json")
    require(before[str(raw.relative_to(ROOT))] == historic["raw"]["sha256"], "Raw SHA differs from historical manifest")
    for path in paths:
        if path.is_relative_to(SKILL.prepared):
            rel = str(path.relative_to(SKILL.prepared))
            if rel in historic["artifacts"]:
                require(before[str(path.relative_to(ROOT))] == historic["artifacts"][rel]["sha256"],
                        f"Historical artifact checksum mismatch: {rel}")
    events = list(csv_rows(SKILL.prepared / "events.csv"))
    skill = load_json(SKILL.prepared / "skill_mapping.json")
    skill_map = skill["skill_to_idx"]
    require(skill["fitted_on"] == "train", "Historical skill mapping must be fitted on train")
    require(set(skill_map.values()) == set(range(len(skill_map))), "Skill indices must be contiguous")
    users = load_json(SKILL.prepared / "split_manifest.json")
    split_users = {}
    for split in SPLITS:
        for user in users["users"][split]:
            require(user not in split_users, "Duplicate learner across manifest splits")
            split_users[user] = split
    require({int(e["user_id"]) for e in events} == set(split_users), "Event and manifest learners differ")
    require({e["skill_id"] for e in events if e["split"] == "train"} == set(skill_map),
            "Skill map domain differs from training cohort")
    join = restore_behavior(raw, events)
    with tempfile.TemporaryDirectory(prefix=".feature_build_", dir=out.parent) as temp:
        stage = Path(temp) / "dataset"
        stage.mkdir()
        stats, missing, medians = write_tables(stage, events, split_users, skill_map)
        require(hashes(paths) == before, "A source or historical artifact changed during preparation")
        for split in SPLITS:
            stats[split]["learners"] = len(users["users"][split])
            stats[split]["oov_excluded"] += 0
            stats[split]["skills_observed"] = len({e["skill_id"] for e in events if e["split"] == split})
        groups = feature_groups(len(skill_map))
        write_json(stage / "manifest.json", {
            "cohort": SKILL.name, "source_hashes_before": before, "source_hashes_after": before,
            "tables": {split: {"file": f"{split}.csv.gz", "sha256": sha(stage / f"{split}.csv.gz"),
                               "rows": stats[split]["targets"]} for split in SPLITS},
            "columns": COLUMNS, "feature_spec_sha256": sha(HERE / "feature_spec.py"),
            "build_script_sha256": sha(Path(__file__)), "training_run": False,
        })
        write_json(stage / "train_preprocessing.json", {
            "fit_split": "train", "fit_rows": stats["train"]["targets"],
            "fit_table_sha256": sha(stage / "train.csv.gz"),
            "medians": medians, "skill_categories": sorted(skill_map.values()),
            "scaling": None, "duration_transform": "identity", "clipping": None,
            "continuous_missing_policy": "train median + original missing flag",
        })
        write_json(stage / "build_summary.json", {
            "status": "PENDING_VALIDATION", "dataset": SKILL.name, "seed": users["seed"],
            "skill_mapping_fitted_on": skill["fitted_on"], "skills": len(skill_map),
            "split_counts": stats, "behavior_join": join,
            "feature_missing_counts": {s: {f: missing[s][f] for f in sorted(NULLABLE)} for s in SPLITS},
            "experiments": {name: {k: exp[k] for k in ("stored_feature_count", "encoded_feature_count")}
                            for name, exp in groups["experiments"].items()},
            "training_run": False,
        })
        write_json(stage / "FEATURE_GROUPS.json", groups)
        write_json(stage / "environment.json", environment())
        require(not out.exists(), f"Output was created concurrently: {out}")
        os.rename(stage, out)
    print(f"Prepared {sum(v['targets'] for v in stats.values())} common targets in {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "outputs",
                        help="New direct child of feature_experiments, named outputs or outputs_*")
    out = parser.parse_args().output.resolve()
    require(out.parent == HERE and (out.name == "outputs" or out.name.startswith("outputs_")),
            "Output must be a local, gitignored outputs or outputs_* directory")
    build(out)


if __name__ == "__main__":
    main()

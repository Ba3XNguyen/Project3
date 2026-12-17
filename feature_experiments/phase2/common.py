"""Paths, dataset evidence and metrics shared by Phase 2 stages."""
import csv
import fcntl
import hashlib
import json
import os
import platform
import shutil
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss, log_loss, roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT_CONFIG = HERE / "config.json"
HIST = ROOT / "results/assist2009_phase2a"
LEGACY = ROOT / "results/assist2009_phase2b_run3"
CORRECTED = ROOT / "results/assist2009_phase2c"
SPLITS = ("train", "validation", "test")
METADATA = ["event_id", "user_id", "order_id"]
MAIN_METRICS = ("auc", "accuracy", "log_loss", "brier")
BENCHMARK = ("Skill-frequency", "BKT corrected", "DKT-LSTM")


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def staged(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix="partial-", suffix=path.suffix, dir=path.parent, delete=False) as stream:
        temp = Path(stream.name)
    try:
        yield temp
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def dump(path, value):
    with staged(path) as temp:
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_csv(path, data):
    with staged(path) as temp:
        pd.DataFrame(data).to_csv(temp, index=False, float_format="%.17g")


def read_csv(path, **kwargs):
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


@contextmanager
def lock(out):
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".phase2.lock").open("a", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


class Run:
    def __init__(self, out=HERE, config=DEFAULT_CONFIG):
        self.out = Path(out).resolve()
        self.config_path = Path(config).resolve()
        self.config = load(self.config_path)
        self.phase1 = (self.config_path.parent / self.config["phase1_dir"]).resolve()
        self.dataset = (self.config_path.parent / self.config["dataset_dir"]).resolve()
        self.contract = load(self.dataset / "FEATURE_GROUPS.json")
        self.phase1_manifest = load(self.dataset / "manifest.json")
        self.prep = load(self.dataset / "train_preprocessing.json")
        self.results = self.out / "results"
        self.logs = self.out / "logs"
        self.models = self.out / "models"
        self.predictions = self.out / "predictions"
        self.reports = self.out / "reports"
        self.figures = self.out / "figures"
        self.manifest_path = self.results / "RUN_MANIFEST.json"
        self.freeze_path = self.results / "SELECTION_MANIFEST.json"
        self.test_gate_path = self.results / "TEST_EVALUATION.json"
        require(self.out == HERE or self.out.is_relative_to(HERE / "runs"),
                "New runs must live under phase2/runs")
        require(self.contract["label"] == "correct" and self.contract["metadata_only"] == METADATA,
                "Unexpected Phase 1 metadata/label contract")

    def relative(self, path):
        return str(Path(path).relative_to(self.out))

    def log(self, message):
        self.logs.mkdir(parents=True, exist_ok=True)
        line = f"{now()} {message}"
        with (self.logs / "training.log").open("a", encoding="utf-8") as stream:
            print(line, file=stream)
        print(line, flush=True)

    def input_hashes(self):
        expected = self.phase1_manifest["source_hashes_before"]
        require(expected == self.phase1_manifest["source_hashes_after"], "Inconsistent Phase 1 source manifest")
        paths = {ROOT / relative: digest for relative, digest in expected.items()}
        for entry in self.phase1_manifest["tables"].values():
            paths[self.dataset / entry["file"]] = entry["sha256"]
        paths[self.phase1 / "build_features.py"] = self.phase1_manifest["build_script_sha256"]
        paths[self.phase1 / "feature_spec.py"] = self.phase1_manifest["feature_spec_sha256"]
        for parent, files in [
            (self.phase1, ("README.md", "DATA_PREPARATION_REPORT.md", "VALIDATION_REPORT.md", "DATASET_SUMMARY.json",
                           "FEATURE_DICTIONARY.csv", "FEATURE_GROUPS.json", "DAOTAO_FEATURE_MAPPING.csv",
                           "environment.json", "validate_features.py", "model_inputs.py")),
            (self.dataset, ("manifest.json", "train_preprocessing.json", "FEATURE_GROUPS.json", "validation.json",
                            "build_summary.json", "dataset_summary.json", "environment.json")),
        ]:
            paths.update({parent / name: None for name in files})
        historical_seed = load(CORRECTED / "metrics.json")["selected_seed"]
        for path in (CORRECTED / f"dkt_seed{historical_seed}.ckpt", CORRECTED / "run_status.json",
                     CORRECTED / "artifact_manifest.json", LEGACY / "artifact_manifest.json"):
            paths[path] = None
        actual = {str(path.relative_to(ROOT)): sha(path) for path in sorted(paths)}
        for path, digest in paths.items():
            require(digest is None or actual[str(path.relative_to(ROOT))] == digest, f"Input checksum mismatch: {path}")
        return actual

    def frame(self, split):
        frame = read_csv(self.dataset / self.phase1_manifest["tables"][split]["file"])
        require(list(frame.columns) == self.phase1_manifest["columns"], f"Schema differs in {split}")
        return frame

    def provenance(self):
        return {
            "config_sha256": sha(self.config_path),
            "fit_code_sha256": {name: sha(HERE / name) for name in ("common.py", "preprocess.py", "train_models.py")},
            "input_sha256": self.input_hashes(),
            "environment": {k: version(k) for k in ("numpy", "pandas", "scipy", "scikit-learn", "joblib",
                                                     "matplotlib", "threadpoolctl")},
            "python_version": platform.python_version(),
        }


def metrics(y, p, config):
    p = np.asarray(p, dtype=np.float64)
    require(len(p) == len(y) and np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all(), "Invalid probabilities")
    epsilon = config["log_loss_epsilon"]
    return {"targets": len(y), "positive": int(np.sum(y)), "negative": int(len(y) - np.sum(y)),
            "auc": float(roc_auc_score(y, p)),
            "accuracy": float(accuracy_score(y, p >= config["threshold"])),
            "log_loss": float(log_loss(y, np.clip(p, epsilon, 1 - epsilon), labels=[0, 1])),
            "brier": float(brier_score_loss(y, p)), "average_precision": float(average_precision_score(y, p))}


def prediction_frame(frame, p, config, model, experiment, split):
    result = frame[[*METADATA, "correct"]].copy()
    result["p_correct"] = p
    result["predicted_label"] = (p >= config["threshold"]).astype(int)
    result["model_name"] = model
    result["experiment_id"] = experiment
    result["split"] = split
    return result


def compare_targets(prediction, frame, *, ordered=True):
    left, right = prediction[[*METADATA, "correct"]], frame[[*METADATA, "correct"]]
    if not ordered:
        left, right = left.sort_values("event_id"), right.sort_values("event_id")
    require(left.event_id.is_unique and left.reset_index(drop=True).equals(right.reset_index(drop=True)),
            "Prediction target IDs/order, learners or labels differ")


def resources(run):
    memory = {}
    for entry in Path("/proc/meminfo").read_text().splitlines():
        key, value = entry.split(":", 1)
        if key in ("MemAvailable", "MemTotal", "SwapFree"):
            memory[key + "_KiB"] = int(value.split()[0])
    return {**memory, "logical_cpu_affinity": len(os.sched_getaffinity(0)),
            "free_disk_bytes": shutil.disk_usage(run.out).free, "workers": run.config["threads"],
            "python_executable": sys.executable, "platform": platform.platform()}

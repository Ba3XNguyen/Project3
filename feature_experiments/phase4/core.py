"""Phase 4 provenance, frozen data and output contracts."""
import hashlib
import os
import signal
import sys
import time
from importlib import metadata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FEATURES = HERE.parent
ROOT = FEATURES.parent
P2 = FEATURES / "phase2"
P3 = FEATURES / "phase3"
DATA = FEATURES / "outputs"
HIST = ROOT / "results/assist2009_phase2a"
PYKT = ROOT / "code/pykt-toolkit/pykt/models"
sys.path.insert(0, str(P2))
if (HERE / ".deps").is_dir():
    sys.path.insert(0, str(HERE / ".deps"))

from common import (compare_targets, dump, load, metrics, now, prediction_frame, read_csv, require, sha,
                    staged, write_csv)

SPLITS = ("train", "validation", "test")
META = ["event_id", "user_id", "order_id", "correct"]
MODELS = ("xgboost", "mlp", "dkvmn", "sakt", "akt")
EXPS = ("EXP02", "EXP04", "EXP05")
RUNS = {m: (EXPS if m in MODELS[:2] else ("skill-only",)) for m in MODELS}
PYKT_FILES = ("dkvmn.py", "sakt.py", "akt.py", "utils.py")
CORE_FILES = ("core.py", "sequence_dataset.py", "model_adapters.py", "train_kt.py", "train_tabular.py")


class Pause(Exception):
    """Graceful stop after an atomic periodic checkpoint."""


class Control:
    def __init__(self, minutes):
        self.end = time.monotonic() + 60 * minutes if minutes else float("inf")
        self.reason = None
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, self._stop)

    def _stop(self, sig, _frame):
        self.reason = signal.Signals(sig).name

    def stopping(self):
        return self.reason or ("wall-clock budget reached" if time.monotonic() >= self.end else None)

    def check(self):
        if reason := self.stopping():
            raise Pause(reason)


def environment():
    import shutil
    import torch
    packages = {}
    for name in ("pandas", "numpy", "scipy", "scikit-learn", "joblib", "matplotlib", "xgboost", "xgboost-cpu"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    portable = HERE / ".deps/xgboost/lib/libxgboost.so"
    return {"python": sys.version.split()[0], "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
            "logical_cpus": len(os.sched_getaffinity(0)),
            "memory": {line.split(":")[0]: line.split(":")[1].strip() for line in Path("/proc/meminfo").read_text().splitlines()
                       if line.startswith(("MemAvailable:", "MemTotal:"))},
            "disk_free_bytes": shutil.disk_usage(HERE).free, "libraries": packages,
            "cpu_model": next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                              if line.startswith("model name")),
            "xgboost_local_binary_sha256": sha(portable) if portable.is_file() else None}


def input_hashes():
    verified = load(P3 / "ANALYSIS_MANIFEST.json")["protected_sha256"]
    current = {name: sha(ROOT / name) for name in verified}
    require(current == verified, "Phase 3 protected source checksum mismatch")
    for path in [P3 / "VALIDATION_STATUS.json", P3 / "ANALYSIS_MANIFEST.json", P3 / "PHASE3_SUMMARY.md",
                 P3 / "FINAL_DATASET_RECOMMENDATION.csv", ROOT / "dataset_design/DATASET_READINESS.md",
                 *(PYKT / name for name in PYKT_FILES)]:
        current[str(path.relative_to(ROOT))] = sha(path)
    require(load(P3 / "VALIDATION_STATUS.json")["status"] == "COMPLETE"
            and load(FEATURES / "DATASET_SUMMARY.json")["status"] == "READY",
            "Prior phases are not validated")
    return current


class Context:
    def __init__(self, output, config):
        self.out = Path(output).resolve()
        require(self.out != HERE and not self.out.is_relative_to(ROOT / "results")
                and (not self.out.is_relative_to(ROOT) or self.out.is_relative_to(HERE)),
                "Choose a dedicated directory under Phase 4 or outside workspace")
        self.out.mkdir(parents=True, exist_ok=True)
        self.results = self.out / "results"
        self.results.mkdir(exist_ok=True)
        self.cfg = load(config)
        self.config_hash = sha(config)
        self.contract = load(DATA / "FEATURE_GROUPS.json")
        self.imputation = load(DATA / "train_preprocessing.json")
        self.skill = load(HIST / "skill_mapping.json")["skill_to_idx"]
        self.sources = input_hashes()
        self.code = {name: sha(HERE / name) for name in CORE_FILES}
        self.env = environment()
        self.statistics, self.targets = self.preflight()
        self.manifest = {"phase": 4, "config": self.cfg, "config_sha256": self.config_hash,
                         "fit_code_sha256": self.code, "input_sha256": self.sources,
                         "splits": self.statistics, "models": RUNS}
        manifest = self.results / "RUN_MANIFEST.json"
        if manifest.exists():
            require(load(manifest) == {**self.manifest, "models": {m:list(v) for m,v in RUNS.items()}},
                    "Output manifest differs. Use a new output directory for changed config/source.")
        else:
            dump(manifest, self.manifest)
        dump(self.results / "ENVIRONMENT.json", self.env)

    def preflight(self):
        events = read_csv(HIST / "target_eligibility.csv")
        split_manifest = load(HIST / "split_manifest.json")
        mapping = load(HIST / "skill_mapping.json")
        require(mapping["fitted_on"] == "train" and set(self.skill) == set(events.loc[events.split.eq("train"), "skill_id"].astype(str))
                and self.imputation["skill_categories"] == sorted(self.skill.values()), "Skill mapping mismatch")
        require(events.event_id.is_unique and set(events.correct) == {0, 1}
                and split_manifest["seed"] == self.cfg["seed"], "Event contract mismatch")
        stats, targets, users = {}, {}, {}
        for split in SPLITS:
            part = events[events.split.eq(split)]
            users[split] = set(part.user_id)
            require(users[split] == set(split_manifest["users"][split]), f"Wrong learner split: {split}")
            target = part.loc[part.common_target.eq(1), META].reset_index(drop=True)
            frame = read_csv(DATA / f"{split}.csv.gz", usecols=META)[META]
            compare_targets(target, frame)
            targets[split] = target
            stats[split] = {"learners": len(users[split]), "interactions": len(part),
                            "target_learners": target.user_id.nunique(), "targets": len(target)}
        require(sum(map(len, users.values())) == len(set.union(*users.values())), "Learner split overlap")
        history_stats = read_csv(P3 / "LEARNER_COUNTS.csv").set_index("split")
        for s, row in stats.items():
            require(all(row[a] == history_stats.loc[s,b] for a,b in {
                "learners":"learners_history", "interactions":"interactions_history",
                "target_learners":"learners_target", "targets":"targets"}.items()), "Phase 3 counts differ")
        return stats, targets

    def run_folder(self, model, exp):
        folder = self.out / "models" / f"{model}_{exp}"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def job_contract(self, model, exp):
        lib = self.env["libraries"]
        return {"model": model, "experiment": exp, "params": self.cfg[model],
                "config_sha256": self.config_hash, "code_sha256": self.code,
                "manifest_sha256": sha(self.results / "RUN_MANIFEST.json"),
                "python": self.env["python"], "torch": self.env["torch"],
                "runtime_libraries": {x: lib[x] for x in ("numpy", "scipy", "pandas", "scikit-learn",
                                                          *(("xgboost", "xgboost-cpu") if model == "xgboost" else ()))},
                "xgboost_binary_sha256": self.env["xgboost_local_binary_sha256"] if model == "xgboost" else None}

    def pred_path(self, model, exp, split):
        return self.out / "predictions" / split / f"{model}_{exp}.csv.gz"

    def predictions(self, model, exp, split, p):
        expected = self.targets[split]
        measured = metrics(expected.correct.to_numpy(), p, self.cfg)
        path = self.pred_path(model, exp, split)
        write_csv(path, prediction_frame(expected, p, self.cfg, model, exp, split))
        return measured, sha(path)

    def log(self, message):
        line = f"{now()} {message}"
        (self.out / "logs").mkdir(exist_ok=True)
        with (self.out / "logs" / "training.log").open("a", encoding="utf-8") as stream:
            print(line, file=stream)
        print(line, flush=True)


def finish(ctx, model, exp, checkpoint, prediction, history, fit_seconds, prep, best, started):
    folder = ctx.run_folder(model, exp)
    measured, checksum = ctx.predictions(model, exp, "validation", prediction)
    done = {"status": "FITTED", "model": model, "experiment": exp, "contract": ctx.job_contract(model, exp),
            "validation": measured, "validation_sha256": checksum, "checkpoint": checkpoint.name,
            "checkpoint_sha256": sha(checkpoint), "preprocessing": prep,
            "preprocessing_sha256": hashlib.sha256(__import__("json").dumps(prep, sort_keys=True).encode()).hexdigest(),
            "fit_seconds": fit_seconds, "history": history, "best_step": best, "steps":len(history),
            "started_at": started, "finished_at": now(), "checkpoint_bytes": checkpoint.stat().st_size,
            "device": ctx.cfg["device"]}
    dump(folder / "fit.json", done)
    ctx.log(f"FITTED {model} {exp} best={best}, val AUC={measured['auc']:.6f}, fit={fit_seconds:.1f}s")
    return done


def verified_fit(ctx, model, exp):
    folder = ctx.run_folder(model, exp)
    path = folder / "fit.json"
    if not path.exists():
        return None
    report = load(path)
    require(report["status"] == "FITTED" and report["contract"] == ctx.job_contract(model, exp)
            and sha(folder / report["checkpoint"]) == report["checkpoint_sha256"]
            and sha(ctx.pred_path(model, exp, "validation")) == report["validation_sha256"],
            f"Stored fit checksum mismatch: {model} {exp}")
    return report

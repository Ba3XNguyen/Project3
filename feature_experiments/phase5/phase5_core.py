"""Load immutable prior artifacts and provide per-cohort Phase 4 training adapters."""
import hashlib
import sys
from ast import literal_eval
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
FEATURES = HERE.parent
ROOT = FEATURES.parent
P4 = FEATURES / "phase4"
P4O = P4 / "outputs"
P2 = FEATURES / "phase2"
sys.path.insert(0, str(P4))

from core import (DATA, HIST, META, RUNS, SPLITS, Context as PriorContext, Control, Pause, compare_targets, dump,
                  environment, input_hashes, load, metrics, now, prediction_frame, read_csv, require, sha, write_csv)
from prepare_non_skill import PREP, check_prepared, frozen, sources

METRICS = ("auc", "accuracy", "log_loss", "brier", "average_precision")
FAMILIES = ("LR", "RF", "xgboost", "mlp")
EXPS = ("EXP02", "EXP05")
NON = "non_skill_builder"
SKILL = "skill_builder"
NAMES = {"LR": "Logistic Regression", "RF": "Random Forest", "xgboost": "XGBoost", "mlp": "MLP"}
CODE = ("phase5_core.py", "prepare_non_skill.py", "train_phase5.py")


def prior_guard():
    manifest = load(P4O / "results/RUN_MANIFEST.json")
    before = input_hashes()
    require(manifest["input_sha256"] == before and load(P4O / "results/PHASE4_RESULTS.json")["status"] == "COMPLETE"
            and load(P4O / "results/VALIDATION_STATUS.json")["status"] == "PASSED", "Phase 4 input/validation differs")
    for name, checksum in manifest["fit_code_sha256"].items():
        require(sha(P4 / name) == checksum, f"Phase 4 training source differs: {name}")
    digest = load(P4O / "results/REVIEW_ZIP.json")["sha256"]
    require(sha(ROOT / "EduBrain_Phase4_Review.zip") == digest, "Historical Phase 4 review archive differs")
    paths = [ROOT / "EduBrain_Phase4_Review.zip", *P4.glob("*.py"), P4 / "config.json",
             FEATURES / "build_features.py", FEATURES / "feature_spec.py"]
    paths.extend(p for p in (P4O / "results").iterdir() if p.is_file())
    for model, exps in RUNS.items():
        for exp in exps:
            folder = P4O / "models" / f"{model}_{exp}"
            fit_path = folder / "fit.json"
            fit = load(fit_path)
            pred = P4O / "predictions" / "validation" / f"{model}_{exp}.csv.gz"
            best = folder / fit["checkpoint"]
            require(sha(pred) == fit["validation_sha256"] and sha(best) == fit["checkpoint_sha256"],
                    "Phase 4 validation prediction/checkpoint differs")
            paths.extend([pred, *list(folder.iterdir())])
    for key, row in load(P4O / "results/TEST_GATE.json").items():
        pred = P4O / "predictions" / "test" / f"{key.replace('/', '_')}.csv.gz"
        require(sha(pred) == row["prediction_sha256"] and row["state"] == "COMPLETE",
                "Phase 4 test prediction differs")
        paths.append(pred)
    before.update({str(p.relative_to(ROOT)): sha(p) for p in paths if p.is_file()})
    return before


def tag(cohort, model, exp, seed):
    return f"{cohort}_{model}_{exp}_seed{seed}"


class Workspace:
    def __init__(self, out, config):
        self.out = Path(out).resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.results = self.out / "results"
        self.results.mkdir(exist_ok=True)
        self.config = load(config)
        self.env = environment()
        self.p4cfg = load(P4 / "config.json")
        self.p2cfg = load(P2 / "results/SELECTION_MANIFEST.json")["chosen_hyperparameters"]
        # The forest's parameters came from the Phase 2 selected preset, even for EXP02/EXP05.
        for model in ("LR", "RF"):
            file = load(P2 / "results/SELECTION_MANIFEST.json")["winners_by_family"][model]["fit_run_id"]
            record = load(P2 / "results/fits" / f"{file}.json")
            require(record["realized"] == self.p2cfg[model], "Archived estimator parameters differ from selection")
        self.protected = {**prior_guard(), **sources()}
        self.code = {name: sha(HERE / name) for name in CODE}
        self.fit_plan = ([(NON, m, e, self.config["non_skill_seed"]) for m in FAMILIES for e in EXPS]
                         + [(SKILL, m, e, seed) for m, es in self.config["skill_seed_plan"].items()
                            for e in es for seed in self.config["skill_extra_seeds"]])
        require(self.config["non_skill_seed"] == 42 and self.config["threads"] == self.p4cfg["threads"]
                and self.config["skill_seed_plan"] == {"mlp": ["EXP02", "EXP05"], "xgboost": ["EXP05"]}
                and self.config["skill_extra_seeds"] == [43, 44], "Phase 5 fit plan differs from frozen protocol")
        self.ns = self.out / "non_skill_features"
        manifest = {"config": self.config, "config_sha256": sha(config), "fit_code_sha256": self.code,
                    "source_sha256": self.protected, "fit_plan": [list(item) for item in self.fit_plan],
                    "phase4_config": self.p4cfg, "phase2_sklearn_configs": self.p2cfg}
        path = self.results / "RUN_MANIFEST.json"
        if path.exists():
            require(load(path) == manifest, "Run manifest differs, use a new output directory")
        else:
            dump(path, manifest)
        dump(self.results / "ENVIRONMENT.json", self.env)
        self.datasets = {}

    def log(self, message):
        PriorContext.log(self, message)

    def dataset(self, cohort):
        if cohort not in self.datasets:
            if cohort == NON:
                evidence = check_prepared(self.ns)
                _, targets, statistics, _, skill = frozen()
                path = self.ns
            else:
                path = DATA
                evidence = load(DATA / "manifest.json")
                skill = load(HIST / "skill_mapping.json")["skill_to_idx"]
                shim = SimpleNamespace(skill=skill, imputation=load(DATA / "train_preprocessing.json"), cfg=self.p4cfg)
                statistics, targets = PriorContext.preflight(shim)
            self.datasets[cohort] = (path, evidence, targets, statistics, skill)
        return self.datasets[cohort]

    def job(self, cohort, model, exp, seed):
        return Job(self, cohort, model, exp, seed)

    def recheck(self):
        require({**prior_guard(), **sources()} == self.protected, "Protected input changed")


class Job(PriorContext):
    """Adapt paths and contract without modifying Phase 4 training modules."""

    def __init__(self, workspace, cohort, model, exp, seed):
        self.ws = workspace
        self.cohort, self.model, self.exp, self.seed = cohort, model, exp, seed
        self.id = tag(cohort, model, exp, seed)
        self.out, self.results = workspace.out, workspace.results
        self.cfg = {**workspace.p4cfg, **workspace.p2cfg, "seed": seed}
        self.data, self.evidence, self.targets, self.statistics, self.skill = workspace.dataset(cohort)
        self.contract = load(self.data / "FEATURE_GROUPS.json")
        self.imputation = load(self.data / "train_preprocessing.json")
        self.env = workspace.env
        self.config_hash = sha(workspace.results / "RUN_MANIFEST.json")
        self.code = workspace.code

    def run_folder(self, model, exp):
        require((model, exp) == (self.model, self.exp), "Wrong job identity")
        folder = self.out / "models" / self.id
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def job_contract(self, model, exp):
        return {**super().job_contract(model, exp), "dataset": self.cohort, "seed": self.seed, "run_id": self.id,
                "prepared_manifest_sha256": sha(self.data / "manifest.json")}

    def pred_path(self, model, exp, split):
        require((model, exp) == (self.model, self.exp), "Wrong prediction job identity")
        return self.out / "predictions" / split / f"{self.id}.csv.gz"

    def predictions(self, model, exp, split, p):
        expected = self.targets[split]
        measured = metrics(expected.correct.to_numpy(), p, self.cfg)
        path = self.pred_path(model, exp, split)
        frame = prediction_frame(expected, p, self.cfg, model, exp, split)
        frame["dataset"], frame["seed"] = self.cohort, self.seed
        write_csv(path, frame)
        return measured, sha(path)

    def log(self, message):
        self.ws.log(f"{self.id} {message}")

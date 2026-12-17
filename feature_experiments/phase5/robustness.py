"""Paired learner bootstrap and equal-width calibration from frozen predictions."""
from types import SimpleNamespace

import numpy as np
from sklearn.metrics import roc_auc_score

from common import CORRECTED
from evaluation import aligned
from phase5_core import P2, P4O, ROOT, SKILL, load, metrics, require, sha, write_csv

CONTRASTS = {
    "test": (("MLP EXP05", "RF EXP04"), ("MLP EXP05", "XGBoost EXP05"),
             ("MLP EXP05", "DKT-LSTM"), ("XGBoost EXP05", "RF EXP04")),
    "validation": (("MLP EXP05", "MLP EXP02"),),
}
CALIBRATION = ("MLP EXP02", "MLP EXP05", "XGBoost EXP05", "RF EXP04", "LR EXP05")


def prediction_sources(split):
    phase2 = load(P2 / "results/SELECTION_MANIFEST.json")["winners_by_family"]
    result = {}
    for model in ("LR", "RF"):
        fit = phase2[model]["fit_run_id"]
        exp = phase2[model]["experiment_id"]
        result[f"{model} {exp}"] = P2 / "predictions" / split / f"{fit}.csv.gz"
    for label, name in (("MLP", "mlp"), ("XGBoost", "xgboost")):
        result[f"{label} EXP05"] = P4O / "predictions" / split / f"{name}_EXP05.csv.gz"
    if split == "validation":
        result["MLP EXP02"] = P4O / "predictions" / split / "mlp_EXP02.csv.gz"
    dkt_seed = load(CORRECTED / "metrics.json")["selected_seed"]
    result["DKT-LSTM"] = CORRECTED / f"predictions_dkt_seed{dkt_seed}_{split}.csv"
    return result


def inputs(ws, split, names):
    _, _, targets, _, _ = ws.dataset(SKILL)
    files = prediction_sources(split)
    for name in names:
        path = files[name]
        require(sha(path) == ws.protected[str(path.relative_to(ROOT))],
                f"Protected prediction checksum mismatch: {name}")
    ctx = SimpleNamespace(targets=targets)
    return targets[split], {name: aligned(ctx, files[name], split) for name in names}


class WeightedAUC:
    """Rank once and calculate weighted concordance with half credit for tied scores."""

    def __init__(self, y, p):
        order = np.argsort(p, kind="stable")
        self.order = order
        self.start = np.r_[0, np.flatnonzero(np.diff(p[order])) + 1]
        self.y = y[order]

    def __call__(self, w):
        sorted_weights = w[self.order]
        positives = np.add.reduceat(sorted_weights * self.y, self.start)
        total = np.add.reduceat(sorted_weights, self.start)
        negatives = total - positives
        denom = positives.sum() * negatives.sum()
        return float(np.dot(positives, np.cumsum(negatives) - .5 * negatives) / denom) if denom else np.nan


def bootstrap(ws, validate_reference=False):
    seed, replicates = ws.config["bootstrap_seed"], ws.config["bootstrap_replicates"]
    require(replicates == 1000, "Expected 1000 planned learner replicates")
    output = []
    for split, pairs in CONTRASTS.items():
        names = sorted({n for pair in pairs for n in pair})
        frame, p = inputs(ws, split, names)
        y = frame.correct.to_numpy()
        learners, member = np.unique(frame.user_id.to_numpy(), return_inverse=True)
        ranks = {name: WeightedAUC(y, p[name]) for name in names}
        base = {name: roc_auc_score(y, p[name]) for name in names}
        rng = np.random.default_rng(seed)
        differences = {pair: [] for pair in pairs}
        for i in range(replicates):
            multiplicity = np.bincount(rng.integers(len(learners), size=len(learners)), minlength=len(learners))
            weight = multiplicity[member]
            auc = {name: rank(weight) for name, rank in ranks.items()}
            if validate_reference and i in (0, 1, 9, 99, 999) and all(np.isfinite(s) for s in auc.values()):
                for name in names:
                    np.testing.assert_allclose(auc[name], roc_auc_score(y, p[name], sample_weight=weight), atol=1e-12)
            for left, right in pairs:
                delta = auc[left] - auc[right]
                if np.isfinite(delta):
                    differences[left, right].append(delta)
        for left, right in pairs:
            values = differences[left, right]
            require(values, "No valid learner replicates")
            output.append({"dataset": SKILL, "split": split, "model": left, "reference": right,
                           "delta_auc": float(base[left] - base[right]), "ci95_low": float(np.quantile(values, .025)),
                           "ci95_high": float(np.quantile(values, .975)), "valid_replicates": len(values),
                           "replicates": replicates, "learners": len(learners), "targets": len(frame), "seed": seed,
                           "scope": "post hoc historical test" if split == "test" else "historical validation"})
    return output


def calibration(ws, validate_reference=False):
    results, bins = [], []
    n_bins = ws.config["calibration_bins"]
    require(n_bins == 10, "Expected ten planned bins")
    edges = np.linspace(0, 1, n_bins + 1)
    for split in ("validation", "test"):
        names = [name for name in CALIBRATION if split == "validation" or name != "MLP EXP02"]
        frame, p = inputs(ws, split, names)
        y = frame.correct.to_numpy()
        for name in names:
            prob = p[name]
            measured = metrics(y, prob, ws.p4cfg)
            membership = np.searchsorted(edges[1:-1], prob, side="right")
            ece = 0.0
            for idx in range(n_bins):
                chosen = membership == idx
                count = int(chosen.sum())
                confidence = float(prob[chosen].mean()) if count else None
                empirical = float(y[chosen].mean()) if count else None
                if count:
                    ece += count / len(y) * abs(confidence - empirical)
                if validate_reference:
                    band = (prob >= edges[idx]) & ((prob < edges[idx + 1]) if idx < n_bins - 1 else (prob <= 1))
                    require(np.array_equal(chosen, band), "Calibration bin boundary is incorrect")
                bins.append({"dataset": SKILL, "split": split, "model": name, "bin": idx + 1,
                             "lower": float(edges[idx]), "upper": float(edges[idx + 1]), "count": count,
                             "mean_probability": confidence, "observed_accuracy": empirical})
            results.append({"dataset": SKILL, "split": split, "model": name, "targets": len(y), "bins": n_bins,
                            "auc": measured["auc"], "brier": measured["brier"], "log_loss": measured["log_loss"],
                            "ece": ece, "mean_probability": float(prob.mean()), "actual_accuracy_rate": float(y.mean()),
                            "definition": "equal-width [lower,upper); last bin includes 1; sample-weighted absolute gap"})
    return results, bins


def analyze(ws, task):
    if task in ("bootstrap", "both"):
        rows = bootstrap(ws)
        write_csv(ws.results / "BOOTSTRAP_COMPARISON.csv", rows)
        ws.log(f"BOOTSTRAP {len(rows)} comparisons")
    if task in ("calibration", "both"):
        scores, bins = calibration(ws)
        write_csv(ws.results / "CALIBRATION_METRICS.csv", scores)
        write_csv(ws.results / "CALIBRATION_BINS.csv", bins)
        from phase5_plots import draw_calibration

        draw_calibration(ws, bins)
        ws.log(f"CALIBRATION {len(scores)} model-split rows")

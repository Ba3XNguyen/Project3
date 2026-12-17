"""Render figures from validated metrics and prediction files."""
import os
import tempfile

# Keep matplotlib's font cache outside the repository.
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "edubrain-phase2-mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from common import load, read_csv
from evaluate import evaluate_historical

COLORS = {"LR": "#246f91", "RF": "#a54133"}


def plots(run):
    run.figures.mkdir(parents=True, exist_ok=True)
    validation = read_csv(run.results / "VALIDATION_METRICS.csv")
    deltas = read_csv(run.results / "FEATURE_CONTRIBUTIONS.csv")
    comparison = read_csv(run.results / "MODEL_COMPARISON.csv")
    selection = load(run.freeze_path)
    gate = load(run.test_gate_path)
    cumulative = [f"EXP{i:02}" for i in range(1, 6)]

    def save(fig, ax, filename, title, ylabel):
        ax.set_title(title, loc="left", fontweight="bold", pad=12)
        ax.set_ylabel(ylabel)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.22)
        ax.set_axisbelow(True)
        fig.tight_layout()
        fig.savefig(run.figures / filename, dpi=240)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    for family, color in COLORS.items():
        values = validation[validation.model_name.eq(family)].set_index("experiment_id")
        ax.plot(cumulative, values.loc[cumulative, "auc"], color=color, marker="o", label=family)
    ax.legend(frameon=False)
    save(fig, ax, "01_validation_auc_comparison.png", "Validation · Cumulative feature experiments", "ROC-AUC")

    for mode, groups, filename, title in [
        ("cumulative", ["F2", "F3", "F4", "F5"], "02_cumulative_feature_improvement.png",
         "Validation · AUC change when adding a group"),
        ("leave_one_out", ["F1", "F2", "F3", "F4", "F5"], "03_ablation_contributions.png",
         "Validation · EXP05 minus leave-one-group-out"),
    ]:
        fig, ax = plt.subplots(figsize=(7.6, 4.2))
        focus = deltas[deltas.split.eq("validation") & deltas.comparison.eq(mode)]
        x = np.arange(len(groups))
        for offset, (family, color) in zip((-.19, .19), COLORS.items()):
            values = focus[focus.model_name.eq(family)].set_index("feature_group")
            ax.bar(x + offset, values.loc[groups, "delta_auc"], width=.37, color=color, label=family)
        ax.set_xticks(x, groups)
        ax.axhline(0, color="#333333", linewidth=.7)
        ax.legend(frameon=False)
        save(fig, ax, filename, title, "Δ ROC-AUC")

    selected = comparison[comparison.selection_role.str.contains("historical|selected_by_validation")]
    labels = [r.model_name if r.model_name not in COLORS else f"{r.model_name}\n{r.experiment_id}"
              for r in selected.itertuples()]
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    bars = ax.bar(labels, selected.auc, color=[COLORS.get(m, "#788592") for m in selected.model_name])
    ax.set_ylim(0, max(selected.auc) * 1.14)
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=9)
    save(fig, ax, "04_model_comparison_test_auc.png", "Historical test · Frozen model comparison", "ROC-AUC")

    test = run.frame("test")
    _, scores = evaluate_historical(run, test)
    for family, row in selection["winners_by_family"].items():
        scores[f"{family} {row['experiment_id']}"] = read_csv(
            run.out / gate["predictions"][row["fit_run_id"]]["path"]
        ).p_correct.to_numpy()
    fig, ax = plt.subplots(figsize=(6.3, 5.0))
    for name, p in scores.items():
        x, y, _ = roc_curve(test.correct, p)
        ax.plot(x, y, label=name, linewidth=1.7)
    ax.plot([0, 1], [0, 1], color="#999999", linestyle=":", linewidth=1)
    ax.set_xlabel("False positive rate")
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    save(fig, ax, "05_test_roc_curves.png", "Historical test · ROC curves", "True positive rate")

    order = cumulative + [f"EXP05_without_F{i}" for i in range(1, 6)]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(order))
    for offset, (family, color) in zip((-.19, .19), COLORS.items()):
        values = validation[validation.model_name.eq(family)].set_index("experiment_id").loc[order, "fit_seconds"]
        ax.bar(x + offset, values, width=.37, color=color, label=family)
    ax.set_xticks(x, [*cumulative, *(f"−F{i}" for i in range(1, 6))])
    ax.set_xlabel("EXP04 and −F5 share one fit")
    ax.legend(frameon=False)
    save(fig, ax, "06_training_runtime.png", "Training · Estimator fit time", "Seconds")

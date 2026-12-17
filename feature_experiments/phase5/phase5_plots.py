"""Render aggregate Phase 5 figures with the non-interactive Matplotlib backend."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from common import staged
from phase5_core import NON, SKILL, read_csv

COLORS = {"historic": "#64748b", "tabular": "#0e7490", "kt": "#7c3aed"}


def save(ws, fig, name):
    folder = ws.out / "figures"
    folder.mkdir(exist_ok=True)
    with staged(folder / name) as temp:
        fig.savefig(temp, dpi=160, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def draw_calibration(ws, bins):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, split in zip(axes, ("validation", "test")):
        models = dict.fromkeys(row["model"] for row in bins if row["split"] == split)
        ax.plot([0, 1], [0, 1], color="#64748b", ls=":", lw=1)
        for model in models:
            rows = [r for r in bins if r["model"] == model and r["split"] == split and r["count"]]
            ax.plot([r["mean_probability"] for r in rows], [r["observed_accuracy"] for r in rows],
                    marker="o", ms=3, lw=1.3, label=model)
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Xác suất dự đoán trung bình",
               ylabel="Tỷ lệ đúng quan sát", title=split.capitalize())
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    fig.suptitle("Calibration Skill Builder · 10 bin đều")
    save(ws, fig, "05_calibration.png")


def render(ws, result, seeds, seed_summary, features):
    for cohort, title, figure in ((SKILL, "Skill Builder", "01_skill_builder_benchmark.png"),
                                  (NON, "Non-Skill Builder", "02_non_skill_builder_benchmark.png")):
        rows = result["skill" if cohort == SKILL else "non"]
        fit = [row for row in rows if row["test"]]
        ordered = sorted(fit, key=lambda row: row["test"]["auc"])
        fig, ax = plt.subplots(figsize=(8, max(3.5, .4 * len(rows) + 1.2)))
        if ordered:
            values = [r["test"]["auc"] for r in ordered]
            bars = ax.barh([r["model_name"] for r in ordered], values,
                           color=[COLORS["tabular"] if r["model_name"] in
                                  ("Logistic Regression", "Random Forest", "XGBoost", "MLP")
                                  else COLORS["kt"] if r["model_name"] != "Skill-frequency"
                                  else COLORS["historic"] for r in ordered])
            ax.bar_label(bars, labels=[f"{x:.4f}" for x in values], padding=4)
        else:
            ax.text(.5, .5, "Chưa có phương pháp qua kiểm chứng", transform=ax.transAxes, ha="center")
        ax.set(xlabel="ROC-AUC test", title=f"{title} · test lịch sử · {len(ordered)}/{10 if cohort == SKILL else 7}",
               xlim=(0, 1))
        ax.grid(axis="x", alpha=.2)
        save(ws, fig, figure)

    fig, ax = plt.subplots(figsize=(8, 4.4))
    groups = list(dict.fromkeys(f"{r['model_name']} {r['experiment']}" for r in seeds))
    for j, split in enumerate(("validation", "test")):
        summary = [r for r in seed_summary if r["split"] == split]
        if summary:
            locations = [groups.index(f"{r['model_name']} {r['experiment']}") + (.11 if j else -.11)
                         for r in summary]
            ax.errorbar(locations, [r["auc_mean"] for r in summary],
                        yerr=[r["auc_sd"] or 0 for r in summary], fmt="o", capsize=5, label=split)
    ax.set_xticks(range(len(groups)), groups)
    ax.set(ylabel="ROC-AUC trung bình ± SD qua seed", title="Skill Builder · seed 42, 43 và 44")
    ax.grid(alpha=.2)
    if ax.lines:
        ax.legend()
    save(ws, fig, "03_multi_seed.png")

    bpath = ws.results / "BOOTSTRAP_COMPARISON.csv"
    if bpath.exists():
        b = read_csv(bpath)
        fig, ax = plt.subplots(figsize=(10, 4.6))
        point = b.delta_auc.to_numpy()
        locations = np.arange(len(b))
        ax.hlines(locations, b.ci95_low, b.ci95_high, color="#0e7490")
        ax.plot(point, locations, "o", color="#0e7490")
        ax.axvline(0, color="#64748b", lw=1, ls=":")
        ax.set_yticks(locations, [f"{r.model} − {r.reference} ({r.split})" for r in b.itertuples()])
        ax.invert_yaxis()
        ax.set(xlabel="Δ ROC-AUC và CI 95%", title="Paired learner bootstrap · 1.000 mẫu lặp")
        ax.grid(axis="x", alpha=.2)
        save(ws, fig, "04_bootstrap_ci.png")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, cohort, title in zip(axes, (SKILL, NON), ("Skill Builder · seed 42", "Non-Skill Builder · seed 42")):
        rows = [r for r in features if r["dataset"] == cohort]
        for model in dict.fromkeys(row["model_name"] for row in rows):
            candidates = sorted((r for r in rows if r["model_name"] == model), key=lambda r: r["experiment"])
            if {r["experiment"] for r in candidates} == {"EXP02", "EXP05"}:
                ax.plot([r["experiment"] for r in candidates], [r["validation_auc"] for r in candidates],
                        marker="o", label=model)
        ax.set(title=title, ylabel="ROC-AUC validation")
        ax.grid(alpha=.2)
        if ax.lines:
            ax.legend(fontsize=8)
    fig.suptitle("Bộ feature tối giản và bộ đủ hành vi")
    save(ws, fig, "06_exp02_vs_exp05.png")

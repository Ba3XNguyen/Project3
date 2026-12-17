"""Render only verified metrics and saved probabilities."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

from core import staged
from evaluation import NAMES

COLORS = {"Tabular": "#155e75", "KT": "#7c3aed", "Baseline": "#64748b"}


def figures(ctx, entries):
    out = ctx.out / "figures"
    out.mkdir(exist_ok=True)
    rows = [row for row in entries["rows"] if row["test"]]

    def save(fig, name):
        with staged(out / name) as temp:
            fig.savefig(temp, dpi=160, bbox_inches="tight", facecolor="white")
        plt.close(fig)

    def bars(subset, title, name):
        ordered = sorted(subset, key=lambda row: row["test"]["auc"])
        fig, ax = plt.subplots(figsize=(7.8, max(3.3, 1.3 + 0.43 * len(ordered))))
        values = [row["test"]["auc"] for row in ordered]
        bars = ax.barh([row["model_name"] for row in ordered], values, color=[COLORS[r["group"]] for r in ordered])
        ax.bar_label(bars, labels=[f"{v:.4f}" for v in values], padding=4)
        ax.set(xlim=(0, 1), xlabel="ROC-AUC trên test", title=title)
        ax.grid(axis="x", alpha=.2)
        save(fig, name)

    bars(rows, f"Benchmark trên test lịch sử ({len(rows)}/10 phương pháp)", "01_all_models_test_auc.png")
    fig, ax = plt.subplots(figsize=(7.6, 4.4))
    for model in ("xgboost", "mlp"):
        fits = [(exp, entries["fits"][model, exp]["validation"]["auc"])
                for exp in ("EXP02", "EXP04", "EXP05") if (model, exp) in entries["fits"]]
        if fits:
            ax.plot([exp for exp, _ in fits], [v for _, v in fits], marker="o", label=NAMES[model])
    if ax.lines:
        ax.legend()
    else:
        ax.text(.5, .5, "Chưa có fit tabular qua kiểm chứng", transform=ax.transAxes, ha="center")
    ax.set(title="So sánh nhóm đặc trưng trên validation", ylabel="ROC-AUC", xlabel="Cấu hình")
    ax.grid(alpha=.2)
    save(fig, "02_tabular_feature_comparison.png")
    bars([r for r in rows if r["group"] in ("KT", "Baseline")], "Baseline và Knowledge Tracing", "03_kt_model_comparison.png")

    fig, ax = plt.subplots(figsize=(7.8, 5.5))
    y = ctx.targets["test"].correct.to_numpy()
    for row in rows:
        name = row["model_name"]
        fpr, tpr, _ = roc_curve(y, entries["test_probabilities"][name])
        ax.plot(fpr, tpr, lw=1.05, label=f"{name} ({row['test']['auc']:.3f})")
    ax.plot([0, 1], [0, 1], color="grey", lw=.8, ls=":")
    ax.legend(fontsize=8, loc="lower right")
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title="Đường ROC trên test lịch sử")
    ax.grid(alpha=.15)
    save(fig, "04_roc_curves.png")

    fig, ax = plt.subplots(figsize=(7.7, max(3.4, .5 * len(entries["fits"]) + 1.2)))
    done = sorted(entries["fits"].values(), key=lambda fit: fit["fit_seconds"])
    runtime = [item["fit_seconds"] for item in done]
    if done:
        bars = ax.barh([f"{NAMES[f['model']]} {f['experiment']}" for f in done], runtime,
                       color=[COLORS["Tabular" if f["model"] in ("xgboost", "mlp") else "KT"] for f in done])
        ax.bar_label(bars, labels=[f"{x:.1f} s" for x in runtime], padding=4)
        ax.set_xlim(0, max(runtime) * 1.17)
    else:
        ax.text(.5, .5, "Chưa có fit qua kiểm chứng", transform=ax.transAxes, ha="center")
    ax.set(xlabel="Thời gian fit (giây)", title="Thời gian huấn luyện các lượt Phase 4")
    save(fig, "05_training_runtime.png")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for fit in entries["fits"].values():
        ax = axes[int(fit["model"] == "xgboost")]
        history = fit["history"]
        label = f"{NAMES[fit['model']]} {fit['experiment']}"
        ax.plot([r["step"] for r in history], [r["val_auc"] for r in history], label=label)
        ax.scatter(fit["best_step"], fit["validation"]["auc"], s=15)
    for axis, xlabel in zip(axes, ("Epoch", "Boosting round")):
        if axis.lines:
            axis.legend(fontsize=7)
        axis.set(xlabel=xlabel, ylabel="Validation ROC-AUC")
        axis.grid(alpha=.2)
    save(fig, "06_training_curves.png")

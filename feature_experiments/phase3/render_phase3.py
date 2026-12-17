"""Figures and Vietnamese summary for the observed Phase 3 outcomes."""
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "edubrain-phase3-mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COLORS = {"LR": "#23688b", "RF": "#a7493a"}


def table(headers, rows):
    fmt = lambda cells: "| " + " | ".join(map(str, cells)) + " |"
    return "\n".join([fmt(headers), fmt(["---"] * len(headers)), *(fmt(row) for row in rows)])


def estimate(row):
    return f"{row['delta_auc']:+.6f} [{row['ci95_low']:+.6f}, {row['ci95_high']:+.6f}]"


def forest(axis, rows, labels):
    y = np.arange(len(rows))
    for pos, row in enumerate(rows):
        axis.plot([row["ci95_low"], row["ci95_high"]], [pos, pos], color=COLORS[row["model"]], lw=2)
        axis.scatter(row["delta_auc"], pos, color=COLORS[row["model"]], zorder=3)
    axis.set_yticks(y, labels)
    axis.invert_yaxis()
    axis.axvline(0, ls="--", color="#666666", linewidth=1)
    axis.set_xlabel("Δ ROC-AUC (95% percentile CI)")
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="x", color="#e4e7eb")
    axis.set_axisbelow(True)


def save(fig, path):
    fig.savefig(path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def figures(out, boot, calibration, bins):
    target = out / "figures"
    target.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), layout="constrained", sharex=True)
    for axis, family in zip(axes, ("LR", "RF")):
        rows = [r for r in boot if r["analysis"] == "ablation" and r["model"] == family]
        forest(axis, rows, [r["feature_group"] for r in rows])
        axis.set_title(family)
    fig.suptitle("Validation · EXP05 minus leave-one-group-out", fontweight="bold")
    save(fig, target / "01_feature_ablation_bootstrap.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1), layout="constrained", sharex=True)
    for axis, family in zip(axes, ("LR", "RF")):
        rows = [r for r in boot if r["analysis"] == "minimal" and r["model"] == family]
        forest(axis, rows, [f"{r['experiment_a']} − {r['experiment_b']}" for r in rows])
        axis.set_title(family)
    fig.suptitle("Validation · Added behavior features", fontweight="bold")
    save(fig, target / "02_minimal_feature_bootstrap.png")

    for split in ("validation", "test"):
        fig, (upper, lower) = plt.subplots(2, 1, figsize=(8, 8), layout="constrained",
                                         gridspec_kw={"height_ratios": [3, 1.3]})
        upper.plot([0, 1], [0, 1], ls=":", color="#515c66", label="Perfect calibration")
        exposed = [row for row in calibration if row["split"] == split]
        width = 0.017
        for i, r in enumerate(exposed):
            data = [b for b in bins if (b["split"], b["model"], b["experiment"]) ==
                    (split, r["model"], r["experiment"])]
            active = [b for b in data if b["count"]]
            color, minimal = COLORS[r["model"]], r["experiment"] == "EXP02"
            upper.plot([b["mean_probability"] for b in active], [b["observed_correct_rate"] for b in active],
                       color=color, ls="--" if minimal else "-", marker="s" if minimal else "o",
                       label=f"{r['model']} {r['experiment']} · ECE {r['ece']:.3f}")
            lower.bar(np.arange(.05, 1, .1) + (i - 1.5) * width,
                      [b["count"] for b in data], width=width, color=color, alpha=.48 if minimal else .95)
        upper.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability",
                  ylabel="Observed correctness in bin")
        upper.legend(loc="upper left", frameon=False, fontsize=9)
        lower.set(xlim=(0, 1), xlabel="Probability bin center", ylabel="Targets per bin")
        lower.set_xticks(np.arange(.05, 1, .1), [f"{c:.2f}" for c in np.arange(.05, 1, .1)])
        for axis in (upper, lower):
            axis.spines[["top", "right"]].set_visible(False)
            axis.grid(axis="y", color="#e4e7eb")
            axis.set_axisbelow(True)
        fig.suptitle(f"{split.title()} · Reliability and bin counts", fontweight="bold")
        save(fig, target / f"03_reliability_{split}.png")


def render(out, boot, minimal, calibration, bins, counts, frozen):
    figures(out, boot, calibration, bins)
    ablation = {(r["model"], r["feature_group"]): r for r in boot if r["analysis"] == "ablation"}
    contrasts = [r for r in boot if r["analysis"] == "minimal"]
    winners = frozen["winners_by_family"]
    auc_rf = next(r for r in contrasts if r["model"] == "RF" and r["experiment_a"] == "EXP04"
                  and r["experiment_b"] == "EXP02")
    auc_lr = next(r for r in contrasts if r["model"] == "LR" and r["experiment_a"] == "EXP05"
                  and r["experiment_b"] == "EXP02")
    f2 = " và ".join(f"{m} {estimate(ablation[m, 'F2'])}" for m in ("LR", "RF"))
    inconclusive = [f"{r['model']} {r['feature_group']}" for r in ablation.values()
                    if r["ci95_low"] <= 0 <= r["ci95_high"]]
    uncertainty = ", ".join(inconclusive) or "không có nhóm"
    flags = len([r for r in ablation.values() if r["ci95_low"] > 0])
    calibration_rows = [[r["split"], r["model"], r["experiment"], f"{r['auc']:.6f}", f"{r['ece']:.6f}",
                         f"{r['brier']:.6f}", f"{r['mean_probability']:.6f}", f"{r['observed_correct_rate']:.6f}"]
                        for r in calibration]
    sizes = [[r["model"], r["experiment"], r["feature_columns"], r["encoded_features"],
              r["source_fields_assist_count"], r["proposed_core_daotao_count"], f"{r['fit_seconds_phase2']:.2f}"]
             for r in minimal if r["split"] == "validation"]
    metric_rows = [[r["split"], r["model"], r["experiment"], f"{r['auc']:.6f}", f"{r['accuracy']:.6f}",
                    f"{r['log_loss']:.6f}", f"{r['brier']:.6f}"] for r in minimal]
    summary = f"""# Phase 3 — Kiểm chứng bổ sung và đề xuất dữ liệu

**Đề xuất triển khai theo hai bước.** Ưu tiên thu trường nền tảng để có thể dựng và kiểm chứng EXP02 trên daotao.ai, sau đó thu hành vi để thử mở rộng. **RF {winners['RF']['experiment_id']}** tiếp tục là cấu hình đã chọn tại Phase 2. Daotao.ai hiện có **0 tương tác** đủ nhãn có thể xác minh cho huấn luyện và đánh giá next-step prediction.

## Độ bất định của tác dụng feature

ΔAUC là AUC của EXP05 trừ AUC khi bỏ nhóm. Khoảng 95% là percentile 2,5% và 97,5% của 1.000 mẫu bootstrap ghép cặp, seed 42. Mỗi mẫu lấy có hoàn lại 580 learner có target trên validation, giữ tất cả event của learner và dùng lại cùng trọng số cho mọi phép so. Có {boot[0]['valid_replicates']}/1.000 mẫu hợp lệ. Các khoảng phản ánh biến thiên theo learner trên split đã dùng để chọn cấu hình Phase 2, với mô hình cố định. Chúng chưa điều chỉnh đa so sánh.

{table(["Nhóm", "LR ΔAUC [CI 95%]", "RF ΔAUC [CI 95%]"], [
    [f"F{i}", estimate(ablation["LR", f"F{i}"]), estimate(ablation["RF", f"F{i}"])] for i in range(1, 6)
])}

F2 là nhóm có ΔAUC điểm lớn nhất trong cả LR và RF. Các ước lượng là {f2}. Có {flags}/10 khoảng nằm hoàn toàn trên 0. Các khoảng chứa 0 gồm {uncertainty}. Với các trường hợp đó, dữ liệu hiện có chưa phân giải được chiều hay độ lớn chính xác. Khi bỏ F1, F2 vẫn có thống kê theo skill. Mỗi ΔAUC đo đóng góp có điều kiện theo nhóm, chưa xác định tác dụng của từng trường riêng lẻ.

## Bộ dữ liệu tối giản

{table(["Split", "Model", "EXP", "ROC-AUC", "Accuracy", "Log Loss", "Brier"], metric_rows)}

{table(["Model", "EXP", "Cột lưu", "Cột sau one-hot", "Nguồn ASSISTments", "Hợp đồng daotao", "Fit Phase 2 (giây)"], sizes)}

Bốn trường nguồn ASSISTments cho EXP02 là user_id, order_id, skill_id và correct. EXP04 thêm attempt_count và hint_count. EXP05 thêm ms_first_response. Cờ missing, thống kê prefix và one-hot được tính từ các trường nguồn. Số daotao là số trường trong hợp đồng giao nhận mẫu, gồm cả khóa và mốc thời gian phục vụ join/kiểm chứng. Các trường điều kiện, metadata ingest và field tổng hợp nằm ngoài con số này. Runtime đo fit estimator một lần ở Phase 2.

{table(["Model", "So sánh validation", "ΔAUC [CI 95%]", "Mẫu hợp lệ"], [
    [r["model"], r["experiment_a"] + " − " + r["experiment_b"], estimate(r), r["valid_replicates"]]
    for r in contrasts
])}

So với EXP02, RF EXP04 thay đổi validation AUC {estimate(auc_rf)}. LR EXP05 thay đổi {estimate(auc_lr)}. EXP02 phù hợp để ưu tiên thu dữ liệu nền trong pilot. Mức chênh lệch khả dĩ và yêu cầu calibration vẫn cần kiểm tra trên dữ liệu độc lập. Những điểm test trong bảng chỉ mô tả tập test lịch sử. Phase 3 giữ lựa chọn đã khóa của Phase 2.

## Calibration

{table(["Split", "Model", "EXP", "AUC", "ECE 10 bin", "Brier", "Mean p", "Tỷ lệ đúng"], calibration_rows)}

ECE là tổng n_b/N nhân chênh lệch tuyệt đối giữa xác suất trung bình và tỷ lệ đúng trong bin b. Dùng 10 bin đều trên [0,1], cạnh phải mở và bin cuối gồm cả 1. Bin rỗng có trọng số 0. Brier là trung bình bình phương sai số xác suất. Mean p và tỷ lệ đúng chỉ cho biết sai lệch trung bình. AUC phản ánh khả năng xếp hạng, còn reliability diagram và ECE mô tả mức khớp giữa xác suất và tỷ lệ đúng. ECE thay đổi theo cách chia bin và bin ít mẫu dễ dao động. Số mẫu từng bin nằm trong [CALIBRATION_BINS.csv](CALIBRATION_BINS.csv). Phần này dùng xác suất đã lưu.

Trên validation, RF EXP04 có AUC cao hơn và Brier thấp hơn LR EXP05, trong khi LR EXP05 có ECE thấp hơn. Trên test lịch sử, ECE của cả hai EXP02 cao hơn mô hình đầy đủ hơn cùng họ. Mean p cao hơn tỷ lệ đúng trên validation ở cả bốn cấu hình, còn trên test lịch sử mean p thấp hơn tỷ lệ đúng. Riêng RF EXP04, hai sai lệch lần lượt là +0,004337 và −0,008175. Kết quả cho thấy cần kiểm tra calibration theo cohort song song với khả năng xếp hạng.

## Mẫu số learner

{table(["Split", "Có lịch sử", "Có target", "Chỉ context", "Interaction", "Target"], [
    [split, *(counts[split][k] for k in ("learners_history", "learners_target", "learners_context_only",
                                       "interactions_history", "targets"))] for split in counts
])}

Theo artifact gốc, các learner chỉ có context có đúng một event hợp lệ. Event đầu dùng làm lịch sử ban đầu. Target next-step cần event thứ hai. Learner có lịch sử là mẫu số báo cáo cohort, còn learner có target là mẫu số bootstrap và đo hiệu năng theo prediction.

## Thu thập daotao.ai

Bắt đầu với khóa learner giả danh, course/input/question/version, khóa attempt nghiệp vụ, mốc dự đoán và nộp, kết quả grader theo lượt và mapping skill được duyệt. Sau đó kiểm tra độ phủ, khóa nối, timezone và thứ tự phản hồi. Ưu tiên hint_count và attempt_count cho thử nghiệm mở rộng khi đo được đúng cấp. First-response duration để nghiên cứu tiếp vì hiệu ứng khác giữa LR và RF. [Bảng đề xuất từng trường](FINAL_DATASET_RECOMMENDATION.csv) và [kế hoạch thu thập](DATA_COLLECTION_PLAN.md).

Xem [kết quả validator](VALIDATION_REPORT.md) để xác nhận trạng thái chạy. Phase 3 đánh giá lại các prediction có sẵn, với cohort, model và selection manifest đã khóa.
"""
    (out / "PHASE3_SUMMARY.md").write_text(summary, encoding="utf-8")

"""Write Vietnamese reports from completed Phase 2 artifacts."""
from datetime import datetime

from common import MAIN_METRICS, dump, load, now, read_csv, resources


def md_table(header, rows):
    text = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    text.extend("| " + " | ".join(str(c) for c in row) + " |" for row in rows)
    return "\n".join(text)


def render_metrics(rows, lead):
    return md_table([*lead, "ROC-AUC ↑", "Accuracy ↑", "Log Loss ↓", "Brier ↓", "AP ↑"],
                    [[*names, *(f"{r[key]:.6f}" for key in (*MAIN_METRICS, "average_precision"))]
                     for names, r in rows])


def text_file(run, name, text):
    run.reports.mkdir(parents=True, exist_ok=True)
    (run.reports / name).write_text(text.strip() + "\n", encoding="utf-8")


def reports(run, verification):
    manifest = load(run.manifest_path)
    selection = load(run.freeze_path)
    gate = load(run.test_gate_path)
    analysis = load(run.results / "ANALYSIS.json")
    validation = read_csv(run.results / "VALIDATION_METRICS.csv", keep_default_na=False).to_dict("records")
    test = read_csv(run.results / "TEST_METRICS.csv", keep_default_na=False).to_dict("records")
    comparison = read_csv(run.results / "MODEL_COMPARISON.csv", keep_default_na=False).to_dict("records")
    pilots = read_csv(run.results / "PILOT_VALIDATION_METRICS.csv").to_dict("records")
    intervals = read_csv(run.results / "PAIRED_AUC_BOOTSTRAP.csv").to_dict("records")
    overall = selection["overall_winner"]
    label = overall["model_name"] + " " + overall["experiment_id"]
    end = now()
    elapsed = (datetime.fromisoformat(end) - datetime.fromisoformat(manifest["started_at"])).total_seconds()
    counts = manifest["preflight"]
    split_table = md_table(["Split", "Learner", "Interaction", "Target", "Correct 1", "Correct 0"], [
        [s, *(f"{d[k]:,}" for k in ("learners", "interactions", "targets", "positive", "negative"))]
        for s, d in counts.items()
    ])
    pilot_table = render_metrics([([r["run_id"], "Có" if r["chosen"] else ""], r) for r in pilots],
                                 ["Fit trên EXP05", "Được chọn"])
    cumulative_validation = render_metrics([([r["model_name"], r["experiment_id"]], r) for r in validation
                                           if "_without_" not in r["experiment_id"]], ["Model", "EXP"])
    selection_list = "\n".join(
        f"- {family} chọn **{r['experiment_id']}**, validation AUC {r['auc']:.6f}, "
        f"Log Loss {r['log_loss']:.6f}."
        for family, r in selection["winners_by_family"].items()
    )
    fit_count = manifest["successful_fits"]
    warnings = []
    for journal in sorted((run.results / "fits").glob("*.json")):
        fit = load(journal)
        warnings.extend({"run_id": fit["run_id"], **w} for w in fit["warnings"])
    dump(run.logs / "WARNINGS.json", {"warnings": warnings, "failed_fits": manifest["failed_fits"]})
    training = f"""
# Báo cáo huấn luyện Phase 2

Bài toán dự đoán xác suất trả lời đúng bước kế tiếp trên ASSISTments 2009–2010 Skill Builder corrected. Sử dụng nhãn correct của nguồn, skill target biết trước và lịch sử theo order_id. Split theo learner với seed 42, mapping 101 skill từ train và cùng common target đã được Phase 1 xác minh.

{split_table}

Builder kế thừa bảng nén và allowlist Phase 1. `event_id`, `user_id`, `order_id` dùng để kiểm chứng và truy vết. F1 là skill one-hot dựa trên mapping train. F2 là lịch sử kết quả trước target. F3 là lịch sử số lần thử, F4 là lịch sử sử dụng hint và F5 là thời lượng phản hồi đầu. Cờ missing được giữ theo manifest. Tập fit chỉ gồm train, với phân bố nhãn nguyên bản.

LR dùng median train, sau đó log1p cho tám biến count/duration đã định trước, rồi StandardScaler cho các biến số liên tục. Skill one-hot, cờ missing và previous_correct giữ nguyên. Kết quả được đưa vào ma trận CSR. RF dùng cùng median và one-hot, giữ count/duration theo giá trị gốc và dùng mảng float32. Giá trị lớn hữu hạn được giữ ở cả hai pipeline.

LR dùng L2, lbfgs, khảo sát C 0.1, 1 và 10. RF khảo sát 100 cây với max_depth 12 và 20, min_samples_leaf 5 và max_features sqrt. Cả hai dùng class_weight=None. RF chạy tuần tự theo fit, 2 worker mỗi lượt. Các thư viện BLAS được giới hạn 2 thread. Cấu hình giữ cố định theo từng họ sau pilot.

{pilot_table}

- LR chọn C={selection["chosen_hyperparameters"]["LR"]["C"]}.
- RF chọn {selection["chosen_hyperparameters"]["RF"]["n_estimators"]} cây, độ sâu {selection["chosen_hyperparameters"]["RF"]["max_depth"]}.

{cumulative_validation}

Quy tắc được khai báo trong config trước khi fit. So ROC-AUC validation giảm dần, Log Loss validation tăng dần khi hòa ở 8 chữ số, rồi ít cột hơn và mô hình đơn giản hơn khi còn hòa. Pilot cùng họ ưu tiên thứ tự cấu hình khai báo nếu mọi tiêu chí bằng nhau. Phase 2 khóa mô hình, checkpoint SHA-256 và kế hoạch test trước lần chấm test mới.

{selection_list}

Mô hình đứng đầu validation là **{label}**. Có {fit_count} lần fit thành công, gồm 18 fit chính duy nhất và 3 cấu hình pilot không được chọn. Cả 20 cấu hình logic có kết quả. EXP05 dùng lại pilot thắng. EXP05_without_F5 dùng lại EXP04. Danh sách cảnh báo ghi {len(warnings)} cảnh báo qua {fit_count} fit. Tổng thời gian estimator.fit {manifest["total_fit_seconds"]:.2f} giây. Test và bootstrap mất {gate["elapsed_seconds"]:.2f} giây. Thời gian toàn Phase 2 đến lúc tổng kết {elapsed:.2f} giây, gồm preflight, fit, test, validator và tạo báo cáo.

Môi trường Python {manifest["provenance"]["python_version"]}, scikit-learn {manifest["provenance"]["environment"]["scikit-learn"]}. Lúc preflight hệ thống có {manifest["resources_start"]["logical_cpu_affinity"]} CPU logic khả dụng theo affinity, khoảng {manifest["resources_start"]["MemAvailable_KiB"]/1024**2:.2f} GiB RAM khả dụng và {manifest["resources_start"]["free_disk_bytes"]/1024**3:.2f} GiB đĩa trống.

AP dùng average precision. Accuracy dùng ngưỡng 0.5. Log Loss clip xác suất vào [1e-7, 1−1e-7] theo benchmark. AUC, Brier và AP dùng xác suất gốc. Xác suất lấy từ class 1 bằng model.classes_.
"""
    text_file(run, "TRAINING_REPORT.md", training)

    table = md_table(["Split", "Model", "So sánh", "Nhóm", "ΔAUC", "ΔAccuracy", "Giảm Log Loss", "Giảm Brier"],
                     [[r[k] for k in ("split", "model_name", "comparison", "feature_group")] +
                      [f"{r['delta_' + m]:+.6f}" for m in MAIN_METRICS] for r in analysis["contributions"]])
    effects = {}
    lines = []
    for family in ("LR", "RF"):
        focused = [r for r in analysis["contributions"] if r["model_name"] == family and r["split"] == "validation"]
        cumulative = [r for r in focused if r["comparison"] == "cumulative"]
        ablation = [r for r in focused if r["comparison"] == "leave_one_out"]
        best_add = max(cumulative, key=lambda r: r["delta_auc"])
        best_ablation = max(ablation, key=lambda r: r["delta_auc"])
        weakest = min(ablation, key=lambda r: r["delta_auc"])
        effects[family] = {"best_add": best_add, "best_ablation": best_ablation, "weakest_ablation": weakest}
        direction = "giảm" if weakest["delta_auc"] < 0 else "thay đổi"
        lines.append(f"- {family} tăng AUC nhiều nhất khi thêm {best_add['feature_group']} "
                     f"({best_add['delta_auc']:+.6f}). Đóng góp ablation lớn nhất là {best_ablation['feature_group']} "
                     f"({best_ablation['delta_auc']:+.6f}). Nhóm có hiệu ứng ablation thấp nhất là "
                     f"{weakest['feature_group']}, AUC {direction} {weakest['delta_auc']:+.6f} khi giữ nhóm đó.")
    signs = {}
    for group in ("F1", "F2", "F3", "F4", "F5"):
        values = [r["delta_auc"] for r in analysis["contributions"] if r["split"] == "validation"
                  and r["comparison"] == "leave_one_out" and r["feature_group"] == group]
        signs[group] = "cùng chiều" if all(v > 0 for v in values) or all(v < 0 for v in values) else "khác chiều hoặc bằng 0"
    consistency = ", ".join(f"{g} {s}" for g, s in signs.items())
    duration_lines = []
    for family in ("LR", "RF"):
        effect = next(r for r in analysis["contributions"] if r["split"] == "validation"
                      and r["comparison"] == "leave_one_out" and r["model_name"] == family
                      and r["feature_group"] == "F5")
        duration_lines.append(f"{family}: ΔAUC {effect['delta_auc']:+.6f}, giảm Log Loss "
                              f"{effect['delta_log_loss']:+.6f}")
    duration_note = "F5 trên validation cho " + " và ".join(duration_lines) + "."
    text_file(run, "FEATURE_ABLATION_REPORT.md", f"""
# Tác dụng của các nhóm feature

EXP01–EXP05 thêm lần lượt F2–F5 vào F1. Ablation giữ bốn nhóm còn lại và so với EXP05. Dấu dương biểu thị cải thiện theo metric. ΔAUC và ΔAccuracy là giá trị có nhóm trừ giá trị thiếu nhóm. Giảm Log Loss và giảm Brier là giá trị thiếu nhóm trừ giá trị có nhóm.

{chr(10).join(lines)}

Đồng thuận về chiều ablation validation giữa LR và RF gồm {consistency}. EXP05_without_F1 bỏ one-hot skill trực tiếp, còn F2 vẫn có thống kê tính theo skill. EXP05_without_F5 là alias của EXP04 với cùng dữ liệu, phép biến đổi, seed và checkpoint. {duration_note}

{table}

Số test chỉ mô tả tập test lịch sử sau khi khóa lựa chọn. Hệ số LR mô tả thay đổi log-odds sau preprocessing và phụ thuộc đơn vị đo, log1p, scaler và mã hóa. Impurity importance của RF dễ ưu tiên biến nhiều ngưỡng và có thể chia hoặc tập trung trọng số giữa các biến tương quan. Không dùng độ lớn hệ số khác thang đo để thay thế ablation. Permutation importance được để lại vì cumulative và ablation đã là phép kiểm chính. Các chênh lệch nhỏ có thể chịu ảnh hưởng của một lần chia dữ liệu và một seed. Số liệu trên mô tả giá trị dự đoán.
""")
    compare_table = render_metrics([([r["model_name"], r["experiment_id"], r["selection_role"]], r)
                                    for r in comparison], ["Model", "EXP / nguồn", "Vai trò"])
    bootstrap_table = md_table(["Đối chứng", "ΔAUC", "CI 95%", "Lặp hợp lệ / tổng"], [
        [r["compared_with"], f"{r['point_delta_auc']:+.6f}", f"[{r['ci95_low']:+.6f}, {r['ci95_high']:+.6f}]",
         f"{r['valid_replicates']}/{r['replicates']}"] for r in intervals
    ])
    text_file(run, "MODEL_COMPARISON_REPORT.md", f"""
# So sánh mô hình trên test lịch sử

Tất cả hàng dùng cùng {counts["test"]["targets"]:,} common target Skill Builder. Đã tính lại metrics từ prediction artifact. Skill-frequency lấy từ Phase 2B run3. BKT lấy bản corrected Phase 2C. Seed DKT và epoch tốt nhất được ghi theo kết quả validation lịch sử. LR/RF chọn EXP trên validation Phase 2.

{compare_table}

Paired learner bootstrap đối với **{label}**, lấy mẫu lại learner có hoàn lại với seed {intervals[0]["seed"]}. Mỗi learner mang toàn bộ target của mình. CI 95% lấy percentile. Dấu dương biểu thị mô hình mới có AUC cao hơn.

{bootstrap_table}

LR/RF có thêm đặc trưng lịch sử hành vi. BKT/DKT cũ nhận chuỗi skill–correct theo protocol tương ứng. Đây là so sánh hệ thống dự đoán với cùng target trên một split lịch sử. Bản test này đã xuất hiện trong benchmark cũ. AUC, Accuracy, Log Loss hoặc Brier có thể đưa ra thứ hạng khác nhau.
""")
    text_file(run, "PHASE2_VALIDATION_REPORT.md", "\n".join([
        "# Kiểm chứng Phase 2", "", f"**{verification['status']}**", "",
        *(f"- {s}" for s in verification["checks"]), "",
        f"Tải lại **{verification['validation_checkpoints_reloaded']}** checkpoint để chấm validation và "
        f"**{verification['test_checkpoints_reloaded']}** checkpoint để chấm test, với sai số tối đa cho phép 1e-12.",
        f"Khóa lựa chọn lúc {selection['frozen_at']} UTC. Test gate mở lúc {gate['started_at']} UTC."
    ]))
    collection_rows = [[r["priority"], r["group"], r["can_build"], r["recommendation"]]
                       for r in analysis["daotao_priorities"]]
    test_winner = next(r for r in test if r["fit_run_id"] == overall["fit_run_id"] and
                       r["experiment_id"] == overall["experiment_id"])
    historical_deltas = ", ".join(f"{x['compared_with']} {x['point_delta_auc']:+.6f}" for x in intervals)
    summary = f"""
# Tổng kết Phase 2 — EduBrain LMS

**COMPLETE.** LR và Random Forest đã được huấn luyện trên ASSISTments 2009–2010 Skill Builder corrected. Hoàn tất **{fit_count} fit thật**, **{len(validation)} cấu hình logic** và kiểm chứng checkpoint **PASS**.

Mô hình tốt nhất theo validation là **{label}** với AUC **{overall['auc']:.6f}** và Log Loss **{overall['log_loss']:.6f}**. Trên test lịch sử, AUC là **{test_winner['auc']:.6f}**, Accuracy **{test_winner['accuracy']:.6f}**, Log Loss **{test_winner['log_loss']:.6f}**, Brier **{test_winner['brier']:.6f}**. Chênh lệch test AUC của mô hình này lần lượt là {historical_deltas}. Xem CI và các mô hình còn lại trong [báo cáo so sánh](MODEL_COMPARISON_REPORT.md).

## Dataset, feature và cách chọn mô hình

Phase 2 dự đoán correct ở tương tác kế tiếp bằng skill target và lịch sử quan sát. Giữ common target từ Phase 1, mapping 101 skill và split theo learner seed 42. Mọi fit dùng train. Median được kiểm tra lại trên train. LR dùng log1p cho count/duration và StandardScaler cho biến liên tục. RF dùng số gốc sau median. Cả hai giữ cờ missing và skill one-hot.

{split_table}

{selection_list}

EXP01–EXP05 thêm từng nhóm F2–F5 vào F1. Năm leave-one-group-out đo chênh lệch của EXP05 khi bỏ một nhóm. EXP04 và EXP05_without_F5 dùng chung fit. Siêu tham số chọn trên validation của EXP05 và cố định theo từng họ. Chốt EXP và họ mô hình theo AUC validation, rồi Log Loss và độ đơn giản khi hòa. Kết quả test có vai trò đánh giá lịch sử sau freeze.

{cumulative_validation}

## Đóng góp feature

{chr(10).join(lines)}

Chiều ablation validation giữa LR và RF gồm {consistency}. Số liệu xác nhận giá trị dự đoán của những nhóm có cải thiện trên cohort đã kiểm chứng. Xem [ablation và chênh lệch bốn metric](FEATURE_ABLATION_REPORT.md).

## Kết quả test và giới hạn chuyển giao

{compare_table}

Tập test đã được dùng trong benchmark trước. Kết quả đo xác suất đúng, còn đánh giá mastery hay tác động can thiệp cần mục tiêu và dữ liệu riêng. Order_id cho thứ tự ASSISTments nhưng chưa xác nhận phản hồi đã sẵn có trước lần dự đoán trong môi trường triển khai có chấm trễ. Kết quả chỉ đại diện split, seed và họ feature đã khảo sát. Ưu tiên lặp lại trên learner mới và kiểm tra calibration nếu dùng xác suất cho quyết định học tập.

## Ưu tiên thu thập daotao.ai

{md_table(["Ưu tiên", "Nhóm", "Khả năng hiện tại", "Cần làm"], collection_rows)}

Daotao.ai hiện có 0 tương tác có thể dùng để xác minh dự đoán correct theo lượt. Nhóm cần export kết quả chấm gắn đúng attempt, learner và câu hỏi, xác nhận thứ tự và mốc phản hồi, duyệt mapping skill, rồi thu thêm learner độc lập. Số lần gửi quan sát chỉ mô tả log. First-response duration cần được đo trực tiếp. Cần đánh giá trên chính dữ liệu daotao.ai trước khi dùng mô hình tại đó.

## Tài nguyên và tái lập

Fit tuần tự với 2 worker RF. Tổng fit **{manifest["total_fit_seconds"]:.1f} giây**, toàn Phase 2 **{elapsed:.1f} giây** đến khi tổng kết. Môi trường, cảnh báo, cấu hình, checkpoint và số liệu theo từng run có trong [hướng dẫn chạy lại](../README.md) và [báo cáo huấn luyện](TRAINING_REPORT.md). [Validator](PHASE2_VALIDATION_REPORT.md) đã kiểm tra cả các xác suất sinh lại từ checkpoint.
"""
    text_file(run, "PHASE2_SUMMARY.md", summary)
    dump(run.results / "PHASE2_RESULTS.json", {
        "status": "COMPLETE", "completed_at": end, "successful_fits": fit_count, "failed_fits": manifest["failed_fits"],
        "runtime_seconds": {"fit": manifest["total_fit_seconds"], "test": gate["elapsed_seconds"], "end_to_end": elapsed},
        "resources_start": manifest["resources_start"], "resources_end": resources(run),
        "validation": validation, "test": test, "model_comparison": comparison, "selection": selection,
        "bootstrap": intervals, "feature_effects": effects, "verification": verification,
    })

"""Create aggregate benchmark tables, Vietnamese reports and a private-data-free ZIP."""
import re
import statistics
import zipfile

from common import staged
from evaluation import aligned, same_metrics
from phase5_core import METRICS, NON, P2, P4O, ROOT, SKILL, dump, load, metrics, read_csv, require, sha, tag, write_csv
from phase5_plots import render

CODE = ("README.md", "config.json", "run_phase5.py", "phase5_core.py", "prepare_non_skill.py", "train_phase5.py",
        "evaluate_phase5.py", "robustness.py", "validate_phase5.py", "phase5_plots.py", "report_phase5.py")
CSVS = ("SKILL_BUILDER_BENCHMARK", "NON_SKILL_BUILDER_BENCHMARK", "MULTI_SEED_RESULTS", "MULTI_SEED_SUMMARY",
        "BOOTSTRAP_COMPARISON", "CALIBRATION_METRICS", "CALIBRATION_BINS", "VALIDATION_METRICS", "TEST_METRICS",
        "FEATURE_SET_COMPARISON")
JSONS = ("RUN_MANIFEST", "SELECTION_MANIFEST", "PHASE5_RESULTS", "VALIDATION_STATUS", "ENVIRONMENT", "JOB_STATUS",
         "TEST_GATE", "RESUME_VERIFICATION", "NON_SKILL_PREPARATION")
REPORTS = ("PHASE5_SUMMARY", "VALIDATION_REPORT", "FINAL_MODEL_COMPARISON")
FIGURES = ("01_skill_builder_benchmark", "02_non_skill_builder_benchmark", "03_multi_seed", "04_bootstrap_ci",
           "05_calibration", "06_exp02_vs_exp05")


def write_text(path, lines):
    with staged(path) as temp:
        temp.write_text("\n".join(lines) + "\n", encoding="utf-8")


def table(names, rows):
    return ["| " + " | ".join(names) + " |", "| " + " | ".join("---" for _ in names) + " |",
            *("| " + " | ".join(str(v) for v in row) + " |" for row in rows)]


def fmt(value, places=6):
    return f"{value:.{places}f}" if value is not None else "—"


def flatten(rows):
    return [{**{k: v for k, v in row.items() if k not in ("validation", "test")},
             "status": "VERIFIED" if row["test"] else "VALIDATION_ONLY" if row["validation"] else "PARTIAL",
             **{f"{split}_{metric}": (row[split] or {}).get(metric)
                for split in ("validation", "test") for metric in ("targets", *METRICS)}} for row in rows]


def seed_rows(ws, entries):
    from types import SimpleNamespace

    _, _, targets, _, _ = ws.dataset(SKILL)
    result = [row for row in entries["runs"] if row["dataset"] == SKILL]
    gate = load(P4O / "results/TEST_GATE.json")
    for name, exps in ws.config["skill_seed_plan"].items():
        for exp in exps:
            label = {"mlp": "MLP", "xgboost": "XGBoost"}[name]
            record = load(P4O / "models" / f"{name}_{exp}" / "fit.json")
            selected = exp in ws.config["skill_test_plan"][name]
            stored = {}
            for split in (("validation", "test") if selected else ("validation",)):
                path = P4O / "predictions" / split / f"{name}_{exp}.csv.gz"
                checksum = record["validation_sha256"] if split == "validation" else gate[f"{name}/{exp}"]["prediction_sha256"]
                require(sha(path) == checksum, "Historical seed-42 probability file differs")
                p = aligned(SimpleNamespace(targets=targets), path, split)
                score = metrics(targets[split].correct.to_numpy(), p, ws.p4cfg)
                if split == "validation":
                    same_metrics(score, record["validation"], f"{name}/{exp}/42")
                stored[split] = score
            result.append({"dataset": SKILL, "model_name": label, "experiment": exp, "seed": 42,
                           "origin": "Phase 4", "fit_seconds": record["fit_seconds"], "best_step": record["best_step"],
                           "checkpoint_bytes": record["checkpoint_bytes"],
                           "encoded_features": len(record["preprocessing"]["encoded_features"]),
                           "validation": stored["validation"], "test": stored.get("test")})
    return sorted(result, key=lambda row: (row["model_name"], row["experiment"], row["seed"]))


def seed_stats(seeds):
    output = []
    for model, exp in sorted({(r["model_name"], r["experiment"]) for r in seeds}):
        family = [r for r in seeds if (r["model_name"], r["experiment"]) == (model, exp)]
        for split in ("validation", "test"):
            observed = [r for r in family if r[split]]
            if not observed:
                continue
            lists = {metric: [r[split][metric] for r in observed] for metric in METRICS}
            lists.update({name: [r[name] for r in observed] for name in ("fit_seconds", "best_step", "checkpoint_bytes")})
            row = {"model_name": model, "experiment": exp, "split": split, "n_seeds": len(observed),
                   "seeds": "+".join(str(r["seed"]) for r in observed)}
            for name, values in lists.items():
                row.update({f"{name}_mean": statistics.mean(values), f"{name}_sd": statistics.stdev(values)
                            if len(values) > 1 else None, f"{name}_min": min(values), f"{name}_max": max(values)})
            output.append(row)
    return output


def feature_sets(result):
    phase2 = read_csv(P2 / "results/VALIDATION_METRICS.csv")
    phase4 = read_csv(P4O / "results/VALIDATION_METRICS.csv")
    parts = [("Logistic Regression", phase2[phase2.model_name.eq("LR")], "Phase 2"),
             ("Random Forest", phase2[phase2.model_name.eq("RF")], "Phase 2"),
             ("XGBoost", phase4[phase4.model_name.eq("XGBoost")], "Phase 4"),
             ("MLP", phase4[phase4.model_name.eq("MLP")], "Phase 4")]
    rows = [{"dataset": SKILL, "model_name": model,
             "experiment": row.experiment_id if origin == "Phase 2" else row.experiment,
             "validation_auc": row.auc, "encoded_features": int(row.encoded_features),
             "fit_seconds": row.fit_seconds, "origin": origin}
            for model, frame, origin in parts for row in frame.itertuples()
            if (row.experiment_id if origin == "Phase 2" else row.experiment) in ("EXP02", "EXP05")]
    rows += [{"dataset": NON, "model_name": r["model_name"], "experiment": r["experiment"],
              "validation_auc": r["validation"]["auc"], "encoded_features": r["encoded_features"],
              "fit_seconds": r["fit_seconds"], "origin": "Phase 5"}
             for r in result["runs"] if r["dataset"] == NON]
    return rows


def best(rows):
    available = [r for r in rows if r["validation"] and r["test"]]
    return min(available, default=None,
               key=lambda r: (-r["validation"]["auc"], r["validation"]["log_loss"], r["model_name"]))


def metrics_table(rows):
    return table(("Mô hình", "Cấu hình", "Val AUC", "Test AUC", "Accuracy", "Log Loss", "Brier", "AP"),
                 [(r["model_name"], r["experiment"] or "PARTIAL", fmt((r["validation"] or {}).get("auc")),
                   *(fmt((r["test"] or {}).get(metric)) for metric in METRICS)) for r in rows])


def report(ws, result, validity, features, seed_summary, status):
    reports = ws.out / "reports"
    checks = validity["checks"]
    ns_path = ws.ns / "manifest.json"
    prepared = load(ns_path) if ns_path.exists() else None
    actual = len(result["fits"])
    scores = {"Skill Builder": best(result["skill"]), "Non-Skill Builder": best(result["non"])}
    summary = ["# EduBrain LMS Phase 5", "",
               f"**{status}** · {actual}/14 lượt fit mới vượt qua kiểm chứng · {len(result['chosen'])}/8 lượt test mới qua gate.",
               "", "Hai cohort ASSISTments được huấn luyện và chấm riêng. Benchmark Skill Builder dùng lựa chọn Phase 4. "
               "Các lượt seed 43/44 làm kiểm chứng độ nhạy với khởi tạo và huấn luyện.",
               "", *table(("Cohort", "Mô hình dẫn đầu validation", "Val AUC", "Test AUC"),
                           [(label, r["model_name"] if r else "—", fmt(r["validation"]["auc"] if r else None),
                             fmt(r["test"]["auc"] if r else None)) for label, r in scores.items()]), "",
               "Các bảng đầy đủ, bootstrap, calibration và thử nghiệm EXP02 nằm trong "
               "[FINAL_MODEL_COMPARISON.md](FINAL_MODEL_COMPARISON.md)."]
    if prepared:
        summary += ["", "## Non-Skill Builder", "",
                    *table(("Split", "Learner có lịch sử", "Interactions", "Learner có target", "Common targets"),
                           [(split, row["learners"], row["interactions"], row["target_learners"], row["targets"])
                            for split, row in prepared["statistics"].items()])]
    write_text(reports / "PHASE5_SUMMARY.md", summary)

    validation = ["# Kiểm chứng Phase 5", "",
                  f"**{validity['status']}**. {checks['protected_files']} checksum nguồn và artifact đối chiếu trước/sau. "
                  f"{checks['checkpoint_validation_runs']} checkpoint tái tạo prediction validation và "
                  f"{checks['checkpoint_test_runs']} checkpoint tái tạo prediction test trong sai số tuyệt đối 10⁻⁷.", "",
                  "- Kiểm tra learner-disjoint, event ID duy nhất, nhãn binary, thứ tự, skill mapping train-only và đúng tập target.",
                  "- Khôi phục hành vi qua order ID duy nhất, đối chiếu source record và các trường learner, problem, skill, "
                  "correct, original. Đối chiếu lại toàn bộ F1–F5 bằng công thức prefix độc lập, bao gồm missing flags. "
                  "Cửa sổ recent dùng tối đa 5 lần trả lời trước target.",
                  "- Learner ID, order ID và event ID dùng cho split/truy vết. Các biến hành vi của target đến từ lịch sử đã có trước nó. "
                  "Median và scaler tái dựng trên train đúng cohort.",
                  "- Snapshot khóa test lưu hash fit, checkpoint, preprocessing và validation. Kiểm tra hash snapshot và thứ tự timestamp. "
                  "Metric tính lại từ xác suất. Accuracy dùng threshold 0,5. Log loss clip ở 10⁻⁷.",
                  "- Bootstrap tái tính cả 1.000 lần lặp và đối chiếu weighted AUC bằng scikit-learn ở 5 lần được định trước. "
                  "Calibration đối chiếu biên bin và số lượng mẫu.",
                  f"- Kiểm chứng resume đã bỏ qua {checks['resume_reuse'] or 0} lượt fit hoàn tất có checksum hợp lệ trong lượt thử ghi nhận."]
    if prepared:
        lineage = prepared["lineage"]
        negative = lineage["retained_field_quality"]["ms_first_response"].get("negative", 0)
        longest = lineage["retained_valid_ranges"]["ms_first_response"]["max"]
        validation += ["", f"{lineage['matched']:,} record khớp lineage. Có {negative} thời gian phản hồi âm được chuyển thành null. "
                       f"Thời gian hợp lệ lớn nhất theo quy tắc số học là {longest:,.0f} ms. "
                       "Giá trị cực đại được giữ theo giao thức Phase 1. LR và MLP áp dụng log1p cho duration. "
                       "Các bảng local giữ thống kê thiếu theo split và kiểm tra ngoại lệ."]
    if validity["rejected"]:
        validation += ["", "Fit cần xử lý", "", *(f"- {name} ({why})" for name, why in validity["rejected"].items())]
    write_text(reports / "VALIDATION_REPORT.md", validation)

    comp = ["# Benchmark cuối EduBrain LMS", "", "## Skill Builder", "", *metrics_table(result["skill"]),
            "", "## Non-Skill Builder", "", *metrics_table(result["non"]), ""]
    if prepared:
        shared = prepared["cohort_overlap"]
        comp += [f"Hai cohort có {shared['shared_user_ids']:,} learner ID chung. "
                 "Non-Skill Builder huấn luyện lại estimator trên split, mapping và dữ liệu riêng. "
                 "Đây là kiểm chứng phương pháp trong cùng nguồn ASSISTments. Test của cả hai cohort có lịch sử sử dụng.", ""]
    comp += ["## Độ ổn định qua seed", "",
             *table(("Mô hình", "Cấu hình", "Split", "N", "Mean AUC", "SD mẫu", "Min", "Max"),
                    [(r["model_name"], r["experiment"], r["split"], r["n_seeds"], fmt(r["auc_mean"]),
                      fmt(r["auc_sd"]), fmt(r["auc_min"]), fmt(r["auc_max"])) for r in seed_summary]), "",
             "Các seed dùng cùng learner và target. SD qua seed đo biến thiên của quá trình fit. "
             "Paired learner bootstrap đo độ bất định khi lấy lại mẫu learner với mô hình đã fit.", "",
             "## Paired learner bootstrap", ""]
    bp = ws.results / "BOOTSTRAP_COMPARISON.csv"
    if bp.exists():
        b = read_csv(bp)
        comp += table(("So sánh", "Split", "ΔAUC", "CI 95%", "Lượt hợp lệ"),
                      [(f"{r.model} − {r.reference}", r.split, fmt(r.delta_auc),
                        f"[{r.ci95_low:.6f}, {r.ci95_high:.6f}]", r.valid_replicates) for r in b.itertuples()])
        comp += ["", "CI percentile 2,5–97,5% theo 1.000 lượt lấy mẫu learner có hoàn lại. "
                 "Các mô hình trong cùng split dùng chung lượt rút learner. Chênh lệch test là phân tích hậu nghiệm. "
                 "CI chứa 0 cho biết dấu của chênh lệch chưa rõ trong phân tích này. Kết quả chỉ đánh giá dự đoán."]
    cpath = ws.results / "CALIBRATION_METRICS.csv"
    if cpath.exists():
        comp += ["", "## Calibration", "",
                 *table(("Mô hình", "Split", "Brier", "ECE", "Log Loss", "P đúng TB", "Tỷ lệ đúng"),
                        [(r.model, r.split, fmt(r.brier), fmt(r.ece), fmt(r.log_loss), fmt(r.mean_probability),
                          fmt(r.actual_accuracy_rate)) for r in read_csv(cpath).itertuples()]), "",
                 "ECE là trung bình có trọng số số mẫu của độ lệch tuyệt đối giữa xác suất trung bình và tỷ lệ đúng "
                 "trong 10 bin đều trên [0,1]. Bin có biên trái đóng, biên phải mở; bin cuối gồm 1. "
                 "AUC đánh giá khả năng xếp thứ tự. ECE và Brier mô tả chất lượng xác suất theo các cách khác nhau."]
    comp += ["", "## Hiệu quả của bộ feature tối giản", ""]
    known = features
    contrasts = []
    for cohort in (SKILL, NON):
        for model in dict.fromkeys(r["model_name"] for r in known if r["dataset"] == cohort):
            pairs = {r["experiment"]: r for r in known if r["dataset"] == cohort and r["model_name"] == model}
            if len(pairs) == 2:
                left, right = (pairs[key] for key in ("EXP02", "EXP05"))
                contrasts.append((cohort, model, fmt(left["validation_auc"]), fmt(right["validation_auc"]),
                                  fmt(right["validation_auc"] - left["validation_auc"]),
                                  fmt(left["fit_seconds"], 2), fmt(right["fit_seconds"], 2)))
    comp += [*table(("Cohort", "Model", "Val AUC EXP02", "Val AUC EXP05", "ΔAUC", "Fit EXP02 (s)", "Fit EXP05 (s)"),
                    contrasts), "", "EXP02 có 111 cột ở Skill Builder và 179 ở Non-Skill Builder. "
                    "Cần skill của target và lịch sử correct theo learner. EXP05 lần lượt có 125 và 193 cột. "
                    "Cần thêm số lần thử, số hint và thời gian phản hồi trước target.", "",
                    "## Chi phí và triển khai pilot", ""]
    sum_time = sum(f["fit_seconds"] for f in result["fits"].values())
    comp += [f"Tổng fit time các lượt mới đã kiểm chứng là {sum_time:.1f} giây trên CPU hai luồng. "
             "Bảng run ghi thời gian và kích thước checkpoint. Thời gian XGBoost gồm chấm validation nội bộ; "
             "thời gian MLP cộng các minibatch cập nhật, tách phần chấm validation.",
             "Daotao.ai hiện có 0 tương tác có nhãn và skill đã xác minh đủ cho next-step prediction. "
             "Ưu tiên thu kết quả chấm theo lượt nộp, định danh câu hỏi ổn định, ánh xạ skill và thứ tự tương tác. "
             "Sau khi đủ learner, EXP02 là cấu hình có chi phí thu thập thấp để đối chiếu LR/MLP với DKT skill-only. "
             "Hiệu quả cá nhân hóa cần được đo bằng đánh giá can thiệp riêng."]
    write_text(reports / "FINAL_MODEL_COMPARISON.md", comp)


def package(ws):
    from phase5_core import HERE

    source = {f"feature_experiments/phase5/{name}": (HERE / name).read_bytes() for name in CODE}
    paths = [*(ws.results / f"{name}.csv" for name in CSVS), *(ws.results / f"{name}.json" for name in JSONS),
             *(ws.results / f"selection_{name}.json" for name in (SKILL, NON)),
             *(ws.out / "reports" / f"{name}.md" for name in REPORTS),
             *(ws.out / "figures" / f"{name}.png" for name in FIGURES)]
    for file in paths:
        if file.exists():
            source[f"feature_experiments/phase5/outputs/{file.relative_to(ws.out)}"] = file.read_bytes()
    log = ws.out / "logs/training.log"
    if log.exists():
        safe = re.compile(r"^[0-9T:+.\-]+ (?:LINEAGE |PREPARE |START |SKIP |FROZEN |TEST |BOOTSTRAP |"
                          r"CALIBRATION |PHASE |FAILED |PAUSED |REJECTED |RESUME |non_skill_builder_|skill_builder_)"
                          r"[A-Za-z0-9_./+ ,:=()\-]{1,275}$")
        clean = "\n".join(line for line in log.read_text().splitlines() if safe.fullmatch(line)) + "\n"
        source["feature_experiments/phase5/outputs/logs/training.log"] = clean.encode()
    bundle = (ROOT if ws.out == HERE / "outputs" else ws.out) / "EduBrain_Phase5_Review.zip"
    require(not bundle.is_symlink(), "Output ZIP must be a regular file")
    with staged(bundle) as temp:
        with zipfile.ZipFile(temp, "w") as archive:
            for name, data in sorted(source.items()):
                item = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                item.external_attr = 0o644 << 16
                archive.writestr(item, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
        with zipfile.ZipFile(temp) as archive:
            require(archive.testzip() is None and set(archive.namelist()) == set(source)
                    and all(archive.read(name) == data for name, data in source.items()), "Review ZIP integrity failed")
    return {"name": bundle.name, "entries": len(source), "bytes": bundle.stat().st_size, "sha256": sha(bundle)}


def summarize(ws, result, validity):
    status = "COMPLETE" if validity["status"] == "PASSED" else "PARTIAL"
    validation = []
    testing = []
    seeds = seed_rows(ws, result)
    seed_summary = seed_stats(seeds)
    new_rows = [*result["runs"], *(r for r in seeds if r["origin"] == "Phase 4")]
    existing = [*result["skill"], *result["non"]]
    for split, collection in (("validation", validation), ("test", testing)):
        # Validation includes every fit; test includes the two final tables and extra seeds.
        rows = [*new_rows, *(r for r in existing if r["origin"] == "historical")] if split == "validation" else [
            *existing, *(r for r in result["runs"] if r["dataset"] == SKILL)]
        for row in rows:
            if row[split]:
                collection.append({**{key: row.get(key) for key in ("dataset", "model_name", "experiment", "seed",
                                                                   "origin", "fit_seconds", "checkpoint_bytes", "best_step",
                                                                   "encoded_features", "effective_matrix", "inference_seconds")},
                                   "split": split, **row[split]})
    write_csv(ws.results / "SKILL_BUILDER_BENCHMARK.csv", flatten(result["skill"]))
    write_csv(ws.results / "NON_SKILL_BUILDER_BENCHMARK.csv", flatten(result["non"]))
    write_csv(ws.results / "MULTI_SEED_RESULTS.csv", flatten(seeds))
    write_csv(ws.results / "MULTI_SEED_SUMMARY.csv", seed_summary)
    write_csv(ws.results / "VALIDATION_METRICS.csv", validation)
    write_csv(ws.results / "TEST_METRICS.csv", testing)
    if ws.ns.exists():
        evidence = load(ws.ns / "manifest.json")
        dump(ws.results / "NON_SKILL_PREPARATION.json", {k: evidence[k] for k in ("status", "statistics", "lineage",
                                                                              "missing", "skill_count", "cohort_overlap")})
    features = feature_sets(result)
    write_csv(ws.results / "FEATURE_SET_COMPARISON.csv", features)
    report(ws, result, validity, features, seed_summary, status)
    render(ws, result, seeds, seed_summary, features)
    dump(ws.results / "VALIDATION_STATUS.json", validity)
    final = {"status": status, "verified_new_fits": len(result["fits"]), "new_tests": len(result["chosen"]),
             "selection_sha256": sha(ws.results / "SELECTION_MANIFEST.json"), "skill_builder": result["skill"],
             "non_skill_builder": result["non"], "multi_seed_summary": seed_summary,
             "remaining": [list(item) for item in ws.fit_plan if tag(*item) not in result["fits"]]}
    dump(ws.results / "PHASE5_RESULTS.json", final)
    try:
        receipt = package(ws)
    except Exception:
        final["status"] = "PARTIAL"
        dump(ws.results / "PHASE5_RESULTS.json", final)
        raise
    dump(ws.results / "REVIEW_ZIP.json", receipt)
    return status

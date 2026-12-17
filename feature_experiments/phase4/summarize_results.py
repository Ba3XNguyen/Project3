"""Build checked aggregate results, Vietnamese reports and the review bundle."""
import re
import zipfile

import pandas as pd

from core import HERE, RUNS, dump, load, require, sha, staged, write_csv
from evaluation import METRICS, NAMES
from phase4_plots import figures


def markdown(path, lines):
    with staged(path) as temp:
        temp.write_text("\n".join(lines) + "\n", encoding="utf-8")


def table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(str(val) for val in row) + " |" for row in rows)]


def fmt(value, n=6):
    return f"{value:.{n}f}" if value is not None else "—"


def outcome(rows, group):
    candidates = [row for row in rows if row["group"] == group and row["validation"]]
    return max(candidates, key=lambda row: row["validation"]["auc"]) if candidates else None


def comparisons(rows):
    return [{**{k: v for k, v in row.items() if k not in ("validation", "test")},
             **{f"{split}_{key}": (row[split] or {}).get(key)
                for split in ("validation", "test") for key in ("targets", *METRICS)}} for row in rows]


def build_tables(ctx, entries):
    rows, fits = entries["rows"], entries["fits"]
    both = comparisons(rows)
    write_csv(ctx.results / "MODEL_COMPARISON.csv", both)
    write_csv(ctx.results / "KT_COMPARISON.csv", [r for r in both if r["group"] in ("KT", "Baseline")])
    validation = []
    for (name, exp), fit in fits.items():
        winner = entries["selected"].get(name)
        validation.append({"model_name": NAMES[name], "experiment": exp, "split": "validation",
                           "selected": bool(winner and winner[2]["experiment"] == exp),
                           "groups": "+".join(fit["preprocessing"].get("groups", [])) or "skill-only",
                           "encoded_features": len(fit["preprocessing"].get("encoded_features", [])) or None,
                           "best_step": fit["best_step"], "steps": fit["steps"],
                           "fit_seconds": fit["fit_seconds"], "checkpoint_bytes": fit["checkpoint_bytes"],
                           **fit["validation"]})
    cols = ["model_name", "experiment", "split", "selected", "groups", "encoded_features", "best_step", "steps",
            "fit_seconds", "checkpoint_bytes", "targets", "positive", "negative", *METRICS]
    write_csv(ctx.results / "VALIDATION_METRICS.csv", pd.DataFrame(validation, columns=cols))
    test = [{"model_name": r["model_name"], "experiment": r["experiment"], "split": "test", "origin": r["origin"],
             **r["test"]} for r in rows if r["test"]]
    write_csv(ctx.results / "TEST_METRICS.csv", test)
    history = [{"model_name": NAMES[m], "experiment": exp, **row}
               for (m, exp), fit in fits.items() for row in fit["history"]]
    history_cols = ["model_name", "experiment", "step", "training_loss", "fit_seconds", "validation_seconds",
                    "val_targets", "val_positive", "val_negative", *(f"val_{key}" for key in METRICS)]
    write_csv(ctx.results / "TRAINING_HISTORY.csv", pd.DataFrame(history, columns=history_cols))
    tabular = [r for r in both if r["group"] == "Tabular"]
    extras = []
    for val in validation:
        if val["model_name"] not in ("XGBoost", "MLP"):
            continue
        exp02 = next((x for x in validation if x["model_name"] == val["model_name"] and x["experiment"] == "EXP02"), None)
        main = next((r for r in tabular if r["model_name"] == val["model_name"] and r["experiment"] == val["experiment"]), {})
        extras.append({**main, "model_name": val["model_name"], "experiment": val["experiment"], "group": "Tabular",
                       "origin": "Phase 4", "status": "VERIFIED" if main else "VALIDATION_ONLY",
                       "groups": val["groups"], "encoded_features": val["encoded_features"],
                       "source_behavior_fields": {"EXP02": 0, "EXP04": 2, "EXP05": 3}[val["experiment"]],
                       "validation_delta_auc_from_exp02": val["auc"] - exp02["auc"] if exp02 else None,
                       "fit_seconds": val["fit_seconds"], "best_step": val["best_step"], "steps": val["steps"],
                       "checkpoint_bytes": val["checkpoint_bytes"],
                       **{f"validation_{key}": val[key] for key in ("targets", *METRICS)}})
    tab = [r for r in tabular if r["origin"] == "historical" or r["status"] != "VERIFIED"] + extras
    write_csv(ctx.results / "TABULAR_COMPARISON.csv", tab)
    return validation, tab


def report(ctx, entries, verification, status, validation, tab):
    out = ctx.out / "reports"
    rows, fits = entries["rows"], entries["fits"]
    tab_best, kt_best = (outcome(rows, g) for g in ("Tabular", "KT"))
    summary = ["# Phase 4 — Benchmark EduBrain LMS", "",
               f"**{status}** · {len(entries['selected'])}/5 mô hình mới đã khóa theo validation · "
               f"{len(fits)}/9 lượt fit vượt qua kiểm chứng checkpoint và validation.", "",
               "ASSISTments 2009–2010 Skill Builder corrected. Split tách theo learner, ánh xạ 101 skill fit trên train. "
               "Event đầu của mỗi learner làm context. Test có lịch sử sử dụng trong các benchmark trước.", "",
               *table(("Split", "Learner có lịch sử", "Interaction", "Learner có target", "Target"),
                      [(s, r["learners"], r["interactions"], r["target_learners"], r["targets"])
                       for s, r in ctx.statistics.items()]), "",
               *table(("Nhóm", "Dẫn đầu theo validation", "Val AUC"),
                      [(group, row["model_name"] if row else "—", fmt(row["validation"]["auc"] if row else None))
                       for group, row in (("Tabular", tab_best), ("Knowledge Tracing", kt_best))]),
               "", "Bảng test và phân tích nằm trong [MODEL_COMPARISON_REPORT.md](MODEL_COMPARISON_REPORT.md). "
               "Các lượt fit riêng lẻ và kết quả validator nằm trong hai báo cáo bên cạnh."]
    markdown(out / "PHASE4_SUMMARY.md", summary)

    training = ["# Huấn luyện và checkpoint", "",
                f"CPU {ctx.env['cpu_model']}, {ctx.cfg['threads']} luồng, Python {ctx.env['python']}, "
                f"PyTorch {ctx.env['torch']}, seed {ctx.cfg['seed']}, CUDA khả dụng = {ctx.env['cuda_available']}.", "",
                *table(("Mô hình", "Cấu hình", "Trạng thái", "Bước tốt nhất / tổng", "Fit (s)", "Checkpoint gần nhất", "Lý do"),
                       [(NAMES[m], e, "FITTED" if (m,e) in fits else
                         entries["states"].get(f"{m}/{e}", {}).get("status", "PENDING"),
                         f"{fits[m,e]['best_step']} / {fits[m,e]['steps']}" if (m,e) in fits else "—",
                         fmt(fits[m,e]["fit_seconds"], 2) if (m,e) in fits else "—",
                         next((f"`models/{m}_{e}/{name}`" for name in ("latest.pt", "latest.joblib")
                               if (ctx.out / "models" / f"{m}_{e}" / name).is_file()), "—"),
                         entries["rejected"].get(f"{m}/{e}") or entries["states"].get(f"{m}/{e}", {}).get("reason", "—"))
                        for m, exps in RUNS.items() for e in exps]), "",
                "- XGBoost dùng XGBClassifier CPU 2.1.4, hist depth 5, learning rate 0,05, tối đa 300 vòng, patience 25. "
                "Dense float32 giữ số 0 quan sát. Checkpoint inference chứa đúng số cây ở best iteration. "
                "[XGBoost CPU](https://pypi.org/project/xgboost-cpu/2.1.4/)",
                "- MLP dùng lớp 64/32 ReLU, dropout 0,1, BCEWithLogitsLoss, Adam 0,001, batch 1.024, tối đa 20 epoch. "
                "Median, log1p và scaler sử dụng quy tắc Phase 2 và thống kê train. One-hot và cờ thiếu giữ nguyên.",
                "- DKVMN dùng bộ nhớ 20 slot, chiều 32 và toàn bộ history hợp lệ mỗi learner. "
                "SAKT và AKT dùng chiều 32, 4 heads, 1 block, tối đa 64 bước lịch sử và overlap 16. "
                "AKT dùng d_ff 64, final_fc_dim 128 và n_pid=0. Ba model dùng dropout 0,1, Adam 0,001, tối đa 10/10/8 epoch. "
                "[pyKT](https://github.com/pykt-team/pykt-toolkit)",
                "- Mỗi epoch PyTorch ghi bốn metric validation và thời gian. Epoch best lấy AUC lớn nhất, log loss để phá hòa. "
                "Patience 3 dùng min_delta 0,0005. Train time PyTorch cộng thời gian các minibatch, tách validation và chuẩn bị ma trận. "
                "Train time XGBoost gồm callback và chấm validation nội bộ.",
                "- Inference time đo từ checkpoint đã nạp và ma trận hoặc window đã chuẩn bị. "
                "Với KT, thời gian gồm tạo minibatch, padding, forward và đưa xác suất về đúng thứ tự. "
                "Kích thước là dung lượng file checkpoint, có thể gồm preprocessing. Runtime lịch sử giữ định nghĩa ở nguồn.",
                "- XGBoost ban đầu thiếu trong môi trường DKT. Sandbox chặn DNS ở lần cài đầu, bản wheel CPU chính thức "
                "được cài vào thư mục riêng sau khi quyền tải được cấp. Runner ghi version và SHA-256 thư viện tại chỗ.",
                "- Tên module biểu đồ ban đầu trùng với Phase 2. Đổi tên module Phase 4 rồi dùng lại các checkpoint "
                "đã khớp checksum. Phiên sandbox chặn socket tmux, nên lần chạy gốc dùng runner trực tiếp.",
                "- PyTorch 2.5 lưu version dưới dạng TorchVersion trong metadata. Bổ sung riêng kiểu này vào "
                "allowlist của chế độ weights-only để phục hồi các checkpoint đã khớp checksum.",
                "", "Tham số đầy đủ, checksum và thời điểm chạy ở `results/RUN_MANIFEST.json` và `results/SELECTION_MANIFEST.json`."]
    resume_record = ctx.results / "RESUME_VERIFICATION.json"
    if resume_record.exists():
        v = load(resume_record)
        training += ["", f"Lệnh resume đã bỏ qua {v['verified_fit_skips']} fit hợp lệ. "
                     f"Tất cả {v['unchanged_files']} checkpoint, prediction và manifest được đối chiếu "
                     "giữ nguyên checksum. Số lượt fit bổ sung trong lần kiểm tra là 0."]
    markdown(out / "TRAINING_REPORT.md", training)

    checks = verification["checks"]
    valid = ["# Kiểm chứng Phase 4", "",
             f"**{verification['status']}**. Đối chiếu {checks['protected_source_checksums']} checksum input trước và sau; "
             f"kiểm tra {checks['validation_checkpoint_predictions']} checkpoint trên validation và "
             f"{len(verification['tests'])} checkpoint trên test. Đọc lại prediction validation/test của 5 phương pháp lịch sử.", "",
             f"- Kiểm tra {checks['latest_resume_checkpoint_metadata']} checkpoint latest, số bước đã chạy, "
             "preprocessing, metadata tiếp tục và liên kết với checkpoint best.",
             "- Xác minh learner-disjoint, đúng thứ tự, nhãn, tập target và skill mapping 0–100. "
             "Token padding 101 được reserve riêng. Context và padding có target index −1, nằm ngoài BCE.",
             "- DKVMN đọc memory trước khi ghi correct hiện tại và reset theo dãy learner. SAKT nhận query skill dịch một bước. "
             "AKT dùng strict past attention và tách regularization ở forward. "
             "Thử thay label hiện tại, thông tin tương lai và padding phải giữ xác suất mục tiêu trong sai số tuyệt đối 10⁻⁶.",
             "- Đối soát từng event, label, xác suất, threshold 0,5, và metric. Checkpoint đã nạp lại phải tái tạo xác suất "
             "của các lượt mới với sai số tuyệt đối tối đa 10⁻⁷. Preprocessing tabular được dựng lại từ train.",
             "- Hash của snapshot selection phải có trước thời điểm mở test gate. Mỗi test đã chấm có 32.563 target chung. "
             "Feature configs tabular đóng vai trò candidate trên validation. Chỉ cấu hình đã khóa được chấm test Phase 4.",
             "- ROC-AUC và AP dùng xác suất. Brier dùng xác suất gốc. Log loss dùng epsilon 10⁻⁷.",
             "", *table(("Mô hình", "Test target", "Khóa trước test"),
                        [(NAMES[name], r["targets"], r["selection_preceded_test"]) for name, r in verification["tests"].items()])]
    if entries["rejected"]:
        valid += ["", "Các fit bị loại ở cửa kiểm chứng", "",
                  *(f"- {name} · {reason}" for name, reason in entries["rejected"].items())]
    markdown(out / "VALIDATION_REPORT.md", valid)

    cmp = ["# So sánh mô hình", "",
           *table(("Mô hình", "Cấu hình", "Val AUC", "Test AUC", "Accuracy", "Log Loss", "Brier", "AP"),
                  [(r["model_name"], r["experiment"] or r["status"], fmt((r["validation"] or {}).get("auc")),
                    *(fmt((r["test"] or {}).get(k)) for k in METRICS)) for r in rows]), "",
           "## Hiệu quả của bộ feature tối giản", "",
           *table(("Model", "Cấu hình", "Số cột", "Trường hành vi thêm", "Val AUC", "ΔAUC so với EXP02", "Fit (s)"),
                  [(r["model_name"], r["experiment"], r["encoded_features"], r["source_behavior_fields"],
                    fmt(r["validation_auc"]), fmt(r["validation_delta_auc_from_exp02"]), fmt(r["fit_seconds"], 2))
                   for r in tab if "encoded_features" in r]), ""]
    cmp += ["EXP02 cần định danh learner để nhóm, skill của target và lịch sử correct để tạo F2. "
            "EXP04 thêm attempt count và hint count ở lịch sử. EXP05 thêm response time.", ""]
    by_name = {r["model_name"]: r for r in rows if r["test"]}
    for label in ("XGBoost", "MLP", "DKVMN", "SAKT", "AKT"):
        if label not in by_name:
            continue
        candidate = by_name[label]
        refs = ["Logistic Regression", "Random Forest"] if label in ("XGBoost", "MLP") else ["DKT-LSTM"]
        deltas = [f"{ref} {candidate['validation']['auc']-by_name[ref]['validation']['auc']:+.6f} val / "
                  f"{candidate['test']['auc']-by_name[ref]['test']['auc']:+.6f} test" for ref in refs]
        cmp.append(f"- ΔAUC của {label} khi đối chiếu với " + ", ".join(deltas) + ".")
    if tab_best and kt_best:
        cmp += ["", "## Chi phí và nghiên cứu pilot", "",
                f"- {tab_best['model_name']} {tab_best['experiment']} dẫn đầu nhóm tabular theo validation. "
                f"Fit mất {fmt(tab_best['fit_seconds'], 2)} giây; checkpoint "
                f"{fmt(tab_best['checkpoint_bytes'] / 1024, 1)} KiB; inference trên 32.563 target mất "
                f"{fmt(tab_best['inference_seconds'], 4)} giây." if tab_best["origin"] == "Phase 4" else
                f"- {tab_best['model_name']} {tab_best['experiment']} dẫn đầu nhóm tabular đã có kết quả.",
                f"- {kt_best['model_name']} dẫn đầu nhóm KT theo validation."]
        minimal = next((r for r in validation if r["model_name"] == "MLP" and r["experiment"] == "EXP02"), None)
        if minimal:
            cmp.append(f"- MLP EXP02 phù hợp để cân nhắc cho pilot có bộ trường nền tảng. "
                       f"Validation AUC {minimal['auc']:.6f}, fit {minimal['fit_seconds']:.2f} giây, "
                       f"checkpoint {minimal['checkpoint_bytes'] / 1024:.1f} KiB. "
                       "Bằng chứng cho cấu hình này lấy từ validation.")
        cmp += ["- Sau khi có label theo lượt, question–skill mapping và thứ tự đáng tin cậy, "
                "đối chiếu LR hoặc MLP EXP02 với skill-only KT. Khảo sát cấu hình mở rộng khi các trường hành vi có độ phủ đủ dùng.",
                "- Kiểm kê daotao.ai đã xác minh 131 lượt gửi và 0 tương tác có đủ điều kiện học có giám sát theo lượt. "
                "Cần kết quả chấm gắn được với submission và ánh xạ skill đã duyệt. "
                "[Kiểm kê dataset](../../../../dataset_design/DATASET_READINESS.md)"]
    cmp += ["", "Attention mới dùng cửa sổ giới hạn. DKT/DKVMN dùng lịch sử đầy đủ trong phạm vi đã lọc. "
            "Mô hình tabular có thể có dữ liệu hành vi bổ sung. Các khác biệt AUC mang tính mô tả theo một split lịch sử "
            "và seed 42 cho fit mới. Phase 4 không đo độ bất định bổ sung hoặc hiệu quả cá nhân hóa ngoài thực tế."]
    markdown(out / "MODEL_COMPARISON_REPORT.md", cmp)


def package(ctx, bundle):
    code = ("README.md", "config.json", "core.py", "run_phase4.py", "sequence_dataset.py", "model_adapters.py",
            "train_kt.py", "train_tabular.py", "evaluation.py", "validate_phase4.py", "summarize_results.py",
            "phase4_plots.py")
    table_names = ("VALIDATION_METRICS", "TEST_METRICS", "MODEL_COMPARISON", "TABULAR_COMPARISON",
                   "KT_COMPARISON", "TRAINING_HISTORY")
    json_names = ("RUN_MANIFEST", "SELECTION_MANIFEST", "PHASE4_RESULTS", "ENVIRONMENT", "TEST_GATE",
                  "VALIDATION_STATUS", "JOB_STATUS", "RESUME_VERIFICATION")
    report_names = ("PHASE4_SUMMARY", "TRAINING_REPORT", "VALIDATION_REPORT", "MODEL_COMPARISON_REPORT")
    figure_names = ("01_all_models_test_auc", "02_tabular_feature_comparison", "03_kt_model_comparison",
                    "04_roc_curves", "05_training_runtime", "06_training_curves")
    data = [*(ctx.results / f"{name}.csv" for name in table_names),
            *(ctx.results / f"{name}.json" for name in json_names if (ctx.results / f"{name}.json").exists()),
            *sorted(ctx.results.glob("selection_freeze_[0-9][0-9].json")),
            *(ctx.out / "reports" / f"{name}.md" for name in report_names),
            *(ctx.out / "figures" / f"{name}.png" for name in figure_names)]
    allow = {f"feature_experiments/phase4/{name}": (HERE / name).read_bytes() for name in code}
    for path in data:
        allow[f"feature_experiments/phase4/outputs/{path.relative_to(ctx.out)}"] = path.read_bytes()
    log = ctx.out / "logs/training.log"
    if log.exists():
        lines = log.read_text().splitlines()
        pattern = re.compile(r"^[0-9T:+.\-]+ (?:START |BATCH |EPOCH |ROUND |SMOKE PASSED |FITTED |SKIP VERIFIED |"
                             r"RESUME |PAUSED |FAILED |FROZEN |TEST |PHASE 4 |TRAIN-ONLY |VALIDATOR REJECTED )"
                             r"[A-Za-z0-9 /_,.=:;()\-]{1,300}$")
        reviewed = "\n".join(line for line in lines if pattern.fullmatch(line)) + "\n"
        allow["feature_experiments/phase4/outputs/logs/training.log"] = reviewed.encode()
    with staged(bundle) as temp:
        with zipfile.ZipFile(temp, "w") as archive:
            for name, value in sorted(allow.items()):
                item = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
                item.external_attr = 0o644 << 16
                archive.writestr(item, value, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
        with zipfile.ZipFile(temp) as archive:
            require(archive.testzip() is None and set(archive.namelist()) == set(allow)
                    and all(archive.read(name) == value for name, value in allow.items()), "ZIP integrity failure")
    return {"entries": len(allow), "sha256": sha(bundle), "bytes": bundle.stat().st_size}


def summarize(ctx, entries, verification, bundle):
    status = "COMPLETE" if verification["status"] == "PASSED" else "PARTIAL"
    validation, tabular = build_tables(ctx, entries)
    report(ctx, entries, verification, status, validation, tabular)
    figures(ctx, entries)
    dump(ctx.results / "VALIDATION_STATUS.json", verification)
    final = {"status": status, "new_models": len(verification["tests"]), "verified_fits": len(entries["fits"]),
             "benchmark": entries["rows"], "selection_sha256": sha(ctx.results / "SELECTION_MANIFEST.json"),
             "remaining_runs": [f"{name}/{exp}" for name, exps in RUNS.items() for exp in exps
                                if (name, exp) not in entries["fits"]],
             "test_is_historical": True}
    dump(ctx.results / "PHASE4_RESULTS.json", final)
    try:
        receipt = package(ctx, bundle)
    except Exception:
        final["status"] = "PARTIAL"
        dump(ctx.results / "PHASE4_RESULTS.json", final)
        report(ctx, entries, verification, "PARTIAL", validation, tabular)
        raise
    dump(ctx.results / "REVIEW_ZIP.json", receipt)
    return status

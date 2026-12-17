"""Compute feature contributions and summarize stored fitted estimators."""
from collections import defaultdict

import joblib

from common import MAIN_METRICS, dump, load, read_csv, write_csv


def contributions(run):
    rows = []
    for filename in ("VALIDATION_METRICS.csv", "TEST_METRICS.csv"):
        table = read_csv(run.results / filename).set_index(["model_name", "experiment_id"])
        for family in ("LR", "RF"):
            for i in range(1, 6):
                group = f"F{i}"
                comparisons = [("leave_one_out", "EXP05", f"EXP05_without_{group}")]
                if i > 1:
                    comparisons.append(("cumulative", f"EXP{i:02}", f"EXP{i - 1:02}"))
                for mode, included, excluded in comparisons:
                    plus, minus = table.loc[(family, included)], table.loc[(family, excluded)]
                    delta = {f"delta_{m}": float((plus[m] - minus[m]) * (1 if m in ("auc", "accuracy") else -1))
                             for m in MAIN_METRICS}
                    rows.append({"split": plus["split"], "model_name": family, "comparison": mode,
                                 "feature_group": group, "with_group": included, "without_group": excluded, **delta})
    write_csv(run.results / "FEATURE_CONTRIBUTIONS.csv", rows)
    return rows


def importance(run, plan):
    rows = []
    by_field = {field: group for group, fields in run.contract["groups"].items() for field in fields}
    for e in plan:
        if e["alias_of"]:
            continue
        bundle = joblib.load(run.out / e["model_path"])
        prep, model = bundle["preprocessing"], bundle["model"]
        family = e["model_name"]
        scores = model.coef_[0] if family == "LR" else model.feature_importances_
        grouped = defaultdict(float)
        for name, value in zip(prep.names(), scores, strict=True):
            base = name.split("=")[0]
            group = by_field[base]
            stats = prep.stats.get(base, {})
            rows.append({"model_name": family, "experiment_id": e["experiment_id"],
                         "feature_group": group, "level": "feature", "feature": name, "value": float(value),
                         "statistic": "signed_log_odds_coefficient" if family == "LR" else "mean_decrease_impurity",
                         "one_hot": "=" in name, "log1p": stats.get("log1p", False),
                         "scaled": bool(stats), "scale": stats.get("scale"), "mean": stats.get("mean")})
            if family == "RF":
                grouped[group] += float(value)
        if family == "LR":
            rows.append({"model_name": family, "experiment_id": e["experiment_id"],
                         "level": "intercept", "feature": "intercept", "value": float(model.intercept_[0]),
                         "statistic": "intercept"})
        for group, value in grouped.items():
            rows.append({"model_name": family, "experiment_id": e["experiment_id"],
                         "feature_group": group, "level": "group", "feature": group,
                         "value": value, "statistic": "sum_mean_decrease_impurity"})
    write_csv(run.results / "FEATURE_IMPORTANCE.csv", rows)


def collection(run, deltas):
    phase1 = read_csv(run.phase1 / "DAOTAO_FEATURE_MAPPING.csv")
    rows = [{
        "priority": "P0", "group": "data_pipeline", "category": "Khóa và thứ tự",
        "source_needed": "Learner pseudonym ổn định, attempt/submission key, submitted_at + timezone và graded_at",
        "available_daotao": "Learner giả danh và timestamp log trong phạm vi export",
        "missing_or_unverified": "Khóa attempt, timezone, mốc khả dụng phản hồi và độ phủ cohort",
        "can_build": "Có thể mô tả log quan sát. Cần khóa nguồn và thời điểm chấm để dựng lịch sử.",
        "recommendation": "Xin sample server graded events có khóa và metadata để truy vết.",
    }, {
        "priority": "P0", "group": "data_pipeline", "category": "Nhãn",
        "source_needed": "Kết quả chấm theo từng submission/question, rubric hoặc correctness từ nguồn",
        "available_daotao": "Điểm snapshot và choice token",
        "missing_or_unverified": "Attempt-level grade, semantics lần thử/gửi lại/chấm lại",
        "can_build": "Chưa thể tạo nhãn có xác minh.",
        "recommendation": "Xin kết quả chấm lần nộp trước khi chuẩn bị supervised rows.",
    }]
    for group in ("F1", "F2", "F3", "F4", "F5"):
        fields = phase1[phase1.group.eq(group)]
        auc = {d["model_name"]: d["delta_auc"] for d in deltas if d["split"] == "validation"
               and d["comparison"] == "leave_one_out" and d["feature_group"] == group}
        foundational = group in ("F1", "F2")
        if foundational:
            priority = "P1"
            recommendation = ("Xác minh input → question và xin mapping skill được duyệt." if group == "F1"
                              else "Tính prefix strict as-of khi đã có correctness và thứ tự phản hồi.")
        else:
            both_positive = min(auc.values()) > 0
            priority = "P2" if both_positive else "P3"
            recommendation = ("Đề nghị thu nếu hệ thống cung cấp cùng đơn vị và thời điểm đo."
                              if both_positive else "Dữ liệu bổ sung để kiểm tra lại trên cohort mới.")
        rows.append({"priority": priority, "group": group, "category": "Feature đã dùng" if foundational else "Hành vi bổ sung",
                     "source_needed": " / ".join(dict.fromkeys(fields.required_daotao_data)),
                     "available_daotao": " / ".join(dict.fromkeys(fields.daotao_current)),
                     "missing_or_unverified": " / ".join(dict.fromkeys(fields.required_daotao_data)),
                     "can_build": "Chưa có feature tương đương đã xác minh",
                     "validation_lr_delta_auc_ablation": auc["LR"], "validation_rf_delta_auc_ablation": auc["RF"],
                     "recommendation": recommendation})
    rows.append({
        "priority": "P3", "group": "analysis", "category": "Phân tích mở rộng",
        "source_needed": "Phiên bản câu, rubric, cohort/export scope, hint_total, answer_type",
        "available_daotao": "Nhãn component và course key ở một số log",
        "missing_or_unverified": "Metadata câu hỏi ổn định và phiên bản",
        "can_build": "Có thể lập catalog khi course staff cung cấp dữ liệu.",
        "recommendation": "Dùng cho kiểm chứng, phân tầng và thí nghiệm mở rộng sau.",
    })
    write_csv(run.results / "DAOTAO_COLLECTION_PRIORITIES.csv", rows)
    return rows


def analyze(run):
    selection = load(run.freeze_path)
    deltas = contributions(run)
    importance(run, selection["test_plan"])
    priorities = collection(run, deltas)
    fits = [load(path) for path in sorted((run.results / "fits").glob("*.json"))]
    pilot_rows = [{"run_id": fit["run_id"], "model_name": fit["contract"]["family"],
                   "parameters": fit["realized"], "fit_seconds": fit["fit_seconds"],
                   "chosen": fit["run_id"] in selection["chosen_pilot_ids"].values(), **fit["metrics"]}
                  for fit in fits if fit["contract"]["candidate"]]
    write_csv(run.results / "PILOT_VALIDATION_METRICS.csv", pilot_rows)
    dump(run.results / "ANALYSIS.json", {"contributions": deltas, "daotao_priorities": priorities,
                                       "permutation_importance": "Not run. Cumulative and ablation are the primary analyses."})

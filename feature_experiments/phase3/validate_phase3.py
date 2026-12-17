#!/usr/bin/env python3
"""Verify the numerical outputs and the immutability of the frozen inputs."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import brier_score_loss

from analyze_phase3 import (
    CORE_ASSIST, CORE_DAOTAO, DESIGN, FAMILIES, FEATURES, HERE, METRICS, MINIMAL, REPLICATES,
    ROOT, SEED, bootstrap, cohort, load_predictions, metrics, protection_paths, read_csv,
    read_json, require, sha, write_json,
)


def close(actual, expected, message):
    require(np.isclose(actual, expected, rtol=0, atol=2e-12), message)


def validate(out):
    manifest = read_json(out / "ANALYSIS_MANIFEST.json")
    before = manifest["protected_sha256"]

    def check_protected():
        require({str(p.relative_to(ROOT)): sha(p) for p in sorted(protection_paths())} == before,
                "Protected files changed")

    check_protected()
    for name, digest in manifest["outputs_sha256"].items():
        require(sha(out / name) == digest, f"Output checksum mismatch: {name}")

    counts, frames = cohort()
    _, predictions, fits, file_count = load_predictions(frames)
    require(file_count == manifest["prediction_files_checked"] == 39, "Wrong prediction coverage")
    learner_csv = read_csv(out / "LEARNER_COUNTS.csv").set_index("split").to_dict("index")
    require(learner_csv == counts and all(
        d["learners_target"] + d["learners_context_only"] == d["learners_history"] for d in counts.values()),
        "Learner accounting mismatch")

    reference, audit = bootstrap(frames["validation"], predictions)
    require(audit == manifest["bootstrap"], "Paired resampling checksum changed")
    archive = read_csv(FEATURES / "phase2/results/FEATURE_CONTRIBUTIONS.csv")
    combined = [*read_csv(out / "FEATURE_BOOTSTRAP.csv").to_dict("records"),
                *read_csv(out / "MINIMAL_FEATURE_AUC_CI.csv").to_dict("records")]
    require(len(reference) == len(combined) == 16, "Bootstrap contrast missing")
    ordered = [r for mode in ("ablation", "minimal") for r in reference if r["analysis"] == mode]
    for observed, calculated in zip(combined, ordered, strict=True):
        for field in ("model", "analysis", "experiment_a", "experiment_b", "seed", "valid_replicates"):
            require(observed[field] == calculated[field], f"Bootstrap metadata mismatch: {field}")
        require(observed["split"] == "validation" and observed["seed"] == SEED
                and observed["replicates"] == REPLICATES
                and observed["target_learners"] == counts["validation"]["learners_target"]
                and observed["ci95_low"] <= observed["ci95_high"], "Invalid cluster-bootstrap setup")
        for field in ("delta_auc", "ci95_low", "ci95_high"):
            close(observed[field], calculated[field], f"Bootstrap reproduction differs: {field}")
        if observed["analysis"] == "ablation":
            archived = archive[(archive.split == "validation") & (archive.comparison == "leave_one_out")
                               & (archive.model_name == observed["model"])
                               & (archive.feature_group == observed["feature_group"])]
            require(len(archived) == 1, "Phase 2 ablation reference missing")
            close(observed["delta_auc"], archived.delta_auc.iloc[0], "Ablation point differs from Phase 2")

    minimal = read_csv(out / "MINIMAL_FEATURE_COMPARISON.csv")
    groups = read_json(FEATURES / "FEATURE_GROUPS.json")["experiments"]
    require(len(minimal) == 12 and set(zip(minimal.split, minimal.model, minimal.experiment)) == {
        (split, family, exp) for split in ("validation", "test") for family in FAMILIES for exp in MINIMAL
    }, "Incomplete minimal table")
    for r in minimal.to_dict("records"):
        split, family, exp = r["split"], r["model"], r["experiment"]
        y = frames[split].correct.to_numpy()
        expected = metrics(y, predictions[split, family, exp])
        baseline = metrics(y, predictions[split, family, "EXP02"])
        require(r["targets"] == len(y) and r["feature_columns"] == groups[exp]["stored_feature_count"]
                and r["encoded_features"] == groups[exp]["encoded_feature_count"], "Minimal shape mismatch")
        for name, core in (("source_fields_assist", CORE_ASSIST), ("proposed_core_daotao", CORE_DAOTAO)):
            field = name if name.startswith("source_") else f"{name}_fields"
            fields = set(r[field].split("+"))
            require(r[f"{name}_count"] == len(fields) and set(core) <= fields, "Source count mismatch")
        close(r["fit_seconds_phase2"], fits[family, exp]["fit_seconds"], "Historical fit time mismatch")
        for field in METRICS:
            close(r[field], expected[field], f"Minimal metrics mismatch: {field}")
        for field, sign, column in (("auc", 1, "delta_auc"), ("accuracy", 1, "delta_accuracy"),
                                     ("log_loss", -1, "log_loss_improvement"), ("brier", -1, "brier_improvement")):
            close(r[column + "_vs_exp02"], sign * (expected[field] - baseline[field]), "Minimal delta mismatch")
        if split == "test" or exp == "EXP02":
            require(np.isnan(r["validation_ci95_low_vs_exp02"]), "CI attached outside validation contrasts")
        else:
            ci = next(c for c in reference if c["analysis"] == "minimal" and c["model"] == family
                      and c["experiment_a"] == exp and c["experiment_b"] == "EXP02")
            for edge in ("low", "high"):
                close(r[f"validation_ci95_{edge}_vs_exp02"], ci[f"ci95_{edge}"], "Minimal CI mismatch")

    summaries = read_csv(out / "CALIBRATION_METRICS.csv")
    bins = read_csv(out / "CALIBRATION_BINS.csv")
    require(len(summaries) == 8 and len(bins) == 80
            and not summaries.duplicated(["split", "model", "experiment"]).any(), "Wrong calibration coverage")
    edges = np.linspace(0, 1, 11)
    for r in summaries.to_dict("records"):
        split, family, exp = r["split"], r["model"], r["experiment"]
        p = predictions[split, family, exp]
        y = frames[split].correct.to_numpy()
        groups = bins[bins.split.eq(split) & bins.model.eq(family) & bins.experiment.eq(exp)].sort_values("bin")
        require(groups.bin.to_list() == list(range(1, 11)) and groups["count"].sum() == r["targets"] == len(y),
                "Bin population differs")
        independent_ece = 0.0
        for i, row in enumerate(groups.to_dict("records")):
            mask = (p >= edges[i]) & ((p < edges[i + 1]) if i < 9 else (p <= 1))
            n = int(mask.sum())
            require(n == row["count"] and row["correct_count"] == y[mask].sum(), "Bin counts mismatch")
            close(row["lower"], edges[i], "Incorrect lower edge")
            close(row["upper"], edges[i + 1], "Incorrect upper edge")
            if n:
                close(row["mean_probability"], p[mask].mean(), "Bin mean probability mismatch")
                close(row["observed_correct_rate"], y[mask].mean(), "Bin observed frequency mismatch")
                independent_ece += n / len(y) * abs(p[mask].mean() - y[mask].mean())
            else:
                require(np.isnan(row["mean_probability"]) and np.isnan(row["observed_correct_rate"]),
                        "Empty bin should have null means")
        close(r["ece"], independent_ece, "ECE reproduction differs")
        close(r["brier"], brier_score_loss(y, p), "Brier reproduction differs")
        close(r["mean_probability"], p.mean(), "Calibration mean p differs")
        close(r["observed_correct_rate"], y.mean(), "Observed correct fraction differs")

    fields = read_csv(out / "FINAL_DATASET_RECOMMENDATION.csv", keep_default_na=False)
    source = read_csv(DESIGN / "DAOTAO_FIELD_SELECTION.csv", keep_default_na=False)
    expected_raw = {(f"raw_{r.dataset}", r.field) for r in source.itertuples() if r.record_kind == "ORIGINAL"}
    observed_raw = {(r.layer, r.field) for r in fields.itertuples() if r.layer.startswith("raw_")}
    require(observed_raw == expected_raw and not fields.duplicated(["layer", "field"]).any()
            and set(fields.status) == {"KEEP", "DROP", "ADD", "TRANSFORM"}
            and set(CORE_DAOTAO) <= set(fields.field), "Field recommendation scope mismatch")
    require({"predictor_derived", "canonical", "collection_extension"} <= set(fields.layer), "Recommendation layers missing")
    figures = sorted((out / "figures").glob("*.png"))
    require(len(figures) == 4 and all(p.read_bytes().startswith(b"\x89PNG\r\n\x1a\n") for p in figures),
            "Figures incomplete")
    require(sha(FEATURES / "phase2/results/SELECTION_MANIFEST.json") ==
            before["feature_experiments/phase2/results/SELECTION_MANIFEST.json"], "Selection changed")
    check_protected()
    return {"status": "COMPLETE", "prediction_files_verified": file_count, "bootstrap_contrasts_verified": len(reference),
            "calibration_bins_verified": len(bins), "recommended_field_rows": len(fields),
            "protected_files_verified": len(before), "training_run": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE)
    out = parser.parse_args().output.resolve()
    require(out == HERE or out.is_relative_to(HERE / "runs"), "Use phase3 or a child under phase3/runs")
    try:
        summary = validate(out)
    except Exception as error:
        write_json(out / "VALIDATION_STATUS.json", {"status": "PARTIAL", "error": str(error)})
        (out / "VALIDATION_REPORT.md").write_text(f"# Kiểm chứng Phase 3\n\n**PARTIAL.**\n\n{error}\n", encoding="utf-8")
        raise
    text = (
        "# Kiểm chứng Phase 3\n\n**COMPLETE — validator PASS.**\n\n"
        "- Đối chiếu cohort từ histories, split manifest và target eligibility gốc. "
        "Kiểm tra số learner lịch sử, learner có target và learner chỉ có context.\n"
        f"- So checksum, provenance, ID, nhãn và metric của {summary['prediction_files_verified']} file prediction.\n"
        f"- Tạo lại cùng learner draws và CI của {summary['bootstrap_contrasts_verified']} phép so. "
        "So weighted AUC với scikit-learn trên mẫu ghép cặp và so điểm AUC ablation với Phase 2.\n"
        "- Kiểm tra sáu cấu hình model–EXP trên từng split, số feature, thời gian fit và số trường nguồn.\n"
        "- Tính lại calibration bằng mask bin độc lập cho cả 80 ô. Kiểm tra số mẫu, ECE, Brier và hai giá trị trung bình.\n"
        f"- Kiểm tra 47 cột raw và {summary['recommended_field_rows']} dòng đề xuất. Xác nhận đủ bốn hình PNG.\n"
        f"- SHA-256 của {summary['protected_files_verified']} file nguồn, Phase 1, Phase 2 và benchmark đã khóa "
        "trùng lúc bắt đầu và kết thúc. Selection manifest tiếp tục chọn RF EXP04.\n"
    )
    (out / "VALIDATION_REPORT.md").write_text(text, encoding="utf-8")
    write_json(out / "VALIDATION_STATUS.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()

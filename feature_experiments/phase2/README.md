# Phase 2 — Logistic Regression và Random Forest

Dùng ASSISTments Skill Builder corrected và dữ liệu feature đã kiểm chứng ở Phase 1. Các EXP lấy predictor từ FEATURE_GROUPS.json. Cùng một split và cùng target dùng xuyên suốt hai họ mô hình. Đọc [tổng kết](reports/PHASE2_SUMMARY.md), [huấn luyện](reports/TRAINING_REPORT.md), [ablation](reports/FEATURE_ABLATION_REPORT.md), [đối chứng lịch sử](reports/MODEL_COMPARISON_REPORT.md) và [kiểm chứng](reports/PHASE2_VALIDATION_REPORT.md).

## Chạy hoặc tiếp tục

Từ thư mục gốc dự án, dùng môi trường Python đã có. Lệnh mặc định tiếp tục vào đúng bộ artifact hiện tại.

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  experiments/dkt_smoke/.venv/bin/python -B feature_experiments/phase2/run_phase2.py
```

Muốn chạy một bản tái lập riêng, thêm `--out feature_experiments/phase2/runs/replay` và chọn tên thư mục mới. `--config` đọc đường dẫn config, các đường dẫn dữ liệu bên trong config được tính tương đối theo chính file config. Thay đổi config, dữ liệu, mã fit hoặc phiên bản thư viện cần dùng thư mục run mới. Thư mục hiện hữu chỉ tiếp tục khi checksum và provenance trùng. Khi tiếp tục một fit đã xong, runner kiểm tra journal, model, prediction validation và tham số preprocessing. Một fit chưa có journal hoàn tất có thể được chạy lại. Lần chấm test chỉ bắt đầu sau selection freeze và có journal riêng cho từng prediction.

Chỉ kiểm chứng lại kết quả đã lưu:

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  experiments/dkt_smoke/.venv/bin/python -B feature_experiments/phase2/run_phase2.py --validate-only
```

Runner kiểm tra Phase 1 và preflight, chạy pilot trên EXP05 theo validation, fit các EXP và ablation, ghi selection manifest, đánh giá test, kiểm chứng checkpoint và xuất báo cáo. Log và kết quả từng fit được lưu qua đĩa để có thể tiếp tục. Lần chạy mặc định đã hoàn thành sẽ chạy lại validator khi gọi lần nữa.

## Tệp đầu ra

| Đường dẫn | Nội dung |
|---|---|
| `config.json` | Seed, pilot, số worker, quy tắc chọn, threshold và bootstrap |
| `common.py`, `preprocess.py`, `train_models.py` | Đọc/checksum nguồn, transform train-only, fit/pilot, resume và freeze |
| `evaluate.py`, `validate_phase2.py` | Chấm test sau freeze, đối chứng lịch sử, bootstrap và kiểm chứng độc lập |
| `analyze_features.py`, `plot_results.py`, `reports.py`, `run_phase2.py` | Tác dụng feature, biểu đồ Agg 240 DPI, báo cáo và điều phối |
| `reports/` | Năm báo cáo Markdown |
| `results/{RUN_MANIFEST,SELECTION_MANIFEST,TEST_EVALUATION,VALIDATION_STATUS,PHASE2_RESULTS}.json` | Hash, thời điểm, lựa chọn, kiểm chứng và kết quả |
| `results/{PILOT_VALIDATION_METRICS,VALIDATION_METRICS,TEST_METRICS,MODEL_COMPARISON,PAIRED_AUC_BOOTSTRAP}.csv` | Metric tính từ prediction và khoảng tin cậy |
| `results/{FEATURE_CONTRIBUTIONS,FEATURE_IMPORTANCE,DAOTAO_COLLECTION_PRIORITIES}.csv` | Phân tích nhóm, hệ số LR/importance RF và thứ tự thu thập |
| `results/ANALYSIS.json`, `results/fits/` | Phân tích có cấu trúc và journal từng fit |
| `models/*.joblib`, `predictions/{validation,test}/*.csv.gz` | Checkpoint đầy đủ và xác suất theo target |
| `logs/` | Log theo giai đoạn, runtime, môi trường và cảnh báo/lỗi khi phát sinh |
| `figures/` | Sáu PNG tạo từ metric và xác suất thật |

EXP05 dùng checkpoint của pilot thắng. EXP05_without_F5 ánh xạ vào EXP04. Các dòng metric logic giữ tên EXP riêng và có `alias_of` cùng `fit_run_id`. Prediction lưu một file vật lý cho mỗi fit trên mỗi split tham gia đánh giá. Bản ghi prediction của alias dùng tên EXP04 và có liên kết trong selection manifest. 

Mỗi bundle joblib có estimator, danh sách cột, skill catalogue, median train, quy tắc log1p và tham số mean/scale. Để đọc bundle trong mã Python, thêm `feature_experiments/phase2` vào đường dẫn import, rồi dùng `joblib.load` và `preprocess.probability(bundle, raw_frame)`. Chỉ tải bundle đã xác minh hash từ project. Frame đầu vào dùng schema feature Phase 1.

`predictions/`, `models/`, `logs/` và `runs/` được Git-ignore. Các file theo learner dùng nội bộ. CSV công bố tổng hợp theo model, EXP hoặc nhóm feature. Thư mục figures dùng AUC và đường ROC đã tổng hợp.

# Phase 3 — Kiểm chứng trên prediction có sẵn

Phase 3 sử dụng 21 prediction validation và 18 prediction test đã lưu. Cohort, nhãn, split và lựa chọn **RF EXP04** kế thừa từ Phase 2. [Tổng kết](PHASE3_SUMMARY.md), [kiểm chứng](VALIDATION_REPORT.md) và [kế hoạch thu thập](DATA_COLLECTION_PLAN.md)

Từ root workspace, chạy bằng môi trường Python có sẵn:

```bash
PYTHON_PHASE3=experiments/dkt_smoke/.venv/bin/python
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PYTHON_PHASE3" -B feature_experiments/phase3/analyze_phase3.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$PYTHON_PHASE3" -B feature_experiments/phase3/validate_phase3.py
```

Hai lệnh mặc định ghi lại artifact phân tích trong Phase 3. Để giữ kết quả đang có, thêm cùng tùy chọn `--output feature_experiments/phase3/runs/replay` vào cả hai lệnh. Chạy validator sau analyze để xác nhận COMPLETE. Checksum checkpoint chỉ phục vụ kiểm tra provenance. Phân tích đọc xác suất đã lưu.

| Tệp | Nội dung |
|---|---|
| FEATURE_BOOTSTRAP.csv | 10 đối chiếu ablation LR/RF trên validation. Point ΔAUC, percentile CI95%, seed và số mẫu hợp lệ. |
| MINIMAL_FEATURE_COMPARISON.csv | EXP02, EXP04, EXP05 trên validation và test. Bốn metric, số predictor, số trường nguồn, runtime và mức cải thiện so với EXP02. |
| MINIMAL_FEATURE_AUC_CI.csv | Sáu CI validation cho EXP04−EXP02, EXP05−EXP02 và EXP05−EXP04 |
| CALIBRATION_METRICS.csv | ECE 10 bin, Brier, AUC, mean p và tỷ lệ đúng cho LR EXP05, RF EXP04 và EXP02 của cả hai trên hai split |
| CALIBRATION_BINS.csv | 10 bin mỗi mô hình và split. Cạnh bin, số target, correct count, mean probability và tỷ lệ đúng. |
| LEARNER_COUNTS.csv | Learner lịch sử, learner có target và chỉ context từ artifact gốc |
| FINAL_DATASET_RECOMMENDATION.csv | Đề xuất theo trường gốc, trường giao nhận, extension và predictor dẫn xuất |
| PHASE3_SUMMARY.md, DATA_COLLECTION_PLAN.md, VALIDATION_REPORT.md | Báo cáo tiếng Việt, đề xuất triển khai và kết quả validator |
| ANALYSIS_MANIFEST.json, VALIDATION_STATUS.json | Checksum bảo vệ input/output và trạng thái |
| analyze_phase3.py, recommendations.py, render_phase3.py, validate_phase3.py | Mã phân tích, đề xuất, biểu đồ và kiểm chứng |
| figures/ | Forest plot ablation, forest plot bộ tối giản và reliability diagram hai split |

Bootstrap lấy mẫu learner validation có target với hoàn lại, cố định 1.000 mẫu và seed 42. Cùng một vector số lần xuất hiện learner được áp dụng cho mọi cấu hình. Mỗi learner mang toàn bộ target. AUC có trọng số xử lý tie bằng nửa điểm cho cặp bằng xác suất. Dùng percentile CI hai phía và loại mẫu một lớp. Point estimate tính trên toàn validation. Test là mô tả lịch sử. Các khoảng CI theo từng phép so, điều kiện trên cohort và mô hình đã chọn trước, chưa điều chỉnh đa so sánh.

Mười bin calibration cách đều trong khoảng [0,1], cạnh trái đóng, cạnh phải mở và bin cuối nhận p=1. Bin rỗng có trọng số 0 và để trống giá trị trung bình trong CSV. AUC đo khả năng xếp hạng. ECE đo chênh lệch xác suất tuyệt đối có trọng số theo số target. Brier đo sai số xác suất bình phương.

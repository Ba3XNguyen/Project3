# EduBrain LMS Phase 5

Phase 5 dùng riêng hai cohort của ASSISTments 2009–2010. Non-Skill Builder có tám lượt fit để đối chiếu với ba phương pháp lịch sử. Skill Builder giữ nguyên benchmark Phase 4 và bổ sung sáu fit seed 43/44. LR dùng CSR float64 như Phase 2. RF, XGBoost và MLP dùng dense float32. Trường `transform` lưu thông số thực tế. `effective_matrix` ở bảng run ghi định dạng thực thi; mô tả `matrix` kế thừa trong metadata Phase 4 vốn dành cho XGBoost và MLP.

## Chạy độc lập từ thư mục gốc project

```bash
PY=experiments/dkt_smoke/.venv/bin/python
"$PY" -B feature_experiments/phase5/run_phase5.py --resume --budget-minutes 90
```

Runner khóa output cho toàn phiên, chạy tuần tự trên 2 CPU threads, kiểm tra checksum khi resume và chỉ fit các run còn thiếu. XGBoost và MLP giữ checkpoint theo cơ chế Phase 4. LR và RF lưu nguyên estimator sau khi fit, trước khi dự đoán validation. Nếu OS dừng tiến trình giữa lần gọi fit của sklearn, bước fit đó bắt đầu lại. Mã thoát 0 biểu thị stage thành công, 2 còn việc hoặc validator chưa đạt toàn bộ và 1 biểu thị lỗi cần xem log.

### Các lệnh theo nhiệm vụ

```bash
"$PY" -B feature_experiments/phase5/run_phase5.py --task prepare
"$PY" -B feature_experiments/phase5/run_phase5.py --task non-skill --resume
"$PY" -B feature_experiments/phase5/run_phase5.py --task multi-seed --resume
"$PY" -B feature_experiments/phase5/run_phase5.py --task non-skill --model xgboost --experiment EXP05
"$PY" -B feature_experiments/phase5/run_phase5.py --task multi-seed --model mlp --experiment EXP02 --seed 44
"$PY" -B feature_experiments/phase5/run_phase5.py --task evaluate
"$PY" -B feature_experiments/phase5/run_phase5.py --task bootstrap
"$PY" -B feature_experiments/phase5/run_phase5.py --task calibration
"$PY" -B feature_experiments/phase5/run_phase5.py --task summarize
"$PY" -B feature_experiments/phase5/validate_phase5.py
```

`evaluate` kiểm chứng checkpoint và dự đoán qua test gate. `summarize` cập nhật các bảng kết quả, biểu đồ và ZIP. `validate_phase5.py` chạy lại cả lineage và kiểm tra toàn bộ feature với công thức prefix độc lập. `--output feature_experiments/phase5/runs/reproduce` tạo một run riêng với ZIP bên trong output. Giữ nguyên output và config trong các lần resume cùng run. `--budget-minutes` áp dụng ở ranh giới fit hoặc điểm lưu checkpoint của XGBoost/MLP; chấm và đóng gói có thể tiếp tục sau mốc đó.

### tmux

```bash
tmux -L edubrain-phase5 new-session -d -s phase5 -c "$PWD" \
  'experiments/dkt_smoke/.venv/bin/python -B feature_experiments/phase5/run_phase5.py --resume --budget-minutes 90'
tmux -L edubrain-phase5 attach -t phase5
tail -f feature_experiments/phase5/outputs/logs/training.log
```

Dùng Ctrl+B, D để tách phiên. Mỗi output chỉ cần một runner. XGBoost đọc bản CPU 2.1.4 đã có trong Phase 4. Giữ nguyên đường dẫn của source và artifact Phase 1–4 khi chạy lại.

## Test gate và dữ liệu chia sẻ

Non-Skill Builder khóa mỗi family bằng AUC validation, tiếp theo là Log Loss và độ gọn. Phân tích seed Skill Builder dùng tất cả seed đã định trước. MLP EXP02 có kết quả validation. MLP EXP05 và XGBoost EXP05 có kết quả validation và test theo cấu hình Phase 4 đã khóa. Bootstrap test mang tính hậu nghiệm. Calibration dùng xác suất đã lưu và 10 bin đều. Các bảng learner-level, checkpoint và dữ liệu nguồn dành cho kiểm chứng cục bộ. ZIP review chứa source, báo cáo, kết quả tổng hợp và hình.

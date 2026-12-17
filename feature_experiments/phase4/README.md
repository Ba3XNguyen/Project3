# EduBrain LMS Phase 4

Benchmark ASSISTments 2009–2010 Skill Builder corrected gồm 9 lượt fit mới. Các package và input lịch sử vẫn cần có tại vị trí gốc trong workspace. Runner kiểm tra checksum trước mỗi lần chạy. Python ưu tiên lấy từ môi trường DKT hiện có, sử dụng CPU và hai luồng.

## Chạy từ thư mục gốc project

```bash
export PYTHONDONTWRITEBYTECODE=1
PY=experiments/dkt_smoke/.venv/bin/python
"$PY" -B feature_experiments/phase4/run_phase4.py --budget-minutes 103
```

Tự động tiếp tục hoặc bỏ qua các fit đã khớp checksum. Mã thoát 0 biểu thị hoàn thành, 2 biểu thị còn việc, 1 biểu thị lỗi cần kiểm tra. Gõ Ctrl+C một lần để dừng có checkpoint. SIGTERM cũng yêu cầu dừng có trật tự. Các lần fit được tuần tự hóa bằng khóa thư mục. Khi hết ngân sách trong training, runner giữ checkpoint rồi tổng hợp những family đã sẵn sàng. Fit PyTorch có checkpoint sau mỗi epoch, hoặc ngay sau minibatch cuối cùng khi nhận yêu cầu dừng. XGBoost lưu mỗi 20 vòng, khi hoàn tất và khi nhận yêu cầu dừng. Tiếp tục boosting từ booster và số vòng đã lưu. Mức đồng nhất bit khi ngắt cứng hoặc tiếp tục XGBoost phụ thuộc engine và môi trường. Best checkpoint dùng cho inference có checksum riêng.

```bash
"$PY" -B feature_experiments/phase4/run_phase4.py --resume --budget-minutes 103
"$PY" -B feature_experiments/phase4/run_phase4.py --model xgboost --experiment EXP04 --train-only
"$PY" -B feature_experiments/phase4/run_phase4.py --model mlp --train-only
"$PY" -B feature_experiments/phase4/run_phase4.py --model dkvmn --train-only
"$PY" -B feature_experiments/phase4/run_phase4.py --model sakt --train-only
"$PY" -B feature_experiments/phase4/run_phase4.py --model akt --train-only
"$PY" -B feature_experiments/phase4/run_phase4.py --summary-only
"$PY" -B feature_experiments/phase4/validate_phase4.py
```

Dùng `--output feature_experiments/phase4/runs/my_run` cho thư mục độc lập. Luôn dùng cùng đường dẫn và config khi resume. Muốn đổi tham số, sao chép config và dùng `--config` cùng thư mục output mới. Chạy `--summary-only` để khóa các family đã hoàn thành và tạo báo cáo, biểu đồ, ZIP. Tùy chọn `--train-only` dành cho phiên chỉ fit và có thể trả 2 khi mới chạy một phần.

## Phiên terminal có thể tách

Chạy từ thư mục gốc, thiết lập một socket tmux riêng cho project. Tách phiên bằng Ctrl+B rồi D, xem lại bằng attach. Chỉ khởi tạo một phiên cho cùng output.

```bash
tmux -L edubrain-phase4 new-session -d -s training -c "$PWD" \
  'export PYTHONDONTWRITEBYTECODE=1; experiments/dkt_smoke/.venv/bin/python -B feature_experiments/phase4/run_phase4.py --resume --budget-minutes 103'
tmux -L edubrain-phase4 attach -t training
tail -f feature_experiments/phase4/outputs/logs/training.log
```

## XGBoost CPU và artifact

Runner nạp XGBoost từ `.deps/` nếu có. Cài bản CPU đã dùng trong lần chạy gốc khi cần. Kiểm tra `ENVIRONMENT.json` trước khi tiếp tục checkpoint trên môi trường khác. [Gói XGBoost CPU 2.1.4](https://pypi.org/project/xgboost-cpu/2.1.4/)

```bash
"$PY" -m pip install --no-deps --only-binary=:all: \
  --target feature_experiments/phase4/.deps xgboost-cpu==2.1.4
```

Các thư mục `outputs/models/` và `outputs/predictions/` chứa checkpoint và prediction theo event để kiểm chứng cục bộ. `outputs/results/`, `outputs/reports/`, `outputs/figures/` và log tổng hợp được đưa vào ZIP phục vụ review. Chỉ chia sẻ ZIP hoặc báo cáo tổng hợp. Các kết quả Phase 1–3 và benchmark lịch sử được đọc tại chỗ.

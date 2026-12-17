# Feature và thực nghiệm

Thư mục này chứa mã nghiên cứu đã sử dụng trong các thực nghiệm ASSISTments 2009–2010.

| Đường dẫn | Nội dung |
|---|---|
| feature_spec.py, build_features.py, model_inputs.py | Định nghĩa F1–F5, xây dựng và đọc feature theo tập |
| FEATURE_DICTIONARY.csv, FEATURE_GROUPS.json | Công thức feature và cấu hình EXP01–EXP05 |
| DAOTAO_FEATURE_MAPPING.csv | Đối chiếu feature với thông tin hiện có trên daotao.ai |
| phase2/ | Logistic Regression, Random Forest và phân tích feature |
| phase3/ | Bootstrap, calibration và đề xuất dữ liệu |
| phase4/ | XGBoost, MLP, DKVMN, SAKT và AKT trên Skill Builder |
| phase5/ | Mở rộng Non-Skill Builder, nhiều seed và so sánh kết quả |

## Dữ liệu và artifact

Các script phase được giữ theo giao thức lần chạy lịch sử. Chúng đọc dữ liệu đã chuẩn bị, dự đoán và manifest của các phase trước tại results/ và feature_experiments/*/outputs/. Phase 5 kiểm tra checksum của source, checkpoint, prediction và file ZIP Phase 4. Các artifact này không nằm trong Git, vì vậy **clone repo và cài thư viện chưa đủ để chạy lại Phase 4–5**.

Để kiểm chứng đúng lần chạy lịch sử cần nhận bộ artifact tương ứng và đặt theo đường dẫn mà manifest yêu cầu. Khi thiếu, script báo lỗi ở bước kiểm tra đầu vào. Các bảng feature và prediction chứa ID phục vụ đối chiếu, cần trao đổi trong phạm vi nhóm. Không tự chỉnh checksum hoặc dùng dữ liệu khác dưới tên kết quả cũ.

Kết quả tổng hợp có thể xem ngay tại [KET_QUA_PHASE5.md](../docs/ket_qua/KET_QUA_PHASE5.md). Các kết quả này là số liệu đã lưu, không phải kết quả được tạo lại khi clone.

## Môi trường nghiên cứu

Từ thư mục gốc repo, cài bằng python -m pip install -r requirements-research.txt. Danh sách này bổ sung thư viện cho code nghiên cứu bên cạnh dependency của dashboard. Lần thực nghiệm lịch sử sử dụng Python 3.12 trên Linux, NumPy 1.26.4, pandas 2.2.3, scikit-learn 1.5.2, PyTorch 2.5.1, matplotlib 3.9.2 và XGBoost CPU 2.1.4. File dependency trong repo là khoảng phiên bản dùng để phát triển, chưa phải môi trường tái lập chính xác lần chạy lịch sử.

Một số module dùng fcntl, os.sched_getaffinity và /proc, nên các runner Phase 2–5 hiện hướng tới Linux. Các lệnh cũ trong source yêu cầu thư mục đầu vào và output cụ thể. Xem [hướng dẫn artifact](../docs/ARTIFACT_SETUP.md) cho benchmark BKT/DKT. Repo chưa có quy trình một lệnh để tái lập toàn bộ kết quả Phase 5 từ bản clone sạch.

## Nguyên tắc feature

EXP02 dùng skill của câu dự đoán và lịch sử đúng/sai. EXP05 bổ sung lịch sử số lần thử, gợi ý và thời gian phản hồi. Các feature lịch sử sử dụng thông tin của các tương tác trước target. Các tập ASSISTments được huấn luyện và đánh giá riêng. Trên daotao.ai, dữ liệu hiện có chưa có correct và skill được xác minh theo từng lượt.

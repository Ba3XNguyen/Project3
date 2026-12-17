# EduBrain LMS — Knowledge Tracing

Dự án nghiên cứu dự đoán kết quả trả lời ở tương tác tiếp theo. Nhóm dùng ASSISTments 2009–2010 để thử nghiệm mô hình, đồng thời thiết kế dữ liệu mục tiêu cho daotao.ai.

## Bắt đầu từ đâu?

| Việc cần làm | Tài liệu hoặc thư mục |
|---|---|
| Xem kết quả trên hai tập ASSISTments | [Báo cáo PDF](docs/ket_qua/BAO_CAO_THUC_NGHIEM.pdf) · [Kết quả Phase 5](docs/ket_qua/KET_QUA_PHASE5.md) |
| Xem các trường dữ liệu hướng tới | [Bảng dataset mục tiêu](data_integration/BANG_DATASET_MUC_TIEU.csv) |
| Xem đặc tả trường chi tiết | [Schema dữ liệu](data_integration/TARGET_DATASET_SCHEMA.csv) |
| Hướng dẫn kiểm tra và tái lập | [Tái lập thực nghiệm](docs/RESEARCH_REPRODUCTION.md) |
| Xem feature F1–F5 và các experiment | [Feature và thực nghiệm](feature_experiments/README.md) |
| Chuẩn bị dataset từ CSV | [Dataset daotao.ai](dataset_design/README.md) |
| Chạy preprocessing và DKT | [Chuẩn bị dữ liệu](data/README.md) và [artifact](docs/ARTIFACT_SETUP.md) |
| Làm việc cùng nhau | [Hướng dẫn nhóm](docs/TEAM_WORKFLOW.md) |

## Kết quả hiện tại

Thử nghiệm dùng Skill Builder corrected và Non-Skill Builder, xử lý riêng và chia tập theo người học. Các phương pháp gồm baseline theo skill, BKT, DKT-LSTM, Logistic Regression, Random Forest, XGBoost và MLP. DKVMN, SAKT và AKT có kết quả trên Skill Builder.

MLP EXP05 đạt validation AUC 0,762138 và test AUC 0,759150 trên Skill Builder. Trên Non-Skill Builder, validation AUC là 0,779110 và test AUC là 0,764931. Đây là kết quả đã lưu từ các lần chạy lịch sử trên ASSISTments. Các tập test đã được dùng trong các benchmark trước.

Với daotao.ai, dữ liệu đang có 131 lượt gửi quan sát từ 2 người học. Còn thiếu kết quả chấm gắn với từng lượt và ánh xạ câu hỏi–skill được xác minh. Hiện chưa huấn luyện các mô hình trên dữ liệu daotao.ai.

## Cài đặt

Dùng Python 3.11–3.13, tạo môi trường riêng rồi chạy từ thư mục gốc repo.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python scripts/check_setup.py
    python tests/smoke.py
    python tests/integration_smoke.py

Trên Windows PowerShell, kích hoạt bằng .venv\Scripts\Activate.ps1. Smoke test dùng dữ liệu hư cấu để kiểm tra luồng phần mềm. Các stage nghiên cứu Phase 2–5 có phụ thuộc Linux và cần thêm python -m pip install -r requirements-research.txt.

## Dữ liệu và chạy thực nghiệm

- Raw ASSISTments và dữ liệu daotao.ai được đặt riêng theo [data/README.md](data/README.md). Dữ liệu daotao.ai và các bảng theo người học chỉ trao đổi trong nhóm.
- Pipeline BKT/DKT lịch sử và dashboard cần dữ liệu, kết quả hoặc checkpoint riêng tùy bước. [Hướng dẫn chuẩn bị artifact](docs/ARTIFACT_SETUP.md).
- Source Phase 1–5 có trong feature_experiments/. Các runner lịch sử phụ thuộc checksum, checkpoint và kết quả từ các phase trước. [Hướng dẫn feature](feature_experiments/README.md).
- Bảng dataset mục tiêu gồm trường nguồn và feature tính từ lịch sử. Dấu thiếu được ghi riêng, không suy nhãn đúng/sai từ điểm snapshot.

Repo GitHub đã được cấu hình tại https://github.com/Ba3XNguyen/Project3. Dùng URL clone phù hợp với quyền truy cập của nhóm. Mỗi người có thể tạo nhánh cho việc mình làm và mô tả thay đổi trong pull request.

## Cấu trúc

    code/                  Các phần source pyBKT và pyKT được sử dụng
    experiments/           Preprocessing và benchmark BKT/DKT lịch sử
    feature_experiments/   Feature F1–F5 và mã nghiên cứu Phase 2–5
    data_integration/      Schema, bảng trường và pipeline chuẩn hóa
    dataset_design/        Chuẩn bị và kiểm tra dataset daotao.ai
    docs/                  Kết quả và hướng dẫn
    kt_demo/               Dashboard Streamlit
    scripts/               Kiểm tra cài đặt, train DKT và đánh giá
    tests/                 Smoke test dùng fixture hư cấu

Các source bên thứ ba giữ thông tin giấy phép trong code/. Chi tiết tại [THIRD_PARTY.md](THIRD_PARTY.md).

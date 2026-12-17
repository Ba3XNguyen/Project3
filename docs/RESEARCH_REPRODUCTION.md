# Hướng dẫn tái lập thực nghiệm

Repo này chứa mã nghiên cứu, cấu hình, schema và báo cáo. Chạy kiểm tra từ thư mục gốc repo để xem một số đầu vào quan trọng còn thiếu:

    python scripts/check_research_setup.py

Các mục PRESENT xác nhận đường dẫn tồn tại. Kiểm tra đầy đủ checksum và phụ thuộc được thực hiện bởi validator của từng phase.

## Môi trường và kiểm tra phần mềm

Các phase thực nghiệm lịch sử sử dụng Linux và Python 3.12. Môi trường lần chạy Phase 4 có NumPy 1.26.4, pandas 2.2.3, scikit-learn 1.5.2, PyTorch 2.5.1 CPU, matplotlib 3.9.2 và XGBoost CPU 2.1.4. Cần tham khảo manifest môi trường của từng phase để đối chiếu đầy đủ.

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    python -m pip install -r requirements-research.txt
    python tests/integration_smoke.py
    python tests/smoke.py

Các khoảng phiên bản trong requirements dùng để cài môi trường phát triển. Chúng chưa phải bản khóa của môi trường benchmark lịch sử. Smoke test dùng dữ liệu hư cấu.

## Các bước của thực nghiệm

1. Chuẩn bị hai tập ASSISTments 2009–2010 riêng biệt, lọc theo protocol và chia theo learner. Pipeline Skill Builder nằm trong experiments/assist2009_preparation/, Non-Skill Builder nằm trong experiments/assist2009_non_skill/.
2. Tạo feature F1–F5 từ lịch sử trước lượt dự đoán. EXP02 gồm F1 và F2. EXP05 dùng F1–F5. Xem feature_experiments/FEATURE_DICTIONARY.csv và FEATURE_GROUPS.json.
3. Phase 2 huấn luyện Logistic Regression và Random Forest trên Skill Builder, chọn theo validation và đánh giá. Phase 3 phân tích prediction đã lưu.
4. Phase 4 thử XGBoost, MLP, DKVMN, SAKT và AKT trên Skill Builder. Phase 5 thử LR, RF, XGBoost và MLP trên Non-Skill Builder, đồng thời chạy thêm seed cho Skill Builder.
5. Xem kết quả tổng hợp tại docs/ket_qua/KET_QUA_PHASE5.md và docs/ket_qua/BAO_CAO_THUC_NGHIEM.pdf.

Đọc feature_experiments/README.md trước khi chạy. Các README trong từng phase mô tả giao thức gốc và output. Lệnh trong các tài liệu đó tham chiếu cấu trúc workspace và môi trường được sử dụng lúc chạy.

## Khôi phục kết quả đã lưu

Runner Phase 1–5 có phụ thuộc vào raw data và artifact lịch sử, gồm các kết quả preprocessing, prediction, checkpoint, manifest và output phase trước. Chẳng hạn build_features.py đối chiếu prediction baseline/BKT/DKT đã lưu. Phase 4 kiểm tra manifest Phase 3 và các file được bảo vệ. Phase 5 còn kiểm tra checkpoint, prediction và ZIP review của Phase 4.

Manifest Phase 3 kiểm tra hash của nhiều file, bao gồm cả source, README và các báo cáo. Repo hiện tại đã được chỉnh cho làm việc nhóm, vì vậy không thể giả định rằng chép các thư mục output vào repo này sẽ vượt qua kiểm tra. Cần khôi phục **một bản snapshot gốc riêng**, giữ nguyên cả các file code và tài liệu đã được manifest kiểm tra, cùng raw data và output lịch sử. Trên snapshot đó, chạy validator của từng phase và đối chiếu metric. Không đổi hash để làm một lần chạy khác giống lịch sử.

Các thành phần đầu vào chính cần chuyển cùng snapshot gồm:

- data/assistment_2009/ với hai CSV Skill Builder và Non-Skill Builder đúng bản gốc.
- results/assist2009_phase2a/, assist2009_phase2b_run3/, assist2009_phase2c/, assist2009_non_skill/ và assist2009_non_skill_training/.
- feature_experiments/ gồm source, tài liệu, manifest, feature outputs và output các Phase 2–5 của lần chạy gốc.
- dataset_design/ và code/pykt-toolkit/pykt/models/ theo các đường dẫn mà manifest gốc yêu cầu.
- EduBrain_Phase4_Review.zip và các file được checksum của từng phase tham chiếu.

Danh sách chính xác phụ thuộc manifest của run. Các thư mục này có thể chứa dữ liệu theo learner, checkpoint và khóa giả danh. Chỉ đưa vào snapshot các file thực sự cần, kiểm tra trước khi chia sẻ. Khóa và dữ liệu daotao.ai không cần để xem kết quả ASSISTments.

## Chạy một lần mới

Repo hiện giữ mã các runner gốc. Những runner này vẫn có các kiểm tra và phụ thuộc vào artifact cũ ngay cả khi chọn thư mục output mới. Repo chưa có workflow được xác minh để dựng lại toàn bộ Phase 1–5 từ hai CSV raw trong một bản clone sạch. Để phát triển một workflow mới, dùng các module feature và model làm điểm bắt đầu, chọn output riêng và ghi lại dữ liệu, split, config, seed cùng phiên bản thư viện. Đối chiếu prediction và metric trước khi so sánh với benchmark đã lưu.

## Kiểm tra tham số lệnh

Sau khi phục hồi snapshot và cài đúng dependency, xem tham số thực tế bằng:

    python feature_experiments/phase2/run_phase2.py --help
    python feature_experiments/phase4/run_phase4.py --help
    python feature_experiments/phase5/run_phase5.py --help

Phase 2 dùng --out. Phase 4 và 5 dùng --output. Phase 5 đọc manifest Non-Skill Builder trong khi import, nên cần chuẩn bị artifact đó trước cả khi xem trợ giúp lệnh. Các lệnh chạy lại đầy đủ chưa được kiểm chứng trong bản repo này.

## Gói snapshot cục bộ

Máy chuẩn bị có thể có file ASSISTMENTS_RESEARCH_SNAPSHOT.tar.gz đặt ở root repo. Gói gồm hai CSV ASSISTments và các artifact, code, tài liệu được chọn từ workspace lịch sử. Gói không chứa raw CSV daotao.ai hoặc khóa HMAC. Prediction và feature trong gói có mã learner và event. Gói được Git bỏ qua do kích thước và cần được trao đổi riêng giữa các thành viên.

SHA-256 của gói đã tạo:

    ad46d92fe85cefc8b803211535a5ef8cc914fad496f8bc1aaa9206d155f51d55

Tạo một bản clone riêng để kiểm chứng, chép gói vào root của bản clone đó, sau đó trên Linux chạy:

    sha256sum ASSISTMENTS_RESEARCH_SNAPSHOT.tar.gz
    tar -xzf ASSISTMENTS_RESEARCH_SNAPSHOT.tar.gz
    python scripts/check_research_setup.py

Giải nén sẽ thay thế các file source và README cùng đường dẫn trong bản clone riêng bằng phiên bản lịch sử. Gói không chứa môi trường Python và thư viện XGBoost nhị phân. Bạn cần cài môi trường phù hợp và chạy validator của từng phase. Đã kiểm tra 195/195 checksum file trong protected_sha256 của Phase 3 và sự hiện diện 203/203 đường dẫn input trong manifest Phase 4. Việc giải nén và chạy lại đầy đủ từng phase trên máy thứ hai chưa được kiểm chứng.

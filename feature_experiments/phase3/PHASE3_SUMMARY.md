# Phase 3 — Kiểm chứng bổ sung và đề xuất dữ liệu

**Đề xuất triển khai theo hai bước.** Ưu tiên thu trường nền tảng để có thể dựng và kiểm chứng EXP02 trên daotao.ai, sau đó thu hành vi để thử mở rộng. **RF EXP04** tiếp tục là cấu hình đã chọn tại Phase 2. Daotao.ai hiện có **0 tương tác** đủ nhãn có thể xác minh cho huấn luyện và đánh giá next-step prediction.

## Độ bất định của tác dụng feature

ΔAUC là AUC của EXP05 trừ AUC khi bỏ nhóm. Khoảng 95% là percentile 2,5% và 97,5% của 1.000 mẫu bootstrap ghép cặp, seed 42. Mỗi mẫu lấy có hoàn lại 580 learner có target trên validation, giữ tất cả event của learner và dùng lại cùng trọng số cho mọi phép so. Có 1000/1.000 mẫu hợp lệ. Các khoảng phản ánh biến thiên theo learner trên split đã dùng để chọn cấu hình Phase 2, với mô hình cố định. Chúng chưa điều chỉnh đa so sánh.

| Nhóm | LR ΔAUC [CI 95%] | RF ΔAUC [CI 95%] |
| --- | --- | --- |
| F1 | +0.019836 [+0.016250, +0.023535] | +0.016371 [+0.013461, +0.019677] |
| F2 | +0.031227 [+0.025375, +0.037362] | +0.026010 [+0.021331, +0.031229] |
| F3 | +0.000634 [-0.000289, +0.001691] | +0.000613 [-0.000474, +0.001611] |
| F4 | +0.002947 [+0.001612, +0.004217] | +0.001025 [-0.000497, +0.002514] |
| F5 | +0.001843 [+0.000595, +0.003085] | -0.000457 [-0.001513, +0.000531] |

F2 là nhóm có ΔAUC điểm lớn nhất trong cả LR và RF. Các ước lượng là LR +0.031227 [+0.025375, +0.037362] và RF +0.026010 [+0.021331, +0.031229]. Có 6/10 khoảng nằm hoàn toàn trên 0. Các khoảng chứa 0 gồm LR F3, RF F3, RF F4, RF F5. Với các trường hợp đó, dữ liệu hiện có chưa phân giải được chiều hay độ lớn chính xác. Khi bỏ F1, F2 vẫn có thống kê theo skill. Mỗi ΔAUC đo đóng góp có điều kiện theo nhóm, chưa xác định tác dụng của từng trường riêng lẻ.

## Bộ dữ liệu tối giản

| Split | Model | EXP | ROC-AUC | Accuracy | Log Loss | Brier |
| --- | --- | --- | --- | --- | --- | --- |
| validation | LR | EXP02 | 0.741385 | 0.721853 | 0.561561 | 0.189172 |
| validation | LR | EXP04 | 0.744521 | 0.723450 | 0.556212 | 0.186985 |
| validation | LR | EXP05 | 0.746364 | 0.725313 | 0.553818 | 0.186002 |
| validation | RF | EXP02 | 0.747075 | 0.723483 | 0.554990 | 0.186637 |
| validation | RF | EXP04 | 0.749625 | 0.729106 | 0.550205 | 0.184732 |
| validation | RF | EXP05 | 0.749168 | 0.728108 | 0.549727 | 0.184577 |
| test | LR | EXP02 | 0.735637 | 0.734668 | 0.543886 | 0.181762 |
| test | LR | EXP04 | 0.738528 | 0.736695 | 0.539511 | 0.179965 |
| test | LR | EXP05 | 0.739954 | 0.738691 | 0.537222 | 0.179012 |
| test | RF | EXP02 | 0.742815 | 0.739797 | 0.536980 | 0.178937 |
| test | RF | EXP04 | 0.743611 | 0.742253 | 0.533324 | 0.177510 |
| test | RF | EXP05 | 0.744301 | 0.743236 | 0.532256 | 0.177113 |

| Model | EXP | Cột lưu | Cột sau one-hot | Nguồn ASSISTments | Hợp đồng daotao | Fit Phase 2 (giây) |
| --- | --- | --- | --- | --- | --- | --- |
| LR | EXP02 | 11 | 111 | 4 | 12 | 1.85 |
| LR | EXP04 | 21 | 121 | 6 | 14 | 2.23 |
| LR | EXP05 | 25 | 125 | 7 | 15 | 2.36 |
| RF | EXP02 | 11 | 111 | 4 | 12 | 25.35 |
| RF | EXP04 | 21 | 121 | 6 | 14 | 27.07 |
| RF | EXP05 | 25 | 125 | 7 | 15 | 36.83 |

Bốn trường nguồn ASSISTments cho EXP02 là user_id, order_id, skill_id và correct. EXP04 thêm attempt_count và hint_count. EXP05 thêm ms_first_response. Cờ missing, thống kê prefix và one-hot được tính từ các trường nguồn. Số daotao là số trường trong hợp đồng giao nhận mẫu, gồm cả khóa và mốc thời gian phục vụ join/kiểm chứng. Các trường điều kiện, metadata ingest và field tổng hợp nằm ngoài con số này. Runtime đo fit estimator một lần ở Phase 2.

| Model | So sánh validation | ΔAUC [CI 95%] | Mẫu hợp lệ |
| --- | --- | --- | --- |
| LR | EXP04 − EXP02 | +0.003136 [+0.001676, +0.004632] | 1000 |
| LR | EXP05 − EXP02 | +0.004979 [+0.003197, +0.006775] | 1000 |
| LR | EXP05 − EXP04 | +0.001843 [+0.000595, +0.003085] | 1000 |
| RF | EXP04 − EXP02 | +0.002550 [+0.000781, +0.004271] | 1000 |
| RF | EXP05 − EXP02 | +0.002093 [+0.000074, +0.004020] | 1000 |
| RF | EXP05 − EXP04 | -0.000457 [-0.001513, +0.000531] | 1000 |

So với EXP02, RF EXP04 thay đổi validation AUC +0.002550 [+0.000781, +0.004271]. LR EXP05 thay đổi +0.004979 [+0.003197, +0.006775]. EXP02 phù hợp để ưu tiên thu dữ liệu nền trong pilot. Mức chênh lệch khả dĩ và yêu cầu calibration vẫn cần kiểm tra trên dữ liệu độc lập. Những điểm test trong bảng chỉ mô tả tập test lịch sử. Phase 3 giữ lựa chọn đã khóa của Phase 2.

## Calibration

| Split | Model | EXP | AUC | ECE 10 bin | Brier | Mean p | Tỷ lệ đúng |
| --- | --- | --- | --- | --- | --- | --- | --- |
| validation | LR | EXP05 | 0.746364 | 0.012587 | 0.186002 | 0.645366 | 0.643332 |
| validation | RF | EXP04 | 0.749625 | 0.015499 | 0.184732 | 0.647669 | 0.643332 |
| validation | LR | EXP02 | 0.741385 | 0.013304 | 0.189172 | 0.647536 | 0.643332 |
| validation | RF | EXP02 | 0.747075 | 0.015829 | 0.186637 | 0.650349 | 0.643332 |
| test | LR | EXP05 | 0.739954 | 0.013401 | 0.179012 | 0.671113 | 0.680343 |
| test | RF | EXP04 | 0.743611 | 0.016617 | 0.177510 | 0.672167 | 0.680343 |
| test | LR | EXP02 | 0.735637 | 0.016949 | 0.181762 | 0.671768 | 0.680343 |
| test | RF | EXP02 | 0.742815 | 0.017664 | 0.178937 | 0.673593 | 0.680343 |

ECE là tổng n_b/N nhân chênh lệch tuyệt đối giữa xác suất trung bình và tỷ lệ đúng trong bin b. Dùng 10 bin đều trên [0,1], cạnh phải mở và bin cuối gồm cả 1. Bin rỗng có trọng số 0. Brier là trung bình bình phương sai số xác suất. Mean p và tỷ lệ đúng chỉ cho biết sai lệch trung bình. AUC phản ánh khả năng xếp hạng, còn reliability diagram và ECE mô tả mức khớp giữa xác suất và tỷ lệ đúng. ECE thay đổi theo cách chia bin và bin ít mẫu dễ dao động. Số mẫu từng bin nằm trong [CALIBRATION_BINS.csv](CALIBRATION_BINS.csv). Phần này dùng xác suất đã lưu.

Trên validation, RF EXP04 có AUC cao hơn và Brier thấp hơn LR EXP05, trong khi LR EXP05 có ECE thấp hơn. Trên test lịch sử, ECE của cả hai EXP02 cao hơn mô hình đầy đủ hơn cùng họ. Mean p cao hơn tỷ lệ đúng trên validation ở cả bốn cấu hình, còn trên test lịch sử mean p thấp hơn tỷ lệ đúng. Riêng RF EXP04, hai sai lệch lần lượt là +0,004337 và −0,008175. Kết quả cho thấy cần kiểm tra calibration theo cohort song song với khả năng xếp hạng.

## Mẫu số learner

| Split | Có lịch sử | Có target | Chỉ context | Interaction | Target |
| --- | --- | --- | --- | --- | --- |
| train | 2802 | 2693 | 109 | 150605 | 147803 |
| validation | 600 | 580 | 20 | 30656 | 30056 |
| test | 601 | 572 | 29 | 33164 | 32563 |

Theo artifact gốc, các learner chỉ có context có đúng một event hợp lệ. Event đầu dùng làm lịch sử ban đầu. Target next-step cần event thứ hai. Learner có lịch sử là mẫu số báo cáo cohort, còn learner có target là mẫu số bootstrap và đo hiệu năng theo prediction.

## Thu thập daotao.ai

Bắt đầu với khóa learner giả danh, course/input/question/version, khóa attempt nghiệp vụ, mốc dự đoán và nộp, kết quả grader theo lượt và mapping skill được duyệt. Sau đó kiểm tra độ phủ, khóa nối, timezone và thứ tự phản hồi. Ưu tiên hint_count và attempt_count cho thử nghiệm mở rộng khi đo được đúng cấp. First-response duration để nghiên cứu tiếp vì hiệu ứng khác giữa LR và RF. [Bảng đề xuất từng trường](FINAL_DATASET_RECOMMENDATION.csv) và [kế hoạch thu thập](DATA_COLLECTION_PLAN.md).

Xem [kết quả validator](VALIDATION_REPORT.md) để xác nhận trạng thái chạy. Phase 3 đánh giá lại các prediction có sẵn, với cohort, model và selection manifest đã khóa.

# Kế hoạch thu thập dữ liệu daotao.ai

## Điểm xuất phát

Hai CSV hiện tại có 131 lượt gửi quan sát từ hai tài khoản. Grades chứa điểm snapshot theo thành phần và khóa học. Kiểm kê xác nhận 0 lượt nộp nối được kết quả chấm và 0 liên kết câu hỏi–skill có xác minh. Hiện có 0 tương tác đủ nhãn để huấn luyện và đánh giá next-step prediction. [Kiểm kê dataset](../../dataset_design/DATASET_READINESS.md)

Dùng EXP02 để chốt yêu cầu dữ liệu tối thiểu cho pilot. RF EXP04 tiếp tục là lựa chọn đã khóa trên ASSISTments. Ablation giúp đặt thứ tự thu thập. Việc dùng mô hình trên daotao.ai cần kiểm chứng khi có đủ dữ liệu nguồn.

## Hợp đồng đề xuất và người phối hợp

| Hạng mục | Trường giao nhận | Nguồn cần xác minh | Điều kiện chấp nhận mẫu |
|---|---|---|---|
| Submission và cutoff | learner_id, course_id, input_id, attempt_id, timestamp, prediction_at | Course staff hoặc quản trị xác nhận event submit, mốc hiển thị câu hoặc request dự đoán | Learner pseudonym ổn định giữa các file. Attempt key đúng cấp nghiệp vụ. Timestamp có timezone và ý nghĩa mốc đã duyệt. Cutoff nằm trước lúc trả lời. |
| Catalog | question_id, content_version, skill_id, với course_id và input_id để nối | Catalog hoặc nội dung khóa học do người quản lý cung cấp. Giảng viên duyệt question–skill. | ID ổn định theo phiên bản. Mapping đúng cấp input, question hoặc block, kể cả câu nhiều phần. Báo coverage và các trường hợp mơ hồ. |
| Grader | correct, graded_at, grading_status, cùng khóa attempt/question/learner đã có | Nguồn kết quả chấm từng lượt | Đối chiếu mẫu đúng, sai, pending, retry và regrade theo chính sách nguồn. Giữ null khi thiếu nhãn. Xác nhận thời điểm phản hồi thực sự khả dụng. |

Mười hai trường tên riêng trên được đếm một lần trong hợp đồng pilot. Các khóa lặp ở nhiều bảng dùng để nối. Pipeline tạo interaction_order, source namespace, cờ parse và feature prefix. Nếu mốc thời gian trùng, cần server_sequence hoặc khóa thứ tự tương đương. Khi thời điểm chấm khác mốc khả dụng, cần feedback_available_at. Nếu nguồn chỉ có điểm, bổ sung score, max_score và rubric_version đúng cấp trước khi giảng viên chốt quy tắc nhãn. Khi chấm lại, cần grade_version và hiệu lực theo thời gian.

Nhờ course staff kiểm tra Submission History bằng quyền đã có và cung cấp mẫu đã giả danh. Nếu thiếu khóa hoặc kết quả chấm, nhờ quản trị xác minh khả năng export log, grader và catalog. Đây là các nguồn đề xuất cần kiểm chứng trên daotao.ai. [Kế hoạch khảo sát nguồn](../../data_integration/supervisor_gap_report/DATA_COLLECTION_PLAN.md)

## Trình tự thu thập và nghiệm thu

1. **Chốt đơn vị phân tích và quyền sử dụng.** Thống nhất một record là một lần gửi có kết quả chấm ở cấp question hoặc input cụ thể. Xin phạm vi export, chính sách chấm lại, timezone và mẫu thật nhỏ đã giả danh. Ghi rõ mốc prediction trước khi trả lời.
2. **Nối và kiểm chứng mẫu.** So checksum, tỷ lệ parse và tính duy nhất của khóa. Kiểm tra trường hợp nhiều input trong block, nhiều attempt, partial credit, pending và regrade. Nối bằng khóa nghiệp vụ đúng cấp. Điểm snapshot, token choice_N và ID dòng CSV dùng cho mô tả hoặc truy vết.
3. **Chốt mapping kỹ năng.** Duyệt bảng input–question–skill theo content_version và quy tắc câu nhiều skill. Lưu người duyệt và ngày hiệu lực. Duy trì namespace skill riêng daotao.ai. Đo tỷ lệ nối grade và mapping theo từng scope.
4. **Kiểm tra lịch sử tại thời điểm dự đoán.** Sort theo thứ tự xác minh. Tại cutoff trước trả lời, chỉ dùng hành vi và phản hồi đã khả dụng. Theo dõi riêng dòng thiếu nhãn, thiếu mapping, pending và learner chỉ có context. Đối chiếu prefix tính theo batch và từng bước. Chia cohort theo learner khi đủ learner độc lập và có nhãn ở các tập dự kiến.
5. **Thu thêm hành vi đúng cấp.** Chốt định nghĩa attempt_count, hint_count và quy tắc reset. Response_time_ms lấy từ thời lượng first response đo trực tiếp. Khoảng cách hai timestamp submit chỉ mô tả khoảng cách gửi. Kiểm tra số 0 thật, missing và thời điểm khả dụng trước cutoff. Đánh giá lại trên daotao.ai sau khi có cohort phù hợp.

## Ưu tiên cuối cùng

- **P0** gồm khóa, nhãn, scope, skill và thời điểm. Đây là điều kiện để dựng và đánh giá EXP02 đúng nghĩa.
- **P1** gồm provenance kỹ thuật như file hash, namespace nguồn và raw record index để tái lập và đo độ phủ.
- **P2** gồm attempt_count và hint_count lịch sử. Có thể thu hint trước nếu nguồn sẵn có. So lại từng nhóm với bộ nền khi đủ dữ liệu.
- **P3** gồm thời lượng first response và metadata phân tích. Đặt chi phí telemetry cạnh khoảng bất định và sự khác chiều giữa LR/RF.
- **EXCLUDE** gồm tên đầy đủ, email, IP và ID grades raw chưa xác minh. Các bảng theo learner dùng trong phạm vi nội bộ được cấp quyền.

Theo dõi số lượt xuất, số lượt parse, tỷ lệ khớp grade, số câu có skill được duyệt và learner có target. Kiểm tra drift nhãn, skill và calibration trên learner độc lập trước quyết định triển khai. [Đề xuất theo từng trường](FINAL_DATASET_RECOMMENDATION.csv)

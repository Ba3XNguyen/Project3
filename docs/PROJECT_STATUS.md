# Trạng thái dự án

- Hai tập ASSISTments Skill Builder và Non-Skill Builder đã được xử lý và đánh giá riêng. Kết quả từ baseline đến MLP, cùng DKVMN, SAKT và AKT trên Skill Builder, nằm trong [bảng tổng hợp Phase 5](ket_qua/KET_QUA_PHASE5.md).
- Feature F1–F5 và các thí nghiệm EXP01–EXP05 nằm trong [feature_experiments](../feature_experiments/README.md). Source nghiên cứu mới được đưa vào repo. Chưa xác nhận khả năng tái lập Phase 5 từ bản clone sạch vì runner cần các artifact lịch sử riêng.
- Dữ liệu daotao.ai đã được kiểm kê và thiết kế schema. Export hiện có thiếu nhãn đúng/sai theo lần nộp và ánh xạ câu hỏi–skill đã xác minh. Chưa train mô hình trên nguồn này.
- Dashboard DKT đọc artifact đã tạo. Bản clone cần khôi phục artifact riêng để hiển thị kết quả benchmark.

Công việc tiếp theo gồm xác minh dữ liệu chấm và mapping skill của daotao.ai, bổ sung learner, kiểm tra môi trường trên máy thành viên khác và cải thiện khả năng tái lập các thực nghiệm mới.

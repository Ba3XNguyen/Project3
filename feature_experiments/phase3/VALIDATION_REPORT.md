# Kiểm chứng Phase 3

**COMPLETE — validator PASS.**

- Đối chiếu cohort từ histories, split manifest và target eligibility gốc. Kiểm tra số learner lịch sử, learner có target và learner chỉ có context.
- So checksum, provenance, ID, nhãn và metric của 39 file prediction.
- Tạo lại cùng learner draws và CI của 16 phép so. So weighted AUC với scikit-learn trên mẫu ghép cặp và so điểm AUC ablation với Phase 2.
- Kiểm tra sáu cấu hình model–EXP trên từng split, số feature, thời gian fit và số trường nguồn.
- Tính lại calibration bằng mask bin độc lập cho cả 80 ô. Kiểm tra số mẫu, ECE, Brier và hai giá trị trung bình.
- Kiểm tra 47 cột raw và 110 dòng đề xuất. Xác nhận đủ bốn hình PNG.
- SHA-256 của 195 file nguồn, Phase 1, Phase 2 và benchmark đã khóa trùng lúc bắt đầu và kết thúc. Selection manifest tiếp tục chọn RF EXP04.

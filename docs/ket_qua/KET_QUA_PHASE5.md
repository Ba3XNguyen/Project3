# Benchmark cuối EduBrain LMS

## Skill Builder

| Mô hình | Cấu hình | Val AUC | Test AUC | Accuracy | Log Loss | Brier | AP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Skill-frequency | Phase 2B run3 | 0.630557 | 0.621382 | 0.688389 | 0.604302 | 0.208043 | 0.770836 |
| BKT corrected | Phase 2C | 0.725138 | 0.723331 | 0.726530 | 0.552692 | 0.185613 | 0.833101 |
| DKT-LSTM | Phase 2C seed 42 | 0.745312 | 0.736992 | 0.736879 | 0.542593 | 0.180871 | 0.838504 |
| Logistic Regression | EXP05 | 0.746364 | 0.739954 | 0.738691 | 0.537222 | 0.179012 | 0.839539 |
| Random Forest | EXP04 | 0.749625 | 0.743611 | 0.742253 | 0.533324 | 0.177510 | 0.844510 |
| XGBoost | EXP05 | 0.755953 | 0.752577 | 0.745724 | 0.524898 | 0.174507 | 0.850601 |
| MLP | EXP05 | 0.762138 | 0.759150 | 0.745908 | 0.521576 | 0.173243 | 0.854615 |
| DKVMN | skill-only | 0.739268 | 0.735492 | 0.736142 | 0.541709 | 0.180914 | 0.836660 |
| SAKT | skill-only | 0.728963 | 0.726482 | 0.725977 | 0.550658 | 0.184875 | 0.833669 |
| AKT | skill-only | 0.740779 | 0.738944 | 0.733931 | 0.542238 | 0.181095 | 0.840219 |

## Non-Skill Builder

| Mô hình | Cấu hình | Val AUC | Test AUC | Accuracy | Log Loss | Brier | AP |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Skill-frequency | baseline | 0.643630 | 0.638549 | 0.657262 | 0.620658 | 0.215698 | 0.754779 |
| BKT | bkt | 0.721853 | 0.711812 | 0.686833 | 0.583006 | 0.199674 | 0.813220 |
| DKT-LSTM | dkt_seed43 | 0.770524 | 0.759875 | 0.716921 | 0.550587 | 0.185828 | 0.847161 |
| Logistic Regression | EXP05 | 0.761980 | 0.745995 | 0.713004 | 0.559154 | 0.189181 | 0.834023 |
| Random Forest | EXP05 | 0.767468 | 0.750024 | 0.714876 | 0.556642 | 0.188154 | 0.838350 |
| XGBoost | EXP05 | 0.772855 | 0.756229 | 0.720321 | 0.548955 | 0.185339 | 0.843219 |
| MLP | EXP05 | 0.779110 | 0.764931 | 0.726003 | 0.541959 | 0.182505 | 0.849160 |

Hai cohort có 2,950 learner ID chung. Non-Skill Builder huấn luyện lại estimator trên split, mapping và dữ liệu riêng. Đây là kiểm chứng phương pháp trong cùng nguồn ASSISTments. Test của cả hai cohort có lịch sử sử dụng.

## Độ ổn định qua seed

| Mô hình | Cấu hình | Split | N | Mean AUC | SD mẫu | Min | Max |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MLP | EXP02 | validation | 3 | 0.755457 | 0.000605 | 0.754957 | 0.756130 |
| MLP | EXP05 | validation | 3 | 0.761915 | 0.000730 | 0.761100 | 0.762508 |
| MLP | EXP05 | test | 3 | 0.758580 | 0.000691 | 0.757812 | 0.759150 |
| XGBoost | EXP05 | validation | 3 | 0.756060 | 0.000201 | 0.755934 | 0.756292 |
| XGBoost | EXP05 | test | 3 | 0.752263 | 0.000278 | 0.752048 | 0.752577 |

Các seed dùng cùng learner và target. SD qua seed đo biến thiên của quá trình fit. Paired learner bootstrap đo độ bất định khi lấy lại mẫu learner với mô hình đã fit.

## Paired learner bootstrap

| So sánh | Split | ΔAUC | CI 95% | Lượt hợp lệ |
| --- | --- | --- | --- | --- |
| MLP EXP05 − RF EXP04 | test | 0.015539 | [0.012138, 0.018953] | 1000 |
| MLP EXP05 − XGBoost EXP05 | test | 0.006573 | [0.004021, 0.009202] | 1000 |
| MLP EXP05 − DKT-LSTM | test | 0.022158 | [0.016694, 0.027384] | 1000 |
| XGBoost EXP05 − RF EXP04 | test | 0.008965 | [0.007007, 0.010970] | 1000 |
| MLP EXP05 − MLP EXP02 | validation | 0.006008 | [0.004303, 0.007713] | 1000 |

CI percentile 2,5–97,5% theo 1.000 lượt lấy mẫu learner có hoàn lại. Các mô hình trong cùng split dùng chung lượt rút learner. Chênh lệch test là phân tích hậu nghiệm. CI chứa 0 cho biết dấu của chênh lệch chưa rõ trong phân tích này. Kết quả chỉ đánh giá dự đoán.

## Calibration

| Mô hình | Split | Brier | ECE | Log Loss | P đúng TB | Tỷ lệ đúng |
| --- | --- | --- | --- | --- | --- | --- |
| MLP EXP02 | validation | 0.183448 | 0.011404 | 0.546668 | 0.654737 | 0.643332 |
| MLP EXP05 | validation | 0.180312 | 0.005521 | 0.538784 | 0.642879 | 0.643332 |
| XGBoost EXP05 | validation | 0.182060 | 0.006246 | 0.542940 | 0.646422 | 0.643332 |
| RF EXP04 | validation | 0.184732 | 0.015499 | 0.550205 | 0.647669 | 0.643332 |
| LR EXP05 | validation | 0.186002 | 0.012587 | 0.553818 | 0.645366 | 0.643332 |
| MLP EXP05 | test | 0.173243 | 0.011175 | 0.521576 | 0.670011 | 0.680343 |
| XGBoost EXP05 | test | 0.174507 | 0.010835 | 0.524898 | 0.672611 | 0.680343 |
| RF EXP04 | test | 0.177510 | 0.016617 | 0.533324 | 0.672167 | 0.680343 |
| LR EXP05 | test | 0.179012 | 0.013401 | 0.537222 | 0.671113 | 0.680343 |

ECE là trung bình có trọng số số mẫu của độ lệch tuyệt đối giữa xác suất trung bình và tỷ lệ đúng trong 10 bin đều trên [0,1]. Bin có biên trái đóng, biên phải mở; bin cuối gồm 1. AUC đánh giá khả năng xếp thứ tự. ECE và Brier mô tả chất lượng xác suất theo các cách khác nhau.

## Hiệu quả của bộ feature tối giản

| Cohort | Model | Val AUC EXP02 | Val AUC EXP05 | ΔAUC | Fit EXP02 (s) | Fit EXP05 (s) |
| --- | --- | --- | --- | --- | --- | --- |
| skill_builder | Logistic Regression | 0.741385 | 0.746364 | 0.004979 | 1.85 | 2.36 |
| skill_builder | Random Forest | 0.747075 | 0.749168 | 0.002093 | 25.35 | 36.83 |
| skill_builder | XGBoost | 0.751132 | 0.755953 | 0.004821 | 20.40 | 19.69 |
| skill_builder | MLP | 0.756130 | 0.762138 | 0.006008 | 11.76 | 7.30 |
| non_skill_builder | Logistic Regression | 0.759632 | 0.761980 | 0.002347 | 2.43 | 3.93 |
| non_skill_builder | Random Forest | 0.767416 | 0.767468 | 0.000052 | 54.74 | 59.32 |
| non_skill_builder | XGBoost | 0.770278 | 0.772855 | 0.002577 | 49.27 | 55.34 |
| non_skill_builder | MLP | 0.776712 | 0.779110 | 0.002398 | 27.10 | 19.42 |

EXP02 có 111 cột ở Skill Builder và 179 ở Non-Skill Builder. Cần skill của target và lịch sử correct theo learner. EXP05 lần lượt có 125 và 193 cột. Cần thêm số lần thử, số hint và thời gian phản hồi trước target.

## Chi phí và triển khai pilot

Tổng fit time các lượt mới đã kiểm chứng là 348.6 giây trên CPU hai luồng. Bảng run ghi thời gian và kích thước checkpoint. Thời gian XGBoost gồm chấm validation nội bộ; thời gian MLP cộng các minibatch cập nhật, tách phần chấm validation.
Daotao.ai hiện có 0 tương tác có nhãn và skill đã xác minh đủ cho next-step prediction. Ưu tiên thu kết quả chấm theo lượt nộp, định danh câu hỏi ổn định, ánh xạ skill và thứ tự tương tác. Sau khi đủ learner, EXP02 là cấu hình có chi phí thu thập thấp để đối chiếu LR/MLP với DKT skill-only. Hiệu quả cá nhân hóa cần được đo bằng đánh giá can thiệp riêng.

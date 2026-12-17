"""Predictor contract shared by the builder and future LR/RF consumers."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Feature:
    name: str
    group: str
    dtype: str
    unit: str
    assist: str
    definition: str
    missing: str
    daotao_needed: str


HISTORY = "Chuỗi tương tác đã xác minh và thứ tự phản hồi"
LABEL = HISTORY + " + correct theo lần nộp"
SKILL = "Crosswalk input → question và mapping question → skill được duyệt"
ATTEMPT = HISTORY + " + attempt_count đúng cấp theo hệ thống"
HINT = HISTORY + " + hint_count đã dùng theo lượt"
DURATION = HISTORY + " + thời lượng first response đo trực tiếp, đơn vị ms"

BASE_FEATURES = [
    Feature("target_skill_idx", "F1", "category", "train index", "skill_id; skill_mapping.json",
            "Tra skill của câu target bằng mapping lịch sử fit trên train. Unknown skill theo OOV gate lịch sử.",
            "Cấm null trên common target", SKILL),
    Feature("prior_interaction_count", "F2", "int", "event", "common history; order_id",
            "Đếm tất cả event train-known trước target trong cùng learner", "0 khi prefix rỗng", HISTORY),
    Feature("prior_correct_rate", "F2", "float", "ratio", "correct; order_id",
            "Tổng correct / số event trước target trong learner", "Null khi prefix rỗng", LABEL),
    Feature("prior_skill_attempts", "F2", "int", "event", "skill_id; order_id",
            "Số event trước target có cùng skill. Một event nguồn tính một lần.",
            "0 khi chưa gặp skill", HISTORY + " + " + SKILL),
    Feature("prior_skill_correct_rate", "F2", "float", "ratio", "skill_id; correct; order_id",
            "Tổng correct / số event trước target của skill target",
            "Null khi learner chưa gặp skill", LABEL + " + " + SKILL),
    Feature("recent_correct_rate", "F2", "float", "ratio", "correct; order_id",
            "Trung bình correct của tối đa 5 event gần nhất trước target", "Null khi prefix rỗng", LABEL),
    Feature("previous_correct", "F2", "int", "binary", "correct; order_id",
            "Nhãn của event ngay trước target", "Null khi prefix rỗng", LABEL),
    Feature("previous_attempt_count", "F3", "int", "attempt", "attempt_count",
            "Giá trị nguồn hợp lệ của event ngay trước target", "Null nếu event trước thiếu/sai", ATTEMPT),
    Feature("prior_mean_attempt_count", "F3", "float", "attempt", "attempt_count",
            "Trung bình attempt_count không thiếu của prefix", "Null nếu prefix không có số hợp lệ", ATTEMPT),
    Feature("previous_hint_count", "F4", "int", "hint", "hint_count",
            "Số hint đã dùng ở event ngay trước target", "Null nếu event trước thiếu/sai", HINT),
    Feature("prior_mean_hint_count", "F4", "float", "hint", "hint_count",
            "Trung bình số hint đã dùng trên các event prefix có hint_count hợp lệ",
            "Null nếu prefix không có số hợp lệ", HINT),
    Feature("prior_hint_usage_rate", "F4", "float", "ratio", "hint_count",
            "Tỷ lệ event prefix có hint_count > 0 trên các event có hint_count hợp lệ",
            "Null nếu mẫu số bằng 0", HINT),
    Feature("previous_response_time_ms", "F5", "float", "ms", "ms_first_response",
            "Thời lượng first response hợp lệ của event ngay trước target",
            "Null với thiếu, âm hoặc không hữu hạn", DURATION),
    Feature("prior_mean_response_time_ms", "F5", "float", "ms", "ms_first_response",
            "Trung bình số ms không âm hữu hạn của prefix", "Null nếu prefix không có số hợp lệ", DURATION),
]

NULLABLE = {f.name for f in BASE_FEATURES} - {
    "target_skill_idx", "prior_interaction_count", "prior_skill_attempts"
}
FEATURES = [
    item
    for feature in BASE_FEATURES
    for item in (
        [feature, Feature(
            feature.name + "_missing", feature.group, "int", "binary", feature.assist,
            "1 khi " + feature.name + " là null trước imputation, ngược lại 0.",
            "Luôn xác định", feature.daotao_needed,
        )] if feature.name in NULLABLE else [feature]
    )
]
GROUPS = {g: [f.name for f in FEATURES if f.group == g] for g in ("F1", "F2", "F3", "F4", "F5")}
PREDICTORS = [f.name for f in FEATURES]
METADATA = ["event_id", "user_id", "order_id"]
COLUMNS = METADATA + ["correct"] + PREDICTORS
BEHAVIOR = ("attempt_count", "hint_count", "ms_first_response")

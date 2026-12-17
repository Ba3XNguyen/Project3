"""Field-level data collection recommendations anchored to project contracts."""
from analyze_phase3 import CORE_DAOTAO, DESIGN, FEATURES, RESULTS, read_csv, read_json, require

# Status, priority, purpose, validation gate. Existing schema supplies semantics and provenance.
POLICY = {
    "source": ("TRANSFORM", "P1", "trace", "Gắn namespace nguồn và snapshot trong manifest."),
    "learner_id": ("TRANSFORM", "P0", "foundation", "Pseudonym ổn định giữa event, grader và split. Kiểm tra uniqueness ánh xạ và tách khóa bí mật."),
    "input_id": ("TRANSFORM", "P0", "foundation", "Parse payload có schema, giữ ID DOM gốc trong phạm vi content version. Kiểm tra mẫu thật với catalog."),
    "question_id": ("ADD", "P0", "foundation", "Kiểm tra input → block/question đúng course và content_version, cả câu nhiều input."),
    "attempt_id": ("ADD", "P0", "foundation", "Khóa từ hệ thống hoặc khóa tương đương do nguồn xác nhận. Kiểm tra uniqueness đúng grain, retry, reset và regrade."),
    "timestamp": ("TRANSFORM", "P0", "foundation", "Giữ giờ raw nội bộ, xác nhận mốc submitted_at và múi giờ trước chuẩn hóa UTC. Kiểm tra ties."),
    "interaction_order": ("TRANSFORM", "P0", "foundation", "Tạo thứ tự từ thời điểm nộp và thông tin server nếu trùng giờ. Kiểm tra mỗi learner và availability."),
    "selected_answer": ("KEEP", "P3", "trace", "Chỉ giữ token an toàn và kiểm chứng đúng input/version. Token choice dùng để đối chiếu lượt nộp."),
    "skill_id": ("ADD", "P0", "foundation", "Catalog skill được giảng viên duyệt. Crosswalk có phiên bản và quy tắc câu nhiều skill."),
    "correct": ("ADD", "P0", "foundation", "Nhãn nhị phân của grader tại đúng attempt và đơn vị chấm. Chốt partial credit, pending, regrade và thời điểm hiển thị."),
    "course_id": ("TRANSFORM", "P0", "foundation", "Đối chiếu course key với export có thẩm quyền. Scope phải nhất quán giữa log, grader và catalog."),
    "assignment_id": ("ADD", "P3", "trace", "Chỉ nhận ID bài/assessment từ catalog. Xác minh cấp ID và quan hệ với question."),
    "attempt_count": ("ADD", "P2", "behavior", "Định nghĩa count nghiệp vụ và reset. Dùng lịch sử có sẵn, giữ số 0 hợp lệ và null riêng."),
    "hint_count": ("ADD", "P2", "behavior", "Đếm hint thực sự dùng đúng lượt từ telemetry hoặc bộ đếm nghiệp vụ."),
    "response_time_ms": ("ADD", "P3", "behavior", "Đo first-response duration trực tiếp, thống nhất mốc mở câu và gửi đầu. Loại duration âm thành missing."),
    "hint_total": ("ADD", "P3", "analytics", "Metadata số hint có thể dùng, kiểm tra version và không trộn với số đã dùng."),
    "answer_type": ("ADD", "P3", "analytics", "Lấy từ question catalog, chuẩn hóa enum và kiểm tra đúng version."),
    "score": ("ADD", "P0 nếu chỉ có điểm", "label_evidence", "Điểm đạt đúng cấp attempt/input. Đối chiếu rubric và grader, giữ riêng snapshot."),
    "max_score": ("ADD", "P0 nếu chỉ có điểm", "label_evidence", "Điểm tối đa cùng cấp với score. Kiểm tra max>0 và rubric. Max tổng của report nằm riêng."),
    "normalized_score": ("TRANSFORM", "P3", "label_evidence", "Chia score cho max_score cùng cấp đã xác minh, kiểm tra miền [0,1]. Chỉ tạo khi có căn cứ."),
    "prior_skill_attempts": ("TRANSFORM", "P0", "derived_model", "Đếm prefix theo learner/skill. Chỉ cập nhật khi phản hồi hợp lệ đến trước prediction_at."),
    "prior_skill_accuracy": ("TRANSFORM", "P0", "derived_model", "Tính prior_skill_correct_rate từ đúng lịch sử đã biết. Cold start giữ null và missing flag."),
    "prior_accuracy": ("TRANSFORM", "P0", "derived_model", "Tính prior_correct_rate từ nhãn trước target đã khả dụng. So batch prefix với tính online."),
    "internal_event_id": ("KEEP", "P1", "trace", "Dùng source hash và CSV record để truy vết kỹ thuật. Kiểm tra uniqueness trong lần ingest."),
    "source_record": ("KEEP", "P1", "trace", "Giữ record number CSV đúng parser và schema."),
    "event_type": ("TRANSFORM", "P0", "trace", "Phân loại submission, enrollment và sự kiện quản trị từ payload. Kiểm tra tỷ lệ parse."),
    "timestamp_timezone_status": ("TRANSFORM", "P0", "trace", "Lưu trạng thái xác minh timezone. Giữ unknown cho export chưa xác nhận."),
    "timestamp_valid": ("KEEP", "P1", "trace", "Báo parse và lỗi miền thời gian riêng với trạng thái timezone."),
    "input_parse_status": ("KEEP", "P1", "trace", "Theo dõi parsed/unparsed theo version của adapter."),
    "content_version": ("ADD", "P0", "foundation", "Lấy version từ catalog được duyệt. Kiểm tra cùng nội dung khi nối grader và skill."),
    "grading_status": ("ADD", "P0", "foundation", "Phân biệt pending, graded, error và regraded theo schema nguồn."),
    "graded_at": ("ADD", "P0", "foundation", "Xác minh thời điểm nhãn khả dụng cho pipeline. Bổ sung feedback_available_at nếu giờ chấm khác giờ khả dụng."),
    "grade_version": ("ADD", "P0 nếu có chấm lại", "trace", "Lấy phiên bản chấm và hiệu lực đến trước cutoff. Một regrade vẫn thuộc attempt gốc."),
    "observed_prior_input_submissions": ("KEEP", "P3", "analytics", "Chỉ thống kê số lượt gửi đã quan sát. Theo dõi độ phủ export và phần log chưa quan sát."),
}

EXTRAS = {
    "prediction_at": ("Mốc dự đoán trước khi trả lời", "Chưa có. Log hiện quan sát lúc gửi.",
                      "Ghi thời điểm hiển thị câu hoặc request inference trước trả lời.", "Dùng làm cutoff lịch sử causal.",
                      "P0", "foundation", "So thứ tự với submit và thời điểm nhãn/hành vi khả dụng."),
    "server_sequence": ("Thứ tự đáng tin cậy khi timestamp trùng", "Chưa xác minh thứ tự server.",
                        "Xin khóa tuần tự của nguồn khi thời gian không đủ phân giải.", "Phân giải thứ tự trong learner.",
                        "P0 nếu có ties", "trace", "Kiểm tra monotonicity và phạm vi reset."),
    "feedback_available_at": ("Mốc phản hồi thực sự sẵn có", "Chưa có event grader.",
                              "Dùng graded_at nếu xác minh trùng mốc khả dụng, hoặc thu timestamp riêng.", "Causal cutoff khi chấm trễ.",
                              "P0 nếu khác graded_at", "trace", "Reconstruct as-of với mẫu chấm trễ và chấm lại."),
    "rubric_version": ("Phiên bản rubric/quy tắc phân loại", "Grades snapshot chưa đủ.",
                       "Xin cấu hình grader đúng course và input/version.", "Kiểm chứng nhãn và điểm phân số.",
                       "P0 nếu chỉ có điểm", "label_evidence", "Giảng viên xác nhận quy tắc và test bằng lượt có điểm một phần."),
    "export_scope": ("Phạm vi khóa học, cohort, thời gian và consent", "Hai CSV chỉ là snapshot hẹp.",
                     "Xin manifest export và thêm learner độc lập có chuỗi đã chấm.", "Đo coverage, tách learner và kiểm chứng chuyển miền.",
                     "P0", "trace", "Đối chiếu bộ lọc, phân bố nhãn và đủ learner theo từng split."),
}

GROUP_FOR_FIELD = {"skill_id": "F1+F2", "correct": "F2", "interaction_order": "F2",
                   "prior_skill_attempts": "F2", "prior_skill_accuracy": "F2", "prior_accuracy": "F2",
                   "attempt_count": "F3", "hint_count": "F4", "response_time_ms": "F5"}


def recommend(bootstrap_rows):
    schema = read_csv(DESIGN / "TARGET_DATASET_SCHEMA.csv", keep_default_na=False)
    raw_fields = read_csv(DESIGN / "DAOTAO_FIELD_SELECTION.csv", keep_default_na=False)
    p1 = read_csv(FEATURES / "DAOTAO_FEATURE_MAPPING.csv", keep_default_na=False)
    definitions = read_csv(FEATURES / "FEATURE_DICTIONARY.csv", keep_default_na=False).set_index("feature")
    raw_meaning = {
        "Địa chỉ IP": "Địa chỉ mạng của người dùng",
        "Email": "Địa chỉ email nhận dạng trực tiếp",
        "Tên đầy đủ": "Họ tên nhận dạng trực tiếp",
        "Tên đăng nhập": "Định danh tài khoản gốc trong export",
        "ID": "ID grades raw chưa xác minh tương ứng với Activity Log",
        "Thời gian": "Thời điểm ghi log theo giờ export",
        "Hành động": "Payload và loại hành động quan sát",
        "Trang tương tác": "URL hoặc HTML có thể chứa course ID",
        "Trạng thái": "Trạng thái ghi danh ở thời điểm snapshot",
        "Điểm tổng": "Điểm tổng hiển thị trong snapshot",
        "Điểm tối đa": "Điểm tối đa của tổng hiển thị",
        "Điểm quy đổi": "Điểm tổng đã quy đổi hiển thị trong report",
    }
    p2 = read_csv(RESULTS / "DAOTAO_COLLECTION_PRIORITIES.csv", keep_default_na=False)
    require(set(schema.field) == set(POLICY) and set(p1.group) == set(p2.group).intersection(p1.group)
            and all(field in POLICY or field in EXTRAS for field in CORE_DAOTAO),
            "Review data design coverage before issuing recommendations")
    readiness = read_json(DESIGN / "outputs/SUMMARY.json")["counts"]
    require(readiness["supervised_lr_eligible"] == readiness["verified_attempt_grade_links"]
            == readiness["verified_question_skill_links"] == 0, "Review changed dataset readiness")

    def evidence(groups):
        results = [r for r in bootstrap_rows if r["analysis"] == "ablation" and r["feature_group"] in groups]
        if not results:
            return "Chưa đo tác dụng riêng. Xét vai trò dữ liệu hoặc truy vết."
        return "Ablation theo nhóm, validation ASSISTments: " + " / ".join(
            f"{r['feature_group']} {r['model']} {r['delta_auc']:+.5f} [{r['ci95_low']:+.5f}, {r['ci95_high']:+.5f}]"
            for r in results)

    output = []
    for row in schema.to_dict("records"):
        field = row["field"]
        status, priority, category, gate = POLICY[field]
        group = GROUP_FOR_FIELD.get(field, "")
        phase1 = p1[p1.group.isin(group.split("+"))]
        availability = " / ".join(phase1.daotao_current.unique()) if group else row["daotao_origin"]
        output.append({"field": field, "layer": "canonical", "meaning": row["unit"], "current_source": availability,
                       "status": status, "acquisition_or_transform": row["transformation"],
                       "pipeline_or_model_role": row["role"], "phase2_feature_group": group,
                       "empirical_evidence": evidence(group.split("+")), "priority": priority,
                       "category": category, "verification": gate})
    for field, values in EXTRAS.items():
        meaning, origin, method, role, priority, category, gate = values
        output.append({"field": field, "layer": "collection_extension", "meaning": meaning, "current_source": origin,
                       "status": "ADD", "acquisition_or_transform": method, "pipeline_or_model_role": role,
                       "phase2_feature_group": "", "empirical_evidence": evidence([]), "priority": priority,
                       "category": category, "verification": gate})
    for row in p1.to_dict("records"):
        field, group = row["feature"], row["group"]
        if field in POLICY:
            continue
        priority = {"F1": "P0", "F2": "P0", "F3": "P2", "F4": "P2", "F5": "P3"}[group]
        gate = ("Kiểm tra null và cờ missing cùng hàng trước imputation. Fit tham số trên train."
                if field.endswith("_missing") else
                "Tái lập từ prefix và chỉ dùng phản hồi/hành vi đã khả dụng. Mã hóa skill từ train nếu áp dụng.")
        output.append({"field": field, "layer": "predictor_derived", "meaning": definitions.at[field, "definition"],
                       "current_source": row["daotao_current"], "status": "TRANSFORM",
                       "acquisition_or_transform": definitions.at[field, "definition"] + ". Điều kiện: " + row["required_daotao_data"],
                       "pipeline_or_model_role": row["model_priority"], "phase2_feature_group": group,
                       "empirical_evidence": evidence([group]), "priority": priority,
                       "category": "derived_model", "verification": gate})
    for row in raw_fields[raw_fields.record_kind.eq("ORIGINAL")].to_dict("records"):
        source, field = row["dataset"], row["field"]
        status = "DROP" if row["decision"] == "UNVERIFIED" else row["decision"]
        if status == "DROP":
            priority, category, gate = "EXCLUDE", "privacy_or_unverified_key", "Kiểm tra raw field không xuất vào dataset AI."
        elif source == "grades":
            priority, category = "P3", "snapshot_only"
            gate = "Giữ snapshot riêng, bảo toàn 0 và Chưa làm. Grade theo attempt cần khóa và nguồn chấm riêng."
        else:
            priority, category, gate = "P0", "foundation_source", "Trích trường quan sát. Kiểm tra semantics và scope trước khi gắn nhãn."
        output.append({"field": field, "layer": f"raw_{source}", "meaning": raw_meaning.get(field, "Điểm hoặc trạng thái snapshot của thành phần " + field),
                       "current_source": "Activity Log" if source == "activity" else "Visual Grades Report",
                       "status": status, "acquisition_or_transform": row["reason"],
                       "pipeline_or_model_role": row["model_or_preprocessing_role"], "phase2_feature_group": "",
                       "empirical_evidence": evidence([]), "priority": priority, "category": category, "verification": gate})
    return output

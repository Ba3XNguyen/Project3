"""Dataset contracts, not model code. Meanings use the local ASSIST dictionary/audits."""
CORE='source learner_id input_id question_id attempt_id timestamp interaction_order selected_answer skill_id correct'.split()
EXTENDED='course_id assignment_id attempt_count response_time_ms hint_count hint_total answer_type score max_score normalized_score prior_skill_attempts prior_skill_accuracy prior_accuracy'.split()
PROVENANCE='internal_event_id source_record event_type timestamp_timezone_status timestamp_valid input_parse_status content_version grading_status graded_at grade_version observed_prior_input_submissions'.split()
INTERACTION_FIELDS=CORE+EXTENDED+PROVENANCE
COMPONENTS=['Blank Common Problem','Text Input','Dropdown']+[f'Câu {i}' for i in range(1,31)]+['Code Runner']

# dtype, unit, nullable, requirement, origin, availability, conversion, model role
SPECS={
'source':('string','namespace',False,'trace','File nguồn','static','daotao_ai; ASSIST variant giữ riêng','Nhận diện domain; không mặc định skill/label tương đương'),
'learner_id':('string','pseudonym',False,'model_grouping','Tên đăng nhập','before interaction','trim exact + HMAC-SHA256 có secret; không ép số','BKT/DKT nhóm chuỗi; LR group split, không đưa ID learner làm predictor mặc định'),
'input_id':('string','observed input key',True,'linkage','Hành động','at submission','Regex toàn payload; giữ input DOM ID, không suy question','Nối catalog/grade; chưa phải skill'),
'question_id':('string','versioned question key',True,'linkage','Cần catalog input→question','static before response','Để null đến khi crosswalk được xác minh','Tùy chọn LR/question-aware KT; DKT skill-only không cần tensor question'),
'attempt_id':('string','business submission key',True,'linkage','Cần nguồn submission','at submission','Không lấy rank/source_record làm attempt ID','Nối grade đúng lượt; không bắt buộc tensor DKT'),
 'timestamp':('datetime ISO8601','export local time; UTC only after verified timezone',True,'ordering_or_time','Thời gian','event time; not necessarily available before answer','dd/mm/yyyy HH:MM:SS→ISO naive; không tự gắn +07:00/Z','Sort; absolute time không bắt buộc BKT/DKT nếu có order tin cậy'),
'interaction_order':('integer','1-based observed learner event rank',True,'model_order','Timestamp theo learner','as event is observed','Sort learner/time; ties/invalid time→null, không tự phân xử','BKT/DKT cần order; LR prefix needs causal cutoff'),
'selected_answer':('string','choice token',True,'optional','Hành động','after submit','Trích choice_N; không là answer key/correct','Không dùng giá trị target hiện tại để dự đoán trước trả lời'),
'skill_id':('string','daotao_ai skill namespace',True,'model_skill','Cần mapping chuyên môn duyệt','before response; mapping static/versioned','Null đến khi approved; không lấy input/question làm skill','BKT/DKT skill-only cần; LR skill-frequency optional formulation'),
'correct':('integer {0,1}','binary supplied graded outcome',True,'model_label','Cần grade từng attempt','after grade','Không suy từ snapshot/choice/Chưa làm; cần semantics nguồn','Label LR/BKT/DKT; past feedback chỉ khi đã available'),
'course_id':('string','course key',True,'trace','Trang tương tác URL','event time / static catalog','Chỉ trích course-v1 từ URL; không lan sang hàng trống','Scope catalog/split/domain; không phải skill'),
'assignment_id':('string','assignment key',True,'trace','Cần assignment/assessment catalog','static','Null; sequential URL chưa đủ xác minh','Liên kết; optional context feature nếu biết trước'),
'attempt_count':('integer >=0','source-defined attempts',True,'optional','Cần source attempts','usually after completed interaction','Không dùng số submission nhìn thấy làm tổng attempts','Chỉ lagged/past; target completed count sẽ leakage'),
'response_time_ms':('number >=0','milliseconds',True,'optional','Cần measured start/end/duration','after response','Không dùng gap giữa log; ASSIST ms_first_response là first-response duration','Past-only behavior; không dùng thời gian hoàn tất target'),
'hint_count':('integer >=0','observed hints per problem',True,'optional','Cần hints log/count','during/after problem','Null không phải 0; prior events only','LR/extended DKT lagged behavior; BKT chuẩn không dùng'),
'hint_total':('integer >=0','hints possible',True,'optional','Cần question metadata','static if catalog verified','Số hint có thể dùng, khác hint_count','Optional difficulty/context trước câu; chưa có daotao'),
'answer_type':('string','source problem/answer type',True,'optional','Cần catalog','before response','Không đoán từ choice hay tên Code Runner','Optional question metadata'),
'score':('number >=0','per-input/per-question earned points',True,'label_evidence','Cần grade từng attempt','after grade','Null ở interactions; snapshot nằm grades_long','Label evidence; không predictor target'),
'max_score':('number >0','same-level possible points',True,'label_evidence','Cần grade/rubric đúng cấp','static or after grading depending source','42 tổng không sao chép xuống component','Dùng xác minh grade, không giả định mỗi câu max=1'),
'normalized_score':('number [0,1]','same-level earned/possible ratio',True,'derivable_when_available','score/max_score cùng cấp','after grade','Chỉ chia khi có valid max>0, score<=max; không phải correct','Không predictor target; missing component max→null'),
'prior_skill_attempts':('integer >=0','count of earlier valid labeled skill interactions',True,'derivable_when_available','Approved skill + ordered grade history','strict prefix before prediction','Count j<t với feedback available; thiếu skill/grade→null','LR history; optional DKT extension; không là source attempt_count'),
'prior_skill_accuracy':('number [0,1]','prefix binary mean per learner/skill',True,'derivable_when_available','Past correct + skill','strict prefix before prediction','Sum(correct_j)/n; n=0→null; không lấy toàn chuỗi','LR/DKT history; never current/future label'),
'prior_accuracy':('number [0,1]','prefix binary mean per learner',True,'derivable_when_available','Past verified correct','strict prefix before prediction','Không dùng điểm tổng cuối kỳ; n=0→null','LR/DKT optional history'),
'internal_event_id':('string','technical lineage key',False,'trace','Source SHA + CSV record','ingestion','namespace + source hash + record; NOT attempt_id','Join local tables only'),
'source_record':('integer','CSV record number excluding header',False,'trace','CSV parser','ingestion','Multiline record khác physical line','Audit; không feature'),
'event_type':('enum','event category',False,'trace','Hành động','at event','answer_submission/enrollment/unenrollment/report_created/unknown','Filter actual submissions; admin events not KT answers'),
'timestamp_timezone_status':('enum','timezone verification',False,'trace','Export documentation','ingestion','unknown_export_timezone until verified','Không claim actual UTC chronology'),
'timestamp_valid':('boolean','parse-valid flag',False,'quality','Timestamp parser','ingestion','1 khi parse thành công; không bịa thời gian','Quality, not learner ability'),
'input_parse_status':('enum','strict parse status',False,'quality','Payload regex','ingestion','parsed/not_submission/unparsed_submission','Quality and coverage'),
'content_version':('string','question/catalog version',True,'linkage','Cần catalog version','static','Không lấy export filename làm version','Join approved mapping'),
'grading_status':('enum','pending/graded/error/unknown as source verified',True,'label_evidence','Cần grader','after grader status','Null khi chưa có; submission không đồng nghĩa graded','Không predictor target'),
'graded_at':('datetime ISO8601','time result became known, semantics verified',True,'causal_trace','Cần grader availability','after grade','Không lấy timestamp activity làm graded_at','Block future/delayed-label leakage'),
'grade_version':('string','grade/regrade version',True,'causal_trace','Cần grade source','after grade','Regrade không phải attempt mới','Reconstruct as-of history'),
'observed_prior_input_submissions':('integer >=0','earlier observed submissions for learner/input',True,'derived','Parsed activity','prefix before current submit','Count observed only; chưa đủ để gọi attempt_count; unknown order→null','Mô tả; dùng prediction kế tiếp khi đã có, không thay skill history'),
}

# category, meaning, equivalent daotao data, target, model roles, caution
ASSIST={
'':('không cần thiết trước mắt','Cột index CSV không tên','Không cần','DROP','Không model','Không nhầm index với learner/order'),
'order_id':('cần cho liên kết và truy vết','ID problem log có thứ tự','Timestamp log/rank quan sát, chưa attempt key','interaction_order; lineage','BKT/DKT sort; LR prefix','Order không phải timestamp hay attempt number'),
'user_id':('bắt buộc cho mô hình cơ sở','ID learner','Username→pseudonym','learner_id','BKT/DKT grouping; LR split','Không export raw ID, không cross-platform identity join'),
'problem_id':('cần cho liên kết và truy vết','ID question','input ID chưa là question','question_id','KT gắn skill; LR/question-aware optional','Không suy DOM input thành problem_id'),
'skill_id':('bắt buộc cho mô hình cơ sở','ID kỹ năng; có multi-skill','Chưa có approved mapping','skill_id','BKT/DKT skill-only; LR skill indicator','Single-skill policy; không đồng nhất catalog giữa nguồn'),
'list_skill_ids':('bắt buộc cho mô hình cơ sở','Danh sách skill Full; semantics chưa verified','Chưa có','skill_id after verification','Full NO-GO currently','Delimiter ; khác Skill _ và Non-Skill comma; không expand tùy tiện'),
'correct':('bắt buộc cho mô hình cơ sở','Nhãn do nguồn cấp; có fractional ngoài binary','Chưa có per-attempt grade','correct','Label LR/BKT/DKT','Không làm tròn; audit có exceptions first-attempt semantics'),
'assignment_id':('cần cho liên kết và truy vết','ID assignment nguồn','Chưa có verified assignment','assignment_id','Preprocessing/context optional','Không lấy sequential URL làm assignment'),
'assistment_id':('cần cho liên kết và truy vết','Nhóm main/scaffold trong overarching problem','Chưa có group catalog','optional question_group_id','Preprocessing; optional question context','Không tương đương problem_id đơn lẻ'),
'original':('cần cho liên kết và truy vết','Main=1, scaffolding=0','Chưa có main/scaffold metadata','optional is_original','Filter cohort benchmarking','Không gán 1 mặc định cho daotao'),
'attempt_count':('hữu ích để mở rộng mô hình','Số lần nhập trả lời trong problem log','Chỉ đếm số submission quan sát','attempt_count','LR/extended DKT past only','Final count target là post-outcome; không phải unique attempt key'),
'ms_first_response':('hữu ích để mở rộng mô hình','Milliseconds tới phản hồi đầu theo nguồn','Không có measured duration','response_time_ms','Lagged LR/DKT; BKT chuẩn không dùng','Không bằng gap log/total duration; negative/missing invalid'),
'ms_first_response_time':('hữu ích để mở rộng mô hình','Full first response duration ms','Không có','response_time_ms','Lagged behavior only','Không timestamp; không suy thời điểm từ duration'),
'hint_count':('hữu ích để mở rộng mô hình','Số hints đã xin trong problem','Không có','hint_count','Past behavior LR/extended DKT','Null≠0; target count post-response'),
'hint_total':('hữu ích để mở rộng mô hình','Số hints có thể xin trên câu','Không có metadata','hint_total','Optional static question context','Khác hint_count; cần xác minh trước prediction'),
'answer_type':('hữu ích để mở rộng mô hình','Kiểu trả lời/câu hỏi theo nguồn','Choice token không xác định đầy đủ type','answer_type','Optional LR/question-aware DKT','Không coi tên cột grades là type verified'),
'answer_id':('hữu ích để mở rộng mô hình','ID lựa chọn theo dictionary; 0/empty đặc thù','choice_N là token riêng','selected_answer only after catalog','Response history optional','Không answer key; ID0 không mặc định missing'),
'answer_text':('hữu ích để mở rộng mô hình','Text nhập/lựa chọn theo dictionary','Chỉ choice token; không text','selected_answer if safe verified','Past-only optional','Không xuất free text có thể có PII; không predictor target'),
'first_action':('hữu ích để mở rộng mô hình','0 attempt/1 hint/2 scaffolding; empty clicked only','Log event type khác semantics','optional first_action','Past behavior optional','Không proxy correct; không copy enum across platforms'),
'bottom_hint':('hữu ích để mở rộng mô hình','Cờ xin bottom-out hint; blank theo dictionary','Không có','optional bottom_hint','Past behavior only','Blank có nghĩa nguồn riêng; không global fill zero'),
'overlap_time':('không cần thiết trước mắt','Thời gian nguồn; units/semantics chưa xác minh đủ','Không có equivalent','none','Exclude until verified','Không đồng nhất response_time_ms'),
'opportunity':('có thể tính toán','Số cơ hội luyện skill theo nguồn','Có thể đếm observed prefix khi có skill','prior_skill_attempts after recompute','LR/extended DKT prefix','Không dùng trực tiếp full-data counter; chốt count before/after và multi-skill'),
'opportunity_original':('có thể tính toán','Cơ hội skill chỉ main problems','Chưa có skill/main flags','optional prior_original_skill_count','Causal recompute optional','Không lấy giá trị sau current làm prefix trước current'),
'skill_name':('cần cho liên kết và truy vết','Tên skill giúp thẩm định','Cần taxonomy/giảng viên','skill catalog metadata','Human interpretation; not default predictor','Tên giống không chứng minh same skill'),
'list_skills':('cần cho liên kết và truy vết','Tên skills Full theo list','Cần taxonomy','catalog metadata','Full semantics verification','Không dùng tên để join variant'),
}
META={
 'tutor_mode':'Chế độ tutor/test/pre/post theo nguồn', 'sequence_id':'ID problem set/sequence nguồn, không course',
 'student_class_id':'ID lớp nguồn', 'position':'Vị trí nguồn trong sequence, không chronological learner order',
 'type':'Loại nguồn; cần dictionary cụ thể để diễn giải', 'problem_set_type':'Linear/random/mastery theo dictionary',
 'base_sequence_id':'Sequence gốc khi copy', 'teacher_id':'ID giáo viên nguồn', 'school_id':'ID trường nguồn',
 'template_id':'Nhóm template câu tương tự'}
for k,meaning in META.items():
 ASSIST[k]=('không cần thiết trước mắt',meaning,'Không có verified equivalent','optional metadata only','Không input LR/BKT/DKT cơ sở; optional grouping/drift audits','Không yêu cầu daotao sao chép; ID không là numerical predictor')

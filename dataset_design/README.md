# Chuẩn bị dataset daotao.ai

Ba script trong thư mục này xây dựng dataset và kiểm tra trên năm CSV đầu vào. Các bảng dữ liệu đầu ra nằm trong outputs/ trên máy cục bộ. Danh sách trường hướng tới có thể xem ở [bảng dataset mục tiêu](../data_integration/BANG_DATASET_MUC_TIEU.csv) và [schema chi tiết](../data_integration/TARGET_DATASET_SCHEMA.csv).

Các script đã được viết cho snapshot daotao.ai được khảo sát. Chúng đối chiếu số lượng với audit lưu sẵn và từ chối các snapshot có số lượng khác. Các thống kê eligibility hiện phản ánh snapshot này và cần được thiết kế lại khi nguồn dữ liệu được bổ sung.

Các đầu vào và vị trí dự kiến được ghi trong [hướng dẫn dữ liệu](../data/README.md). Cần hai CSV daotao.ai và ba CSV ASSISTments để chạy pipeline này. Script sẽ tạo khóa giả danh riêng nếu chưa có khóa mặc định và có thể yêu cầu cấu hình đường dẫn khóa cho những lần chạy tiếp theo. Giữ khóa cùng dữ liệu nội bộ ở nơi phù hợp, không đưa vào Git.

Chạy từ thư mục gốc repo khi đã chuẩn bị đầu vào:

    python dataset_design/prepare_dataset.py
    python dataset_design/validate_dataset.py

Pipeline xuất các bảng event, submission, điểm, người học và interaction một phần. Điểm snapshot được giữ riêng với lượt nộp. Với snapshot đã khảo sát, interaction chưa có nhãn correct và skill được xác minh. Các trường đó chỉ được bổ sung khi có nguồn tương ứng.

Bản script này được chuyển từ workspace nghiên cứu. Chưa chạy lại trên bản clone sạch trong lần cập nhật repo. Output, các bảng đặc tả được sinh lại và khóa cục bộ được Git bỏ qua.

# Làm việc cùng nhau

Mỗi thành viên clone repo và tạo môi trường Python riêng. Xem [README](../README.md) để cài đặt và kiểm tra phần mềm. Khi bắt đầu một việc, tạo nhánh từ main, lưu thay đổi trong nhánh đó và tạo pull request để người còn lại xem.

    git switch main
    git pull
    git switch -c feature/ten-cong-viec
    git status
    git add <cac-file-da-kiem-tra>
    git commit -m "Mo ta thay doi"
    git push -u origin feature/ten-cong-viec

Trong pull request, mô tả mục tiêu, file đã sửa, lệnh kiểm thử và kết quả. Với thay đổi mô hình, ghi thêm dữ liệu, split, config và seed để người còn lại đối chiếu.

Dữ liệu gốc daotao.ai, bảng theo learner, khóa và checkpoint được giữ ngoài Git. Nếu cần chạy cùng dữ liệu hoặc xác minh checkpoint, nhóm trao đổi artifact riêng và ghi rõ bộ artifact tương ứng. Các kết quả tổng hợp trong repo có thể đọc trực tiếp mà không cần dữ liệu gốc.

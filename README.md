# AIDetect

## Tiền xử lý FAIDSet

Notebook trong `src/preprocessing/` chuẩn bị ba tập train, validation và test cho bài toán nhận diện văn bản Người–Người (HH = 0), AI–AI (AA = 1) và Người–AI (HA = 2).

[Mở notebook trên Google Colab](https://colab.research.google.com/github/tranbaohoang10/AIDetect/blob/main/src/preprocessing/Preprocessing_FAIDSet_3_nhan.ipynb). Chọn **Runtime → Run all**. CPU là đủ. Notebook tự tải FAIDSet từ phiên bản đã cố định trên Hugging Face và giữ nguyên văn bản gốc cho mô hình.

Năm mục lần lượt là làm sạch, thống nhất nhãn và tập dữ liệu, loại trùng, biến đổi đặc trưng độ dài và trực quan hóa. Bước tìm trùng dùng Unicode NFC và khoảng trắng. Các bản diễn đạt lại vẫn cần kiểm tra riêng.

Ô cuối tạo `FAIDSet_preprocessing_3_nhan.zip` gồm ba tệp Parquet, bảng trước–sau, danh sách dòng loại, biểu đồ và nhật ký kiểm tra. Ô lưu yêu cầu kết nối Drive và kiểm tra SHA-256 của bản đã lưu trong `MyDrive/KhoaLuan/ThucNghiem/FAIDSet_3_nhan/`. Nếu Drive từ chối quyền, Colab giữ ZIP và gửi bản tải xuống dự phòng. Trong cùng phiên, chạy lại riêng ô lưu để thử lại.

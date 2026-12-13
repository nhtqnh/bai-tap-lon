# Prompt Tiêu Biểu — Chương 2: Không gian vector & Ánh xạ tuyến tính

## 1. Prompt tiêu biểu 1 (Thành công có kiểm soát)
- **Hàm mục tiêu:** Bộ hàm Chương 2 trong `mlmath/ch2.py` (độc lập tuyến tính, hạng, chuẩn vector/Frobenius, đổi cơ sở `P(B->S)`, Gram–Schmidt, ánh xạ tuyến tính `Im`/`Ker`, trị riêng & chéo hóa trực giao, Sylvester & Cholesky) cùng `spec.md`, `src/`, `tests/`.
- **Người thực hiện & Công cụ:** Dương Nhật Quỳnh — Gemini Hydrogen 4
- **Prompt đã gửi:**
  > "Vai trò: Trợ giảng lập trình toán cho ML và Kỹ sư kiểm thử. Hoàn thiện Chương 2 (`chapters/ch2_vector_spaces/` và `mlmath/ch2.py`) theo quy trình 9 bước, bám sát cấu trúc Chương 1, 4, 5 và file kiến thức Chương 2 đính kèm. Tự cài thuật toán bằng Python/NumPy, không dùng `np.linalg.qr`, `np.linalg.eigh`, `np.linalg.cholesky`, `np.linalg.inv` trong code lõi; chỉ dùng làm oracle trong `tests/`. Cài đủ 7 nhóm hàm bắt buộc, bài mẫu + tối thiểu 2 bài tự đặt, viết `analysis.md` trả lời 3 câu phản biện. Chỉ hoàn tất khi `pytest -v` pass 100%."
- **Tóm tắt kết quả AI:** AI đọc đúng cấu trúc repo và tài liệu Chương 2, sinh đầy đủ `spec.md`, `mlmath/ch2.py`, các script trong `src/` và bộ test khởi tạo ban đầu.
- **Cách kiểm chứng & Oracle:** Đối chiếu với `np.linalg.qr`, `np.linalg.eigh`, `np.linalg.cholesky`, `scipy.linalg.null_space`, kết hợp kiểm tra tính chất toán học (`Q^T Q = I`, `[u]_B = A [u]_S`, `dim(Im f) + dim(Ker f) = n`, `Av = λv`) và ví dụ tính tay trong giáo trình.

## 2. Prompt tiêu biểu 2 (BẮT BUỘC: AI trả lời sai hoặc chưa tốt & quá trình gỡ lỗi)
- **Hàm mục tiêu:** `vector_system_rank`, `is_positive_definite_sylvester`, `gram_schmidt`, `eigenvalues_eigenvectors` và bộ test của `mlmath/ch2.py`.
- **Người thực hiện & Công cụ:** Dương Nhật Quỳnh — Claude Sonnet 5.5
- **Prompt ban đầu:**
  > "Rà soát toàn bộ repo (BÁO CÁO ĐI KÈM VỚI GỢI Ý SỬA CODE, chỉ đọc README.md, tên các file trong repo, chạy pytest -v và grep tìm hàm cấm trước, cần file nào mới mở file đó)" (trích phần đầu)
- **Lỗi phát hiện ở bước Kiểm chứng:**
  1. Lần rà đầu báo test pass và chỉ ra lỗ hổng của test (cấm hàm, cơ sở ảnh, không gian riêng), nhưng bỏ sót lỗi trong code lõi.
  2. Stress test ở lượt sau cho thấy hạng, Sylvester, Gram–Schmidt và trị riêng sai hoặc báo lỗi khi ma trận rất lớn hoặc rất nhỏ.
  3. Một số ma trận hoán vị khiến hàm tìm trị riêng trả về kết quả rỗng mà không báo lỗi.
- **Nguyên nhân gốc:**
  1. Lần rà đầu chỉ dựa vào pytest, grep và đọc test, chưa thử nhiều loại đầu vào.
  2. Ngưỡng `tol` là tuyệt đối, không co giãn theo độ lớn của ma trận.
  3. QR không hội tụ thì âm thầm lấy đường chéo làm kết quả.
- **Prompt sửa lỗi đã gửi:**
  > "chỉ tập trung sửa, rà soát, bổ sung chương 2 và chương 3"
- **Kết quả sau sửa & Bài học rút ra:**
  - Ngưỡng `tol` chuyển sang tương đối theo `max|A|`, QR được sửa và báo lỗi khi không hội tụ; test Chương 2 pass toàn bộ.
  - Đã kiểm chứng trên toàn bộ 5.913 ma trận hoán vị cỡ tối đa 7.
  - *Hạn chế:* `diag(1e12, 1)` được tính là hạng 1.
  - *Bài học:* test pass ở thang số bình thường chưa đủ; cần stress test với thang cực lớn, cực nhỏ và các lớp ma trận đặc biệt.
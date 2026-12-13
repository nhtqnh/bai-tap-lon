# Prompt Tiêu Biểu — Chương 3: Giải tích ma trận (`prompts.md`)

## 1. Prompt tiêu biểu 1 (Thành công có kiểm soát)
- **Hàm mục tiêu:** Bộ hàm Chương 3 trong `mlmath/ch3.py` (`numerical_gradient` sai phân tiến/trung tâm, Jacobian/Hessian số, bảng >= 8 đạo hàm ma trận giải tích, quy tắc tích/chuỗi, Taylor bậc 1 & 2, ứng dụng ML) cùng `spec.md`, `src/`, `tests/`.
- **Người thực hiện & Công cụ:** [Dương Nhật Quỳnh] — Gemini Hydrogen 4
- **Prompt đã gửi:**
  > "Vai trò: Trợ giảng lập trình toán cho ML và Kỹ sư kiểm thử. Hoàn thiện Chương 3 (`chapters/ch3_matrix_calculus/` và `mlmath/ch3.py`) theo quy trình 9 bước, bám sát file kiến thức Chương 3 đính kèm. Cài `numerical_gradient` (sai phân tiến & trung tâm), Jacobian/Hessian số, >= 8 hàm đạo hàm ma trận giải tích đúng quy ước bố trí của tài liệu, kiểm chứng quy tắc tích/chuỗi, Taylor bậc 1–2, bài mẫu + tối thiểu 2 bài tự đặt (trong đó bài ML gọi hàm kiểm tra xác định dương từ `mlmath/ch2.py`), và `analysis.md`. Sai số giải tích vs sai phân trung tâm phải < 1e-6 và `pytest -v` pass 100%."
- **Tóm tắt kết quả AI:** AI bám sát quy ước ký hiệu trong tài liệu, cài đủ bộ hàm giải tích và sai phân số, tạo script vẽ sai số hội tụ `o(δ)` vs `o(δ^2)` và pass bộ test khởi tạo ban đầu.
- **Cách kiểm chứng & Oracle:** So sánh công thức đạo hàm giải tích với `numerical_gradient` sai phân trung tâm (`δ = 1e-5`, sai số tương đối `< 1e-6`).

## 2. Prompt tiêu biểu 2 (BẮT BUỘC: AI trả lời sai hoặc chưa tốt & quá trình gỡ lỗi)
- **Hàm mục tiêu:** Bảng đạo hàm giải tích, kiểm chứng hội tụ Taylor, hồi quy theo thang ma trận và `numerical_hessian` trong `mlmath/ch3.py` & `chapters/ch3_matrix_calculus/`.
- **Người thực hiện & Công cụ:** Dương Nhật Quỳnh - Claude Sonnet 5.5
- **Prompt ban đầu:**
  > "Rà soát cấu trúc thư mục, chất lượng kiểm thử và stress-test ổn định số học cho mã nguồn `mlmath/ch3.py` và thư mục `chapters/ch3_matrix_calculus/` (chỉ báo cáo trước, không tự ý sửa code)."
- **Lỗi phát hiện ở bước Kiểm chứng:**
  1. Bộ test ban đầu thiếu đối chiếu symbolic độc lập bằng `SymPy` cho bảng đạo hàm, thiếu kiểm tra bậc hội tụ Taylor và hồi quy theo thang ma trận.
  2. Trong `chapters/ch3_matrix_calculus/tests/` tồn tại 2 file rỗng đặt nhầm chỗ (`analysis.md` và `prompts.md`).
  3. Khi stress-test `numerical_hessian` ở giá trị đầu vào lớn (`|x|` cỡ `7000`) với `delta` mặc định cố định, kết quả sai lệch khoảng `0,5`.
- **Nguyên nhân gốc:**
  1. Bộ test mới dừng ở mức đối chiếu số cục bộ, chưa kiểm chứng ký hiệu (symbolic) và bậc hội tụ.
  2. Do `spec.md` quy định `delta` cố định nhỏ; khi `|x|` lớn, phép sai phân hữu hạn bậc hai bị triệt tiêu chữ số có nghĩa (floating-point cancellation) và sai số làm tròn bị khuếch đại khi chia cho `delta^2`.
- **Prompt sửa lỗi đã gửi:**
  > "Giới hạn trong Chương 3 (`mlmath/ch3.py`, `chapters/ch3_matrix_calculus/`): bổ sung test đối chiếu bảng đạo hàm với `SymPy`, kiểm tra bậc hội tụ Taylor và hồi quy theo thang ma trận; siết chặt test cấm hàm lách import. Giữ nguyên `delta` cố định của `numerical_hessian` theo đúng `spec.md` nhưng ghi rõ hạn chế sai số khi `|x|` lớn vào `analysis.md`, đồng thời hoàn thiện `analysis.md`."
- **Kết quả sau sửa & Bài học rút ra:**
  - Toàn bộ test mới (SymPy, hội tụ Taylor, hồi quy) và các script trong `src/` đều chạy pass không lỗi; 2 file rỗng trong `tests/` đã được đánh dấu để xóa sạch khỏi repo.
  - *Bài học:* Sai phân hữu hạn với bước `delta` cố định luôn tồn tại vùng mất ổn định số học khi `|x|` lớn; stress-test giúp xác định rõ giới hạn áp dụng của thuật toán để giải trình trong `analysis.md`.
# Prompt Tiêu Biểu — Chương 1 (`prompts.md`)

*(Theo mẫu chuẩn của dự án, mỗi chương trích tối thiểu **2 prompt tiêu biểu**, trong đó **bắt buộc có ít nhất 1 prompt chỉ ra điểm AI làm chưa tốt / sai lệch khi kiểm chứng** kèm quá trình chỉnh sửa.)*

---

## 1. Prompt tiêu biểu 1 (Thành công có kiểm soát — Lập `spec.md` và cài đặt theo đặc tả)
- **Hàm mục tiêu:** Bộ hàm Chương 1 trong `mlmath/ch1.py` (`det_laplace`, `det_gauss`, `matrix_rank`, `inverse_gj`, `inverse_adjugate` và các hàm phép toán/kiểm tra cấu trúc)
- **Người thực hiện & Công cụ:** TV1 *trương Đình Bảo Dương* — Antigravity (Gemini 4 Hydrogen)
- **Prompt đã gửi (Bước 1 — Chốt `spec.md` trước khi sinh mã):**
  > "Trong file `chapters/ch1_linear_algebra/spec.md`, hãy viết đặc tả đầu vào/ra, công thức, điều kiện biên và oracle dựa trên chữ ký hàm ở `mlmath/ch1.py` cho các thuật toán cốt lõi: tính định thức theo 2 cách (khai triển Laplace đệ quy $O(n!)$ và tam giác hóa sơ cấp $O(n^3)$, đo thời gian chạy để so sánh); tìm hạng ma trận bằng biến đổi bậc thang; tìm ma trận nghịch đảo bằng Gauss–Jordan trên $(A \mid I)$ có chọn pivot và công thức $\operatorname{adj}(A)/\det(A)$, báo lỗi khi $\det(A) = 0$."
- **Prompt tiếp theo (Bước 2 — Sinh mã và môi trường kiểm thử từ `spec.md`):**
  > "Bổ sung lần lượt các hàm đầy đủ vào `mlmath/ch1.py` và thêm thư mục `src/` trong `chapters/ch1_linear_algebra` để có môi trường test."
- **Tóm tắt kết quả AI:**
  - Chốt đầy đủ công thức, ràng buộc `RULES.md` (không dùng `@`, `np.dot`, `np.matmul`, `np.linalg.*`), tính bất biến đầu vào (`copy=True`), kiểm tra `ValueError` và 3 lớp oracle trong [spec.md](file:///c:/Users/baodu/Downloads/bai-tap-lon-main/bai-tap-lon-main/chapters/ch1_linear_algebra/spec.md).
  - Cài đặt đủ 16 hàm trong [ch1.py](file:///c:/Users/baodu/Downloads/bai-tap-lon-main/bai-tap-lon-main/mlmath/ch1.py), tạo script minh họa & benchmark [demo_ch1.py](file:///c:/Users/baodu/Downloads/bai-tap-lon-main/bai-tap-lon-main/chapters/ch1_linear_algebra/src/demo_ch1.py) và bộ kiểm thử [test_ch1.py](file:///c:/Users/baodu/Downloads/bai-tap-lon-main/bai-tap-lon-main/chapters/ch1_linear_algebra/tests/test_ch1.py).
- **Cách kiểm chứng & Oracle:**
  - Chạy `.\.venv\Scripts\python.exe -m pytest -v`: **33/33 test PASS** (25 test Chương 1 + 8 test Pilot), đối chiếu với ví dụ tính tay, `np.linalg.det`, `np.linalg.matrix_rank`, `np.linalg.inv`, `np.linalg.matrix_power` và các bất biến đại số ($A \cdot A^{-1} = I_n$, $\det(AB) = \det(A)\det(B)$, $\operatorname{rank}(A) = \operatorname{rank}(A^T)$) với sai số `rtol=1e-9, atol=1e-10`.
  - Chạy `demo_ch1.py --max-n 8`: `|inv_gj - inv_adj|_max = 8.882e-16`; tại `n = 8`, `det_gauss` (`0.000072s`) nhanh hơn `det_laplace` (`0.187458s`) khoảng `2589.2x`.

---

## 2. Prompt tiêu biểu 2 (BẮT BUỘC: Điểm chưa tốt khi đối chiếu điều kiện kiểm chứng & quá trình chỉnh sửa)
- **Hàm mục tiêu:** Tiêu chí kiểm chứng sai số giữa `det_laplace(A)` và `det_gauss(A)` trong benchmark (`spec.md` mục 3.3 & `demo_ch1.py`)
- **Người thực hiện & Công cụ:** TV1 *(điền tên thành viên)* — Antigravity (Gemini 4 Hydrogen)
- **Bối cảnh / Prompt ban đầu:**
  > Trong `spec.md` mục 3.3, AI đặt tiêu chí kiểm chứng benchmark là sai số tuyệt đối $|\det_{\text{laplace}}(A) - \det_{\text{gauss}}(A)| < 10^{-8}$ cho mọi kích thước $n \le 10$ với ma trận ngẫu nhiên trên $[-5, 5]$ có cộng $+10$ vào đường chéo chính.
- **Vấn đề phát hiện ở bước Kiểm chứng:**
  - Khi chạy thực nghiệm `demo_ch1.py --max-n 8`, ở `n = 8`, sai số tuyệt đối đo được là `|diff| = 2.980e-08` (lớn hơn ngưỡng tuyệt đối cố định `1e-8` trong `spec.md`), mặc dù cả hai hàm đều vượt qua toàn bộ unit test với `np.linalg.det`.
- **Nguyên nhân gốc:**
  - Ma trận $8 \times 8$ với phần tử đường chéo $\sim 10$ có giá trị định thức cỡ $10^8$. Trong số học dấu phẩy động IEEE-754 `float64` (~15–16 chữ số có nghĩa), sai số làm tròn tích lũy ở mức tương đối $\approx 10^{-16}$ khi nhân với $|\det(A)| \approx 10^8$ cho sai số tuyệt đối cỡ $10^{-8}$. Việc đặt ngưỡng kiểm chứng **chỉ dùng sai số tuyệt đối (`atol = 1e-8`)** mà thiếu **sai số tương đối (`rtol`)** là chưa phù hợp về mặt giải tích số.
- **Prompt sửa lỗi / chuẩn hóa đề xuất (theo Mẫu 3 trong `flow/prompt_templates.md`):**
  > "Vai trò: Kỹ sư kiểm thử và gỡ lỗi thuật toán số học. Khi chạy benchmark `det_laplace` và `det_gauss` ở `n = 8`, độ lệch tuyệt đối là `2.980e-08`, vượt ngưỡng `< 1e-8` trong `spec.md` mục 3.3. Hãy phân tích nguyên nhân về sai số dấu phẩy động `float64`, đề xuất tiêu chí kiểm chứng kết hợp `rtol` và `atol` (hoặc sai số tương đối `|d1 - d2| / max(1, |d1|, |d2|)`), và giữ nguyên tính đúng đắn của hai thuật toán."
- **Kết quả & Bài học rút ra:**
  - Khi kiểm chứng các đại lượng có biên độ thay đổi mạnh theo kích thước $n$ (như định thức tăng theo tích đường chéo), **luôn dùng sai số tương đối hoặc kết hợp `np.isclose(..., rtol=1e-9, atol=1e-10)`** thay vì chỉ cố định một ngưỡng tuyệt đối `atol`.
  - *(Lưu ý cho thành viên: Nếu trong quá trình tự cài thử hoặc gỡ lỗi riêng bạn gặp thêm lỗi từ AI — ví dụ quên đổi dấu `sign *= -1` khi hoán vị hàng hoặc chia cho pivot bằng 0 — hãy bổ sung thêm vào mục này hoặc `PROMPT_LOG.md` trước khi nộp.)*

---

## 3. Prompt tiêu biểu 3 (Hiểu kiến trúc và rà soát tuân thủ `RULES.md`)
- **Mục tiêu:** Giải thích vai trò tách biệt giữa `mlmath/ch1.py`, `chapters/ch1_linear_algebra/src/` và `chapters/ch1_linear_algebra/tests/`, đồng thời rà soát tuân thủ `flow/RULES.md`.
- **Người thực hiện & Công cụ:** TV1 *(điền tên thành viên)* — Antigravity (Gemini 4 Hydrogen)
- **Prompt đã gửi:**
  > "Hãy đọc lại Chương 1 và `mlmath/` xem đã đúng yêu cầu trong `RULES.md` chưa, giải thích vì sao cần tách riêng `src/` và `tests/`, và hỗ trợ hoàn thiện file `prompts.md`."
- **Tóm tắt kết quả & Kiểm chứng:**
  - Xác nhận `mlmath/ch1.py` không dùng toán tử/hàm bị cấm, giữ bất biến đầu vào và đủ docstring; xác định các mục còn lại cần nhóm hoàn thiện gồm `chapters/ch1_linear_algebra/analysis.md` (bảng & phân tích benchmark) và cập nhật nhật ký vào `PROMPT_LOG.md`.

# Bộ Quy Tắc Vibe Coding (`RULES.md`)

Tài liệu này quy định các nguyên tắc bắt buộc khi sử dụng AI hỗ trợ lập trình trong học phần **Phương pháp toán cho Máy học**.

## 1. Nguyên tắc cốt lõi
- **Con người chịu trách nhiệm cuối cùng:** AI chỉ là trợ lý sinh mã. Thành viên phải đọc hiểu, đối chiếu công thức toán và giải thích được từng dòng mã. Mã chạy được nhưng không giải thích được sẽ không được tính điểm.
- **Sinh mã theo bước nhỏ:** Chỉ yêu cầu AI viết từng hàm nhỏ dựa trên `spec.md` đã chốt, tuyệt đối không sinh cả chương hoặc cả dự án trong một prompt.
- **Minh bạch tuyệt đối:** Mọi công cụ AI và phiên bản sử dụng phải được khai báo trong `PROMPT_LOG.md`.

## 2. Quy định ngôn ngữ và thư viện
- **Môi trường:** Python 3.10+.
- **Thư viện được phép dùng:** `numpy`, `scipy`, `matplotlib`, `pytest`, `sympy` (đối chiếu ký hiệu), và `cvxopt` hoặc `scipy.optimize.linprog` (cho Chương 5).
- **Thư viện bị cấm thay thế cho phần tự cài đặt:**
  - Không dùng `@`, `np.dot`, `np.matmul`, `np.linalg.inv`, `np.linalg.det`, `np.linalg.matrix_rank`, `np.linalg.eig`, `np.linalg.cholesky` trong phần hàm tự cài của `mlmath/` (trừ khi đề bài của chương đó cho phép dùng hàm đã tự cài từ chương trước).
  - `scikit-learn`, `PyTorch`, `JAX` **chỉ** được dùng làm **oracle đối chiếu** trong `tests/`, không dùng thay cho phần tự cài đặt.

## 3. Quy ước dữ liệu và phong cách mã
- **Kiểu dữ liệu chuẩn:** Mặc định sử dụng `np.ndarray` với `dtype=np.float64` (trừ hàm hỗ trợ số phức như `conjugate_transpose`, ma trận Hermitian). Vector 1D biểu diễn bằng mảng `shape (n,)`.
- **Tính bất biến (Immutability):** Không sửa trực tiếp (in-place) mảng đầu vào do người dùng truyền vào; luôn tạo bản sao (`A.astype(np.float64, copy=True)`) trước khi biến đổi sơ cấp.
- **Xử lý lỗi:** Ném `ValueError` với thông báo rõ ràng khi kích thước ma trận không khớp, ma trận suy biến (`det == 0`), hoặc tham số nằm ngoài miền xác định.
- **Tài liệu trong mã:** Mọi hàm trong `mlmath/` bắt buộc có:
  - Type hints đầy đủ cho tham số và giá trị trả về.
  - Docstring nêu rõ công thức toán học, ý nghĩa tham số, giá trị trả về, trường hợp biên và độ phức tạp thuật toán.

## 4. Quy tắc sinh mã và kiểm thử với AI
- **Trước khi viết mã:** Yêu cầu AI trình bày các bước thuật toán và giả định toán học.
- **Sau khi viết mã:** Yêu cầu AI đề xuất ít nhất 5 test case (trong đó có ít nhất 2 trường hợp biên).
- **Kiểm tra test tự sinh:** Thành viên phải đọc lại toàn bộ unit test để loại bỏ 2 lỗi thường gặp:
  1. Test chỉ kiểm tra điều hiển nhiên (ví dụ chỉ kiểm tra `shape`).
  2. Test dùng chính hàm đang kiểm tra để tạo đáp án đối chiếu.

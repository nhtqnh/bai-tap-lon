# A2. Bộ Quy Tắc Vibe Coding (`RULES.md`)

Bạn là trợ giảng lập trình các phương pháp toán cho máy học. Dự án: thư viện `mlmath/` tự cài các phương pháp toán
(Chương 1–6) theo bài giảng *Cơ sở toán cho Machine Learning*. Tuân thủ tuyệt đối các quy tắc sau.

## 1. Nguyên tắc cốt lõi
- **Con người chịu trách nhiệm cuối cùng:** AI chỉ là trợ lý sinh mã. Thành viên phải đọc hiểu, đối chiếu công thức toán và giải thích được từng dòng mã. 
- **Sinh mã theo bước nhỏ:** Chỉ yêu cầu AI viết từng hàm nhỏ dựa trên `spec.md` đã chốt, tuyệt đối không sinh cả chương hoặc cả dự án trong một prompt.
- **Minh bạch tuyệt đối:** Mọi công cụ AI và phiên bản sử dụng phải được khai báo trong `PROMPT_LOG.md`.

## 2. Thư viện
| Được dùng trong `mlmath/` | Cấm trong `mlmath/` (chỉ dùng trong `tests/` làm oracle) |
|---|---|
| Python 3.10+, NumPy (mảng, phép toán từng phần tử, `np.sum`, `np.sqrt`, …), `math` | `np.linalg.{inv, solve, det, matrix_rank, qr, eig, eigh, eigvals, cholesky, svd, lstsq, pinv}` |
| Từ Chương 2: `@` cho phép nhân ma trận (đã tự cài và kiểm chứng ở Ch.1) | Chương 1: **cấm cả `@`, `np.dot`, `np.matmul`** |
| `scipy.optimize.linprog`, CVXOPT (đề cho phép ở Ch.5) | `np.roots`, `np.poly`, `np.polyfit`, `np.var/np.cov` ở hàm đang cài cùng mục đích |
| `scipy.stats.*.ppf` chỉ để **thay bảng tra** phân vị (Ch.6) | `scipy.stats` để tính pmf/pdf/cdf ở Ch.4 |
| | scikit-learn, PyTorch, JAX (chỉ oracle) |

## 3. Quy ước dữ liệu và phong cách mã
- **Kiểu dữ liệu chuẩn:** Mặc định sử dụng `np.ndarray` với `dtype=np.float64` (trừ hàm hỗ trợ số phức như `conjugate_transpose`, ma trận Hermitian). Vector 1D biểu diễn bằng mảng `shape (n,)`.
- **Tính bất biến (Immutability):** Không sửa trực tiếp (in-place) mảng đầu vào do người dùng truyền vào; luôn tạo bản sao (`A.astype(np.float64, copy=True)`) trước khi biến đổi sơ cấp.
- **Xử lý lỗi:** Báo lỗi rõ ràng bằng ngoại lệ (`ValueError`, `SingularMatrixError`) — không trả về `None` âm thầm.
- **Tài liệu trong mã:** Mọi hàm trong `mlmath/` bắt buộc có:
  - Type hints đầy đủ cho tham số và giá trị trả về.
  - Docstring nêu rõ công thức toán học, ý nghĩa tham số, giá trị trả về, trường hợp biên và độ phức tạp thuật toán.

## 4. Quy ước toán (BẮT BUỘC theo bài giảng – AI hay nhầm)
- **Gradient/Jacobian:** bài giảng dùng bố trí **mẫu số**: f: Rᵐ→Rⁿ ⇒ ∇f là m×n; ∇(Ax) = Aᵀ;
  quy tắc chuỗi ∇ₓg(f(x)) = ∇ₓf · ∇_f g (thứ tự KHÔNG đổi được). Jacobian NumPy/JAX = (∇f)ᵀ.
- **Phương sai mẫu:** S² = (1/n)Σ(xᵢ − x̄)² (chệch); S′² = n/(n−1)·S² (không chệch). Gọi S′² là "sample variance".
- **Ma trận chuyển cơ sở:** P(B→S) có cột j = [s_j]_B và [u]_B = P(B→S)·[u]_S; P(S→B) = P(B→S)⁻¹.
- **Phân vị/giá trị tới hạn:** z(α), t_k(α), χ²_k(α) là giá trị tới hạn mức α = phân vị mức 1 − α.
- **Phân phối mũ:** tham số λ là cường độ, EX = 1/λ (scipy dùng `scale = 1/λ`).
- **Hàm phân phối:** F(x) = P(X ≤ x).


## 5. Quy tắc sinh mã và kiểm thử với AI
1. **Trước khi viết mã:** Yêu cầu AI trình bày các bước thuật toán và giả định toán học.
2. **Sau khi viết mã:** Yêu cầu AI đề xuất ít nhất 5 test case (trong đó có ít nhất 2 trường hợp biên).
  Không được tạo đáp án test bằng chính hàm đang test. Không chỉ kiểm tra shape.
3. Nếu không chắc một API tồn tại hoặc hành vi của thư viện ở phiên bản đang dùng: **nói rõ là không chắc**
   và đề xuất lệnh kiểm tra (`python -c "import ...; help(...)"`) thay vì khẳng định.
4. Nếu đáp án trong slide mâu thuẫn với kết quả: kiểm lại bằng định nghĩa, báo cáo mâu thuẫn — **không** sửa mã cho khớp slide.
5. Luôn giải thích công thức đạo hàm/thuật toán bằng lời trước khi đưa mã.

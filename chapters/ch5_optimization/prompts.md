[Uploading prompts.md…]()
# Prompt Tiêu Biểu — Chương 5 (`prompts.md`)

*(Theo mẫu chuẩn của dự án và [RULES.md](../../flow/RULES.md), mỗi chương trích tối thiểu **2 prompt tiêu biểu**, trong đó **bắt buộc có ít nhất 1 prompt mà AI trả lời sai hoặc gặp lỗi khi kiểm chứng** kèm quá trình phân tích nguyên nhân và sửa lỗi.)*

---

## 1. Prompt tiêu biểu 1 (Thành công có kiểm soát — Kiểm tra tính lồi 6 hàm & Giải 2 bài LP thực tế)
- **Hàm mục tiêu:** `is_convex_by_definition`, `is_convex_by_hessian`, `solve_lp_standard` trong [ch5.py](../../mlmath/ch5.py) (cùng hàm phụ trợ `ch2.is_positive_definite_sylvester` và `ch3.numerical_hessian`)
- **Người thực hiện & Công cụ:** TV2 *(Trương Đình Bảo Dương)* — Antigravity (Gemini 4 Neon)
- **Prompt đã gửi:**
  > "Trong `mlmath/ch5.py`, hãy cài đặt bộ kiểm tra tính lồi của hàm theo định nghĩa (lấy mẫu ngẫu nhiên Jensen) và theo Hessian (dùng Chương 2 và Chương 3) trên ít nhất 6 hàm (lồi, lồi chặt, không lồi); mô hình hóa và giải ít nhất 2 bài quy hoạch tuyến tính thực tế (Nhà xuất bản, vận tải đóng) bằng `scipy.optimize.linprog`."
- **Tóm tắt kết quả AI:**
  - Cài đặt `numerical_hessian` ([ch3.py](../../mlmath/ch3.py)) bằng sai phân trung tâm $O(\delta^2)$ và `is_positive_definite_sylvester` ([ch2.py](../../mlmath/ch2.py)) tái sử dụng `ch1.is_symmetric`, `ch1.det_gauss`.
  - Cài đặt `is_convex_by_definition`, `is_convex_by_hessian` (dùng phép chuẩn hóa $M = H_{\mathrm{sym}} / \tau + I$ để kiểm tra nửa xác định dương qua Sylvester mà không bị underflow định thức) và `solve_lp_standard` (HiGHS) trong [ch5.py](../../mlmath/ch5.py).
  - Tạo script minh họa [demo_ch5_convex_lp.py](src/demo_ch5_convex_lp.py) và bộ kiểm thử [test_ch5_convex_lp.py](tests/test_ch5_convex_lp.py).
- **Cách kiểm chứng & Oracle:**
  - 6 hàm mẫu ($2x-3y+5$, $(x+2y)^2$, $x^2+3y^2+xy$, $e^x+e^y+x^2+y^2$, $x^2-y^2$, $\sin x + \cos y$) đều khớp 100% giữa kiểm tra Jensen, kiểm tra Hessian và phân biệt lồi chặt bằng Sylvester.
  - 2 bài LP thực tế khớp chính xác nghiệm tính tay và `scipy.optimize.linprog`: Nhà xuất bản đạt lợi nhuận tối đa **`2600.00`** tại $x = (20, 60)$; Vận tải đóng đạt tổng chi phí tối thiểu **`355.00`**. Chạy `pytest` đạt **47/47 PASS**.

---

## 2. Prompt tiêu biểu 2 (BẮT BUỘC: Lỗi thực tế ở `newton_method` khi khởi tạo ngoài vùng lồi & quá trình gỡ lỗi) 
- **Hàm mục tiêu:** `newton_method` trong [ch5.py](../../mlmath/ch5.py)
- **Người thực hiện & Công cụ:** TV2 *(điền tên thành viên)* — Antigravity (Gemini 4 Neon)
- **Prompt ban đầu / Bối cảnh kiểm chứng:**
  > Cài đặt `gradient_descent` (3 chiến lược + momentum) và `newton_method` (dùng `mlmath.ch1.inverse_gj`) trong `mlmath/ch5.py`, sau đó kiểm chứng bằng bài toán cực tiểu hóa log-likelihood âm $f(\mu, \eta) = -\ell(\mu, e^\eta)$ trên 25 mẫu độ trễ khởi tạo từ `x0 = [45.0, 2.0]` (kỳ vọng `mu* = 49.823200`, `exp(eta*) = 16.578238`).
- **Lỗi phát hiện ở bước Kiểm chứng:**
  - Khi chạy `ch5.newton_method(neg_log_lik, grad_nll, hess_nll, x0=[45.0, 2.0])`, chương trình dừng đột ngột với ngoại lệ:
    `ValueError: Ma trận suy biến (det(A) = 0), không tồn tại ma trận nghịch đảo.` tại dòng `H_inv = inverse_gj(H)`.
- **Nguyên nhân gốc:**
  - Hàm $f(\mu, \eta) = \frac{n}{2}\eta + \frac{1}{2}e^{-\eta}\sum_{i=1}^n (x_i - \mu)^2$ **không lồi toàn cục** theo $(\mu, \eta)$: định thức Hessian tỷ lệ với $S^2 - (\bar{x} - \mu)^2$. Tại điểm khởi tạo `mu_0 = 45.0`, ta có $(\bar{x} - \mu_0)^2 = (49.8232 - 45)^2 \approx 23.26 > S^2 = 16.5782$, nên $H(x_0)$ **bất định** (có trị riêng âm).
  - Do đó bước Newton $d_0 = -H(x_0)^{-1} g_0$ cho tích vô hướng `slope = g^T d_0 > 0` (hướng **tăng** hàm mục tiêu). Bản cài đặt đầu tiên chỉ chạy Armijo backtracking khi `slope < 0`, nên đã chấp nhận bước tăng $\alpha = 1$, đẩy $\eta \to +\infty \implies e^{-\eta} \to 0 \implies H \approx 0$ (suy biến).
- **Cách sửa lỗi đã áp dụng:**
  - Bổ sung kiểm tra hướng giảm trong `newton_method`: khi `slope = g^T step >= 0.0` (Hessian chưa xác định dương tại điểm hiện tại), tạm chuyển hướng bước về hướng giảm dốc nhất `step = -g` và luôn chạy Armijo line search để đảm bảo $f(x_{k+1}) \le f(x_k) + 10^{-4}\alpha\, g^T d_k$. Khi đã tiến vào vùng lồi quanh cực tiểu (`slope < 0`), thuật toán dùng lại bước Newton đầy đủ $\alpha = 1.0$.
- **Kết quả sau sửa & Bài học rút ra:**
  - `newton_method` hội tụ chính xác về `mu* = 49.823200`, `exp(eta*) = 16.578238` (sai số `< 1e-6`) chỉ sau **15 bước lặp**, vẫn giữ nguyên hội tụ đúng **1 bước** trên hàm bậc hai lồi chặt và hội tụ về `(1, 1)` trên hàm Rosenbrock. Toàn bộ bộ kiểm thử `pytest` đạt **50/50 PASS** ([test_ch5_gd_newton.py](tests/test_ch5_gd_newton.py)).
  - **Bài học:** Phương pháp Newton thuần túy chỉ đảm bảo là hướng giảm khi $H(x_k) \succ 0$; với các bài toán thực tế (như tối ưu log-likelihood hoặc Rosenbrock), luôn cần kiểm tra điều kiện hướng giảm $g^T d_k < 0$ kết hợp line search để ổn định toàn cục.

---

## 3. Prompt tiêu biểu 3 (Thành công có kiểm soát — Chốt đặc tả `spec.md` Chương 5)
- **Mục tiêu:** Viết đặc tả đầy đủ đầu vào/đầu ra, công thức, biên và oracle cho toàn bộ Chương 5 trong [spec.md](spec.md).
- **Người thực hiện & Công cụ:** TV2 *(điền tên thành viên)* — Antigravity (Gemini 4 Neon)
- **Prompt đã gửi:**
  > "Trong `chapters/ch5_optimization/spec.md`, hãy viết đặc tả đầu vào/ra, công thức, biên và oracle cho: Gradient Descent (bước cố định, giảm dần, backtracking line search, có/không momentum), phương pháp Newton, vẽ đường đồng mức kèm quỹ đạo hội tụ, giải bài toán ràng buộc đẳng thức bằng nhân tử Lagrange, và quy hoạch toàn phương tìm điểm gần nhất trên đa diện lồi $\{x : Gx \le h\}$."
- **Tóm tắt kết quả & Kiểm chứng:**
  - Hoàn thiện [spec.md](spec.md) bao phủ đủ 6 hàm trong [ch5.py](../../mlmath/ch5.py) cùng kịch bản trực quan hóa contour và bài toán Lagrange, tuân thủ quy ước không dùng `\operatorname` (dùng `\mathrm{...}`) để hiển thị sạch trên Markdown Preview.

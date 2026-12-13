[analysis.md](https://github.com/user-attachments/files/36284505/analysis.md)
# Phân tích, Đánh giá & Kết luận Chương 5 (`analysis.md`)

Tài liệu này tổng kết toàn bộ kết quả thực nghiệm Chương 5 ([ch5.py](../../mlmath/ch5.py)), liên kết tối ưu hóa số với bài toán ước lượng Chương 6, cùng phần giải thích lý thuyết về nguyên nhân MLE phương sai bị chệch và ý nghĩa của tiên nghiệm liên hợp.

---

## 1. Tổng kết kết quả thực nghiệm Chương 5

### 1.1. Bộ kiểm tra tính lồi trên 6 hàm (Jensen & Hessian liên kết Chương 2 + Chương 3)
Chạy tại [demo_ch5_convex_lp.py](src/demo_ch5_convex_lp.py), sử dụng `is_convex_by_definition` (lấy mẫu ngẫu nhiên Jensen) và `is_convex_by_hessian` (gọi `ch3.numerical_hessian` + chuẩn hóa $M = H_{\mathrm{sym}} / \tau + I$ để kiểm tra qua `ch2.is_positive_definite_sylvester`):

| Hàm mục tiêu | Phân loại lý thuyết | `is_convex_by_definition` | `is_convex_by_hessian` | $H \succ 0$ (Lồi chặt) |
| :--- | :--- | :---: | :---: | :---: |
| $f_1(x, y) = 2x - 3y + 5$ | Lồi (không chặt) | `True` | `True` | `False` |
| $f_2(x, y) = (x + 2y)^2$ | Lồi (không chặt) | `True` | `True` | `False` |
| $f_3(x, y) = x^2 + 3y^2 + xy$ | Lồi chặt | `True` | `True` | `True` |
| $f_4(x, y) = e^x + e^y + x^2 + y^2$ | Lồi chặt | `True` | `True` | `True` |
| $f_5(x, y) = x^2 - y^2$ | Không lồi | `False` | `False` | `False` |
| $f_6(x, y) = \sin(x) + \cos(y)$ | Không lồi | `False` | `False` | `False` |

- **Nhận xét:** Cả hai phương pháp phân loại chính xác 6/6 hàm; việc chuẩn hóa $M = H_{\mathrm{sym}} / \tau + I$ trước khi gọi tiêu chuẩn Sylvester giúp kiểm tra tính nửa xác định dương ($H \succeq 0$) ổn định mà không bị lỗi underflow định thức trên hàm tuyến tính/bậc hai suy biến.

---

### 1.2. Mô hình hóa & giải 2 bài Quy hoạch tuyến tính thực tế (`solve_lp_standard`)

| Bài toán LP thực tế | Dạng ràng buộc | Nghiệm tối ưu | Giá trị tối ưu | Đối chiếu giải tích / SciPy |
| :--- | :--- | :--- | :---: | :---: |
| **Bài 1 — Nhà xuất bản** ($\max 40x_1 + 30x_2$) | Bất đẳng thức $A_{\mathrm{ub}} x \le b_{\mathrm{ub}}$, $x \ge 0$ | $x_1 = 20,\; x_2 = 60$ | **`2600.00`** nghìn đồng | Khớp 100% (`atol < 1e-8`) |
| **Bài 2 — Vận tải đóng** (2 kho `[30, 50]` $\to$ 3 CH `[20, 35, 25]`) | Đẳng thức $A_{\mathrm{eq}} x = b_{\mathrm{eq}}$, $x \ge 0$ | `[[20, 0, 10], [0, 35, 15]]` | **`355.00`** nghìn đồng | Khớp 100% (`atol < 1e-8`) |

---

### 1.3. Thuật toán tối ưu `gradient_descent` & `newton_method` (liên kết Chương 5 – Chương 6)
- **Kiểm chứng trên hàm mẫu chuẩn ([test_ch5_gd_newton.py](tests/test_ch5_gd_newton.py)):**
  - `gradient_descent` hội tụ chính xác với đủ 3 chiến lược (`fixed`, `decay`, `backtracking`) và `momentum`, đảm bảo hàm mục tiêu giảm đơn điệu khi dùng Armijo backtracking.
  - `newton_method` (dùng `mlmath.ch1.inverse_gj`) hội tụ chính xác chỉ sau **1 bước lặp** trên hàm bậc hai lồi chặt và hội tụ về $(1, 1)$ trên hàm Rosenbrock.
- **Liên kết tối ưu số bài toán MLE (Bài 1 mục `(f)` trong [solve_bai1_basic.py](../ch6_estimation/src/solve_bai1_basic.py)):**
  - Tối thiểu hóa log-likelihood âm $f(\mu, \eta) = -\ell(\mu, e^\eta)$ từ điểm khởi tạo ngoài vùng lồi $x_0 = (45.0, 2.0)$:
    - `gradient_descent(strategy="backtracking")` đạt $\mu^* = 49.823200$, $e^{\eta^*} = 16.578238$.
    - `newton_method` (sau khi bổ sung fallback hướng giảm $-g$ khi $g^T d_k \ge 0$ kết hợp Armijo line search) hội tụ chỉ sau **15 bước** về đúng $(\bar{x}, S^2) = (49.823200, 16.578238)$ (sai số `< 1e-6`).
- **Liên kết kiểm chứng lồi bài toán QDA (Bài 2 trong [solve_bai2_gda.py](../ch6_estimation/src/solve_bai2_gda.py)):**
  - `is_convex_by_hessian` xác nhận cả 3 dạng toàn phương $q_c(x) = \frac{1}{2}(x - \mu_c)^T \Lambda_c^{-1} (x - \mu_c)$ đều là hàm lồi (`True` trên cả 3 lớp), bộ phân loại đạt độ chính xác **`93.33%` (14/15)**, sai lệch xác suất hậu nghiệm so với `scipy.stats.multivariate_normal` là `3.331e-16`.
- **Kiểm thử tự động (`pytest`):** Toàn bộ dự án đạt **50/50 test PASS** trong `2.28s`.

---

## 2. Giải thích lý thuyết: MLE phương sai bị chệch & Tiên nghiệm liên hợp

### 2.1. Nguyên nhân MLE phương sai bị chệch
Khi tối ưu hóa hàm log-likelihood của phân phối chuẩn $\mathcal{N}(\mu, \sigma^2)$, nghiệm MLE thu được là $\hat{\mu}_{\mathrm{MLE}} = \bar{x}$ và $\hat{\sigma}^2_{\mathrm{MLE}} = S^2 = \frac{1}{n}\sum_{i=1}^n (x_i - \bar{x})^2$. Từ đồng nhất thức:
$$\sum_{i=1}^n (x_i - \mu)^2 = \sum_{i=1}^n (x_i - \bar{x})^2 + n(\bar{x} - \mu)^2$$
Lấy kỳ vọng hai vế (với $\mathrm{Var}(\bar{x}) = \frac{\sigma^2}{n}$):
$$n\sigma^2 = \mathbb{E}\left[\sum_{i=1}^n (x_i - \bar{x})^2\right] + \sigma^2 \implies \mathbb{E}[S^2] = \frac{n - 1}{n}\sigma^2 < \sigma^2$$
- **Nguyên nhân cốt lõi:** Vì không biết trung bình thực $\mu$, MLE thay thế bằng trung bình mẫu $\bar{x}$ — chính là điểm làm cực tiểu hóa $\sum_{i=1}^n (x_i - c)^2$. Do đó $\sum (x_i - \bar{x})^2 \le \sum (x_i - \mu)^2$ (mất 1 bậc tự do), khiến $S^2$ luôn **đánh giá thấp hơn** phương sai thực một lượng $\frac{\sigma^2}{n}$ (chệch âm).
- **Khắc phục:** Dùng hiệu chỉnh Bessel chia cho $n - 1$ thu được $S'^2$ là ước lượng **không chệch** ($\mathbb{E}[S'^2] = \sigma^2$). Khi $n \to \infty$, $\frac{n-1}{n} \to 1$ nên $S^2$ là ước lượng tiệm cận không chệch.

### 2.2. Ý nghĩa của tiên nghiệm liên hợp (Conjugate Prior) 
Tiên nghiệm $P(\theta)$ gọi là **liên hợp** với likelihood $P(\mathcal{D} \mid \theta)$ nếu hậu nghiệm $P(\theta \mid \mathcal{D})$ thuộc **cùng một họ phân phối** với $P(\theta)$ (ví dụ: $\mathrm{Beta}(\alpha, \beta)$ với Bernoulli/Binomial cho hậu nghiệm $\mathrm{Beta}(m + \alpha, n - m + \beta)$).

**3 ý nghĩa quan trọng trong Machine Learning:**
1. **Nghiệm giải tích đóng & cập nhật trực tuyến:** Không cần tính tích phân chuẩn hóa phức tạp; cập nhật hậu nghiệm khi có thêm dữ liệu chỉ là cộng dồn trực tiếp siêu tham số ($\alpha \leftarrow \alpha + m$, $\beta \leftarrow \beta + n - m$).
2. **Diễn giải trực quan bằng "quan sát ảo" (pseudo-counts):** Các siêu tham số $(\alpha - 1, \beta - 1)$ đại diện cho niềm tin ban đầu trước khi quan sát dữ liệu.
3. **Điều chuẩn tự nhiên khi $n$ nhỏ và hội tụ về MLE khi $n$ lớn:** Từ biểu thức MAP Beta–Bernoulli:
   $$\hat{p}_{\mathrm{MAP}} = \frac{m + \alpha - 1}{n + \alpha + \beta - 2} = \frac{n}{n + \alpha + \beta - 2}\,\hat{p}_{\mathrm{MLE}} + \frac{\alpha + \beta - 2}{n + \alpha + \beta - 2}\,p_0$$
   khi $n$ nhỏ, tiên nghiệm giúp tránh ước lượng cực đoan ($\hat{p}_{\mathrm{MLE}} = 0$ hoặc $1$); khi $n \to \infty$, trọng số tiên nghiệm tiến về $0$ nên $\hat{p}_{\mathrm{MAP}} \to \hat{p}_{\mathrm{MLE}}$.

---

## 3. Kết luận chung Chương 5
1. **Tính đúng đắn & liên kết đa chương:** Các thuật toán Chương 5 (`is_convex_by_definition`, `is_convex_by_hessian`, `solve_lp_standard`, `gradient_descent`, `newton_method`) đã tích hợp xuyên suốt với Chương 1 (`inverse_gj`, `det_gauss`, `matrix_mul`), Chương 2 (`is_positive_definite_sylvester`), Chương 3 (`numerical_hessian`) và kiểm chứng trực tiếp cho bài toán MLE/QDA của Chương 6 (**50/50 test PASS**).
2. **Bài học thực nghiệm về tối ưu số:** Kiểm tra hướng giảm ($g^T d_k < 0$) kết hợp Armijo backtracking là yếu tố quyết định để phương pháp Newton vừa đạt tốc độ hội tụ bậc 2 gần cực tiểu, vừa ổn định toàn cục khi khởi tạo tại vùng hàm không lồi (như tối ưu log-likelihood chuẩn).
3. **Hạng mục mở rộng còn lại của Chương 5:** Cài đặt nốt `solve_qp_nearest_polytope` (QP đa diện lồi $\{x : Gx \le h\}$), kèm hình vẽ đường đồng mức 2D với quỹ đạo hội tụ và ví dụ nhân tử Lagrange độc lập nếu cần bổ sung báo cáo.

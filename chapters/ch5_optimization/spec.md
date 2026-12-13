[spec.md](https://github.com/user-attachments/files/36284172/spec.md)
# Spec Chương 5: Tính lồi, Quy hoạch tuyến tính, Tối ưu không/có ràng buộc & Quy hoạch toàn phương

Tài liệu này đặc tả đầy đủ công thức toán học, đầu vào/đầu ra, điều kiện biên, ràng buộc thư viện và oracle kiểm chứng cho các hàm trong [ch5.py](../../mlmath/ch5.py) và các bài toán thực nghiệm Chương 5, tuân thủ [RULES.md](../../flow/RULES.md).

---

## 1. Mục tiêu
Cài đặt và kiểm chứng các phương pháp tối ưu cốt lõi cho Machine Learning bằng Python 3.10+, NumPy và SciPy/CVXOPT:
1. **Kiểm tra tính lồi & Quy hoạch tuyến tính (LP):** Kiểm tra tính lồi bằng định nghĩa Jensen và tiêu chuẩn Hessian (liên kết `mlmath.ch2` + `mlmath.ch3`) trên tối thiểu 6 hàm; mô hình hóa và giải bài toán LP thực tế bằng `scipy.optimize.linprog`.
2. **Thuật toán tối ưu không ràng buộc:**
   - **Gradient Descent** hỗ trợ 3 chiến lược bước học (cố định, giảm dần, backtracking line search) và tùy chọn có/không **Momentum**.
   - **Phương pháp Newton** bậc hai (tái sử dụng `mlmath.ch1.inverse_gj` để giải bước Newton).
   - **Trực quan hóa:** Vẽ đường đồng mức (contour) 2D kèm quỹ đạo hội tụ để so sánh tốc độ và độ ổn định của các chiến lược.
3. **Tối ưu có ràng buộc đẳng thức bằng Nhân tử Lagrange:** Xây dựng và giải hệ điều kiện cần bậc nhất (KKT đẳng thức).
4. **Quy hoạch toàn phương (QP):** Giải bài toán tìm điểm gần nhất với điểm $a$ trên đa diện lồi $\{x \in \mathbb{R}^d : G x \le h\}$.

---

## 2. Quy ước chung & Ràng buộc toàn chương
- **Kiểu dữ liệu:** Mọi vector điểm $x, a, c, b, h$ dùng mảng 1D `np.float64`; mọi ma trận $H, A, G$ dùng mảng 2D `np.float64`.
- **Tính bất biến (Immutability):** Không sửa trực tiếp (in-place) mảng đầu vào (`x0`, `a`, `G`, `h`, `c`, `A_ub`, `A_eq`, `points`); luôn tạo bản sao `copy=True`.
- **Thư viện được phép / bị cấm trong `mlmath/ch5.py`:**
  - Không dùng `@`, `np.dot`, `np.matmul`, `np.linalg.inv`, `np.linalg.det`, `np.linalg.solve`, `np.linalg.eig` trong các thuật toán tự cài (`is_convex_by_hessian`, `gradient_descent`, `newton_method`). Tái sử dụng `mlmath.ch1` (`inverse_gj`, `matrix_mul`), `mlmath.ch2` (`is_positive_definite_sylvester`), `mlmath.ch3` (`numerical_hessian`).
  - Theo [RULES.md](../../flow/RULES.md) §2, Chương 5 **được phép dùng** `scipy.optimize.linprog` (cho LP) và `cvxopt` hoặc `scipy.optimize.minimize` (SLSQP/trust-constr) cho QP.
- **Xử lý lỗi chuẩn:** Ném `ValueError` rõ ràng khi lệch kích thước, `NaN`/`inf`, tham số ngoài miền (`lr <= 0`, `max_iter < 1`, `tol <= 0`, `momentum` ngoài `[0, 1)`), Hessian suy biến, hoặc miền ràng buộc rỗng (infeasible).

---

## 3. Đặc tả chi tiết nhóm Thuật toán tối ưu & Quy hoạch toàn phương

### 3.1. `gradient_descent(f, grad_f, x0, lr=0.01, max_iter=1000, tol=1e-6, strategy="fixed", momentum=0.0)`

#### Công thức toán học
Tìm cực tiểu không ràng buộc $\min_{x \in \mathbb{R}^d} f(x)$ khởi tạo từ $x_0$ và vận tốc $v_0 = \mathbf{0} \in \mathbb{R}^d$. Tại bước lặp $k = 0, 1, \dots, \mathrm{max\_iter} - 1$:
- Tính $g_k = \nabla f(x_k)$. Nếu $\|g_k\|_2 < \mathrm{tol}$ thì dừng.
- Xác định độ dài bước $\alpha_k$ theo `strategy`:
  1. **`"fixed"` (bước cố định):** $\alpha_k = \mathrm{lr}$.
  2. **`"decay"` (bước giảm dần):** $\alpha_k = \dfrac{\mathrm{lr}}{1 + \gamma k}$ (hoặc $\dfrac{\mathrm{lr}}{\sqrt{k + 1}}$, mặc định $\alpha_k = \dfrac{\mathrm{lr}}{1 + 0.01 k}$).
  3. **`"backtracking"` (Armijo line search):** Khởi đầu $\alpha = \mathrm{lr}$ (hoặc $\alpha = 1.0$), giảm $\alpha \leftarrow \rho \alpha$ ($\rho = 0.5$) cho tới khi thỏa điều kiện Armijo ($c_1 = 10^{-4}$):
     $$f(x_k - \alpha g_k) \le f(x_k) - c_1 \alpha \|g_k\|_2^2$$
- Cập nhật điểm (có/không Momentum với $\beta = \mathrm{momentum} \in [0, 1)$):
  $$v_{k+1} = \beta v_k - \alpha_k g_k, \qquad x_{k+1} = x_k + v_{k+1}$$
  *(Khi $\beta = 0$, công thức rút gọn về $x_{k+1} = x_k - \alpha_k g_k$).*

#### Đầu vào / Đầu ra
- **Đầu vào:**
  - `f: Callable[[np.ndarray], float]` — hàm mục tiêu vô hướng.
  - `grad_f: Callable[[np.ndarray], np.ndarray]` — hàm tính gradient trả về vector 1D `(d,)`.
  - `x0: np.ndarray` — điểm khởi tạo 1D `(d,)`.
  - `lr: float = 0.01` — tốc độ học ban đầu (`lr > 0`).
  - `max_iter: int = 1000` — số vòng lặp tối đa (`>= 1`).
  - `tol: float = 1e-6` — ngưỡng dừng theo chuẩn gradient $\|\nabla f(x_k)\|_2 < \mathrm{tol}$ (`tol > 0`).
  - `strategy: str = "fixed"` — thuộc `{"fixed", "decay", "backtracking"}`.
  - `momentum: float = 0.0` — hệ số momentum $\beta \in [0, 1)$.
- **Đầu ra:** `tuple[np.ndarray, list[np.ndarray]]` — `(x_opt, history)`, trong đó `x_opt` có shape `(d,)` kiểu `float64` và `history = [x_0, x_1, ..., x_K]` chứa toàn bộ quỹ đạo hội tụ (mỗi phần tử là bản sao độc lập).

#### Độ phức tạp
- **Thời gian:** $O(K \cdot (\mathrm{cost}(\nabla f) + d))$ (với backtracking thêm số lần giảm bước Armijo mỗi vòng).
- **Không gian:** $O(K \cdot d)$ để lưu quỹ đạo `history`.

#### Điều kiện biên & Xử lý lỗi
1. `x0.ndim != 1` hoặc rỗng hoặc chứa `NaN`/`inf` $\rightarrow$ ném `ValueError`.
2. `lr <= 0`, `tol <= 0`, `max_iter < 1`, `strategy` ngoài `{"fixed", "decay", "backtracking"}`, `momentum < 0` hoặc `momentum >= 1` $\rightarrow$ ném `ValueError`.
3. `x0` đã là điểm dừng ($\|\nabla f(x_0)\|_2 < \mathrm{tol}$) $\rightarrow$ dừng ngay sau 0 bước, `history = [x0.copy()]`.
4. Nếu bước học quá lớn gây phân kỳ (`NaN`/`inf` trong $x_k$ hoặc $g_k$) $\rightarrow$ ném `ValueError` thông báo thuật toán phân kỳ.

#### Oracle kiểm chứng
1. **Giải tích hàm bậc hai lồi chặt:** $f(x) = \frac{1}{2} x^T Q x - b^T x$ với $Q \succ 0 \implies x^* = Q^{-1} b$, kiểm tra $\|x_{\mathrm{opt}} - x^*\|_2 < 10^{-4}$ và $\|\nabla f(x_{\mathrm{opt}})\|_2 < \mathrm{tol}$.
2. **Thư viện chuẩn:** Đối chiếu với `scipy.optimize.minimize(f, x0, jac=grad_f, method="BFGS")`.
3. **Tính chất đơn điệu:** Với `"backtracking"` và `momentum = 0.0`, giá trị hàm mục tiêu giảm dần: $f(x_{k+1}) \le f(x_k)$ với mọi $k$.

---

### 3.2. `newton_method(f, grad_f, hess_f, x0, max_iter=100, tol=1e-8)`

#### Công thức toán học
Dựa trên khai triển Taylor bậc hai quanh $x_k$:
$$f(x_k + d) \approx f(x_k) + \nabla f(x_k)^T d + \frac{1}{2} d^T H(x_k) d$$
Đặt đạo hàm theo $d$ bằng $0$ thu được hướng bước Newton $d_k$:
$$H(x_k) d_k = -\nabla f(x_k) \implies d_k = -H(x_k)^{-1} \nabla f(x_k), \qquad x_{k+1} = x_k + d_k$$
- **Tái sử dụng liên chương:** Tính $H(x_k)^{-1}$ bằng `mlmath.ch1.inverse_gj(H_k)` và nhân với $-\nabla f(x_k)$ bằng `mlmath.ch1.matrix_mul(...)` (không dùng `@`, `np.linalg.inv`, `np.linalg.solve`).
- Điều kiện dừng: $\|\nabla f(x_k)\|_2 < \mathrm{tol}$ hoặc $\|d_k\|_2 < \mathrm{tol}$.

#### Đầu vào / Đầu ra
- **Đầu vào:**
  - `f: Callable[[np.ndarray], float]` — hàm mục tiêu vô hướng.
  - `grad_f: Callable[[np.ndarray], np.ndarray]` — hàm gradient trả về 1D `(d,)`.
  - `hess_f: Callable[[np.ndarray], np.ndarray]` — hàm Hessian trả về 2D `(d, d)`.
  - `x0: np.ndarray` — điểm khởi tạo 1D `(d,)`.
  - `max_iter: int = 100`, `tol: float = 1e-8`.
- **Đầu ra:** `tuple[np.ndarray, list[np.ndarray]]` — `(x_opt, history)`.

#### Độ phức tạp
- **Thời gian:** $O(K \cdot d^3)$ (do bước nghịch đảo Hessian $d \times d$ bằng Gauss–Jordan ở mỗi vòng lặp), hội tụ bậc hai gần nghiệm.
- **Không gian:** $O(d^2 + K \cdot d)$.

#### Điều kiện biên & Xử lý lỗi
1. `x0` không phải 1D / rỗng / `NaN`, `max_iter < 1`, `tol <= 0` $\rightarrow$ ném `ValueError`.
2. Ma trận Hessian $H(x_k)$ không vuông `(d, d)` hoặc suy biến ($\det(H(x_k)) = 0$) $\rightarrow$ ném `ValueError`.
3. Hàm bậc hai lồi chặt $\frac{1}{2} x^T Q x - b^T x$ ($Q \succ 0$) $\rightarrow$ hội tụ chính xác sau đúng **1 bước lặp** (`len(history) == 2`).

#### Oracle kiểm chứng
1. **Hàm bậc hai:** Đạt nghiệm chính xác $x^* = Q^{-1} b$ sau đúng 1 bước (`atol=1e-10`).
2. **Hàm Rosenbrock** $f(x, y) = (1 - x)^2 + 100(y - x^2)^2$: Hội tụ về $(1, 1)$ với số bước nhỏ hơn nhiều so với Gradient Descent, khớp `scipy.optimize.minimize`.

---

### 3.3. Đặc tả vẽ đường đồng mức kèm quỹ đạo hội tụ (trong `src/`)
- **Hàm thử nghiệm 2D:**
  1. Hàm bậc hai elip điều kiện xấu: $f(x, y) = \frac{1}{2}(x^2 + 10 y^2)$ (điều kiện $\kappa = 10$), khởi tạo từ $x_0 = (8.0, 2.0)$.
  2. Hàm Rosenbrock (tùy chọn bổ sung): $f(x, y) = (1 - x)^2 + 100(y - x^2)^2$.
- **Yêu cầu đồ thị (`matplotlib`):**
  - Vẽ lưới đường đồng mức `plt.contour(X, Y, Z, levels=...)`.
  - Chồng các đường quỹ đạo `history` của: GD `fixed`, GD `decay`, GD `backtracking`, GD `fixed + momentum (0.8)`, và `newton_method` kèm chú giải số bước lặp và điểm đích $x^*$.

---

### 3.4. Giải bài toán tối ưu có ràng buộc đẳng thức bằng Nhân tử Lagrange

#### Công thức toán học
Xét bài toán tối ưu có $m$ ràng buộc đẳng thức:
$$\min_{x \in \mathbb{R}^d} f(x) \qquad \text{s.t. } g_i(x) = 0, \; i = 1, \dots, m$$
Lập hàm Lagrange:
$$\mathcal{L}(x, \lambda) = f(x) + \sum_{i=1}^m \lambda_i g_i(x) = f(x) + \lambda^T g(x)$$
Điều kiện cần bậc nhất (KKT cho ràng buộc đẳng thức):
$$\nabla_x \mathcal{L}(x, \lambda) = \nabla f(x) + J_g(x)^T \lambda = \mathbf{0}, \qquad g(x) = \mathbf{0}$$

Với lớp bài toán quan trọng trong ML — **bậc hai lồi chặt có ràng buộc đẳng thức tuyến tính** ($f(x) = \frac{1}{2} x^T Q x + c^T x$, $Q \succ 0$, $A x = b$, $A \in \mathbb{R}^{m \times d}$ đủ hạng hàng):
$$\begin{pmatrix} Q & A^T \\ A & \mathcal{O}_{m \times m} \end{pmatrix} \begin{pmatrix} x^* \\ \lambda^* \end{pmatrix} = \begin{pmatrix} -c \\ b \end{pmatrix}$$
Hệ tuyến tính $(d + m) \times (d + m)$ này được giải trực tiếp bằng `mlmath.ch1.inverse_gj` và `matrix_mul`.

#### Oracle kiểm chứng
1. **Tính tay:** $\min (x_1^2 + x_2^2)$ s.t. $x_1 + 2 x_2 = 5 \implies x^* = (1, 2)$, $\lambda^* = -2$, $f(x^*) = 5$.
2. **Thư viện chuẩn:** Đối chiếu với `scipy.optimize.minimize(..., method="SLSQP", constraints={"type": "eq", ...})` và kiểm tra điều kiện KKT $\|Q x^* + c + A^T \lambda^*\|_2 < 10^{-10}$, $\|A x^* - b\|_2 < 10^{-10}$.

---

### 3.5. `solve_qp_nearest_polytope(a, G, h)` — Quy hoạch toàn phương tìm điểm gần nhất trên đa diện lồi

#### Công thức toán học
Cho điểm $a \in \mathbb{R}^d$ và đa diện lồi đóng khác rỗng $\mathcal{P} = \{x \in \mathbb{R}^d : G x \le h\}$ ($G \in \mathbb{R}^{m \times d}$, $h \in \mathbb{R}^m$). Bài toán tìm hình chiếu Euclid của $a$ lên $\mathcal{P}$:
$$\min_{x \in \mathbb{R}^d} \frac{1}{2} \|x - a\|_2^2 \iff \min_{x \in \mathbb{R}^d} \frac{1}{2} x^T P x + q^T x \qquad \text{s.t. } G x \le h$$
trong đó $P = I_d \in \mathbb{R}^{d \times d}$ (xác định dương chặt $\implies$ bài toán lồi chặt, nghiệm duy nhất nếu $\mathcal{P} \neq \emptyset$) và $q = -a \in \mathbb{R}^d$.

- **Bộ giải:** Dùng `cvxopt.solvers.qp(P, q, G, h)` (hoặc fallback `scipy.optimize.minimize` với phương pháp `SLSQP` và ràng buộc bất đẳng thức `h - G @ x >= 0` nếu môi trường không cài sẵn `cvxopt`).

#### Đầu vào / Đầu ra
- **Đầu vào:**
  - `a: np.ndarray` — vector 1D kích thước `(d,)`.
  - `G: np.ndarray` — ma trận 2D kích thước `(m, d)`.
  - `h: np.ndarray` — vector 1D kích thước `(m,)`.
- **Đầu ra:** `np.ndarray` — vector 1D kích thước `(d,)`, kiểu `float64`, là điểm $x^* \in \mathcal{P}$ gần $a$ nhất.

#### Độ phức tạp
- **Thời gian:** Phụ thuộc bộ giải QP (điểm trong CVXOPT hoặc SLSQP, đa thức theo $d, m$).
- **Không gian:** $O(m d + d^2)$.

#### Điều kiện biên & Xử lý lỗi
1. `a.ndim != 1`, `G.ndim != 2`, `h.ndim != 1`, hoặc lệch chiều (`G.shape[1] != len(a)` hoặc `G.shape[0] != len(h)`), hoặc mảng rỗng / chứa `NaN`/`inf` $\rightarrow$ ném `ValueError`.
2. **Đa diện rỗng (infeasible):** Ví dụ $x \le 0$ và $-x \le -1$ ($x \ge 1$) $\rightarrow$ ném `ValueError`.
3. **Điểm $a$ nằm sẵn trong đa diện ($G a \le h$):** Kết quả trả về chính là $a$ ($\|x^* - a\|_2 = 0$).

#### Oracle kiểm chứng
1. **Hình chiếu lên hộp $[l, u]^d$:** Biểu diễn bằng $x \le u$ và $-x \le -l$; nghiệm khớp `np.clip(a, l, u)` với sai số `< 1e-6`.
2. **Hình chiếu lên nửa không gian $g^T x \le h_0$ (với $g^T a > h_0$):** Nghiệm đóng $x^* = a - \frac{g^T a - h_0}{\|g\|_2^2} g$.
3. **Điều kiện khả thi & tối ưu:** Kiểm tra $G x^* \le h + 10^{-6}$ và với mọi điểm thử $y \in \mathcal{P}$, $\|x^* - a\|_2 \le \|y - a\|_2 + 10^{-6}$.

---

## 4. Đặc tả nhóm Kiểm tra tính lồi & Quy hoạch tuyến tính trong `mlmath/ch5.py`

| Hàm | Công thức toán học | Đầu vào / Đầu ra | Biên & Lỗi (`ValueError`) | Oracle kiểm chứng |
| :--- | :--- | :--- | :--- | :--- |
| `is_convex_by_definition(f, bounds, n_trials=500, tol=1e-8, rng=None)` | Bất đẳng thức Jensen: $f(tx + (1-t)y) \le tf(x) + (1-t)f(y) + \mathrm{tol}$ trên `n_trials` cặp ngẫu nhiên | Vào: `f`, `bounds=(low, high)`, `n_trials >= 1`, `tol > 0`<br>Ra: `bool` | `low >= high`, lệch shape, `n_trials < 1`, `tol <= 0` | 6 hàm mẫu (2 lồi không chặt, 2 lồi chặt, 2 không lồi) |
| `is_convex_by_hessian(f, points, tol=1e-8)` | $H(x)$ tính bằng `ch3.numerical_hessian`; kiểm tra $H_{\mathrm{sym}} \succeq -\tau I$ qua `ch2.is_positive_definite_sylvester(H_sym / tau + I)` | Vào: `f`, `points` (1D hoặc 2D `(m, d)`), `tol > 0`<br>Ra: `bool` | `points` rỗng / `ndim > 2` / `NaN`, `tol <= 0` | Đối chiếu chéo với `is_convex_by_definition` và trị riêng `np.linalg.eigvalsh(H)` trong `tests/` |
| `solve_lp_standard(c, A_ub, b_ub, A_eq=None, b_eq=None)` | $\min_{x \ge 0} c^T x$ s.t. $A_{\mathrm{ub}} x \le b_{\mathrm{ub}}$, $A_{\mathrm{eq}} x = b_{\mathrm{eq}}$ (`scipy.optimize.linprog` HiGHS) | Vào: `c` `(n,)`, `A_ub`/`b_ub` (hoặc `None`), `A_eq`/`b_eq`<br>Ra: `dict` (`x`, `fun`, `success`, `status`, `message`) | Lệch kích thước, chỉ truyền 1 trong 2 `A_*/b_*`, `NaN`/`inf` | Nghiệm tính tay bài Nhà xuất bản (`2600` tại `(20, 60)`) và bài Vận tải đóng (`355`) |

---

## 5. Tổng hợp Oracle kiểm chứng độc lập
Mọi test trong `chapters/ch5_optimization/tests/` đối chiếu ít nhất 2 lớp oracle độc lập:
1. **Oracle giải tích (Tính tay):** Cực tiểu hàm bậc hai $x^* = Q^{-1} b$, nghiệm bài Lagrange $\min(x_1^2 + x_2^2)$ s.t. $x_1 + 2x_2 = 5$, hình chiếu lên hộp `np.clip` và nửa không gian, nghiệm 2 bài LP thực tế.
2. **Oracle thư viện chuẩn (SciPy / NumPy):** `scipy.optimize.minimize` (BFGS / SLSQP), `scipy.optimize.linprog`, `np.linalg.eigvalsh` (kiểm tra PSD của Hessian).
3. **Oracle điều kiện tối ưu (KKT & bất biến):** $\|\nabla f(x^*)\|_2 < \mathrm{tol}$, $f(x_{k+1}) \le f(x_k)$ với backtracking, tính khả thi $G x^* \le h$ và không mutate mảng đầu vào.

---

## 6. Tiêu chí hoàn thành (Definition of Done)
- [ ] Cài đặt đủ 6 hàm trong [ch5.py](../../mlmath/ch5.py) với đầy đủ type hints, docstring chuẩn `RULES.md`, không dùng hàm bị cấm.
- [ ] Có script trong `chapters/ch5_optimization/src/` minh họa: (a) 6 hàm lồi/lồi chặt/không lồi, (b) 2 bài LP thực tế, (c) đường đồng mức kèm quỹ đạo hội tụ GD & Newton, (d) bài toán nhân tử Lagrange và bài toán QP đa diện lồi.
- [ ] Toàn bộ unit test trong `chapters/ch5_optimization/tests/` chạy `pytest` pass 100%.
- [ ] Hoàn thiện `analysis.md`, `prompts.md` và cập nhật `PROMPT_LOG.md`.

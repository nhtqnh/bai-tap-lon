# Spec Chương 3: Giải tích Ma trận

Tài liệu này đặc tả đầy đủ công thức toán học, quy ước bố trí đạo hàm (mẫu số — denominator layout), đầu vào/đầu ra, điều kiện biên, ràng buộc thư viện và oracle kiểm chứng cho các hàm trong [ch3.py](../../mlmath/ch3.py) và các bài tập trong `chapters/ch3_matrix_calculus/src/`, bám sát giáo trình Chương 3 và tuân thủ [RULES.md](../../flow/RULES.md).

## 1. Mục tiêu
Cài đặt từ đầu bằng Python 3.10+ và NumPy (chỉ dùng mảng và các phép toán cơ bản; tái sử dụng `det_gauss` và `inverse_gj` từ `mlmath.ch1`, `is_positive_definite_sylvester` và `cholesky_decomposition` từ `mlmath.ch2`; **không** dùng thư viện tính đạo hàm tự động như PyTorch/JAX hay `np.linalg.*` trong phần cài đặt cốt lõi):
1. **Đạo hàm số (Numerical Gradient):** cài đặt bằng sai phân tiến $o(\delta)$ và sai phân trung tâm $o(\delta^2)$, hỗ trợ biến vector lẫn biến ma trận; vẽ đồ thị hội tụ sai số theo $\delta$ trên thang log–log để minh họa bậc $o(\delta)$, $o(\delta^2)$ và hiện tượng tăng sai số làm tròn khi $\delta$ quá nhỏ.
2. **Jacobian và Hessian tính bằng số** cho hàm nhiều biến.
3. **Bảng công thức đạo hàm giải tích cơ bản:** cài đặt ít nhất 8 (cụ thể 12+) hàm trong bảng trang 49 giáo trình (`a^T x`, `Ax`, `x^T A x`, `||x||_2^2`, `||Ax - b||_2^2`, `a^T x x^T b`, `trace(X)`, `trace(AX)`, `trace(X^T A X)`, `trace(A^T X B)`, `a^T X b`, `||X||_F^2`, `||AX - B||_F^2`, `det(X)`), kiểm tra tự động toàn bộ bảng bằng đạo hàm số và SymPy.
4. **Quy tắc tích và quy tắc chuỗi** theo đúng bố trí mẫu số của giáo trình (thứ tự nhân ma trận không giao hoán).
5. **Khai triển Taylor bậc 1 và bậc 2** cho hàm 2 biến (và tổng quát $n$ biến), kèm đồ thị sai số xấp xỉ khi điểm tiến gần tâm khai triển.

## 2. Quy ước bố trí đạo hàm (BẮT BUỘC theo giáo trình Chương 3)
1. **Hàm vô hướng biến vector** $f: \mathbb{R}^n \to \mathbb{R}$ (công thức 3.6–3.7, trang 42):
   $$\nabla f(x) \triangleq \begin{bmatrix} \frac{\partial f}{\partial x_1} \\ \vdots \\ \frac{\partial f}{\partial x_n} \end{bmatrix} \in \mathbb{R}^n, \qquad \nabla^2 f(x) \triangleq \left(\frac{\partial^2 f(x)}{\partial x_i \partial x_j}\right)_{n \times n} \in \mathbb{R}^{n \times n}.$$
   Trong NumPy, `grad` trả về mảng 1D `shape (n,)` và `hess` trả về mảng 2D đối xứng `shape (n, n)`.
2. **Hàm vô hướng biến ma trận** $f: \mathbb{R}^{m \times n} \to \mathbb{R}$ (công thức 3.8, trang 43):
   $$(\nabla_X f(X))_{ij} \triangleq \frac{\partial f(X)}{\partial x_{ij}} \in \mathbb{R}^{m \times n}$$
   có cùng kích thước `(m, n)` với $X$.
3. **Hàm giá trị vector — Jacobian bố trí mẫu số (Denominator layout)** $f: \mathbb{R}^m \to \mathbb{R}^n$ (công thức 3.9, trang 43):
   $$\nabla f(x) \triangleq \left[\frac{\partial f_j(x)}{\partial x_i}\right]_{m \times n} = \begin{pmatrix} \nabla f_1(x) & \nabla f_2(x) & \cdots & \nabla f_n(x) \end{pmatrix} \in \mathbb{R}^{m \times n}$$
   trong đó chỉ số hàng $i \in \{0, \dots, m-1\}$ ứng với thành phần biến đầu vào $x_i$, và chỉ số cột $j \in \{0, \dots, n-1\}$ ứng với thành phần đầu ra $f_j$.
   *(Lưu ý đối chiếu: Jacobian chuẩn kiểu tử số của NumPy/SymPy/JAX là chuyển vị $(\nabla f(x))^T$ kích thước $n \times m$.)*
4. **Quy tắc tích** (công thức 3.11, trang 44) cho $f, g: \mathbb{R}^m \to \mathbb{R}^k$:
   $$\nabla (f(x)^T g(x)) = (\nabla f(x)) \cdot g(x) + (\nabla g(x)) \cdot f(x) \in \mathbb{R}^m.$$
5. **Quy tắc chuỗi** (công thức 3.13, trang 44) cho $f: \mathbb{R}^m \to \mathbb{R}^k$, $g: \mathbb{R}^k \to \mathbb{R}^p$:
   $$\nabla_x g(f(x)) = \nabla_x f(x) \cdot \nabla_f g(f) \in \mathbb{R}^{m \times p}.$$
   Thứ tự nhân ma trận **không giao hoán**.
6. **Lưu ý lỗi đánh máy trong slide trang 48–49 đối với $\nabla_X \det(X)$:**
   Trang 48 viết $\nabla_X \det(X) = (X_{ij}) = (X^*)^T = \det(X) \cdot X^{-1}$. Theo định nghĩa $(\nabla_X \det X)_{ij} = \frac{\partial \det X}{\partial x_{ij}} = X_{ij}$ (phần phụ đại số), vì $X^{-1} = \frac{1}{\det X} X^* = \frac{1}{\det X} (X_{ij})^T$, nên công thức đúng phải có dấu chuyển vị:
   $$\nabla_X \det(X) = (X^*)^T = \det(X) \cdot (X^{-1})^T.$$
   Theo `RULES.md` mục 5.4, ta cài đặt đúng $\det(X) (X^{-1})^T$ và ghi rõ mâu thuẫn đánh máy của slide trong `analysis.md`.

## 3. Đặc tả chi tiết các hàm trong `mlmath/ch3.py`

### 3.1. Đạo hàm số, Jacobian số và Hessian số
1. `numerical_gradient_forward(f, x, delta=1e-5) -> np.ndarray`
   - Công thức (3.16): $\frac{\partial f}{\partial x_\alpha} \approx \frac{f(x + \delta e_\alpha) - f(x)}{\delta}$, sai số cắt cụt $O(\delta)$.
   - Hỗ trợ `x` 1D `(n,)` hoặc 2D `(m, n)` (duyệt qua `np.ndindex(x.shape)`), trả về bản sao cùng shape với `x`, không sửa `x` đầu vào.
   - Biên: `delta <= 0` hoặc `NaN/inf`, `x` rỗng hoặc `ndim == 0`, `f` trả về không hữu hạn $\implies$ `ValueError`.
2. `numerical_gradient_central(f, x, delta=1e-5) -> np.ndarray`
   - Công thức (3.18): $\frac{\partial f}{\partial x_\alpha} \approx \frac{f(x + \delta e_\alpha) - f(x - \delta e_\alpha)}{2\delta}$, sai số cắt cụt $O(\delta^2)$.
   - Hỗ trợ `x` 1D `(n,)` hoặc 2D `(m, n)`, không sửa `x` đầu vào.
3. `numerical_jacobian(f, x, delta=1e-5) -> np.ndarray`
   - Cho $f: \mathbb{R}^m \to \mathbb{R}^n$, `x` 1D shape `(m,)`, `f(x)` 1D shape `(n,)` (hoặc vô hướng xem như `(1,)` nếu trả 1D độ dài 1).
   - Trả về mảng shape `(m, n)` theo đúng bố trí mẫu số:
     $$J_{ij} = \frac{f_j(x + \delta e_i) - f_j(x - \delta e_i)}{2\delta}.$$
4. `numerical_hessian(f, x, delta=1e-4) -> np.ndarray`
   - Cho $f: \mathbb{R}^n \to \mathbb{R}$, `x` 1D shape `(n,)`.
   - Phần tử đường chéo ($i = j$):
     $$H_{ii} = \frac{f(x + \delta e_i) - 2 f(x) + f(x - \delta e_i)}{\delta^2}.$$
   - Phần tử ngoài chéo ($i \neq j$):
     $$H_{ij} = H_{ji} = \frac{f(x + \delta e_i + \delta e_j) - f(x + \delta e_i - \delta e_j) - f(x - \delta e_i + \delta e_j) + f(x - \delta e_i - \delta e_j)}{4\delta^2}.$$
   - Trả về ma trận đối xứng shape `(n, n)` với sai số $O(\delta^2)$.
- **Giới hạn ổn định số học:** Do dùng bước `delta=1e-4` cố định, khi $|x|$ rất lớn (ví dụ cỡ $7000$), phép sai phân bậc hai chịu sai số triệt tiêu chữ số có nghĩa và khuếch đại khi chia cho $\delta^2$ (sai số có thể lên tới $\sim 0.5$).
- **Oracle:** Sai số tương đối giữa `numerical_gradient_central` và giải tích $< 10^{-6}$ (thực tế $\sim 10^{-10}$ với $\delta = 10^{-5}$); `numerical_jacobian` khớp `(sympy_jacobian).T`; `numerical_hessian` khớp Hessian giải tích và đối xứng.

### 3.2. Bảng các đạo hàm giải tích (mục 3.6, trang 45–49)
Các hàm bắt buộc (8 hàm cốt lõi trong stub + các hàm mở rộng từ bảng trang 49):
1. `grad_linear(a)`: $f(x) = a^T x \implies \nabla f(x) = a$.
2. `grad_linear_map(A)`: $f(x) = A x \implies \nabla f(x) = A^T \in \mathbb{R}^{n \times m}$ ($A \in \mathbb{R}^{m \times n}$).
3. `grad_quadratic(A, x)`: $f(x) = x^T A x \implies \nabla f(x) = (A + A^T) x$.
4. `grad_norm_sq(x)`: $f(x) = \|x\|_2^2 = x^T x \implies \nabla f(x) = 2x$.
5. `grad_least_squares(A, x, b)`: $f(x) = \|Ax - b\|_2^2 \implies \nabla f(x) = 2 A^T (Ax - b)$.
6. `grad_bilinear_vec(a, x, b)`: $f(x) = (a^T x)(x^T b) \implies \nabla f(x) = (a b^T + b a^T) x$.
7. `grad_trace_x(X)`: $f(X) = \mathrm{trace}(X)$ ($X \in \mathbb{R}^{n \times n}$) $\implies \nabla_X f(X) = I_n$.
8. `grad_trace_ax(A)`: $f(X) = \mathrm{trace}(A X)$ ($A \in \mathbb{R}^{n \times m}, X \in \mathbb{R}^{m \times n}$) $\implies \nabla_X f(X) = A^T \in \mathbb{R}^{m \times n}$.
9. `grad_trace_xtax(A, X)`: $f(X) = \mathrm{trace}(X^T A X)$ ($A \in \mathbb{R}^{m \times m}, X \in \mathbb{R}^{m \times n}$) $\implies \nabla_X f(X) = (A + A^T) X$.
10. `grad_trace_axb(A, B)`: $f(X) = \mathrm{trace}(A^T X B)$ ($A \in \mathbb{R}^{m \times k}, X \in \mathbb{R}^{m \times n}, B \in \mathbb{R}^{n \times k}$) $\implies \nabla_X f(X) = A B^T \in \mathbb{R}^{m \times n}$.
11. `grad_bilinear(a, b)`: $f(X) = a^T X b$ ($a \in \mathbb{R}^m, b \in \mathbb{R}^n$) $\implies \nabla_X f(X) = a b^T \in \mathbb{R}^{m \times n}$.
12. `grad_frobenius_sq(X)`: $f(X) = \|X\|_F^2 = \mathrm{trace}(X^T X) \implies \nabla_X f(X) = 2 X$.
13. `grad_frobenius_axb(A, X, B)`: $f(X) = \|A X - B\|_F^2 \implies \nabla_X f(X) = 2 A^T (A X - B)$.
14. `grad_det(X, tol=1e-12)`: $f(X) = \det(X)$ ($X \in \mathbb{R}^{n \times n}$ khả nghịch) $\implies \nabla_X f(X) = \det(X) \cdot (X^{-1})^T$, tính bằng `det_gauss(X, tol=tol)` và `inverse_gj(X, tol=tol).T` từ `mlmath.ch1` (ném `ValueError` khi $|\det(X)| \le \text{tol}$).
- **Oracle:** Kiểm tra toàn bộ bảng tự động với `numerical_gradient_central` và `numerical_jacobian` (sai số tương đối $< 10^{-6}$ trên nhiều seed và kích thước $1\times 1$, chữ nhật, vuông) và đối chiếu SymPy.

### 3.3. Khai triển Taylor `taylor_approx_2d(f_val, grad, hess, delta_x, order=2)`
- **Công thức (3.19)–(3.20), trang 51:**
  - `order == 1`: $T_1(\Delta x) = f(x) + \nabla f(x)^T \Delta x$.
  - `order == 2`: $T_2(\Delta x) = f(x) + \nabla f(x)^T \Delta x + \frac{1}{2} \Delta x^T \nabla^2 f(x) \Delta x$.
- **Đầu vào/ra:** `f_val: float`, `grad: np.ndarray` `(n,)`, `hess: np.ndarray | None` `(n, n)`, `delta_x: np.ndarray` `(n,)`, `order in {1, 2}` $\to$ `float`.
- **Biên:** `order` không thuộc `{1, 2}`, sai shape giữa `grad`, `hess`, `delta_x`, `order == 2` mà `hess is None` $\implies$ `ValueError`.
- **Oracle:** VD7 trang 42 ($f(x_1, x_2) = x_1^2 - 2 x_1 x_2 + 2 x_2^2$ là đa thức bậc 2 nên xấp xỉ Taylor bậc 2 cho sai số $\approx 0$!); với hàm phi tuyến $f(x, y) = e^{0.5 x} \cos(y) + x^2 y$, sai số $|f(x + h) - T_1(h)| = O(\|h\|^2)$ và $|f(x + h) - T_2(h)| = O(\|h\|^3)$.

##### 3.4. Quy tắc tích và quy tắc chuỗi
1. `product_rule_grad(f_val, g_val, grad_f, grad_g) -> np.ndarray`:
    - Công thức (3.11): $\nabla(f(x)^T g(x)) = (\nabla f(x)) \cdot g(x) + (\nabla g(x)) \cdot f(x)$, với `f_val, g_val` shape `(k,)` và `grad_f, grad_g` shape `(m, k)` $\to$ trả về shape `(m,)`.
2. `chain_rule_grad(grad_f, grad_g) -> np.ndarray`:
    - Công thức (3.13): $\nabla_x g(f(x)) = \nabla_x f(x) \cdot \nabla_f g(f)$, với `grad_f` shape `(m, k)` và `grad_g` shape `(k,)` hoặc `(k, p)` $\to$ trả về shape `(m,)` hoặc `(m, p)`.

## 4. Đặc tả bài tập mẫu & 2 bài tự đặt (`chapters/ch3_matrix_calculus/src/`)
1. **Ví dụ mẫu & Đồ thị hội tụ (`demo_ch3.py`, `plot_convergence_taylor.py`):**
   - Tái hiện VD7–VD11 (gradient/Hessian bậc 2, $\|X\|_F^2$, Jacobian $f(x,y)$, quy tắc tích $\nabla(f^T g)$, quy tắc chuỗi $\nabla_x g(f(x))$).
   - Chạy kiểm tra tự động toàn bộ bảng đạo hàm cơ bản vs `numerical_gradient_central` & `numerical_jacobian`.
   - Vẽ 2 biểu đồ:
     1. `grad_error_vs_delta.png`: sai số `numerical_gradient_forward` $o(\delta)$ vs `numerical_gradient_central` $o(\delta^2)$ theo $\delta \in [10^{-12}, 10^{-1}]$ trên thang log–log (minh họa rõ điểm tối ưu $\delta \approx 10^{-5}$ và nhánh tăng sai số làm tròn khi $\delta \to 10^{-12}$).
     2. `taylor_error_2d.png`: sai số khai triển Taylor bậc 1 ($O(\|h\|^2)$) vs bậc 2 ($O(\|h\|^3)$) cho hàm 2 biến khi $\|h\| \to 0$.
2. **Bài tự đặt 1 (Cơ bản — `ex1_matrix_and_composite.py`):**
   - Phần A (Hàm ma trận $3 \times 3$): $f(X) = \frac{1}{2}\|A X - B\|_F^2 + \alpha\,\mathrm{trace}(X^T C X) + \beta \det(X)$ trên $X \in \mathbb{R}^{3 \times 3}$ khả nghịch; tính $\nabla_X f(X)$ giải tích kết hợp các hàm bảng đạo hàm và kiểm tra sai số $< 10^{-8}$ với `numerical_gradient_central`.
   - Phần B (Hàm hợp 3 tầng theo quy tắc chuỗi mẫu số): $h(x) = \|W_2 \tanh(W_1 x + b_1) + b_2 - y\|_2^2$ ($x \in \mathbb{R}^3$, tầng ẩn $4$ nút, đầu ra $\mathbb{R}^2$), tính $\nabla_x h(x) = \nabla_x z_1 \cdot \nabla_{z_1} a_1 \cdot \nabla_{a_1} z_2 \cdot \nabla_{z_2} \ell$, đối chiếu `numerical_gradient_central` và SymPy.
3. **Bài tự đặt 2 (Ứng dụng ML — `ex2_ml_loss_gradients.py`):**
   - **Ridge Regression:** $L(w) = \|X w - y\|_2^2 + \lambda \|w\|_2^2$ ($\lambda > 0$). Tính gradient bằng `grad_least_squares` + `grad_quadratic`, tính Hessian $H = 2 X^T X + 2 \lambda I$, xác nhận $H \succ 0$ bằng `is_positive_definite_sylvester` và `cholesky_decomposition` từ `mlmath.ch2`, giải $H w^* = 2 X^T y$ bằng Cholesky thế xuôi/ngược tự cài, kiểm tra $\|\nabla L(w^*)\|_\infty < 10^{-10}$ và đối chiếu `np.linalg.solve`.
   - **Binary Logistic Regression (L2):** $L(w) = -\frac{1}{n}\sum_{i=1}^n [y_i \log \sigma(x_i^T w) + (1 - y_i)\log(1 - \sigma(x_i^T w))] + \frac{\lambda}{2}\|w\|_2^2$. Cài ổn định số học (log-sum-exp / `log1p`), tính gradient giải tích $\frac{1}{n} X^T (\sigma(Xw) - y) + \lambda w$ và Hessian $\frac{1}{n} X^T \mathrm{diag}(p(1-p)) X + \lambda I$, kiểm chứng với `numerical_gradient_central` ($< 10^{-7}$), `numerical_hessian` ($< 10^{-6}$) và `is_positive_definite_sylvester`.

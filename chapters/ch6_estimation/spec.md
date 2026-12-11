[spec.md](https://github.com/user-attachments/files/36226020/spec.md)
# Spec Chương 6: Đặc trưng mẫu, Khoảng tin cậy, OLS, MLE và MAP

Tài liệu này đặc tả đầy đủ công thức toán học, đầu vào/đầu ra, điều kiện biên, ràng buộc thư viện và oracle kiểm chứng cho các hàm trong [ch6.py](../../mlmath/ch6.py), tuân thủ [RULES.md](../../flow/RULES.md) và cấu trúc chuẩn tương tự [spec.md Chương 1](../ch1_linear_algebra/spec.md).

---

## 1. Mục tiêu
Xây dựng từ đầu các phương pháp thống kê và ước lượng tham số cốt lõi trong Machine Learning bằng Python 3.10+ và NumPy, đồng thời tái sử dụng các module đã cài đặt ở các chương trước:
1. **Các đặc trưng mẫu & Khoảng tin cậy (KTC):** Trung bình mẫu, phương sai mẫu (có chệch $S^2$ và không chệch $S'^2$), thống kê dữ liệu phân nhóm, ma trận hiệp phương sai mẫu, các KTC cho trung bình ($\sigma$ đã biết / chưa biết), tỷ lệ, phương sai, và mô phỏng độ phủ Monte Carlo ($\ge 10{,}000$ lần lặp).
2. **Hồi quy tuyến tính OLS (Ordinary Least Squares):**
   - OLS đơn giản $f(x) = a + bx$ bằng công thức đóng.
   - OLS tổng quát qua phương trình chuẩn $w = (X^T X)^{-1} X^T y$, **tái sử dụng** phép toán ma trận và `inverse_gj` từ Chương 1 (`mlmath.ch1`), kiểm chứng điểm dừng bằng gradient từ Chương 3 (`mlmath.ch3`), và đối chiếu với `np.polyfit` / `np.linalg.lstsq`.
3. **Ước lượng hợp lý cực đại (MLE):**
   - Phân phối chuẩn 1 chiều $\mathcal{N}(\mu, \sigma^2)$, chuẩn nhiều chiều $\mathcal{N}_k(\mu, \Lambda)$, phân phối Categorical, và phân phối rời rạc Poisson (kèm đối chiếu tối ưu hóa số từ Chương 5 `mlmath.ch5`).
4. **Ước lượng hậu nghiệm cực đại (MAP):**
   - Mô hình liên hợp Beta–Bernoulli và kịch bản thực nghiệm minh họa ảnh hưởng của phân phối tiên nghiệm khi kích thước mẫu $n$ nhỏ so với $n$ lớn.

---

## 2. Quy ước chung & Ràng buộc toàn chương
- **Kiểu dữ liệu:**
  - Mặc định chuyển các mảng số thực đầu vào về `np.ndarray` kiểu `np.float64` (`np.array(..., dtype=np.float64, copy=True)`).
  - Vector dữ liệu 1D có `shape == (n,)`, ma trận dữ liệu $X$ có `shape == (n, k)` ($n$ quan sát, $k$ đặc trưng).
- **Tính bất biến (Immutability):** Không làm thay đổi (in-place) mảng đầu vào do người dùng truyền vào; luôn tạo bản sao trước khi tính toán.
- **Thư viện được phép / bị cấm trong `mlmath/ch6.py`:**
  - Tuyệt đối **không** dùng `@`, `np.dot`, `np.matmul`, `np.einsum`, `np.linalg.inv`, `np.linalg.det`, `np.linalg.lstsq`, `np.polyfit`, `np.cov`, `scipy.stats.linregress` trong phần cài đặt thuật toán của `mlmath/ch6.py`.
  - **Tái sử dụng liên chương được phép:** Dùng `transpose`, `matrix_mul`, `inverse_gj` từ `mlmath.ch1` cho `ols_general` (và các phép toán ma trận ở chuẩn nhiều chiều nếu cần). Dùng `scipy.stats.norm.ppf`, `scipy.stats.t.ppf`, `scipy.stats.chi2.ppf` để tra phân vị trong các hàm KTC.
  - Trong `tests/`, được phép dùng `np.mean`, `np.var`, `np.cov`, `np.polyfit`, `np.linalg.lstsq`, `scipy.stats`, `mlmath.ch3.grad_least_squares`, `mlmath.ch5.gradient_descent` / `newton_method` làm **oracle đối chiếu độc lập**.
- **Xử lý lỗi chuẩn:** Mọi đầu vào sai số chiều (`ndim`), lệch kích thước, mẫu rỗng, độ tin cậy `confidence` không nằm trong $(0, 1)$, `side` không hợp lệ, `tol <= 0`, số đếm âm hoặc ma trận $X^T X$ suy biến đều phải ném `ValueError` với thông báo rõ ràng.

---

## 3. Đặc tả chi tiết các thuật toán cốt lõi: OLS, MLE và MAP

### 3.1. `ols_simple(x, y)` — Hồi quy tuyến tính đơn giản $f(x) = a + bx$

#### Công thức toán học
Cho $n$ cặp quan sát $(x_i, y_i) \in \mathbb{R}^2$ ($i = 0, \dots, n-1$). Tìm $(a, b)$ tối thiểu hóa tổng bình phương phần dư $L(a, b) = \sum_{i=0}^{n-1} (y_i - (a + b x_i))^2$. Đặt $\bar{x} = \frac{1}{n}\sum_{i=0}^{n-1} x_i$ và $\bar{y} = \frac{1}{n}\sum_{i=0}^{n-1} y_i$:
$$b = \frac{\sum_{i=0}^{n-1} (x_i - \bar{x})(y_i - \bar{y})}{\sum_{i=0}^{n-1} (x_i - \bar{x})^2}, \qquad a = \bar{y} - b\,\bar{x}$$

#### Đầu vào / Đầu ra
- **Đầu vào:**
  - `x: np.ndarray` — mảng 1D kích thước `(n,)`, kiểu số thực.
  - `y: np.ndarray` — mảng 1D kích thước `(n,)`, kiểu số thực.
- **Đầu ra:** `tuple[float, float]` — bộ `(a, b)` với `a` là hệ số chặn (intercept) và `b` là hệ số góc (slope).

#### Độ phức tạp
- **Thời gian:** $O(n)$.
- **Không gian:** $O(n)$ (bản sao chuẩn hóa `float64`).

#### Điều kiện biên & Xử lý lỗi
1. `x.ndim != 1` hoặc `y.ndim != 1` hoặc `len(x) != len(y)` $\rightarrow$ ném `ValueError`.
2. `len(x) < 2` $\rightarrow$ ném `ValueError` (cần tối thiểu 2 điểm phân biệt để xác định đường thẳng).
3. Mẫu số $\sum_{i=0}^{n-1} (x_i - \bar{x})^2 \le 10^{-12}$ (mọi giá trị `x_i` trùng nhau) $\rightarrow$ ném `ValueError` do đường thẳng suy biến thẳng đứng.
4. Dữ liệu thẳng hàng tuyệt đối ($y_i = a_0 + b_0 x_i$) $\rightarrow$ khôi phục chính xác $(a_0, b_0)$.
5. Dữ liệu có `NaN` hoặc `inf` $\rightarrow$ ném `ValueError`.

#### Oracle kiểm chứng
1. **Tính tay:** Với $x = [1, 2, 3]$, $y = [2, 3, 5] \implies \bar{x} = 2,\; \bar{y} = \frac{10}{3},\; b = \frac{3}{2} = 1.5,\; a = \frac{10}{3} - 3 = \frac{1}{3}$.
2. **Thư viện chuẩn:** Đối chiếu `(b, a)` với `np.polyfit(x, y, 1)` và `scipy.stats.linregress(x, y)` (sai số `< 1e-10`).
3. **Tính chất đại số / Gradient:** Tổng phần dư $\sum (y_i - (a + bx_i)) = 0$ và trực giao với $x$: $\sum x_i(y_i - (a + bx_i)) = 0$.

---

### 3.2. `ols_general(X, y)` — OLS tổng quát qua phương trình chuẩn

#### Công thức toán học
Cho ma trận thiết kế $X \in \mathbb{R}^{n \times d}$ và vector mục tiêu $y \in \mathbb{R}^n$. Bài toán tối thiểu hóa:
$$J(w) = \|X w - y\|_2^2 = \sum_{i=0}^{n-1} \left(\sum_{j=0}^{d-1} X_{ij} w_j - y_i\right)^2$$
Lấy gradient theo $w$ (liên kết Chương 3: $\nabla_w J(w) = 2 X^T (X w - y)$) và đặt bằng $0$ thu được phương trình chuẩn:
$$(X^T X) w = X^T y \implies w^* = (X^T X)^{-1} X^T y$$

**Yêu cầu liên kết liên chương:**
- Dùng `mlmath.ch1.transpose(X)`, `mlmath.ch1.matrix_mul(...)` và `mlmath.ch1.inverse_gj(...)` để tính $(X^T X)^{-1} X^T y$ (chuyển `y` thành ma trận cột `(n, 1)` rồi ép kết quả về vector 1D `(d,)`).

#### Đầu vào / Đầu ra
- **Đầu vào:**
  - `X: np.ndarray` — mảng 2D kích thước `(n, d)`, chuyển về `float64`. *(Lưu ý: Người dùng tự thêm cột `1` vào `X` nếu muốn có hệ số chặn).*
  - `y: np.ndarray` — mảng 1D kích thước `(n,)`, chuyển về `float64`.
- **Đầu ra:** `np.ndarray` — vector 1D kích thước `(d,)`, kiểu `float64`, là vector tham số ước lượng $w^*$.

#### Độ phức tạp
- **Thời gian:** $O(n d^2 + d^3)$ ($O(n d^2)$ tính $X^T X$ và $O(d^3)$ nghịch đảo bằng Gauss–Jordan).
- **Không gian:** $O(n d + d^2)$.

#### Điều kiện biên & Xử lý lỗi
1. `X.ndim != 2` hoặc `y.ndim != 1` hoặc `X.shape[0] != y.shape[0]` $\rightarrow$ ném `ValueError`.
2. `n == 0` hoặc `d == 0` hoặc `n < d` (hệ thiếu phương trình, $X^T X$ chắc chắn suy biến) $\rightarrow$ ném `ValueError`.
3. Ma trận $X$ có các cột phụ thuộc tuyến tính (đa cộng tuyến hoàn hảo, $\det(X^T X) = 0$) $\rightarrow$ `inverse_gj` ném `ValueError`.
4. Trường hợp $d = 2$ với cột đầu toàn $1$ (tức $X = [\mathbf{1},\; x]$): kết quả `[a, b]` phải trùng khớp với `ols_simple(x, y)`.
5. Không sửa mảng `X` và `y` đầu vào.

#### Oracle kiểm chứng
1. **Đối chiếu thư viện chuẩn:** So sánh với `np.linalg.lstsq(X, y, rcond=None)[0]` (sai số `< 1e-9`) và đối chiếu với `np.polyfit` khi $X$ là ma trận Vandermonde bậc 1 hoặc bậc $p$.
2. **Oracle liên chương (Chương 3 — Gradient):** Dùng `grad_least_squares(X, w, y)` từ `mlmath.ch3` kiểm tra điều kiện tối ưu bậc nhất: $\|2 X^T (X w^* - y)\|_\infty < 10^{-8}$.
3. **Oracle liên hệ với `ols_simple`:** Với $X = [\mathbf{1}, x]$, nghiệm `(w[0], w[1])` khớp `(a, b)` của `ols_simple(x, y)`.

---

### 3.3. `mle_normal_1d(x)` — Ước lượng MLE cho phân phối chuẩn 1 chiều

#### Công thức toán học
Cho mẫu i.i.d. $x = (x_0, \dots, x_{n-1})$ sinh từ $\mathcal{N}(\mu, \sigma^2)$ ($\sigma^2 > 0$). Hàm log-likelihood:
$$\ell(\mu, \sigma^2) = -\frac{n}{2}\ln(2\pi) - \frac{n}{2}\ln(\sigma^2) - \frac{1}{2\sigma^2}\sum_{i=0}^{n-1}(x_i - \mu)^2$$
Giải hệ $\frac{\partial \ell}{\partial \mu} = 0$ và $\frac{\partial \ell}{\partial \sigma^2} = 0$:
$$\hat{\mu}_{\mathrm{MLE}} = \bar{x} = \frac{1}{n}\sum_{i=0}^{n-1} x_i, \qquad \hat{\sigma}^2_{\mathrm{MLE}} = S^2 = \frac{1}{n}\sum_{i=0}^{n-1} (x_i - \bar{x})^2$$

#### Đầu vào / Đầu ra
- **Đầu vào:** `x: np.ndarray` — mảng 1D kích thước `(n,)`, $n \ge 1$.
- **Đầu ra:** `tuple[float, float]` — bộ `(\hat{\mu}, \hat{\sigma}^2)` với $\hat{\sigma}^2 = S^2$ (chia cho $n$, **không** chia $n-1$).

#### Độ phức tạp
- **Thời gian:** $O(n)$.
- **Không gian:** $O(n)$.

#### Điều kiện biên & Xử lý lỗi
1. `x.ndim != 1` hoặc `len(x) == 0` hoặc chứa `NaN`/`inf` $\rightarrow$ ném `ValueError`.
2. Mẫu chỉ có 1 phần tử ($n = 1$): $\hat{\mu} = x_0$, $\hat{\sigma}^2 = 0.0$ (hoặc ném `ValueError` nếu xét phân phối chuẩn không suy biến $\sigma^2 > 0$; quy ước theo docstring `ch6.py`: cho phép trả về `(x[0], 0.0)` với $n \ge 1$ vì $S^2$ xác định với mọi $n \ge 1$, đồng thời ghi chú trường hợp suy biến trong test).
3. Mọi phần tử bằng nhau $\rightarrow$ $(\text{const}, 0.0)$.

#### Oracle kiểm chứng
1. **Tính tay:** $x = [1, 2, 3, 4] \implies \hat{\mu} = 2.5,\; \hat{\sigma}^2 = \frac{2.25 + 0.25 + 0.25 + 2.25}{4} = 1.25$.
2. **Thư viện chuẩn:** So sánh với `(float(np.mean(x)), float(np.var(x, ddof=0)))`.
3. **Oracle tối ưu số (Chương 5):** Tối thiểu hóa hàm log-likelihood âm $f(\mu, \eta) = -\ell(\mu, e^\eta)$ bằng `gradient_descent` hoặc `newton_method` (`mlmath.ch5`) và đối chiếu nghiệm $(\hat{\mu}, e^{\hat{\eta}})$ với $(\hat{\mu}_{\mathrm{MLE}}, \hat{\sigma}^2_{\mathrm{MLE}})$.

---

### 3.4. `mle_normal_multivariate(X)` — Ước lượng MLE cho phân phối chuẩn nhiều chiều

#### Công thức toán học
Cho $n$ vector quan sát i.i.d. $x^{(0)}, \dots, x^{(n-1)} \in \mathbb{R}^k$ (tạo thành ma trận $X \in \mathbb{R}^{n \times k}$) từ $\mathcal{N}_k(\mu, \Lambda)$ với $\Lambda \succ 0$:
$$\ell(\mu, \Lambda) = -\frac{nk}{2}\ln(2\pi) - \frac{n}{2}\ln\det(\Lambda) - \frac{1}{2}\sum_{i=0}^{n-1}(x^{(i)} - \mu)^T \Lambda^{-1} (x^{(i)} - \mu)$$
Nghiệm MLE đóng:
$$\hat{\mu}_{\mathrm{MLE}} = \frac{1}{n}\sum_{i=0}^{n-1} x^{(i)} \in \mathbb{R}^k, \qquad \hat{\Lambda}_{\mathrm{MLE}} = \frac{1}{n} \sum_{i=0}^{n-1} (x^{(i)} - \hat{\mu}_{\mathrm{MLE}})(x^{(i)} - \hat{\mu}_{\mathrm{MLE}})^T \in \mathbb{R}^{k \times k}$$
Dưới dạng ma trận quy tâm $X_c = X - \mathbf{1}_n \hat{\mu}_{\mathrm{MLE}}^T$:
$$\hat{\Lambda}_{\mathrm{MLE}} = \frac{1}{n} X_c^T X_c$$

#### Đầu vào / Đầu ra
- **Đầu vào:** `X: np.ndarray` — mảng 2D kích thước `(n, k)` ($n \ge 1$, $k \ge 1$).
- **Đầu ra:** `tuple[np.ndarray, np.ndarray]` — `(\hat{\mu}, \hat{\Lambda})` với `mu_hat.shape == (k,)` và `Lambda_hat.shape == (k, k)`, kiểu `float64`.

#### Độ phức tạp
- **Thời gian:** $O(n k^2)$.
- **Không gian:** $O(n k + k^2)$.

#### Điều kiện biên & Xử lý lỗi
1. `X.ndim != 2` hoặc `X.shape[0] == 0` hoặc `X.shape[1] == 0` hoặc chứa `NaN`/`inf` $\rightarrow$ ném `ValueError`.
2. $k = 1$ (`shape == (n, 1)`): kết quả phải khớp với `mle_normal_1d(X[:, 0])`.
3. $n = 1$: $\hat{\mu} = X[0]$, $\hat{\Lambda} = \mathcal{O}_{k \times k}$.
4. Không sửa mảng `X` đầu vào; ma trận $\hat{\Lambda}$ thu được phải đối xứng ($\hat{\Lambda} = \hat{\Lambda}^T$) và nửa xác định dương.

#### Oracle kiểm chứng
1. **Thư viện chuẩn:** So sánh $\hat{\mu}$ với `np.mean(X, axis=0)` và $\hat{\Lambda}$ với `np.cov(X, rowvar=False, ddof=0)` (lưu ý `np.cov` trả về mảng 0D nếu $k = 1$, cần ép `np.atleast_2d`).
2. **Tính chất cấu trúc:** Dùng `is_symmetric(Lambda_hat)` (Chương 1) cho kết quả `True`, và các trị riêng của $\hat{\Lambda}$ đều $\ge -10^{-12}$.
3. **Liên hệ 1D:** Khi $k = 1$, $\hat{\mu}[0] = \hat{\mu}_{1D}$ và $\hat{\Lambda}[0, 0] = \hat{\sigma}^2_{1D}$.

---

### 3.5. `mle_categorical(counts)` — Ước lượng MLE cho phân phối Categorical

#### Công thức toán học
Cho $n$ phép thử độc lập thuộc $K$ hạng mục rời rạc, với số lần xuất hiện từng hạng mục là $c = (c_0, \dots, c_{K-1})$ ($c_i \ge 0$, $n = \sum_{i=0}^{K-1} c_i > 0$). Hàm log-likelihood dưới ràng buộc $\sum_{i=0}^{K-1} \lambda_i = 1$, $\lambda_i \ge 0$:
$$\ell(\lambda) = \sum_{i=0}^{K-1} c_i \ln \lambda_i$$
Dùng nhân tử Lagrange $\mathcal{L}(\lambda, \nu) = \sum_{i=0}^{K-1} c_i \ln \lambda_i - \nu\left(\sum_{i=0}^{K-1} \lambda_i - 1\right)$, đạo hàm theo $\lambda_i$ bằng $0$ cho:
$$\hat{\lambda}_i = \frac{c_i}{n}, \quad \forall i \in \{0, \dots, K-1\}$$

#### Đầu vào / Đầu ra
- **Đầu vào:** `counts: np.ndarray` — mảng 1D kích thước `(K,)` chứa các giá trị không âm ($c_i \ge 0$, tổng $n > 0$).
- **Đầu ra:** `np.ndarray` — mảng 1D kích thước `(K,)`, kiểu `float64`, thỏa $\hat{\lambda}_i \ge 0$ và $\sum_{i=0}^{K-1} \hat{\lambda}_i = 1.0$.

#### Độ phức tạp
- **Thời gian:** $O(K)$.
- **Không gian:** $O(K)$.

#### Điều kiện biên & Xử lý lỗi
1. `counts.ndim != 1` hoặc `len(counts) == 0` $\rightarrow$ ném `ValueError`.
2. Có phần tử âm (`c_i < 0`) hoặc không phải số thực/nguyên hữu hạn (`NaN`/`inf`) $\rightarrow$ ném `ValueError`.
3. Tổng `sum(counts) <= 0` (toàn số $0$) $\rightarrow$ ném `ValueError` vì không có quan sát nào.
4. Có hạng mục không xuất hiện ($c_i = 0$, nhưng $\sum c_j > 0$) $\rightarrow$ $\hat{\lambda}_i = 0.0$ hợp lệ.
5. $K = 1$ với `counts = [5]` $\rightarrow$ trả về `[1.0]`.

#### Oracle kiểm chứng
1. **Tính tay:** `counts = [10, 20, 30, 40]` $\implies \hat{\lambda} = [0.1, 0.2, 0.3, 0.4]$.
2. **Oracle tối ưu số (Chương 5):** Tham số hóa softmax $\lambda_i(z) = \frac{e^{z_i}}{\sum_j e^{z_j}}$ với $z_0 = 0$ (hoặc $\sum z_j = 0$), cực tiểu hóa $-\sum_i c_i \ln \lambda_i(z)$ bằng `gradient_descent` (`mlmath.ch5`) và đối chiếu $\lambda(z^*)$ với $\hat{\lambda}_{\mathrm{MLE}}$ (trên các lớp có $c_i > 0$).

---

### 3.6. `mle_poisson(x)` — Ước lượng MLE cho phân phối rời rạc Poisson

*(Ngoài phân phối rời rạc Poisson có sẵn trong `mlmath/ch6.py`, trong phần kiểm thử và `src/` đối chiếu thêm tối ưu số Chương 5 cho cả phân phối rời rạc Poisson và kiểm tra liên kết MLE hàm mũ / chuẩn 1D).*

#### Công thức toán học
Cho mẫu i.i.d. $x = (x_0, \dots, x_{n-1})$ sinh từ $\mathrm{Poisson}(\lambda)$ với $x_i \in \mathbb{Z}_{\ge 0}$, $\lambda > 0$:
$$\ell(\lambda) = \sum_{i=0}^{n-1} \left(x_i \ln \lambda - \lambda - \ln(x_i!)\right)$$
Giải phương trình đạo hàm bậc nhất:
$$\frac{d\ell}{d\lambda} = \frac{\sum_{i=0}^{n-1} x_i}{\lambda} - n = 0 \implies \hat{\lambda}_{\mathrm{MLE}} = \bar{x} = \frac{1}{n}\sum_{i=0}^{n-1} x_i$$
Kiểm tra điều kiện cực đại: $\frac{d^2\ell}{d\lambda^2} = -\frac{\sum_{i=0}^{n-1} x_i}{\lambda^2} < 0$ (với $\sum x_i > 0$).

#### Đầu vào / Đầu ra
- **Đầu vào:** `x: np.ndarray` — mảng 1D kích thước `(n,)` chứa các số nguyên không âm ($x_i \ge 0$).
- **Đầu ra:** `float` — giá trị $\hat{\lambda}_{\mathrm{MLE}} = \bar{x} \ge 0$.

#### Độ phức tạp
- **Thời gian:** $O(n)$.
- **Không gian:** $O(n)$.

#### Điều kiện biên & Xử lý lỗi
1. `x.ndim != 1` hoặc `len(x) == 0` hoặc chứa `NaN`/`inf` $\rightarrow$ ném `ValueError`.
2. Có phần tử âm (`x_i < 0`) hoặc không phải số nguyên (ví dụ `1.5`, kiểm tra `not np.all(x == np.floor(x))`) $\rightarrow$ ném `ValueError`.
3. Mọi $x_i = 0$ $\rightarrow$ trả về `0.0` (nghiệm giới hạn biên $\lambda \to 0^+$).

#### Oracle kiểm chứng
1. **Tính tay:** $x = [0, 1, 2, 2, 5] \implies \hat{\lambda} = \frac{10}{5} = 2.0$.
2. **Thư viện chuẩn:** Đối chiếu với `float(np.mean(x))`.
3. **Oracle tối ưu số (Chương 5):** Với $\sum x_i > 0$, tham số hóa $\lambda = e^\theta$ và dùng `gradient_descent` hoặc `newton_method` (`mlmath.ch5`) cực tiểu hóa $g(\theta) = n e^\theta - (\sum x_i)\theta$; đối chiếu $e^{\theta^*}$ với $\hat{\lambda}_{\mathrm{MLE}}$ (sai số `< 1e-6`).

---

### 3.7. `map_beta_bernoulli(m, n, alpha, beta)` — Ước lượng MAP mô hình Beta–Bernoulli

#### Công thức toán học
Xét $n$ phép thử Bernoulli độc lập với $m$ lần thành công ($0 \le m \le n$) và tiên nghiệm liên hợp $p \sim \mathrm{Beta}(\alpha, \beta)$ ($\alpha, \beta > 0$):
- Likelihood: $P(m \mid n, p) = \binom{n}{m} p^m (1 - p)^{n - m}$.
- Tiên nghiệm: $\pi(p) \propto p^{\alpha - 1}(1 - p)^{\beta - 1}$.
- Hậu nghiệm liên hợp: $p \mid (m, n) \sim \mathrm{Beta}(m + \alpha,\; n - m + \beta)$.
- Khi $m + \alpha > 1$ và $n - m + \beta > 1$, mật độ hậu nghiệm đạt cực đại nội miền duy nhất (mode) tại:
  $$\hat{p}_{\mathrm{MAP}} = \frac{m + \alpha - 1}{n + \alpha + \beta - 2}$$

**Liên hệ giữa MAP và MLE (ảnh hưởng của tiên nghiệm khi $n$ nhỏ vs $n$ lớn):**
Đặt $\hat{p}_{\mathrm{MLE}} = \frac{m}{n}$ và $p_0 = \frac{\alpha - 1}{\alpha + \beta - 2}$ (mode của tiên nghiệm khi $\alpha > 1, \beta > 1$). Khi đó:
$$\hat{p}_{\mathrm{MAP}} = \frac{n}{n + \alpha + \beta - 2}\,\hat{p}_{\mathrm{MLE}} + \frac{\alpha + \beta - 2}{n + \alpha + \beta - 2}\,p_0$$
- **Khi $n$ nhỏ:** Độ mạnh tiên nghiệm $(\alpha + \beta - 2)$ đáng kể so với $n$, nên $\hat{p}_{\mathrm{MAP}}$ bị kéo về phía $p_0$ và tránh ước lượng quá khích (ví dụ tung đồng xu $n = 3$ lần đều ngửa $\implies \hat{p}_{\mathrm{MLE}} = 1.0$ nhưng với $\alpha = \beta = 3$ thì $\hat{p}_{\mathrm{MAP}} = \frac{5}{7} \approx 0.714$).
- **Khi $n$ lớn ($n \to \infty$):** Trọng số $\frac{\alpha + \beta - 2}{n + \alpha + \beta - 2} \to 0$, nên $\hat{p}_{\mathrm{MAP}} \to \hat{p}_{\mathrm{MLE}} = \frac{m}{n}$ (dữ liệu lấn át tiên nghiệm).

#### Đầu vào / Đầu ra
- **Đầu vào:**
  - `m: int` — số lần thành công ($0 \le m \le n$, kiểu nguyên, không phải `bool`).
  - `n: int` — tổng số phép thử ($n \ge 1$, kiểu nguyên, không phải `bool`).
  - `alpha: float` — tham số tiên nghiệm Beta ($\alpha > 0$).
  - `beta: float` — tham số tiên nghiệm Beta ($\beta > 0$).
- **Đầu ra:** `float` — giá trị $\hat{p}_{\mathrm{MAP}} \in (0, 1)$.

#### Độ phức tạp
- **Thời gian:** $O(1)$.
- **Không gian:** $O(1)$.

#### Điều kiện biên & Xử lý lỗi
1. `m` hoặc `n` là `bool` hoặc không phải số nguyên (`int`/`np.integer`) $\rightarrow$ ném `ValueError`.
2. `n < 1` hoặc `m < 0` hoặc `m > n` $\rightarrow$ ném `ValueError`.
3. `alpha <= 0` hoặc `beta <= 0` hoặc không hữu hạn (`NaN`/`inf`) $\rightarrow$ ném `ValueError`.
4. Điều kiện tồn tại mode nội miền của công thức $\frac{m + \alpha - 1}{n + \alpha + \beta - 2}$: yêu cầu $m + \alpha > 1$ và $n - m + \beta > 1$ (đồng thời mẫu số $n + \alpha + \beta - 2 > 0$). Nếu không thỏa (ví dụ $\alpha = \beta = 1, m = 0$ hoặc $\alpha < 1$ dẫn đến mode suy biến ra biên $0$/$1$ hoặc mẫu số $\le 0$) $\rightarrow$ ném `ValueError` nêu rõ lý do không xác định mode nội miền.
5. Trường hợp $\alpha = \beta = 1$ (tiên nghiệm đều $\mathrm{Uniform}(0, 1)$) với $0 < m < n$: $\hat{p}_{\mathrm{MAP}} = \frac{m}{n} = \hat{p}_{\mathrm{MLE}}$.

#### Oracle kiểm chứng
1. **Tính tay:** $m = 3, n = 3, \alpha = 3, \beta = 3 \implies \hat{p}_{\mathrm{MAP}} = \frac{3 + 3 - 1}{3 + 3 + 3 - 2} = \frac{5}{7}$.
2. **Oracle tối ưu số / mật độ SciPy:** Điểm cực đại của `scipy.stats.beta.pdf(p, m + alpha, n - m + beta)` (hoặc cực tiểu hóa `-\ln \pi(p \mid m, n)`) trên $(0, 1)$ khớp $\hat{p}_{\mathrm{MAP}}$ với sai số `< 1e-7`.
3. **Tính chất hội tụ $n$ lớn:** Với tỷ lệ cố định $m/n = 0.7$, kiểm tra $|\hat{p}_{\mathrm{MAP}}(n=10) - 0.7| > |\hat{p}_{\mathrm{MAP}}(n=10000) - 0.7|$ và $|\hat{p}_{\mathrm{MAP}}(n=10000) - 0.7| < 10^{-3}$.

---

## 4. Đặc tả các hàm đặc trưng mẫu & khoảng tin cậy trong `mlmath/ch6.py`

| Hàm | Công thức toán học | Đầu vào / Đầu ra | Biên & Lỗi (`ValueError`) | Oracle kiểm chứng |
| :--- | :--- | :--- | :--- | :--- |
| `sample_mean(x)` | $\bar{x} = \frac{1}{n}\sum_{i=0}^{n-1} x_i$ | Vào: `x` 1D `(n,)`<br>Ra: `float` | `ndim != 1`, rỗng, `NaN`/`inf` | `np.mean(x)` |
| `sample_variance(x, unbiased=True)` | `unbiased=False`: $S^2 = \frac{1}{n}\sum (x_i - \bar{x})^2$<br>`unbiased=True`: $S'^2 = \frac{1}{n-1}\sum (x_i - \bar{x})^2$ | Vào: `x` 1D `(n,)`, `unbiased: bool`<br>Ra: `float` | `ndim != 1`, rỗng, `unbiased=True` với `n < 2`, `NaN`/`inf` | `np.var(x, ddof=0)` / `np.var(x, ddof=1)` |
| `sample_stats_grouped(midpoints, frequencies)` | $N = \sum n_j$, $\bar{x} = \frac{1}{N}\sum n_j x_j$,<br>$S^2 = \frac{1}{N}\sum n_j(x_j - \bar{x})^2$, $S'^2 = \frac{1}{N-1}\sum n_j(x_j - \bar{x})^2$ | Vào: `midpoints`, `frequencies` 1D cùng độ dài<br>Ra: `dict` gồm `"mean"`, `"var_biased"`, `"var_unbiased"` | Khác độ dài, rỗng, `frequencies < 0`, $N < 2$ | Bung thành mảng lặp `np.repeat(midpoints, frequencies)` rồi tính bằng `np.mean`/`np.var` |
| `sample_mean_and_cov_matrix(X)` | $\bar{x} = \frac{1}{n}\sum_{i=0}^{n-1} X_{i,:}$,<br>$\Sigma = \frac{1}{n-1} X_c^T X_c$ ($X_c = X - \mathbf{1}\bar{x}^T$) | Vào: `X` 2D `(n, k)`<br>Ra: `(\bar{x}, \Sigma)` shapes `(k,)`, `(k, k)` | `ndim != 2`, `n < 2` hoặc `k < 1`, `NaN`/`inf` | `np.mean(X, axis=0)` và `np.cov(X, rowvar=False, ddof=1)` |
| `ci_mean_known_var(x, sigma, confidence=0.95, side="two")` | $\alpha = 1 - \mathrm{confidence}$; `two`: $\bar{x} \pm z_{1-\alpha/2}\frac{\sigma}{\sqrt{n}}$;<br>`left`: $(\bar{x} - z_{1-\alpha}\frac{\sigma}{\sqrt{n}}, +\infty)$; `right`: $(-\infty, \bar{x} + z_{1-\alpha}\frac{\sigma}{\sqrt{n}})$ | Vào: `x` 1D `(n,)`, `sigma > 0`, `confidence in (0, 1)`, `side in {"two","left","right"}`<br>Ra: `tuple[float, float]` | `n < 1`, `sigma <= 0`, `confidence` ngoài `(0, 1)`, `side` sai | `scipy.stats.norm.interval` (khi `side="two"`) và tính tay bằng `norm.ppf` |
| `ci_mean_unknown_var(x, confidence=0.95, side="two")` | Thay $\sigma$ bằng $s' = \sqrt{S'^2}$ và $z$ bằng $t_{n-1}$ | Vào: `x` 1D `(n,)`, `confidence in (0, 1)`, `side`<br>Ra: `tuple[float, float]` | `n < 2`, `confidence` ngoài `(0, 1)`, `side` sai | `scipy.stats.t.interval(confidence, df=n-1, loc=mean, scale=sem)` |
| `ci_proportion(k, n, confidence=0.95, side="two")` | $\hat{p} = k/n$, $\mathrm{SE} = \sqrt{\frac{\hat{p}(1-\hat{p})}{n}}$; `two`: $\hat{p} \pm z_{1-\alpha/2}\mathrm{SE}$ (kẹp trong $[0, 1]$); `left`/`right` kẹp tương ứng | Vào: `k: int`, `n: int`, `confidence`, `side`<br>Ra: `tuple[float, float]` trong `[0, 1]` | `n < 1`, `k < 0` hoặc `k > n`, `k`/`n` là `bool` hoặc không nguyên, `confidence`/`side` sai | Công thức tính tay & kiểm chứng điều kiện biên $k=0, k=n$ |
| `ci_variance(x, confidence=0.95, side="two")` | `two`: $\left(\frac{(n-1)S'^2}{\chi^2_{n-1, 1-\alpha/2}}, \frac{(n-1)S'^2}{\chi^2_{n-1, \alpha/2}}\right)$;<br>`left`: $\left(\frac{(n-1)S'^2}{\chi^2_{n-1, 1-\alpha}}, +\infty\right)$; `right`: $\left(0.0, \frac{(n-1)S'^2}{\chi^2_{n-1, \alpha}}\right)$ | Vào: `x` 1D `(n,)`, `confidence`, `side`<br>Ra: `tuple[float, float]` | `n < 2`, `S'^2 == 0` hoặc `confidence`/`side` sai | Tính trực tiếp từ `scipy.stats.chi2.ppf` và kiểm tra tính bao phủ |
| `simulate_ci_coverage(true_mu, true_sigma, n, confidence=0.95, n_sim=10000)` | Sinh `n_sim` mẫu $\mathcal{N}(\mu, \sigma^2)$ cỡ $n$, tính KTC bằng `ci_mean_unknown_var` (hoặc `ci_mean_known_var`), trả về tỷ lệ $L \le \mu \le U$ | Vào: `true_mu`, `true_sigma > 0`, `n >= 2`, `confidence in (0, 1)`, `n_sim >= 10000`<br>Ra: `float` trong `[0, 1]` | `true_sigma <= 0`, `n < 2`, `n_sim < 10000`, `confidence` sai | Độ phủ thực nghiệm hội tụ về `confidence` với sai số $\le 0.015$ khi `n_sim = 10000` |

---

## 5. Đặc tả kịch bản thực nghiệm trong `chapters/ch6_estimation/src/`
Để đáp ứng yêu cầu thực nghiệm của Chương 6, cần xây dựng script minh họa trong `src/` thực hiện 3 thí nghiệm:
1. **OLS và liên kết liên chương:** Chạy `ols_simple` và `ols_general` (tái sử dụng `ch1.inverse_gj`), kiểm tra chuẩn gradient từ `ch3.grad_least_squares` $\approx 0$ và đối chiếu với `np.polyfit` / `np.linalg.lstsq`.
2. **MLE và đối chiếu tối ưu số Chương 5:** So sánh nghiệm đóng của `mle_normal_1d`, `mle_categorical`, `mle_poisson` với nghiệm tìm được bằng thuật toán `gradient_descent` / `newton_method` (`mlmath.ch5`) cực tiểu hóa hàm log-likelihood âm.
3. **Minh họa ảnh hưởng tiên nghiệm MAP Beta–Bernoulli ($n$ nhỏ vs $n$ lớn):**
   - Cố định tỷ lệ thành công thực nghiệm (ví dụ $p_{\mathrm{true}} = 0.7$) và thử nhiều tiên nghiệm $\mathrm{Beta}(\alpha, \beta)$ (ví dụ tiên nghiệm đều $(1, 1)$, tiên nghiệm thiên lệch $(2, 8)$ và $(8, 2)$).
   - Khảo sát $n \in \{5, 10, 30, 100, 500, 2000\}$, vẽ biểu đồ so sánh đường $\hat{p}_{\mathrm{MAP}}(n)$ với $\hat{p}_{\mathrm{MLE}}(n)$ (và mật độ hậu nghiệm tại $n$ nhỏ vs $n$ lớn) để chứng minh trực quan: **tiên nghiệm chi phối mạnh khi $n$ nhỏ và bị dữ liệu lấn át khi $n$ lớn**.

---

## 6. Tiêu chí hoàn thành (Definition of Done)
- [ ] Cài đặt đầy đủ 16 hàm trong [ch6.py](../../mlmath/ch6.py) theo từng bước nhỏ từ đặc tả này, có đủ type hints và docstring chuẩn (công thức, tham số, giá trị trả về, biên, độ phức tạp).
- [ ] `ols_general` tái sử dụng `mlmath.ch1` (không dùng `@`, `np.dot`, `np.linalg.inv`, `np.linalg.lstsq`, `np.polyfit`).
- [ ] Bộ test trong `chapters/ch6_estimation/tests/` có ít nhất 5 test case mỗi hàm cốt lõi (OLS, MLE, MAP), đối chiếu đầy đủ với `np.polyfit`, `np.linalg.lstsq`, `np.mean`/`np.var`/`np.cov`, `mlmath.ch3`, `mlmath.ch5`, `scipy.stats` và chạy `pytest` pass 100%.
- [ ] Có script thực nghiệm và biểu đồ minh họa ảnh hưởng tiên nghiệm MAP ($n$ nhỏ vs $n$ lớn) trong `chapters/ch6_estimation/src/`, ghi nhận phân tích vào `analysis.md` và cập nhật `prompts.md` + `PROMPT_LOG.md`.

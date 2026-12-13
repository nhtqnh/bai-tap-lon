[analysis.md](https://github.com/user-attachments/files/36284240/analysis.md)
[Uploading analysis.md…]()
# Phân tích & Đánh giá Chương 6 (`analysis.md`)

Tài liệu này tổng hợp các kết quả thực nghiệm đã chạy, giải thích nguyên nhân toán học của ước lượng chệch/không chệch, ý nghĩa của tiên nghiệm liên hợp và trạng thái hoàn thành Chương 6 theo [spec.md](spec.md) và [RULES.md](../../flow/RULES.md).

---# Phân tích & Đánh giá Chương 6 (`analysis.md`)

Tài liệu này tổng hợp các kết quả thực nghiệm đã chạy, giải thích nguyên nhân toán học của ước lượng chệch/không chệch, ý nghĩa của tiên nghiệm liên hợp và trạng thái hoàn thành Chương 6 theo [spec.md](spec.md) và [RULES.md](../../flow/RULES.md).

---

## 1. Thực nghiệm $S^2$ vs $S'^2$ & Nguyên nhân MLE phương sai bị chệch

### 1.1. Kết quả mô phỏng thực nghiệm (`demo_ch6_stats_ci.py`)
- **Thiết lập:** Chạy `.\.venv\Scripts\python.exe chapters\ch6_estimation\src\demo_ch6_stats_ci.py --n-sim 20000 --plot` ([demo_ch6_stats_ci.py](src/demo_ch6_stats_ci.py)), lấy $20{,}000$ mẫu độc lập từ $\mathcal{N}(\mu = 10.0, \sigma^2 = 4.0)$ với các cỡ mẫu $n \in \{5, 10, 20, 50\}$.

| Cỡ mẫu $n$ | $\mathbb{E}[S^2]$ mô phỏng (chia $n$) | Lý thuyết $\frac{n-1}{n}\sigma^2$ | $\mathbb{E}[S'^2]$ mô phỏng (chia $n-1$) | $\mathrm{Bias}(S^2)$ | $\mathrm{Bias}(S'^2)$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 5 | `3.2210` | `3.2000` | `4.0262` | `-0.7790` | `+0.0262` |
| 10 | `3.5971` | `3.6000` | `3.9968` | `-0.4029` | `-0.0032` |
| 20 | `3.8043` | `3.8000` | `4.0045` | `-0.1957` | `+0.0045` |
| 50 | `3.9178` | `3.9200` | `3.9978` | `-0.0822` | `-0.0022` |

![Chứng minh thực nghiệm: S^2 chệch và S'^2 không chệch](src/bias_variance_simulation.png)

### 1.2. Giải thích nguyên nhân MLE phương sai ($S^2$) bị chệch
Trong ước lượng hợp lý cực đại (MLE) cho phân phối chuẩn $\mathcal{N}(\mu, \sigma^2)$, nghiệm đóng cho phương sai là $\hat{\sigma}^2_{\mathrm{MLE}} = S^2 = \frac{1}{n}\sum_{i=1}^n (x_i - \bar{x})^2$. Sử dụng đồng nhất thức phân tách tổng bình phương:
$$\sum_{i=1}^n (x_i - \mu)^2 = \sum_{i=1}^n (x_i - \bar{x})^2 + n(\bar{x} - \mu)^2$$
Lấy kỳ vọng hai vế (với $\mathbb{E}[(x_i - \mu)^2] = \sigma^2$ và $\mathrm{Var}(\bar{x}) = \mathbb{E}[(\bar{x} - \mu)^2] = \frac{\sigma^2}{n}$):
$$n\sigma^2 = \mathbb{E}\left[\sum_{i=1}^n (x_i - \bar{x})^2\right] + n \cdot \frac{\sigma^2}{n} \implies \mathbb{E}\left[\sum_{i=1}^n (x_i - \bar{x})^2\right] = (n - 1)\sigma^2$$
Do đó:
$$\mathbb{E}[S^2] = \frac{n - 1}{n}\sigma^2 < \sigma^2, \qquad \mathbb{E}[S'^2] = \mathbb{E}\left[\frac{1}{n - 1}\sum_{i=1}^n (x_i - \bar{x})^2\right] = \sigma^2$$

- **Ý nghĩa trực giác (mất 1 bậc tự do):** Vì trung bình tổng thể $\mu$ chưa biết, MLE dùng trung bình mẫu $\bar{x}$ thay cho $\mu$. Bản thân $\bar{x}$ lại là điểm làm **cực tiểu hóa** hàm $\sum (x_i - c)^2$, nên $\sum (x_i - \bar{x})^2 \le \sum (x_i - \mu)^2$. Sự co hẹp này làm $S^2$ luôn **đánh giá thấp hơn** phương sai thực $\sigma^2$ một lượng đúng bằng $\frac{\sigma^2}{n}$.
- **Hiệu chỉnh Bessel ($n - 1$):** Chia cho $n - 1$ bù lại phần bị thiếu đó giúp $S'^2$ trở thành ước lượng **không chệch**. Khi $n \to \infty$, $\frac{n-1}{n} \to 1$ nên $S^2$ bị chệch ở mẫu nhỏ nhưng là ước lượng **tiệm cận không chệch**.

---

## 2. Kết quả Bài 1: Đặc trưng mẫu, Khoảng tin cậy & Mô phỏng độ phủ

Chạy thực nghiệm tại [solve_bai1_basic.py](src/solve_bai1_basic.py) trên $n = 25$ độ trễ (ms) và $n_{\mathrm{prop}} = 200$ ($k = 168$):

| Hạng mục | Kết quả (`mlmath.ch6`) | Giá trị kỳ vọng | Trạng thái |
| :--- | :--- | :--- | :---: |
| Trung bình mẫu `sample_mean` | `49.823200` | `49.823200` | **PASS** |
| Phương sai chệch $S^2$ (`unbiased=False`) | `16.578238` | `16.578238` | **PASS** |
| Phương sai không chệch $S'^2$ (`unbiased=True`) | `17.268998` | `17.268998` | **PASS** |
| KTC 95% trung bình (biết $\sigma = 5.0$) | `(47.863236, 51.783164)` | `(47.863236, 51.783164)` | **PASS** |
| KTC 95% trung bình (chưa biết $\sigma$, Student) | `(48.107853, 51.538547)` | `(48.107853, 51.538547)` | **PASS** |
| KTC 95% phương sai (Chi-square) | `(10.528786, 33.420766)` | `(10.528786, 33.420766)` | **PASS** |
| KTC 95% tỷ lệ ($k=168, n=200$) | `(0.789192, 0.890808)` | `(0.789192, 0.890808)` | **PASS** |
| Mô phỏng độ phủ (`n_sim=10000`, `conf=0.95`) | `0.951200` | trong `[0.935, 0.965]` | **PASS** |

Ngoài ra, trong [demo_ch6_stats_ci.py](src/demo_ch6_stats_ci.py) với `n = 25, n_sim = 10000`, độ phủ thực nghiệm đạt **`0.9019`** (mức `0.90`), **`0.9507`** (mức `0.95`) và **`0.9906`** (mức `0.99`), khẳng định KTC Student đạt đúng xác suất bao phủ danh nghĩa. Cả 7 trường hợp biên (`NaN`, `inf`, mảng rỗng, `confidence=1.0`, `side='invalid'`, `n_sim=500`, mảng hằng) đều ném `ValueError` đúng quy định.

---

## 3. Bài 2 (Ứng dụng ML): Bộ phân loại sinh Gaussian (QDA)

- **Cài đặt đã hoàn thành:**
  - Đã cài đặt `mle_categorical` và `mle_normal_multivariate` trong [ch6.py](../../mlmath/ch6.py) (tái sử dụng `transpose` và `matrix_mul` từ [ch1.py](../../mlmath/ch1.py)).
  - Đã xây dựng lớp `GaussianGenerativeClassifier` tại [solve_bai2_gda.py](src/solve_bai2_gda.py): ước lượng tiên nghiệm và $(\hat{\mu}_c, \hat{\Lambda}_c)$ bằng Chương 6; tính $\det(\hat{\Lambda}_c)$, $\hat{\Lambda}_c^{-1}$ và khoảng cách Mahalanobis bằng Chương 1 (`det_gauss`, `inverse_gj`, `matrix_mul`, `transpose`); kiểm chứng lồi dạng toàn phương bằng Chương 5 (`is_convex_by_hessian`); chuẩn hóa log-posterior bằng log-sum-exp và đối chiếu oracle `scipy.stats.multivariate_normal`.
- **Kết quả thực nghiệm trên [bai2_train.txt](src/data/bai2_train.txt) (90 mẫu) và [bai2_test.txt](src/data/bai2_test.txt) (15 mẫu):**
  - Tham số MLE khớp chính xác kỳ vọng cho cả 3 lớp (`prior = 0.3333` mỗi lớp; $\hat{\mu}_0 = [-0.0639, -0.1095]$, $\hat{\mu}_1 = [4.1238, 2.7018]$, $\hat{\mu}_2 = [0.4941, 5.0780]$) và cả 3 dạng toàn phương $q_c(x)$ đều đạt `is_convex_by_hessian = True`.
  - **Nhãn thật:** `[0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2]`
  - **Dự đoán:**   `[0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2]` (mẫu duy nhất bị nhầm là mẫu thứ 11 `(2.4957, 4.2817)` nằm ở vùng giao thoa giữa lớp 1 và lớp 2).
  - **Độ chính xác (Accuracy):** **`93.33%` (14/15)** — khớp hoàn toàn giá trị kỳ vọng; sai lệch xác suất hậu nghiệm cực đại so với oracle `scipy.stats.multivariate_normal` chỉ **`3.331e-16`**.

---

## 4. Ý nghĩa của Tiên nghiệm liên hợp (Conjugate Prior) trong MAP Beta–Bernoulli

Trong bài toán ước lượng tham số xác suất thành công $p \in (0, 1)$ của phân phối Bernoulli từ $m$ lần thành công trong $n$ phép thử, phân phối $\mathrm{Beta}(\alpha, \beta)$ là **tiên nghiệm liên hợp** với Likelihood Binomial/Bernoulli vì phân phối hậu nghiệm vẫn giữ nguyên dạng thuộc họ Beta:
$$p \sim \mathrm{Beta}(\alpha, \beta) \;\xrightarrow{\text{quan sát }(m, n)}\; p \mid (m, n) \sim \mathrm{Beta}(m + \alpha,\; n - m + \beta)$$
Khi $m + \alpha > 1$ và $n - m + \beta > 1$, ước lượng MAP có công thức đóng:
$$\hat{p}_{\mathrm{MAP}} = \frac{m + \alpha - 1}{n + \alpha + \beta - 2} = \frac{n}{n + \alpha + \beta - 2}\,\hat{p}_{\mathrm{MLE}} + \frac{\alpha + \beta - 2}{n + \alpha + \beta - 2}\,p_0 \qquad \left(p_0 = \frac{\alpha - 1}{\alpha + \beta - 2}\right)$$

**3 ý nghĩa thực tiễn quan trọng trong Machine Learning:**
1. **Đóng về giải tích & hiệu quả tính toán:** Không cần tích phân số phức tạp để tính hằng số chuẩn hóa của quy tắc Bayes; việc cập nhật niềm tin chỉ đơn giản là cộng thêm **số đếm giả (pseudo-counts)** $(\alpha - 1, \beta - 1)$ vào số lần thành công/thất bại quan sát được.
2. **Cập nhật trực tuyến (Online/Sequential Learning):** Hậu nghiệm sau tập dữ liệu thứ nhất có thể dùng trực tiếp làm tiên nghiệm cho tập dữ liệu tiếp theo mà không cần lưu lại toàn bộ dữ liệu cũ.
3. **Điều chuẩn (Regularization) khi $n$ nhỏ và hội tụ về MLE khi $n$ lớn:**
   - Khi $n$ nhỏ (ví dụ $n = 3, m = 3$), MLE cho kết quả cực đoan $\hat{p}_{\mathrm{MLE}} = 1.0$ (quá khớp vào mẫu nhỏ), còn MAP kéo ước lượng về phía mode tiên nghiệm $p_0$ giúp mô hình ổn định hơn (tương tự Laplace smoothing).
   - Khi $n \to \infty$, trọng số của tiên nghiệm $\frac{\alpha + \beta - 2}{n + \alpha + \beta - 2} \to 0$, nên $\hat{p}_{\mathrm{MAP}} \to \hat{p}_{\mathrm{MLE}}$ — dữ liệu thực tế lấn át giả định ban đầu.

---

## 5. Kiểm chứng tự động (`pytest`) & Công việc còn lại của Chương 6

- **Kết quả `pytest` hiện tại:** `.\.venv\Scripts\python.exe -m pytest -v` $\rightarrow$ **36/36 test PASS** (gồm 11 test ở [test_ch6_stats_ci.py](tests/test_ch6_stats_ci.py), 2 test ở [test_ch6_mle_bai2.py](tests/test_ch6_mle_bai2.py), 15 test Chương 1 và 8 test Pilot).
- **Các hạng mục còn lại của Chương 6 cần hoàn thiện tiếp:**
  1. Cài đặt 5 hàm còn lại trong [ch6.py](../../mlmath/ch6.py): `ols_simple`, `ols_general`, `mle_normal_1d`, `mle_poisson`, `map_beta_bernoulli`.
  2. Bổ sung unit test & script minh họa ảnh hưởng tiên nghiệm MAP ($n$ nhỏ vs $n$ lớn) và đối chiếu tối ưu số Chương 5.
  3. Nạp `bai2_train.txt` / `bai2_test.txt` để chạy thực nghiệm [solve_bai2_gda.py](src/solve_bai2_gda.py) và điền kết quả vào Mục 3 ở trên.


## 1. Thực nghiệm $S^2$ vs $S'^2$ & Nguyên nhân MLE phương sai bị chệch

### 1.1. Kết quả mô phỏng thực nghiệm (`demo_ch6_stats_ci.py`)
- **Thiết lập:** Chạy `.\.venv\Scripts\python.exe chapters\ch6_estimation\src\demo_ch6_stats_ci.py --n-sim 20000 --plot` ([demo_ch6_stats_ci.py](src/demo_ch6_stats_ci.py)), lấy $20{,}000$ mẫu độc lập từ $\mathcal{N}(\mu = 10.0, \sigma^2 = 4.0)$ với các cỡ mẫu $n \in \{5, 10, 20, 50\}$.

| Cỡ mẫu $n$ | $\mathbb{E}[S^2]$ mô phỏng (chia $n$) | Lý thuyết $\frac{n-1}{n}\sigma^2$ | $\mathbb{E}[S'^2]$ mô phỏng (chia $n-1$) | $\mathrm{Bias}(S^2)$ | $\mathrm{Bias}(S'^2)$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 5 | `3.2210` | `3.2000` | `4.0262` | `-0.7790` | `+0.0262` |
| 10 | `3.5971` | `3.6000` | `3.9968` | `-0.4029` | `-0.0032` |
| 20 | `3.8043` | `3.8000` | `4.0045` | `-0.1957` | `+0.0045` |
| 50 | `3.9178` | `3.9200` | `3.9978` | `-0.0822` | `-0.0022` |

![Chứng minh thực nghiệm: S^2 chệch và S'^2 không chệch](src/bias_variance_simulation.png)

### 1.2. Giải thích nguyên nhân MLE phương sai ($S^2$) bị chệch
Trong ước lượng hợp lý cực đại (MLE) cho phân phối chuẩn $\mathcal{N}(\mu, \sigma^2)$, nghiệm đóng cho phương sai là $\hat{\sigma}^2_{\mathrm{MLE}} = S^2 = \frac{1}{n}\sum_{i=1}^n (x_i - \bar{x})^2$. Sử dụng đồng nhất thức phân tách tổng bình phương:
$$\sum_{i=1}^n (x_i - \mu)^2 = \sum_{i=1}^n (x_i - \bar{x})^2 + n(\bar{x} - \mu)^2$$
Lấy kỳ vọng hai vế (với $\mathbb{E}[(x_i - \mu)^2] = \sigma^2$ và $\mathrm{Var}(\bar{x}) = \mathbb{E}[(\bar{x} - \mu)^2] = \frac{\sigma^2}{n}$):
$$n\sigma^2 = \mathbb{E}\left[\sum_{i=1}^n (x_i - \bar{x})^2\right] + n \cdot \frac{\sigma^2}{n} \implies \mathbb{E}\left[\sum_{i=1}^n (x_i - \bar{x})^2\right] = (n - 1)\sigma^2$$
Do đó:
$$\mathbb{E}[S^2] = \frac{n - 1}{n}\sigma^2 < \sigma^2, \qquad \mathbb{E}[S'^2] = \mathbb{E}\left[\frac{1}{n - 1}\sum_{i=1}^n (x_i - \bar{x})^2\right] = \sigma^2$$

- **Ý nghĩa trực giác (mất 1 bậc tự do):** Vì trung bình tổng thể $\mu$ chưa biết, MLE dùng trung bình mẫu $\bar{x}$ thay cho $\mu$. Bản thân $\bar{x}$ lại là điểm làm **cực tiểu hóa** hàm $\sum (x_i - c)^2$, nên $\sum (x_i - \bar{x})^2 \le \sum (x_i - \mu)^2$. Sự co hẹp này làm $S^2$ luôn **đánh giá thấp hơn** phương sai thực $\sigma^2$ một lượng đúng bằng $\frac{\sigma^2}{n}$.
- **Hiệu chỉnh Bessel ($n - 1$):** Chia cho $n - 1$ bù lại phần bị thiếu đó giúp $S'^2$ trở thành ước lượng **không chệch**. Khi $n \to \infty$, $\frac{n-1}{n} \to 1$ nên $S^2$ bị chệch ở mẫu nhỏ nhưng là ước lượng **tiệm cận không chệch**.

---

## 2. Kết quả Bài 1: Đặc trưng mẫu, Khoảng tin cậy & Mô phỏng độ phủ

Chạy thực nghiệm tại [solve_bai1_basic.py](src/solve_bai1_basic.py) trên $n = 25$ độ trễ (ms) và $n_{\mathrm{prop}} = 200$ ($k = 168$):

| Hạng mục | Kết quả (`mlmath.ch6`) | Giá trị kỳ vọng | Trạng thái |
| :--- | :--- | :--- | :---: |
| Trung bình mẫu `sample_mean` | `49.823200` | `49.823200` | **PASS** |
| Phương sai chệch $S^2$ (`unbiased=False`) | `16.578238` | `16.578238` | **PASS** |
| Phương sai không chệch $S'^2$ (`unbiased=True`) | `17.268998` | `17.268998` | **PASS** |
| KTC 95% trung bình (biết $\sigma = 5.0$) | `(47.863236, 51.783164)` | `(47.863236, 51.783164)` | **PASS** |
| KTC 95% trung bình (chưa biết $\sigma$, Student) | `(48.107853, 51.538547)` | `(48.107853, 51.538547)` | **PASS** |
| KTC 95% phương sai (Chi-square) | `(10.528786, 33.420766)` | `(10.528786, 33.420766)` | **PASS** |
| KTC 95% tỷ lệ ($k=168, n=200$) | `(0.789192, 0.890808)` | `(0.789192, 0.890808)` | **PASS** |
| Mô phỏng độ phủ (`n_sim=10000`, `conf=0.95`) | `0.951200` | trong `[0.935, 0.965]` | **PASS** |

Ngoài ra, trong [demo_ch6_stats_ci.py](src/demo_ch6_stats_ci.py) với `n = 25, n_sim = 10000`, độ phủ thực nghiệm đạt **`0.9019`** (mức `0.90`), **`0.9507`** (mức `0.95`) và **`0.9906`** (mức `0.99`), khẳng định KTC Student đạt đúng xác suất bao phủ danh nghĩa. Cả 7 trường hợp biên (`NaN`, `inf`, mảng rỗng, `confidence=1.0`, `side='invalid'`, `n_sim=500`, mảng hằng) đều ném `ValueError` đúng quy định.

---

## 3. Bài 2 (Ứng dụng ML): Bộ phân loại sinh Gaussian (QDA)

- **Cài đặt đã hoàn thành:**
  - Đã cài đặt `mle_categorical` và `mle_normal_multivariate` trong [ch6.py](../../mlmath/ch6.py) (tái sử dụng `transpose` và `matrix_mul` từ [ch1.py](../../mlmath/ch1.py)).
  - Đã xây dựng lớp `GaussianGenerativeClassifier` tại [solve_bai2_gda.py](src/solve_bai2_gda.py): ước lượng tiên nghiệm và $(\hat{\mu}_c, \hat{\Lambda}_c)$ bằng Chương 6; tính $\det(\hat{\Lambda}_c)$, $\hat{\Lambda}_c^{-1}$ và khoảng cách Mahalanobis bằng Chương 1 (`det_gauss`, `inverse_gj`, `matrix_mul`, `transpose`); chuẩn hóa log-posterior bằng log-sum-exp và đối chiếu oracle `scipy.stats.multivariate_normal`.
- **Trạng thái dữ liệu:** Các unit test cho `mle_categorical` và `mle_normal_multivariate` trong [test_ch6_mle_bai2.py](tests/test_ch6_mle_bai2.py) đã pass; phần chạy thực nghiệm `solve_bai2_gda.py` sẽ được cập nhật số liệu ngay khi nạp đủ 2 file `src/data/bai2_train.txt` và `src/data/bai2_test.txt`.

---

## 4. Ý nghĩa của Tiên nghiệm liên hợp (Conjugate Prior) trong MAP Beta–Bernoulli

Trong bài toán ước lượng tham số xác suất thành công $p \in (0, 1)$ của phân phối Bernoulli từ $m$ lần thành công trong $n$ phép thử, phân phối $\mathrm{Beta}(\alpha, \beta)$ là **tiên nghiệm liên hợp** với Likelihood Binomial/Bernoulli vì phân phối hậu nghiệm vẫn giữ nguyên dạng thuộc họ Beta:
$$p \sim \mathrm{Beta}(\alpha, \beta) \;\xrightarrow{\text{quan sát }(m, n)}\; p \mid (m, n) \sim \mathrm{Beta}(m + \alpha,\; n - m + \beta)$$
Khi $m + \alpha > 1$ và $n - m + \beta > 1$, ước lượng MAP có công thức đóng:
$$\hat{p}_{\mathrm{MAP}} = \frac{m + \alpha - 1}{n + \alpha + \beta - 2} = \frac{n}{n + \alpha + \beta - 2}\,\hat{p}_{\mathrm{MLE}} + \frac{\alpha + \beta - 2}{n + \alpha + \beta - 2}\,p_0 \qquad \left(p_0 = \frac{\alpha - 1}{\alpha + \beta - 2}\right)$$

**3 ý nghĩa thực tiễn quan trọng trong Machine Learning:**
1. **Đóng về giải tích & hiệu quả tính toán:** Không cần tích phân số phức tạp để tính hằng số chuẩn hóa của quy tắc Bayes; việc cập nhật niềm tin chỉ đơn giản là cộng thêm **số đếm giả (pseudo-counts)** $(\alpha - 1, \beta - 1)$ vào số lần thành công/thất bại quan sát được.
2. **Cập nhật trực tuyến (Online/Sequential Learning):** Hậu nghiệm sau tập dữ liệu thứ nhất có thể dùng trực tiếp làm tiên nghiệm cho tập dữ liệu tiếp theo mà không cần lưu lại toàn bộ dữ liệu cũ.
3. **Điều chuẩn (Regularization) khi $n$ nhỏ và hội tụ về MLE khi $n$ lớn:**
   - Khi $n$ nhỏ (ví dụ $n = 3, m = 3$), MLE cho kết quả cực đoan $\hat{p}_{\mathrm{MLE}} = 1.0$ (quá khớp vào mẫu nhỏ), còn MAP kéo ước lượng về phía mode tiên nghiệm $p_0$ giúp mô hình ổn định hơn (tương tự Laplace smoothing).
   - Khi $n \to \infty$, trọng số của tiên nghiệm $\frac{\alpha + \beta - 2}{n + \alpha + \beta - 2} \to 0$, nên $\hat{p}_{\mathrm{MAP}} \to \hat{p}_{\mathrm{MLE}}$ — dữ liệu thực tế lấn át giả định ban đầu.

---

## 5. Kiểm chứng tự động (`pytest`) & Công việc còn lại của Chương 6

- **Kết quả `pytest` hiện tại:** `.\.venv\Scripts\python.exe -m pytest -v` $\rightarrow$ **36/36 test PASS** (gồm 11 test ở [test_ch6_stats_ci.py](tests/test_ch6_stats_ci.py), 2 test ở [test_ch6_mle_bai2.py](tests/test_ch6_mle_bai2.py), 15 test Chương 1 và 8 test Pilot).
- **Các hạng mục còn lại của Chương 6 cần hoàn thiện tiếp:**
  1. Cài đặt 5 hàm còn lại trong [ch6.py](../../mlmath/ch6.py): `ols_simple`, `ols_general`, `mle_normal_1d`, `mle_poisson`, `map_beta_bernoulli`.
  2. Bổ sung unit test & script minh họa ảnh hưởng tiên nghiệm MAP ($n$ nhỏ vs $n$ lớn) và đối chiếu tối ưu số Chương 5.
  3. Nạp `bai2_train.txt` / `bai2_test.txt` để chạy thực nghiệm [solve_bai2_gda.py](src/solve_bai2_gda.py) và điền kết quả vào Mục 3 ở trên.

# SPECIFICATION — CHƯƠNG 4: TỔ HỢP VÀ XÁC SUẤT

**Module:** `mlmath/ch4.py`  
**Test:** `chapters/ch4_probability/tests/tests_ch4.py`

## 1. Mục tiêu và phạm vi

Triển khai các phép tính tổ hợp, mô hình xác suất, phân phối xác suất, phương pháp sinh mẫu, đặc trưng của biến ngẫu nhiên và một số mô hình học máy xác suất.

Các yêu cầu chính:

- Tự cài đặt các công thức PMF, PDF, CDF và phương pháp sampling.
- Đảm bảo tính đúng đắn về toán học và xử lý đầy đủ các trường hợp biên.
- Hạn chế sai số số học khi tính toán với giá trị lớn.
- Kiểm thử và đối chiếu: Sử dụng ví dụ tính tay cho một số trường hợp tiêu biểu, kết hợp với các thư viện tham chiếu như math, NumPy, SciPy và scikit-learn để kiểm tra kết quả.
- Không sử dụng thư viện tham chiếu để thay thế phần triển khai.

## 2. Quy ước chung

### 2.1. Kiểu dữ liệu

- Dữ liệu số thực mặc định sử dụng `np.float64`.
- Kết quả xác suất và các phép tính trên số thực trả về kiểu số thực.
- Các phép tính tổ hợp chính xác trả về số nguyên Python.
- Các tham số đếm phải là số nguyên hợp lệ.
- Không chấp nhận `bool` như một giá trị số nguyên.
- Các hàm hỗ trợ mảng phải ghi rõ quy tắc broadcasting và shape đầu ra.

### 2.2. Kiểm tra đầu vào

- Tham số nằm ngoài miền xác định: báo `ValueError`.
- Sai kiểu dữ liệu: báo `TypeError`.
- Không tự động ép kiểu làm thay đổi ý nghĩa đầu vào.
- Không âm thầm chuẩn hóa các vector xác suất sai tổng.
- Các trường hợp đầu vào không hợp lệ phải được kiểm thử.

### 2.3. Thư viện được phép

**Trong mã triển khai:**
- `numpy`: xử lý mảng, ma trận và các phép toán số học.
- `math.factorial`, `math.lgamma`, `math.erf`, `math.log`, `math.exp`, `math.sqrt`, `math.pi`, ... khi phù hợp.
- `numpy.random.Generator.random()` làm nguồn sinh số ngẫu nhiên phân phối đều trên [0, 1).
- `numpy.linalg` cho các phép toán ma trận, phân rã Cholesky và giải hệ tuyến tính.

**Không được sử dụng trong mã triển khai:**
- `scipy.stats` để tính PMF, PDF, CDF hoặc sinh mẫu.
- Hàm thư viện có sẵn để thay thế thuật toán mà bài tập yêu cầu tự cài đặt.

**Trong kiểm thử:**
- Được phép sử dụng `scipy.stats` làm oracle.
- Được phép sử dụng `sklearn` để đối chiếu mô hình Categorical Naive Bayes.
- Có thể sử dụng các hàm chuẩn của Python để kiểm tra kết quả.

### 2.4. Quy ước sinh số ngẫu nhiên
- Các hàm sampling nhận `rng: np.random.Generator`; không phải `Generator` thì `TypeError`.
- Không tự khởi tạo generator toàn cục.
- Không gọi `np.random.seed()` bên trong hàm.
- Kiểm thử phải cố định seed để tái lập kết quả.
- Các hàm sampling phải mô tả rõ shape đầu ra.

### 2.5 Các kí hiệu thống nhất

- **CDF:** $F(x) = P(X \leq x)$.
- **Phân vị:** Phân vị mức $\alpha$ được hiểu là phân vị theo xác suất đuôi dưới, tức $F(x_\alpha) = \alpha$. Spec chỉ sử dụng "mức $\alpha$" theo nghĩa đuôi dưới.
- **Giá trị tới hạn:** $u(\alpha)$ là phân vị mức $1-\alpha$ của phân phối chuẩn tắc, thỏa mãn $\Phi(u(\alpha)) = 1 - \alpha$.
- **Ma trận hiệp phương sai:** Ký hiệu thống nhất là $\Sigma$ (tên biến tương ứng trong mã là `cov`). Slide có sử dụng $\Lambda$ cho cùng đối tượng trong $N(\mu,\Lambda)$, đồng thời dùng $\Lambda$ cho vector tham số của phân phối rời rạc ở phần khác. Spec không sử dụng $\Lambda$.
- **Phân phối siêu bội:** $H(n,M,N)$, trong đó:
  - $N$: Kích thước quần thể (population size).
  - $M$: Số phần tử có tính chất A trong quần thể.
  - $n$: Cỡ mẫu lấy không hoàn lại (sample size).
- **Phân phối mũ:** Sử dụng tham số tốc độ (rate) $\lambda$, với: $E[X] = \frac{1}{\lambda}$
- **Hàm Laplace:** Được định nghĩa là: $\Phi_0(x) = \int_0^x \phi(t)\,dt$
- **Độ lệch chuẩn và phương sai:** `sigma` luôn biểu diễn độ lệch chuẩn ($\sigma$). Riêng `chebyshev_bound` nhận tham số `var` biểu diễn phương sai (variance), không phải độ lệch chuẩn.

---

## 3. Tổ hợp và xác suất cơ bản

### 3.1. `permutations(n)`
Tính giai thừa: \[P_n=n!\]

**Điều kiện:**
- `n` là số nguyên không âm.
- `n < 0`: báo `ValueError`.
- Sai kiểu dữ liệu hoặc `bool`: báo `TypeError`.

**Kết quả:** Số nguyên Python chính xác.

**Trường hợp biên:** \[0!=1,\quad 1!=1\]

**Kiểm thử:**
- Đối chiếu `math.factorial`.
- Kiểm tra `n = 0`, `n = 1`.
- Kiểm tra giá trị lớn.

### 3.2. `arrangements(n, k)`

Tính số chỉnh hợp chập $k$ của $n$:
$$A_n^k = \frac{n!}{(n-k)!}$$

**Điều kiện:**
$$n \geq 0,\quad 0 \leq k \leq n$$

- Các tham số phải là số nguyên hợp lệ.
- `k > n` hoặc `k < 0`: báo `ValueError`.

**Kết quả:** Số nguyên Python chính xác.  
**Trường hợp biên:**
$$A_n^0 = 1,\quad A_n^n = n!$$

**Kiểm thử:**
- Đối chiếu `math.perm`.
- Kiểm tra `n = 0`, `k = 0`, `k = n`.

### 3.3. `comb(n, k)`
Tính số tổ hợp chập $k$ của $n$:
$$C_n^k = \frac{n!}{k!(n-k)!}$$

**Yêu cầu:**
- Sử dụng phương pháp tính toán bằng quy luật truy hồi để hạn chế giá trị trung gian quá lớn.
- Không sử dụng phép chia số thực để tính kết quả nguyên chính xác.

**Điều kiện:** $$n \geq 0,\quad 0 \leq k \leq n$$

**Trường hợp biên:** $$C_n^0 = C_n^n = 1$$

**Kiểm thử:**
- Đối chiếu với `math.comb`.
- Kiểm tra tính đối xứng: $$C_n^k = C_n^{n-k}$$
- Kiểm tra các trường hợp biên và trường hợp $n = 10^4$.

### 3.4. `log_comb(n, k)`
Tính logarit tự nhiên của tổ hợp:
$$
\log \binom{n}{k} = \ln\gamma(n+1) - \ln\gamma(k+1) - \ln\gamma(n-k+1)
$$
**Yêu cầu:**
- Sử dụng `math.lgamma`.
- Không tính trực tiếp giai thừa rồi mới lấy logarit.
- Không thay thế `comb`, vì hai hàm có mục đích và kiểu kết quả khác nhau.
- Kết quả trả về kiểu `float`.

**Điều kiện:** $$n \geq 0,\quad 0 \leq k \leq n$$

- Các tham số phải là số nguyên.
- Không chấp nhận `bool`.
- `k > n`, `k < 0` hoặc `n < 0`: báo `ValueError`.

**Trường hợp biên:**
$$\log \binom{n}{0} = \log \binom{n}{n} = 0 $$

Bao gồm trường hợp `n = 0, k = 0`.

**Kiểm thử:**
- Đối chiếu với `math.log(math.comb(n, k))` cho các giá trị có thể tính trực tiếp.
- Kiểm tra tính đối xứng.
- Kiểm tra trường hợp $n = 10^4$.

---

## 4. Xác suất toàn phần và Bayes

### 4.1. `total_probability(priors, likelihoods)`
Tính xác suất toàn phần.
Với các biến cố $A_1,\ldots,A_m$ tạo thành một hệ đầy đủ:

$$P(B)=\sum_{i=1}^{m}P(A_i)P(B|A_i)$$

**Quy ước dữ liệu:**
- `priors`: vector xác suất tiên nghiệm, shape `(m,)`.
- `likelihoods`: ma trận xác suất có điều kiện, shape `(m, n)`.
- Mỗi hàng biểu diễn phân phối xác suất của các kết quả quan sát khi một giả thuyết tương ứng xảy ra.

**Điều kiện:**
- Các xác suất nằm trong [0, 1].
- Tổng `priors` bằng 1 trong sai số số học cho phép.
- Mỗi hàng của `likelihoods` có tổng bằng 1.
- Shape đầu vào phải tương thích.

**Kết quả:** Vector xác suất của các kết quả quan sát, shape `(n,)`.

### 4.2. `bayes_posterior(priors, likelihoods, evidence)`
Tính xác suất hậu nghiệm theo Bayes:

$$P(A_i|B)=\frac{P(B|A_i)P(A_i)}{\sum_jP(B|A_j)P(A_j)}$$

**Quy ước:**
- `priors`: vector xác suất tiên nghiệm.
- `likelihoods`: ma trận xác suất có điều kiện.
- `evidence`: chỉ số kết quả quan sát.

**Điều kiện:**
- Xác suất đầu vào hợp lệ.
- `evidence` phải nằm trong phạm vi các cột của ma trận.
- Tổng xác suất tiên nghiệm phải bằng 1.
- Nếu xác suất của evidence bằng 0: báo `ValueError`.

**Kết quả:** Vector xác suất hậu nghiệm, tổng bằng 1.

**Kiểm thử:**
- Ví dụ tính tay VD2.
- Kiểm tra tổng xác suất hậu nghiệm.
- Kiểm tra trường hợp evidence có xác suất bằng 0.

### 4.3. `simulate_bayes(priors, likelihoods, evidence, n_samples, rng)`
Ước lượng xác suất hậu nghiệm bằng mô phỏng Monte Carlo.

**Mô hình mô phỏng:**
1. Sinh giả thuyết theo phân phối tiên nghiệm.
2. Sinh kết quả quan sát theo phân phối có điều kiện của giả thuyết.
3. Giữ các mẫu có kết quả quan sát bằng `evidence`.
4. Ước lượng hậu nghiệm bằng tần suất tương đối của các giả thuyết trong những mẫu được giữ lại.

**Điều kiện:**
- `priors`, `likelihoods` và `evidence` tuân thủ các điều kiện đầu vào tại mục 4.2.
- `n_samples` là số nguyên dương, không chấp nhận `bool`.
- `rng` là đối tượng `np.random.Generator`.

**Yêu cầu:**
- Sử dụng `rng` được truyền vào, không sử dụng bộ sinh số ngẫu nhiên toàn cục hoặc tự thiết lập seed.
- Sinh mẫu từ các phân phối rời rạc bằng phương pháp biến đổi ngược dựa trên xác suất tích lũy.
- Trả về tuple `(posterior, n_accepted)`, trong đó:
  - `posterior` là vector xác suất hậu nghiệm ước lượng, có shape `(m,)` và kiểu dữ liệu `np.float64`, với `m` là số giả thuyết.
  - `n_accepted` là số nguyên Python biểu thị số mẫu có kết quả quan sát bằng `evidence`.
- Khi có mẫu phù hợp, các phần tử của `posterior` phải hữu hạn, không âm và có tổng bằng 1 trong giới hạn sai số số học.
- Nếu không có mẫu phù hợp (`n_accepted == 0`), ném `ValueError` vì không thể xác định xác suất hậu nghiệm bằng tần suất tương đối.

**Kiểm thử:**

- Đối chiếu kết quả mô phỏng với xác suất hậu nghiệm chính xác được xác định bằng công thức Bayes hoặc oracle độc lập.
- Kiểm tra shape, kiểu dữ liệu và tính hợp lệ của kết quả trả về.
- Kiểm tra số mẫu phù hợp thỏa mãn `0 < n_accepted <= n_samples` đối với trường hợp mô phỏng thành công.
- Kiểm tra tính tái lập khi sử dụng các bộ sinh số ngẫu nhiên có cùng seed.
- Kiểm tra trường hợp không có mẫu phù hợp phải ném `ValueError`.
- Kiểm tra các đầu vào không hợp lệ.
- Kiểm tra sai số mô phỏng có xu hướng giảm khi tăng số mẫu. Với xác suất xuất hiện evidence cố định và dương, sai số điển hình giảm theo tốc độ:

$$O\left(\frac{1}{\sqrt{N}}\right)$$

Trong đó `N` là tổng số mẫu được sinh. Không yêu cầu sai số phải giảm đơn điệu trong từng lần mô phỏng riêng lẻ.

---

---

## 5. Phân phối xác suất rời rạc

### 5.1. `most_likely_successes(n, p)`
Tìm giá trị hoặc các giá trị có xác suất lớn nhất của phân phối nhị thức:

$$X\sim B(n,p)$$

Đặt: $$a=(n+1)p$$

- Nếu $a$ không nguyên: mode duy nhất là $\lfloor a\rfloor$.
- Nếu $a$ nguyên và $0<p<1$: có hai mode $a-1$ và $a$.
- Nếu $p=0$: mode là 0.
- Nếu $p=1$: mode là n.

**Kiểu trả về:** `tuple[int, ...]`
- Một phần tử nếu có một mode.
- Hai phần tử tăng dần nếu có hai mode.

**Điều kiện:**
- `n` là số nguyên không âm.
- `p` thuộc [0, 1].
- Không chấp nhận `bool`.

**Yêu cầu số học:**
- Không xác định trường hợp số nguyên bằng phép so sánh số thực thiếu kiểm soát.
- Phải xử lý chính xác các trường hợp biên.

**Kiểm thử:**
- So sánh với `argmax` của PMF từ `scipy.stats.binom`.
- Kiểm tra trường hợp có một mode, hai mode, `p = 0`, `p = 1`.

### 5.2. `binom_pmf(n, p, k)`
Hàm khối xác suất của phân phối nhị thức:

$$P(X=k)=\binom nk p^k(1-p)^{n-k}$$

**Điều kiện:**
- `n` là số nguyên không âm.
- `p` thuộc [0, 1].
- `k` là số nguyên.
Nếu `k` nằm ngoài [0, n], trả về 0.

**Yêu cầu:**
- Tính toán ổn định khi n lớn.
- Có thể sử dụng `log_comb` để tính trong miền logarit.
- Xử lý riêng `p = 0` và `p = 1`.

**Kiểm thử:**
- Đối chiếu `scipy.stats.binom.pmf`.
- Kiểm tra tổng PMF bằng 1.
- Kiểm tra `n = 1000`.

### 5.3. `binom_cdf(n, p, x)`
Hàm phân phối tích lũy:
$$F(x)=P(X\leq x)$$

Với X nhận giá trị nguyên:
$$F(x)=\sum_{k=0}^{\lfloor x\rfloor}P(X=k)$$

**Quy ước:**
- `x < 0`: trả về 0.
- `x >= n`: trả về 1.
- `x` không nguyên: sử dụng phần nguyên dưới của x.
- Kiểm soát sai số khi cộng nhiều xác suất.

**Kiểm thử:**
- Đối chiếu `scipy.stats.binom.cdf`.
- Kiểm tra tính đơn điệu và giới hạn [0, 1].

### 5.4. `hypergeom_pmf(n, M, N, k)`
Phân phối siêu bội theo đúng quy ước của tài liệu môn học.
$$X\sim H(n,M,N)$$

Trong đó:
- `N`: Tổng số phần tử trong quần thể.
- `M`: Số phần tử có tính chất A trong quần thể.
- `n`: Số phần tử lấy ra không hoàn lại.
- `k`: Số phần tử có tính chất A trong mẫu.

Hàm khối xác suất:
$$P(X=k)=\frac{\binom Mk\binom{N-M}{n-k}}{\binom Nn}$$

Miền giá trị: 
$$k_{\min}=\max(0,n+M-N)$$

$$k_{\max}=\min(n,M)$$

**Điều kiện:**
$$N\geq1,\quad 0\leq M\leq N,\quad 0\leq n\leq N$$

- Các tham số phải là số nguyên hợp lệ.
- Nếu `k` không phải số nguyên hoặc nằm ngoài miền giá trị, trả về 0.

**Kiểm thử:**
- Đối chiếu `scipy.stats.hypergeom.pmf(k, N, M, n)`.
- Kiểm tra tổng PMF bằng 1.
- Kiểm tra các trường hợp biên.

### 5.5. `poisson_pmf(lam, k)`
Phân phối Poisson:

$$P(X=k)=\frac{\lambda^k e^{-\lambda}}{k!}$$

**Điều kiện:**
- $\lambda\geq0$.
- `k` là số nguyên không âm.
- `lam` phải hữu hạn.

**Yêu cầu:**
- Tính toán ổn định bằng miền logarit khi cần.
- Xử lý riêng $\lambda=0$.

**Kiểm thử:**
- Đối chiếu `scipy.stats.poisson.pmf`.
- Kiểm tra tổng xác suất.
- Kiểm tra $\lambda=200$.

### 5.6. `poisson_cdf(lam, x)`
Tính:

$$F(x)=P(X\leq x)$$

$$F(x)=\sum_{k=0}^{\lfloor x\rfloor}P(X=k)$$

**Quy ước:**
- `x < 0`: trả về 0.
- `x` không nguyên: sử dụng phần nguyên dưới.
- $\lambda=0$: phân phối tập trung tại 0.

**Kiểm thử:**
- Đối chiếu `scipy.stats.poisson.cdf`.
- Kiểm tra tính đơn điệu và giới hạn [0, 1].

### 5.7. `poisson_mode(lam)`
Tìm mode của phân phối Poisson.
- Nếu $\lambda$ không nguyên: mode là $\lfloor\lambda\rfloor$.
- Nếu $\lambda$ là số nguyên dương: có hai mode $\lambda-1$ và $\lambda$.
- Nếu $\lambda=0$: mode là 0.

**Kiểu trả về:** `tuple[int, ...]`.

**Kiểm thử:**
- Đối chiếu với `argmax` PMF trên miền giá trị kiểm thử.
- Kiểm tra các trường hợp $\lambda=0$, nguyên và không nguyên.
---

## 6. Phân phối xác suất liên tục
### 6.1. `normal_pdf(x, mu, sigma)`
Hàm mật độ phân phối chuẩn:

$$
f(x)=
\frac{1}{\sigma\sqrt{2\pi}}
\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)
$$

**Điều kiện:**
- `mu` là số thực hữu hạn.
- `sigma > 0`.
- Hỗ trợ đầu vào scalar và mảng.

### 6.2. `normal_cdf(x, mu, sigma)`

Hàm phân phối tích lũy:

$$
F(x)=
\frac{1}{2}\left[
1+\operatorname{erf}
\left(\frac{x-\mu}{\sigma\sqrt{2}}\right)
\right]
$$

**Yêu cầu:**
- Sử dụng `math.erf` hoặc phương pháp tương đương được phép.
- Hỗ trợ scalar và mảng.
- Xử lý các giá trị biên và vô cực.

**Kiểm thử:**
- Đối chiếu `scipy.stats.norm.pdf/cdf`.
- Kiểm tra $F(\mu)=0.5$.

### 6.3. `uniform_pdf`, `uniform_cdf`
Phân phối đều liên tục trên [a, b].

**Điều kiện:** $$a<b$$

PDF:
$$
f(x)=
\begin{cases}
\frac{1}{b-a},&a\leq x\leq b\\
0,&\text{ngoài miền}
\end{cases}
$$

CDF:
$$
F(x)=
\begin{cases}
0,&x<a\\
\frac{x-a}{b-a},&a\leq x<b\\
1,&x\geq b
\end{cases}
$$

**Kiểm thử:**
- Đối chiếu `scipy.stats.uniform`.
- Kiểm tra biên a, b và ngoài miền.

### 6.4. `expon_pdf`, `expon_cdf`
Phân phối mũ sử dụng tham số tốc độ $\lambda$.

$$E[X]=\frac{1}{\lambda}$$

PDF:
$$
f(x)=
\begin{cases}
\lambda e^{-\lambda x},&x\geq0\\
0,&x<0
\end{cases}
$$

CDF:
$$
F(x)=
\begin{cases}
0,&x<0\\
1-e^{-\lambda x},&x\geq0
\end{cases}
$$

**Điều kiện:** $\lambda>0$.

**Kiểm thử:**
- Đối chiếu `scipy.stats.expon` với `scale = 1/lam`.
- Kiểm tra kỳ vọng và các giá trị biên.

---

## 7. Sinh mẫu ngẫu nhiên

### 7.1. `sample_uniform(a, b, size, rng)`
Sinh mẫu phân phối đều trên [a, b].

$$X=a+(b-a)U,\quad U\sim U(0,1)$$

**Điều kiện:** $a<b$, `size` hợp lệ.

**Kết quả:** Mảng mẫu có shape theo `size`.

### 7.2. `sample_exponential(lam, size, rng)`
Sinh mẫu phân phối mũ bằng phương pháp biến đổi ngược:

$$X=-\frac{\ln(1-U)}{\lambda}$$

Trong đó: $U\sim U(0,1)$.

**Điều kiện:** $\lambda>0$.

**Lưu ý:** U = 0 là trường hợp hợp lệ và cho X = 0; không cần thay thế bằng một giá trị khác.

### 7.3. `sample_normal(mu, sigma, size, rng)`
Sinh mẫu phân phối chuẩn bằng phương pháp Box–Muller.

Với $U_1,U_2\sim U(0,1)$:
$$Z_1=\sqrt{-2\ln U_1}\cos(2\pi U_2)$$
$$Z_2=\sqrt{-2\ln U_1}\sin(2\pi U_2)$$

Sau đó: $$X=\mu+\sigma Z$$

**Điều kiện:** $\sigma>0$.

**Yêu cầu:**
- Xử lý trường hợp $U_1=0$ để tránh $\ln 0$.
- Đảm bảo đúng số lượng mẫu yêu cầu.
- Hỗ trợ `size` là số nguyên hoặc tuple shape.

### 7.4. `sample_mvn(mu, cov, size, rng)`

Sinh mẫu phân phối chuẩn đa biến:

$$X\sim N(\mu,\Sigma)$$

Sử dụng phân rã Cholesky:

$$\Sigma=LL^T$$

$$X=\mu+LZ$$

Trong đó $Z\sim N(0,I)$ được sinh bằng hàm `sample_normal`.

**Điều kiện:**

- `mu` có shape `(d,)`, với `d > 0`.
- `cov` có shape `(d, d)`, đối xứng và xác định dương.
- Các phần tử của `mu` và `cov` phải hữu hạn.
- `size` là `None` hoặc số nguyên không âm, không chấp nhận `bool`.
- `rng` là đối tượng `np.random.Generator`.

**Quy ước shape:**

- `size=None`: trả về một mẫu có shape `(d,)`.
- `size=0`: trả về mảng rỗng có shape `(0, d)`.
- `size=1`: trả về mảng có shape `(1, d)`.
- `size=n`: trả về mảng có shape `(n, d)`.

Kết quả trả về có kiểu dữ liệu `np.float64`.

**Kiểm thử:**

- Sinh $10^5$ mẫu với seed cố định.
- So sánh trung bình mẫu và ma trận hiệp phương sai mẫu với giá trị lý thuyết.
- Kiểm tra shape theo từng trường hợp của `size`.
- Kiểm tra tính tái lập và các đầu vào không hợp lệ.

### 7.5. Kiểm thử chất lượng sampling
- Sử dụng kiểm định Kolmogorov–Smirnov khi phù hợp.
- Với 200 lần kiểm định ở mức ý nghĩa 5%, không yêu cầu chính xác 10 lần bác bỏ.
- Đánh giá số lần bác bỏ theo khoảng chấp nhận của phân phối nhị thức:

$$R\sim B(200,0.05)$$

- Khi tham số phân phối được ước lượng từ chính mẫu kiểm thử, phải sử dụng cách hiệu chỉnh phù hợp; không áp dụng máy móc KS chuẩn.
---

## 8. Phân phối chuẩn đa biến

### 8.1. `mvn_logpdf(x, mu, cov)`
Tính log mật độ của phân phối chuẩn đa biến.

$$
\log f(x)=
-\frac{d}{2}\log(2\pi)
-\frac{1}{2}\log|\Sigma|
-\frac{1}{2}(x-\mu)^T\Sigma^{-1}(x-\mu)
$$

**Điều kiện:**
- `mu` có shape `(d,)`.
- `cov` có shape `(d, d)`.
- `cov` đối xứng và xác định dương.
- `x` có shape `(d,)` hoặc `(..., d)`.

**Kết quả:**
- Một điểm: scalar.
- Batch: mảng có shape bằng các chiều đầu của `x`.

**Yêu cầu:**
- Không tính nghịch đảo ma trận trực tiếp nếu có thể sử dụng phép giải hệ tuyến tính.
- Tính log determinant ổn định.
- Không sử dụng `scipy.stats.multivariate_normal.logpdf` trong triển khai.

**Kiểm thử:**
- Đối chiếu `scipy.stats.multivariate_normal.logpdf`.
- Kiểm tra cả một điểm và batch.

---

## 9. Biến ngẫu nhiên rời rạc — `DiscreteRV`
Đại diện cho một biến ngẫu nhiên rời rạc bằng bảng giá trị và xác suất.

**Dữ liệu đầu vào:**
- `values`: các giá trị có thể nhận.
- `probabilities`: xác suất tương ứng.

**Điều kiện:**
- Hai mảng có cùng độ dài.
- Các giá trị không trùng nhau.
- Xác suất không âm.
- Tổng xác suất bằng 1 trong sai số cho phép.
- Không chấp nhận bảng phân phối rỗng.

### 9.1. `mean()`
$$E[X]=\sum_i x_i p_i$$

### 9.2. `var()`
$$D[X]=E[X^2]-(E[X])^2$$

### 9.3. `std()`
$$\sigma_X=\sqrt{D[X]}$$

### 9.4. `mode()`
Trả về giá trị có xác suất lớn nhất.
Nếu có nhiều mode, trả về tất cả các giá trị đồng xác suất lớn nhất.

### 9.5. `quantiles(alpha)`

Phân vị mức $\alpha$ được xác định bởi:

$$Q(\alpha)=\inf\{x:F(x)\geq\alpha\}$$

**Điều kiện:** $0\leq\alpha\leq1$.

**Quy ước:**
- $\alpha=0$: trả về `-np.inf`.
- $\alpha=1$: trả về giá trị lớn nhất có xác suất dương.
- $0<\alpha<1$: trả về giá trị nhỏ nhất thỏa mãn $F(x)\geq\alpha$.
- Sử dụng phép cộng ổn định và kiểm soát sai số dấu phẩy động khi so sánh xác suất tích lũy.

**Kiểm thử:**
- Kiểm tra phân vị tại các mức xác suất thông thường và trường hợp biên.
- Kiểm tra trường hợp xác suất tích lũy bằng $\alpha$ về mặt toán học nhưng có sai lệch do biểu diễn số thực.

### 9.6. `median()`
Trung vị là phân vị mức 0.5:
$$Med(X)=Q(0.5)$$

### 9.7. `cdf(x)`
$$F(x)=P(X\leq x)$$

### 9.8. `cv()`

Hệ số biến thiên:

$$CV(X)=\frac{\sigma_X}{|E[X]|}$$

**Trường hợp biên:**

- Nếu $E[X]=0$ và $\sigma_X>0$: trả về `np.inf`.
- Nếu $E[X]=0$ và $\sigma_X=0$: trả về `np.nan`.

**Kiểm thử:**

- Đối chiếu với kết quả tính từ `scipy.stats.rv_discrete`.
- Kiểm tra VD5.
- Kiểm tra bảng xác suất không hợp lệ.
- Kiểm tra nhiều mode và các trường hợp biên, bao gồm trường hợp kỳ vọng bằng 0.
---

## 10. Phân phối đồng thời — `JointDiscrete`
Đại diện cho phân phối đồng thời của hai biến ngẫu nhiên rời rạc X và Y.

**Dữ liệu đầu vào:**
- `x_values`: các giá trị của X.
- `y_values`: các giá trị của Y.
- `joint_probabilities`: ma trận xác suất đồng thời.

Ma trận có shape: 
$(\text{len}(\text{x\_values}), \text{len}(\text{y\_values}))$

**Điều kiện:**
- Các giá trị không trùng nhau trong từng biến.
- Xác suất không âm.
- Tổng xác suất đồng thời bằng 1.
- Ma trận có shape phù hợp.

### 10.1. `marginals()`
Tính phân phối biên:
$$P(X=x_i)=\sum_jP(X=x_i,Y=y_j)$$
$$P(Y=y_j)=\sum_iP(X=x_i,Y=y_j)$$

### 10.2. `E_XY()`
Tính kỳ vọng tích:
$$E[XY]=\sum_i\sum_jx_iy_jP(X=x_i,Y=y_j)$$

### 10.3. `cov()`
$$Cov(X,Y)=E[XY]-E[X]E[Y]$$

### 10.4. `corr()`
Hệ số tương quan:
$$Corr(X,Y)=\frac{Cov(X,Y)}{\sigma_X\sigma_Y}$$

**Quy ước:**
- Nếu một trong hai biến có phương sai bằng 0, trả về `np.nan`.
- Trong các trường hợp xác định, kết quả thuộc đoạn $[-1,1]$ trong giới hạn sai số số học.

**Kiểm thử:**

- Đối chiếu với kết quả tính theo công thức lý thuyết.
- Kiểm tra tương quan dương, âm và bằng 0.
- Kiểm tra trường hợp tương quan hoàn toàn ($-1$ và $1$).
- Kiểm tra trường hợp một hoặc cả hai biến có phương sai bằng 0.

### 10.5. `cond_expectation(x)`
Tính kỳ vọng có điều kiện:
$$E[Y|X=x]=\frac{\sum_j y_jP(X=x,Y=y_j)}{P(X=x)}$$

Nếu $P(X=x)=0$, báo `ValueError`.

### 10.6. `portfolio_variance(s)`

Xét danh mục:
$$R=sX+(1-s)Y$$

Phương sai:
$$Var(R)=s^2Var(X)+(1-s)^2Var(Y)+2s(1-s)Cov(X,Y)$$

### 10.7. `min_variance_share()`
Tỷ trọng tối ưu của X:
$$s^*=\frac{Var(Y)-Cov(X,Y)}{Var(X)+Var(Y)-2Cov(X,Y)}$$

Giới hạn tỷ trọng:
$$s^*_{\text{clipped}}=\min(1,\max(0,s^*))$$

**Quy ước:**
- Kết quả trả về là số thực thuộc đoạn $[0,1]$.
- Nếu mẫu số bằng 0, ném `ValueError` vì nghiệm tối ưu không duy nhất.
- Hạn chế sai số triệt tiêu khi tính mẫu số.

**Kiểm thử:**
- Đối chiếu VD16 và kiểm tra kết quả $s^*=48/533$.
- Mô phỏng $4\times10^5$ mẫu để đối chiếu phương sai danh mục.
- Kiểm tra trường hợp tỷ trọng tối ưu nằm ngoài đoạn $[0,1]$.
- Kiểm tra trường hợp mẫu số bằng 0.
- Kiểm tra trường hợp xác suất biên bằng 0 và ma trận xác suất không hợp lệ.

---

### 11.1. `markov_bound(mu, u)`
Bất đẳng thức Markov: Với $X\geq0$ và $u>0$:
$$P(X\geq u)\leq\frac{E[X]}{u}$$

**Điều kiện:**
- `mu` là số thực hữu hạn, không âm.
- `u` là số thực hữu hạn và lớn hơn 0.

**Kết quả:**
$$\min\left(1,\frac{\mu}{u}\right)$$

**Kiểm thử:**
- Đối chiếu với công thức lý thuyết.
- Kiểm tra trường hợp `mu = 0` và `mu >= u`.
- Kiểm tra các đầu vào không hợp lệ, bao gồm `NaN` và giá trị vô cực.

### 11.2. `chebyshev_bound(mu, var, u)`
Bất đẳng thức Chebyshev:
$$P(|X-\mu|\geq u)\leq\frac{Var(X)}{u^2}$$

**Điều kiện:**
- `var >= 0`.
- `u > 0`.

Kết quả là cận trên xác suất, không vượt quá 1.

### 11.3. `chernoff_bound_normal(mu, sigma, u)`
Xét biến ngẫu nhiên:
$$X\sim N(\mu,\sigma^2)$$

Cận Chernoff cho xác suất đuôi trên:

$$
P(X\geq u)\leq
\exp\left(-\frac{(u-\mu)^2}{2\sigma^2}\right)
$$

**Quy ước:**
- Đây là cận một phía cho sự kiện $X\geq u$.
- `sigma > 0`.
- Nếu `u <= mu`, trả về cận tầm thường 1.
- Nếu `u > mu`, sử dụng công thức trên.
- Kết quả nằm trong [0, 1].

**Kiểm thử:**
- Kiểm tra xác suất thực nghiệm không vượt quá cận trong các thí nghiệm mô phỏng.
- Không yêu cầu xác suất thực nghiệm phải bằng cận.

---

## 12. Categorical Naive Bayes — `CategoricalNaiveBayes`
Triển khai mô hình phân loại Naive Bayes cho dữ liệu phân loại.

### 12.1. Công thức
Với lớp $c$, đặc trưng $j$ và giá trị $v$:

$$
P(X_j=v|Y=c)
=
\frac{N_{c,j,v}+\alpha}
{N_c+\alpha K_j}
$$

Trong đó:
- $N_{c,j,v}$: số mẫu lớp c có đặc trưng j nhận giá trị v.
- $N_c$: tổng số mẫu thuộc lớp c.
- $K_j$: số giá trị phân loại có thể có của đặc trưng j.
- $\alpha$: hệ số làm trơn.

Dự đoán sử dụng log xác suất:
$$\log P(Y=c|X)\propto\log P(Y=c)+\sum_j\log P(X_j|Y=c)$$

### 12.2. Yêu cầu
- Hỗ trợ dữ liệu đầu vào dạng phân loại.
- Tính xác suất có điều kiện bằng công thức trên.
- Sử dụng log-space để tránh underflow.
- Có xử lý giá trị chưa xuất hiện trong tập huấn luyện.
- Hỗ trợ `alpha = 0`.
- Không sử dụng `sklearn` trong phần triển khai.

### 12.3. Giao diện đề xuất
- `fit(X, y)`: học tham số từ dữ liệu huấn luyện.
- `predict(X)`: dự đoán nhãn.
- `predict_log_proba(X)`: trả về log xác suất hậu nghiệm.
- `predict_proba(X)`: trả về xác suất hậu nghiệm.

**Quy ước dữ liệu:**
- `X` có shape `(n_samples, n_features)`.
- `y` có shape `(n_samples,)`.
- Tập danh mục hợp lệ của từng đặc trưng được xác định từ dữ liệu huấn luyện.
- Dữ liệu dự đoán phải có cùng số lượng đặc trưng với dữ liệu huấn luyện.
- Nếu dữ liệu dự đoán chứa giá trị nằm ngoài tập danh mục đã học, ném `ValueError`.

**Kiểm thử:**
- Đối chiếu với `sklearn.naive_bayes.CategoricalNB`.
- Đồng bộ `alpha`, `fit_prior` và tập danh mục khi đối chiếu.
- Kiểm tra trường hợp `alpha = 0`.
- Kiểm tra trường hợp danh mục chưa biết phải ném `ValueError`.
- Kiểm tra ví dụ tính tay PlayTennis.
- Kiểm tra tính ổn định số học khi số lượng đặc trưng lớn.

---

## 13. Quy định kiểm thử tổng thể

### 13.1. Kiểm thử tính đúng đắn

Mỗi hàm phải có:
- Kiểm thử trường hợp thông thường.
- Kiểm thử trường hợp biên.
- Kiểm thử đầu vào không hợp lệ.
- Kiểm thử kiểu dữ liệu và shape nếu có hỗ trợ mảng.
- Kiểm thử đối chiếu với oracle khi phù hợp.

### 13.2. Kiểm thử tính chất toán học
Ưu tiên kiểm tra các tính chất:
- Tổng PMF bằng 1.
- CDF nằm trong [0, 1] và không giảm.
- PDF không âm.
- Tính đối xứng của tổ hợp.
- Tính nhất quán giữa PMF và CDF.
- Kỳ vọng và phương sai phù hợp công thức lý thuyết.
- Xác suất hậu nghiệm có tổng bằng 1.
- Ma trận hiệp phương sai và các phép tính đa biến đúng shape.

### 13.3. Kiểm thử mô phỏng
- Cố định seed.
- So sánh trung bình mẫu với kỳ vọng lý thuyết.
- So sánh phương sai mẫu với phương sai lý thuyết.
- Chọn tolerance dựa trên sai số chuẩn hoặc đặc điểm phân phối.
- Không dùng một tolerance tùy ý giống nhau cho mọi phân phối.

### 13.4. Oracle tham chiếu
| Nhóm | Oracle |
|---|---|
| Giai thừa, chỉnh hợp, tổ hợp | `math.factorial`, `math.perm`, `math.comb` |
| Nhị thức | `scipy.stats.binom` |
| Siêu bội | `scipy.stats.hypergeom` |
| Poisson | `scipy.stats.poisson` |
| Chuẩn, đều, mũ | `scipy.stats.norm`, `uniform`, `expon` |
| Chuẩn đa biến | `scipy.stats.multivariate_normal` |
| Biến rời rạc | `scipy.stats.rv_discrete` |
| Categorical Naive Bayes | `sklearn.naive_bayes.CategoricalNB` |

### 13.5. Definition of Done
Một API chỉ được đánh dấu hoàn thành khi:
1. Đúng công thức và quy ước trong spec.
2. Có kiểm tra đầu vào.
3. Xử lý đủ các trường hợp biên đã quy định.
4. Có unit test cho trường hợp thông thường và bất thường.
5. Đối chiếu oracle hoặc ví dụ tính tay khi phù hợp.
6. Không sử dụng thư viện bị cấm trong mã triển khai.
7. Không phát sinh lỗi trong toàn bộ test suite của chương.
8. Tài liệu docstring mô tả rõ tham số, kiểu trả về, công thức và ngoại lệ.

---

## 14. Những điểm cần xác nhận trước khi triển khai

1. **`simulate_bayes`:** thống nhất cách xử lý khi không có mẫu nào khớp evidence.
2. **`CategoricalNaiveBayes`:** thống nhất cách khai báo danh mục hợp lệ và xử lý giá trị chưa xuất hiện.
3. **`JointDiscrete.min_variance_share`:** thống nhất cách xử lý khi mẫu số công thức bằng 0.
4. **Các tên `uniform_*`, `expon_*`:** bản này đề xuất cụ thể hóa thành `uniform_pdf`, `uniform_cdf`, `expon_pdf`, `expon_cdf`; cần đối chiếu tên trong spec gốc trước khi triển khai.

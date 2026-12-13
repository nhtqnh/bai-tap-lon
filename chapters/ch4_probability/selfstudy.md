# Chương 4. Những nội dung cần thiết về xác suất

## I. Các công thức định nghĩa xác suất
### 1. Công thức định nghĩa xác suất theo quan điểm cổ điển
$$P(A)=\frac{m}{n}$$

Trong đó:
- $m$: số kết cục thuận lợi cho $A$.
- $n$: số kết cục đồng khả năng.

### 2. Công thức định nghĩa xác suất theo quan điểm hình học
Giả sử phép thử có các kết cục đồng khả năng và $\Omega\subset\mathbb{R}^k$, có $0<m(\Omega)<+\infty$. Khi đó:
$$P(A)=\frac{m(A)}{m(\Omega)}$$

## II. Xác suất có điều kiện
### 1. Xác suất có điều kiện
Xác suất của biến cố $A$ xét trong điều kiện biến cố $B$ xảy ra được ký hiệu là $P(A\mid B)$ và được tính theo công thức:

$$P(A\mid B)=\frac{P(A.B)}{P(B)}$$

$P(A\mid B)$: là xác suất xảy ra $A$ khi đã xảy ra $B$.

**Công thức nhân:**
$$P(A.B)=P(A\mid B)\cdot P(B)$$

**Hệ quả:** $A$ và $B$ độc lập nhau khi và chỉ khi:
$$P(A.B)=P(A)\cdot P(B)$$

### 2. Công thức xác suất đầy đủ
Giả sử $A_1,A_2,\ldots,A_j,\ldots$ là hệ đầy đủ các biến cố có $P(A_j)>0$, với mọi $j$. Khi đó với mọi biến cố $A$, ta đều có:
$$P(A)=\sum_j P(A_j)\cdot P(A\mid A_j)$$

### 3. Công thức Bayes
**Công thức tổng quát:**
$$
P(A_k\mid A)=\frac{P(A_k)P(A\mid A_k)}{P(A)}=\frac{P(A_k)P(A\mid A_k)}{\sum_j P(A_j)P(A\mid A_j)}
$$

**Ví dụ:**
$$P(A\mid B)=\frac{P(B\mid A)P(A)}{P(B)}$$

### 4. Công thức Bernoulli
$$P_k(n,p)=\binom{n}{k}p^k(1-p)^{n-k},\qquad k=0,1,\ldots,n$$

## III. Phân phối xác suất của đại lượng ngẫu nhiên
### 1. Hàm phân phối xác suất (CDF)
**Định nghĩa:**
$$F(x)=F_X(x)=P(X\leq x),\qquad x\in\mathbb{R}$$

Sử dụng cho biến ngẫu nhiên rời rạc.

### 2. Hàm mật độ xác suất (PDF)
**Định nghĩa:** Biến ngẫu nhiên $\xi$ liên tục khi và chỉ khi tồn tại hàm mật độ xác suất $f(x)$ sao cho:

$$F(x)=\int_{-\infty}^{x}f(t)\,dt,\qquad x\in\mathbb{R}$$
$$P(a\leq X\leq b)=\int_a^b f(x)\,dx$$

Sử dụng cho biến ngẫu nhiên liên tục.
Áp dụng cho cả biến ngẫu nhiên rời rạc và liên tục.

## IV. Kỳ vọng, phương sai và độ lệch chuẩn
### 1. Kỳ vọng
Kỳ vọng của biến ngẫu nhiên $X$ (còn gọi là giá trị trung bình của $X$) là số được ký hiệu $EX$ và được xác định như sau:

**Biến rời rạc:**
$$EX=\sum_j p_jx_j$$

**Biến liên tục:**
$$EX=\int_{-\infty}^{+\infty}xf(x)\,dx$$

### 2. Phương sai và độ lệch chuẩn
**Phương sai:** Phương sai của biến ngẫu nhiên $X$ là số được ký hiệu là $DX$ (hoặc $\operatorname{Var}(X)$).
Công thức: $$DX=E[(X-EX)^2]$$

**Độ lệch chuẩn:** Là căn bậc hai của phương sai
Công thức: $$\sigma=\sqrt{DX}$$

**Trung vị:** Là vị trí chia phân phối xác suất thành hai nửa đều nhau.
Ký hiệu: $Q_{0,5}$.

**Mốt ($\operatorname{Mod}X$):**
- Biến rời rạc: Là giá trị của $X$ có xác suất lớn nhất.
- Biến liên tục: Là giá trị của $X$ làm cho hàm mật độ xác suất đạt giá trị lớn nhất.

## V. Các mô hình phân phối xác suất quan trọng
### 1. Phân phối Bernoulli
$X\sim\operatorname{Bernoulli}(p)$, $0\le p\le1$.
$$P(X=1)=p,\qquad P(X=0)=1-p.$$
$$E[X]=p,\qquad \operatorname{Var}(X)=p(1-p).$$

**Ứng dụng:** mô hình hóa kết quả nhị phân, phân loại hai lớp.

### 2. Phân phối nhị thức (Binomial)
$X\sim B(n,p)$, với $n$ nguyên không âm và $0\le p\le1$.
$$P(X=k)=\binom{n}{k}p^k(1-p)^{n-k},\qquad k=0,\ldots,n.$$
$$E[X]=np,\qquad \operatorname{Var}(X)=np(1-p).$$

**Ứng dụng:** mô hình hóa số lần thành công trong $n$ phép thử Bernoulli độc lập. Không nhầm với phân phối siêu bội, vốn mô hình hóa lấy mẫu không hoàn lại từ tổng thể hữu hạn.

### 3. Phân phối phân loại (Categorical)
$X\sim\operatorname{Categorical}(p_1,\ldots,p_K)$, với $p_i\ge0$ và $\sum_i p_i=1$.

$$P(X=i)=p_i,\qquad i=1,\ldots,K.$$

**Ứng dụng:** mô hình hóa một kết quả thuộc một trong nhiều lớp; liên quan đến Softmax và phân loại đa lớp. Kỳ vọng của mã số lớp không có ý nghĩa chung nếu nhãn chỉ mang tính định danh.

### 4. Phân phối Poisson
$X\sim\operatorname{Poisson}(\lambda)$, $\lambda>0$.
$$P(X=k)=e^{-\lambda}\frac{\lambda^k}{k!},\qquad k=0,1,\ldots.$$
$$E[X]=\lambda,\qquad \operatorname{Var}(X)=\lambda.$$

**Ứng dụng:** mô hình hóa số sự kiện trong một khoảng thời gian hoặc không gian, chẳng hạn trong quá trình Poisson.

### 5. Phân phối chuẩn (Gaussian)
$X\sim N(\mu,\sigma^2)$, $\mu\in\mathbb R$, $\sigma>0$.
$$f_X(x)=\frac{1}{\sigma\sqrt{2\pi}}\exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right),\qquad x\in\mathbb R.$$
$$E[X]=\mu,\qquad \operatorname{Var}(X)=\sigma^2.$$

**Ứng dụng:** mô hình hóa nhiễu, Gaussian Naive Bayes và Gaussian Mixture Model.

### 6. Phân phối đều liên tục (Uniform)
$X\sim U(a,b)$, $a<b$.
$$f_X(x)=\begin{cases}\frac{1}{b-a},&a\le x\le b,\\0,&\text{ngược lại}.\end{cases}$$
$$E[X]=\frac{a+b}{2},\qquad \operatorname{Var}(X)=\frac{(b-a)^2}{12}.$$

**Ứng dụng:** sinh số ngẫu nhiên, lấy mẫu, khởi tạo trọng số và mô phỏng.

### 7. Phân phối mũ (Exponential)
$X\sim\operatorname{Exp}(\lambda)$, $\lambda>0$ là tham số tốc độ.
$$f_X(x)=\begin{cases}\lambda e^{-\lambda x},&x\ge0,\\0,&x<0.\end{cases}$$
$$E[X]=\frac1\lambda,\qquad \operatorname{Var}(X)=\frac1{\lambda^2}.$$

**Ứng dụng:** mô hình hóa thời gian chờ giữa các sự kiện của quá trình Poisson thuần nhất.

### 8. Phân phối Beta
$X\sim\operatorname{Beta}(\alpha,\beta)$, $\alpha,\beta>0$.
$$f_X(x)=\frac{x^{\alpha-1}(1-x)^{\beta-1}}{B(\alpha,\beta)},\qquad 0<x<1.$$

Trong đó $B(\alpha,\beta)=\frac{\Gamma(\alpha)\Gamma(\beta)}{\Gamma(\alpha+\beta)}$ là hàm Beta. Mật độ bằng 0 ngoài đoạn $[0,1]$; giá trị tại hai đầu không ảnh hưởng đến xác suất.

$$E[X]=\frac{\alpha}{\alpha+\beta},\qquad \operatorname{Var}(X)=\frac{\alpha\beta}{(\alpha+\beta)^2(\alpha+\beta+1)}.$$

**Ứng dụng:** mô hình hóa sự bất định của tham số xác suất trong Bayesian Learning.

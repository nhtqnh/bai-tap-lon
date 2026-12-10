# Spec Chương 1: Ma trận, Định thức, Hạng và Ma trận nghịch đảo

Tài liệu này đặc tả đầy đủ công thức toán học, đầu vào/đầu ra, điều kiện biên, ràng buộc thư viện và oracle kiểm chứng cho các hàm trong [ch1.py](file:///c:/Users/baodu/Downloads/bai-tap-lon-main/bai-tap-lon-main/mlmath/ch1.py), tuân thủ [RULES.md](file:///c:/Users/baodu/Downloads/bai-tap-lon-main/bai-tap-lon-main/flow/RULES.md).

---

## 1. Mục tiêu
Xây dựng từ đầu các thuật toán đại số tuyến tính cốt lõi bằng Python 3.10+ và NumPy (chỉ dùng mảng để lưu trữ/truy cập phần tử, không dùng hàm đại số tuyến tính có sẵn):
1. **Tính định thức theo 2 phương pháp** và đo thời gian chạy để so sánh thực nghiệm:
   - Khai triển Laplace đệ quy với độ phức tạp $O(n!)$.
   - Tam giác hóa sơ cấp (khử Gauss có chọn pivot và theo dõi dấu hoán vị) với độ phức tạp $O(n^3)$.
2. **Tìm hạng ma trận** bằng biến đổi sơ cấp về dạng bậc thang (Row Echelon Form).
3. **Tìm ma trận nghịch đảo theo 2 phương pháp**, báo lỗi `ValueError` khi $\det(A) = 0$:
   - Biến đổi Gauss–Jordan trên ma trận bổ sung $(A \mid I_n)$ có chọn pivot.
   - Công thức ma trận phụ hợp $A^{-1} = \dfrac{\operatorname{adj}(A)}{\det(A)}$.
4. Các phép toán ma trận nền tảng và hàm kiểm tra dạng cấu trúc ma trận trong `mlmath/ch1.py`.

---

## 2. Quy ước chung & Ràng buộc toàn chương
- **Kiểu dữ liệu:**
  - Mặc định chuyển đầu vào về `np.ndarray` kiểu `np.float64` (`np.asarray(A, dtype=np.float64)`).
  - Các hàm hỗ trợ số phức (`transpose`, `conjugate_transpose`, `is_hermitian`) giữ kiểu phức `np.complex128` khi đầu vào có kiểu phức (`np.iscomplexobj(A)`), ngược lại dùng `np.float64`.
- **Tính bất biến (Immutability):** Không sửa trực tiếp (in-place) các mảng đầu vào; luôn tạo bản sao (`copy=True`) trước khi thực hiện biến đổi sơ cấp.
- **Thư viện bị cấm trong `mlmath/ch1.py`:** Tuyệt đối **không** dùng `@`, `np.dot`, `np.matmul`, `np.einsum`, `np.linalg.*` (`det`, `inv`, `matrix_rank`, `solve`, `eig`, `cholesky`), `scipy.linalg.*` trong mã cài đặt. Các hàm này chỉ được phép dùng trong `tests/` làm **oracle đối chiếu**.
- **Xử lý lỗi chuẩn:** Mọi vi phạm kích thước, số chiều (`ndim != 2`), ma trận không vuông (khi hàm yêu cầu vuông), tham số `tol <= 0`, `k < 0`, hoặc ma trận suy biến ($\det(A) = 0$) đều phải ném `ValueError` với thông báo mô tả rõ nguyên nhân và kích thước thực tế.

---

## 3. Đặc tả chi tiết các thuật toán cốt lõi

### 3.1. `det_laplace(A)` — Tính định thức bằng khai triển Laplace đệ quy $O(n!)$

#### Công thức toán học
Cho ma trận vuông $A = (a_{ij}) \in \mathbb{R}^{n \times n}$:
- Trường hợp cơ sở:
  - Với $n = 1$: $\det(A) = a_{00}$.
  - Với $n = 2$: $\det(A) = a_{00}a_{11} - a_{01}a_{10}$.
- Công thức đệ quy khai triển theo hàng đầu tiên ($i = 0$):
  $$\det(A) = \sum_{j=0}^{n-1} (-1)^{0 + j} \, a_{0j} \, \det(M_{0j})$$
  trong đó $M_{0j} \in \mathbb{R}^{(n-1) \times (n-1)}$ là ma trận con (minor) thu được bằng cách xóa hàng $0$ và cột $j$ của $A$.

#### Đầu vào / Đầu ra
- **Đầu vào:** `A: np.ndarray` — mảng 2 chiều vuông kích thước `(n, n)`, chuyển về `float64`.
- **Đầu ra:** `float` — giá trị $\det(A)$.

#### Độ phức tạp
- **Thời gian:** $T(n) = n \cdot T(n-1) + O(n^2) \implies O(n!)$.
- **Không gian:** $O(n^2)$ trên mỗi mức đệ quy (tạo ma trận con kích thước $(n-1)\times(n-1)$), độ sâu ngăn xếp $O(n)$.

#### Điều kiện biên & Xử lý lỗi
1. `A.ndim != 2` hoặc `A.shape[0] != A.shape[1]` $\rightarrow$ ném `ValueError`.
2. Ma trận rỗng `shape == (0, 0)` $\rightarrow$ ném `ValueError` (không xét ma trận $0\times 0$ trong phạm vi bài toán, hoặc quy ước rõ không hợp lệ).
3. $n = 1$: trả về `float(A[0, 0])`.
4. Ma trận có hàng/cột toàn $0$, hai hàng tỷ lệ $\rightarrow$ trả về `0.0`.
5. Ma trận chứa số âm, số thực dấu phẩy động.
6. *Lưu ý hiệu năng:* Chỉ chạy trong benchmark/test với $n \le 10$ (vì $10! = 3{,}628{,}800$ lần gọi cơ sở).

#### Oracle kiểm chứng
1. **Tính tay:**
   - $A_1 = \begin{pmatrix} 5 \end{pmatrix} \implies \det = 5$.
   - $A_2 = \begin{pmatrix} 3 & 8 \\ 4 & 6 \end{pmatrix} \implies \det = 3\cdot 6 - 8\cdot 4 = -14$.
   - $A_3 = \begin{pmatrix} 1 & 2 & 3 \\ 0 & 1 & 4 \\ 5 & 6 & 0 \end{pmatrix} \implies \det = 1(0 - 24) - 2(0 - 20) + 3(0 - 5) = 1$.
2. **Thư viện chuẩn:** So sánh với `np.linalg.det(A)` với sai số $|\text{res} - \text{oracle}| < 10^{-9}$ trên các ma trận ngẫu nhiên $n \in \{1, 2, 3, 4, 5, 6\}$.
3. **Tính chất đại số:** $\det(I_n) = 1$, $\det(A^T) = \det(A)$, $\det(cA) = c^n \det(A)$, $\det(AB) = \det(A)\det(B)$.

---

### 3.2. `det_gauss(A, tol=1e-12)` — Tính định thức bằng tam giác hóa sơ cấp $O(n^3)$

#### Công thức toán học
Dùng các phép biến đổi sơ cấp trên hàng đưa $A$ về ma trận tam giác trên $U = (u_{ij})$:
1. **Hoán vị hai hàng $i \leftrightarrow p$ ($i \neq p$):** định thức đổi dấu, cập nhật `sign *= -1`.
2. **Cộng bội của một hàng vào hàng khác ($R_r \leftarrow R_r - \alpha R_i$, với $\alpha = \dfrac{u_{ri}}{u_{ii}}$):** định thức **không đổi**.
3. Chọn phần tử trụ (partial pivoting) ở bước $i$: tìm $p = \arg\max_{i \le r < n} |u_{ri}|$ để tránh chia cho $0$ và tăng ổn định số học. Nếu $|u_{pi}| \le \text{tol}$ thì cột đang xét phụ thuộc tuyến tính $\implies \det(A) = 0.0$.

Khi thu được ma trận tam giác trên $U$:
$$\det(A) = \text{sign} \cdot \prod_{i=0}^{n-1} u_{ii}, \quad \text{sign} \in \{+1, -1\}$$

#### Đầu vào / Đầu ra
- **Đầu vào:**
  - `A: np.ndarray` — mảng 2 chiều vuông kích thước `(n, n)`, chuyển về `float64` (tạo bản sao `U = A.astype(np.float64, copy=True)`).
  - `tol: float = 1e-12` — ngưỡng nhận biết pivot bằng $0$ (`tol > 0`).
- **Đầu ra:** `float` — giá trị $\det(A)$.

#### Độ phức tạp
- **Thời gian:** $O(n^3)$ (chính xác khoảng $\frac{2}{3}n^3$ phép tính số thực).
- **Không gian:** $O(n^2)$ cho bản sao ma trận $U$.

#### Điều kiện biên & Xử lý lỗi
1. `A.ndim != 2` hoặc `A.shape[0] != A.shape[1]` hoặc `A.shape[0] == 0` $\rightarrow$ ném `ValueError`.
2. `tol <= 0` $\rightarrow$ ném `ValueError`.
3. `u_{ii} == 0` nhưng tồn tại $u_{ri} \neq 0$ ở dưới $\rightarrow$ bắt buộc hoán vị hàng (partial pivoting) và đảo dấu `sign`, không được chia cho $0$.
4. Ma trận suy biến (cột trụ có $|u_{pi}| \le \text{tol}$) $\rightarrow$ trả về `0.0` ngay lập tức.
5. Ma trận $1\times 1$, ma trận đường chéo, ma trận tam giác sẵn, ma trận hoán vị (kiểm tra dấu hoán vị lẻ/chẵn).
6. Không sửa mảng `A` đầu vào.

#### Oracle kiểm chứng
1. **Đối chiếu chéo với `det_laplace`:** Trên cùng tập ma trận vuông $n \in \{1, \dots, 7\}$, kiểm tra `np.isclose(det_gauss(A), det_laplace(A), rtol=1e-9, atol=1e-10)`.
2. **Thư viện chuẩn:** Đối chiếu với `np.linalg.det(A)` cho $n \in \{1, 2, 5, 10, 30, 50\}$ bằng `np.isclose(..., rtol=1e-9, atol=1e-10)`.
3. **Tính chất đại số:** Ma trận hoán vị $P$ với $k$ phép đổi chỗ có $\det(P) = (-1)^k$; $\det(AB) = \det(A)\det(B)$; $\det(A^T) = \det(A)$.

---

### 3.3. Đặc tả so sánh thời gian chạy `det_laplace` vs `det_gauss`

- **Mục tiêu:** Chứng minh thực nghiệm sự chênh lệch tăng trưởng $O(n!)$ so với $O(n^3)$ trong khi kết quả khớp nhau.
- **Đầu vào thực nghiệm:** Dãy kích thước $n \in \{2, 3, 4, 5, 6, 7, 8, 9\}$ (có thể thêm $n = 10$ cho `det_laplace` nếu thời gian cho phép, và $n \in \{10, 20, 50, 100\}$ riêng cho `det_gauss`); ma trận ngẫu nhiên sinh bằng `np.random.default_rng(seed)` với phân phối chuẩn hoặc đồng nhất trên $[-5, 5]$ (khả nghịch).
- **Phương pháp đo:** Sử dụng `time.perf_counter()` đo thời gian thực thi (giây) của từng hàm; có thể lặp $R$ lần cho $n$ nhỏ để giảm nhiễu hệ điều hành và lấy trung vị/trung bình.
- **Đầu ra & Tiêu chí kiểm chứng (Oracle):**
  - Bảng so sánh `(n, time_laplace_s, time_gauss_s, speedup, abs_diff)` và đồ thị `n` theo thời gian (thang log).
  - Độ lệch kết quả tại mọi $n$ chung phải thỏa $|\det_{\text{laplace}}(A) - \det_{\text{gauss}}(A)| < 10^{-8}$.
  - Khi $n \ge 8$, thời gian `det_laplace` vượt trội đáng kể so với `det_gauss` ($t_{\text{laplace}} \gg t_{\text{gauss}}$) và tỷ lệ $t(n) / t(n-1)$ của `det_laplace` xấp xỉ $n$.

---

### 3.4. `matrix_rank(A, tol=1e-10)` — Tìm hạng ma trận bằng biến đổi bậc thang

#### Công thức toán học
Cho ma trận chữ nhật $A \in \mathbb{R}^{m \times n}$. Hạng của ma trận $\operatorname{rank}(A)$ bằng số hàng khác $0$ (tương đương số phần tử trụ — pivot) sau khi đưa $A$ về dạng bậc thang hàng (Row Echelon Form) bằng các phép biến đổi sơ cấp trên hàng:
1. Duyệt từng cột $j = 0, \dots, n-1$ với con trỏ hàng hiện tại `row = 0`:
   - Tìm hàng trụ $p = \arg\max_{\text{row} \le r < m} |U_{rj}|$.
   - Nếu $|U_{pj}| \le \text{tol}$: cột $j$ không có phần tử trụ (toàn giá trị xem như $0$ từ hàng `row` trở xuống), chuyển sang cột $j + 1$.
   - Ngược lại: hoán vị hàng `row` và hàng `p`; khử toàn bộ các phần tử bên dưới hàng `row` ở cột $j$:
     $$U_{r, j:} \leftarrow U_{r, j:} - \frac{U_{rj}}{U_{\text{row}, j}} \, U_{\text{row}, j:} \quad \forall r \in \{\text{row}+1, \dots, m-1\}$$
     tăng `row += 1`.
2. Kết thúc khi `row == m` hoặc duyệt hết $n$ cột. Giá trị trả về là `rank = row`.
3. Định lý bất biến hạng: $0 \le \operatorname{rank}(A) \le \min(m, n)$.

#### Đầu vào / Đầu ra
- **Đầu vào:**
  - `A: np.ndarray` — mảng 2 chiều bất kỳ kích thước `(m, n)` (có thể $m < n$, $m = n$, hoặc $m > n$), chuyển về `float64` (tạo bản sao).
  - `tol: float = 1e-10` — ngưỡng coi phần tử bằng $0$ (`tol > 0`).
- **Đầu ra:** `int` — số nguyên không âm là hạng của ma trận $A$.

#### Độ phức tạp
- **Thời gian:** $O(m \cdot n \cdot \min(m, n))$.
- **Không gian:** $O(m \cdot n)$.

#### Điều kiện biên & Xử lý lỗi
1. `A.ndim != 2` hoặc `A.shape[0] == 0` hoặc `A.shape[1] == 0` $\rightarrow$ ném `ValueError`.
2. `tol <= 0` $\rightarrow$ ném `ValueError`.
3. Ma trận toàn $0$ $\rightarrow$ trả về `0`.
4. Ma trận $1 \times n$ hoặc $m \times 1$: toàn $0 \rightarrow 0$, có phần tử khác $0 \rightarrow 1$.
5. Ma trận có các hàng/cột phụ thuộc tuyến tính (ví dụ hàng $3$ bằng tổng hàng $1$ và hàng $2$, hoặc nhiễu số học cỡ $10^{-15} < \text{tol}$).
6. Ma trận chữ nhật cao ($m > n$) và chữ nhật dẹt ($m < n$).
7. Không sửa mảng `A` đầu vào.

#### Oracle kiểm chứng
1. **Tính tay:**
   - $A = \begin{pmatrix} 1 & 2 & 3 \\ 2 & 4 & 6 \\ 0 & 1 & 1 \end{pmatrix} \implies \operatorname{rank}(A) = 2$.
   - $B = \begin{pmatrix} 1 & 0 & 2 & 1 \\ 0 & 1 & -1 & 2 \\ 2 & 1 & 3 & 4 \end{pmatrix}$ (hàng 3 = $2\cdot R_1 + R_2$) $\implies \operatorname{rank}(B) = 2$.
2. **Thư viện chuẩn:** Đối chiếu với `np.linalg.matrix_rank(A, tol=tol)` (lưu ý `np.linalg.matrix_rank` dùng giá trị kỳ dị; thử nghiệm trên ma trận xác định hạng rõ ràng $A = U V^T$ với $U \in \mathbb{R}^{m \times r}, V \in \mathbb{R}^{n \times r}$ đủ hạng $r$ để đảm bảo khớp tuyệt đối).
3. **Tính chất đại số:**
   - $\operatorname{rank}(A) = \operatorname{rank}(A^T)$.
   - Với ma trận vuông $n\times n$: $\operatorname{rank}(A) = n \iff \det(A) \neq 0$.
   - $\operatorname{rank}(I_n) = n$, $\operatorname{rank}(\mathcal{O}_{m\times n}) = 0$.

---

### 3.5. `inverse_gj(A, tol=1e-12)` — Tìm ma trận nghịch đảo bằng Gauss–Jordan trên $(A \mid I)$ có chọn pivot

#### Công thức toán học
Cho ma trận vuông $A \in \mathbb{R}^{n \times n}$ khả nghịch ($\det(A) \neq 0$). Lập ma trận mở rộng $[A \mid I_n] \in \mathbb{R}^{n \times 2n}$ và thực hiện các phép biến đổi sơ cấp trên hàng để đưa nửa trái về ma trận đơn vị $I_n$:
$$[A \mid I_n] \xrightarrow{\text{biến đổi sơ cấp hàng}} [I_n \mid A^{-1}]$$

Các bước cho mỗi cột trụ $i = 0, \dots, n-1$:
1. **Chọn pivot (Partial Pivoting):** Tìm $p = \arg\max_{i \le r < n} |M_{ri}|$.
2. **Kiểm tra suy biến:** Nếu $|M_{pi}| \le \text{tol}$ thì $\det(A) = 0$ $\rightarrow$ **ném `ValueError`**.
3. **Hoán vị hàng:** Nếu $p \neq i$, đổi chỗ hàng $i$ và hàng $p$ trong toàn ma trận mở rộng $M$.
4. **Chuẩn hóa hàng trụ:** Chia toàn bộ hàng $i$ cho phần tử trụ $M_{ii}$:
   $$M_{i, :} \leftarrow \frac{1}{M_{ii}} M_{i, :}$$
5. **Khử cả trên và dưới hàng trụ:** Với mọi $r \in \{0, \dots, n-1\} \setminus \{i\}$:
   $$M_{r, :} \leftarrow M_{r, :} - M_{ri} \, M_{i, :}$$
6. Sau $n$ bước, trả về nửa phải $M_{:, n:2n} \in \mathbb{R}^{n \times n}$.

#### Đầu vào / Đầu ra
- **Đầu vào:**
  - `A: np.ndarray` — mảng 2 chiều vuông kích thước `(n, n)`, chuyển về `float64` (không sửa mảng gốc).
  - `tol: float = 1e-12` — ngưỡng nhận biết pivot bằng $0$ (`tol > 0`).
- **Đầu ra:** `np.ndarray` — mảng 2 chiều kích thước `(n, n)`, kiểu `float64`, là $A^{-1}$.

#### Độ phức tạp
- **Thời gian:** $O(n^3)$.
- **Không gian:** $O(n^2)$ (ma trận mở rộng kích thước $n \times 2n$).

#### Điều kiện biên & Xử lý lỗi
1. `A.ndim != 2` hoặc `A.shape[0] != A.shape[1]` hoặc `A.shape[0] == 0` $\rightarrow$ ném `ValueError`.
2. `tol <= 0` $\rightarrow$ ném `ValueError`.
3. **Ma trận suy biến ($\det(A) = 0$):** ma trận toàn $0$, có hai hàng/cột tỷ lệ hoặc phụ thuộc tuyến tính, hoặc ma trận gần suy biến có $|M_{pi}| \le \text{tol}$ $\rightarrow$ **ném `ValueError`**.
4. Ma trận có $a_{00} = 0$ nhưng khả nghịch (ví dụ $\begin{pmatrix} 0 & 1 \\ 1 & 0 \end{pmatrix}$) $\rightarrow$ phải chọn pivot thành công và trả về đúng nghịch đảo, không được báo lỗi oan.
5. Ma trận $1 \times 1$: $[[a]] \to [[1/a]]$ nếu $|a| > \text{tol}$, ngược lại ném `ValueError`.
6. Ma trận đơn vị, ma trận đường chéo, ma trận trực giao.

#### Oracle kiểm chứng
1. **Tính tay:**
   $$A = \begin{pmatrix} 4 & 7 \\ 2 & 6 \end{pmatrix} \implies A^{-1} = \frac{1}{10} \begin{pmatrix} 6 & -7 \\ -2 & 4 \end{pmatrix} = \begin{pmatrix} 0.6 & -0.7 \\ -0.2 & 0.4 \end{pmatrix}$$
2. **Định nghĩa nghịch đảo:** $A \cdot A^{-1} = I_n$ và $A^{-1} \cdot A = I_n$ (kiểm tra bằng `matrix_mul` hoặc `@` trong test với `atol=1e-10`).
3. **Thư viện chuẩn:** Đối chiếu với `np.linalg.inv(A)` bằng `np.allclose(..., rtol=1e-9, atol=1e-10)` trên nhiều kích thước $n \in \{1, 2, 3, 5, 10, 20\}$.

---

### 3.6. `inverse_adjugate(A, tol=1e-12)` — Tìm ma trận nghịch đảo bằng công thức $\operatorname{adj}(A) / \det(A)$

#### Công thức toán học
Cho ma trận vuông $A \in \mathbb{R}^{n \times n}$ khả nghịch ($\det(A) \neq 0$):
- Phần bù đại số (cofactor) tại vị trí $(i, j)$:
  $$C_{ij} = (-1)^{i+j} \, \det(M_{ij})$$
  trong đó $M_{ij} \in \mathbb{R}^{(n-1)\times(n-1)}$ là ma trận con thu được khi xóa hàng $i$ và cột $j$ của $A$.
- Ma trận phụ hợp (adjugate) là chuyển vị của ma trận phần bù đại số:
  $$\operatorname{adj}(A) = C^T, \quad (\operatorname{adj}(A))_{ij} = C_{ji}$$
- Ma trận nghịch đảo:
  $$A^{-1} = \frac{1}{\det(A)} \operatorname{adj}(A)$$
- Trường hợp riêng $n = 1$: với $A = (a_{00})$, $\operatorname{adj}(A) = (1)$ và $\det(A) = a_{00} \implies A^{-1} = (1 / a_{00})$ khi $|a_{00}| > \text{tol}$.

*(Lưu ý cài đặt: Nên tính $\det(A)$ và $\det(M_{ij})$ bằng `det_gauss` để tránh bùng nổ $O(n!)$ của `det_laplace` khi $n \ge 6$; kiểm tra $|\det(A)| \le \text{tol}$ trước khi chia.)*

#### Đầu vào / Đầu ra
- **Đầu vào:**
  - `A: np.ndarray` — mảng 2 chiều vuông kích thước `(n, n)`, chuyển về `float64`.
  - `tol: float = 1e-12` — ngưỡng kiểm tra $\det(A) = 0$ (`tol > 0`).
- **Đầu ra:** `np.ndarray` — mảng 2 chiều kích thước `(n, n)`, kiểu `float64`, là $A^{-1}$.

#### Độ phức tạp
- **Thời gian:**
  - Nếu dùng `det_gauss` cho $n^2$ ma trận con $(n-1)\times(n-1)$: $O(n^2 \cdot n^3) = O(n^5)$.
  - Nếu dùng `det_laplace`: $O(n^2 \cdot (n-1)!) = O(n \cdot n!)$.
- **Không gian:** $O(n^2)$.

#### Điều kiện biên & Xử lý lỗi
1. `A.ndim != 2` hoặc `A.shape[0] != A.shape[1]` hoặc `A.shape[0] == 0` $\rightarrow$ ném `ValueError`.
2. `tol <= 0` $\rightarrow$ ném `ValueError`.
3. **Ma trận suy biến:** Khi $|\det(A)| \le \text{tol}$ $\rightarrow$ **ném `ValueError`**.
4. Trường hợp $n = 1$: không xóa hàng/cột tạo mảng rỗng `(0, 0)`; xử lý trực tiếp $A^{-1} = [[1.0 / a_{00}]]$.
5. Không sửa mảng `A` đầu vào.

#### Oracle kiểm chứng
1. **Đối chiếu chéo với `inverse_gj`:** Trên cùng ma trận khả nghịch $n \in \{1, 2, 3, 4, 5, 6\}$, kiểm tra `np.allclose(inverse_adjugate(A), inverse_gj(A), rtol=1e-9, atol=1e-10)`.
2. **Thư viện chuẩn & Định nghĩa:** Đối chiếu với `np.linalg.inv(A)` và kiểm tra $A \cdot A^{-1} = I_n$.
3. **Tính chất của ma trận phụ hợp:** $A \cdot \operatorname{adj}(A) = \det(A) \cdot I_n$ (kiểm tra gián tiếp qua $\det(A) \cdot A^{-1}$).

---

## 4. Đặc tả các hàm nền tảng & kiểm tra cấu trúc khác trong `mlmath/ch1.py`

| Hàm | Công thức toán học | Đầu vào / Đầu ra | Biên & Lỗi (`ValueError`) | Oracle kiểm chứng |
| :--- | :--- | :--- | :--- | :--- |
| `transpose(A)` | $(A^T)_{ji} = A_{ij}$ | Vào: `A` 2D `(m, n)` (thực/phức)<br>Ra: 2D `(n, m)` | `A.ndim != 2`; không sửa `A`; hỗ trợ `(1, n)`, `(n, 1)` | `A.T`, $(A^T)^T = A$ |
| `conjugate_transpose(A)` | $(A^H)_{ji} = \overline{A_{ij}}$ | Vào: `A` 2D `(m, n)` (thực/phức)<br>Ra: 2D `(n, m)` | `A.ndim != 2`; không sửa `A`; phần ảo đổi dấu | `A.conj().T`, $(A^H)^H = A$ |
| `matrix_add(A, B)` | $C_{ij} = A_{ij} + B_{ij}$ | Vào: `A, B` 2D cùng shape `(m, n)`<br>Ra: 2D `(m, n)` `float64` | `ndim != 2` hoặc `A.shape != B.shape` | `A + B`, $A + \mathcal{O} = A$ |
| `matrix_mul(A, B)` | $C_{ij} = \sum_{k=0}^{p-1} A_{ik} B_{kj}$ | Vào: `A` `(m, p)`, `B` `(p, n)`<br>Ra: 2D `(m, n)` `float64` | `ndim != 2` hoặc `A.shape[1] != B.shape[0]` | `A @ B`, $AI = A$, $(AB)C = A(BC)$ |
| `matrix_power(A, k)` | $A^0 = I_n$, $A^k = \underbrace{A \cdots A}_{k\text{ lần}}$ ($O(n^3 \log k)$ bằng lũy thừa nhị phân) | Vào: `A` vuông `(n, n)`, `k: int >= 0`<br>Ra: 2D `(n, n)` `float64` | `A.ndim != 2`, không vuông, `k < 0` hoặc `not isinstance(k, int)` (hoặc `bool`) | `np.linalg.matrix_power(A, k)`, $A^0 = I_n$, $A^2 = A \cdot A$ |
| `is_echelon(A, tol=1e-10)` | Chỉ số cột phần tử khác $0$ đầu tiên (leading entry, $|a_{ij}| > \text{tol}$) tăng ngặt theo hàng; mọi hàng toàn $0$ ($\|R_i\|_\infty \le \text{tol}$) nằm dưới cùng | Vào: `A` 2D `(m, n)`, `tol > 0`<br>Ra: `bool` | `ndim != 2`, `tol <= 0`, ma trận toàn $0$ (`True`), hàng $0$ xen giữa (`False`) | Tự kiểm chứng các mẫu bậc thang chuẩn, hàng $0$ nằm giữa, cột trụ trùng nhau |
| `is_upper_triangular(A, tol=1e-10)` | Vuông và $|a_{ij}| \le \text{tol}\;\forall i > j$ | Vào: `A` vuông `(n, n)`, `tol > 0`<br>Ra: `bool` | `ndim != 2` hoặc không vuông, `tol <= 0`, $n=1$ (`True`) | `np.allclose(A, np.triu(A), atol=tol)` |
| `is_lower_triangular(A, tol=1e-10)` | Vuông và $|a_{ij}| \le \text{tol}\;\forall i < j$ | Vào: `A` vuông `(n, n)`, `tol > 0`<br>Ra: `bool` | `ndim != 2` hoặc không vuông, `tol <= 0`, $n=1$ (`True`) | `np.allclose(A, np.tril(A), atol=tol)` |
| `is_diagonal(A, tol=1e-10)` | Vuông và $|a_{ij}| \le \text{tol}\;\forall i \neq j$ | Vào: `A` vuông `(n, n)`, `tol > 0`<br>Ra: `bool` | `ndim != 2` hoặc không vuông, `tol <= 0`, ma trận $0$ (`True`) | `is_upper_triangular(A)` và `is_lower_triangular(A)` |
| `is_symmetric(A, tol=1e-10)` | Vuông thực và $|a_{ij} - a_{ji}| \le \text{tol}\;\forall i, j$ | Vào: `A` vuông `(n, n)`, `tol > 0`<br>Ra: `bool` | `ndim != 2` hoặc không vuông, `tol <= 0`, ma trận phức | `np.allclose(A, A.T, atol=tol)` |
| `is_hermitian(A, tol=1e-10)` | Vuông (thực/phức) và $|a_{ij} - \overline{a_{ji}}| \le \text{tol}\;\forall i, j$ | Vào: `A` vuông `(n, n)`, `tol > 0`<br>Ra: `bool` | `ndim != 2` hoặc không vuông, `tol <= 0`, đường chéo có phần ảo khác $0$ (`False`) | `np.allclose(A, A.conj().T, atol=tol)` |

---

## 5. Tổng hợp Oracle kiểm chứng độc lập (Không dùng hàm tự cài để tự chấm)
Mỗi bài kiểm thử trong `chapters/ch1_linear_algebra/tests/` (hoặc file test Chương 1) phải đối chiếu ít nhất 2 loại oracle độc lập:
1. **Oracle tính tay (Hand-calculated):** Kết quả giải tích chính xác cho các ma trận nhỏ ($1\times 1$, $2\times 2$, $3\times 3$, $3\times 4$), ma trận suy biến, ma trận có phần tử đường chéo bằng $0$ cần đổi hàng.
2. **Oracle thư viện chuẩn (NumPy / SciPy):**
   - `det_laplace`, `det_gauss` $\leftrightarrow$ `np.linalg.det`
   - `matrix_rank` $\leftrightarrow$ `np.linalg.matrix_rank` và hạng biết trước qua tích $U_{m \times r} V_{r \times n}$
   - `inverse_gj`, `inverse_adjugate` $\leftrightarrow$ `np.linalg.inv`
3. **Oracle bất biến toán học (Algebraic invariants):**
   - $\det(A) = \det(A^T)$, $\det(AB) = \det(A)\det(B)$, $\det(cA) = c^n \det(A)$
   - $A \cdot A^{-1} = I_n$, $A^{-1} \cdot A = I_n$
   - $\operatorname{rank}(A) = \operatorname{rank}(A^T)$, $\operatorname{rank}(A) = n \iff \det(A) \neq 0$
   - Kiểm tra bất biến mảng đầu vào (`np.array_equal(A, A_orig)`).

---

## 6. Tiêu chí hoàn thành (Definition of Done)
- [ ] Mọi hàm trong `mlmath/ch1.py` được cài đặt theo từng bước nhỏ từ đặc tả này, có đủ type hints và docstring chuẩn (công thức, tham số, giá trị trả về, biên, độ phức tạp).
- [ ] Không sử dụng `@`, `np.dot`, `np.matmul`, `np.linalg.*` trong `mlmath/ch1.py`.
- [ ] Đủ test case cho mọi hàm (tối thiểu 5 test case mỗi hàm cốt lõi, gồm ít nhất 2 trường hợp biên và test `ValueError` khi $\det(A) = 0$ / sai kích thước), chạy `pytest` pass 100%.
- [ ] Có script/kết quả đo thời gian chạy so sánh `det_laplace` $O(n!)$ và `det_gauss` $O(n^3)$ ghi lại trong `chapters/ch1_linear_algebra/analysis.md`.
- [ ] Cập nhật đầy đủ `chapters/ch1_linear_algebra/prompts.md` và `PROMPT_LOG.md`.

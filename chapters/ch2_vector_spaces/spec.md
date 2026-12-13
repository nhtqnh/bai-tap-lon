# Spec Chương 2: Không gian véc tơ và Ánh xạ tuyến tính

Tài liệu này đặc tả đầy đủ công thức toán học, quy ước biểu diễn, đầu vào/đầu ra, điều kiện biên, ràng buộc thư viện và oracle kiểm chứng cho các hàm trong [ch2.py](../../mlmath/ch2.py) và các bài tập trong `chapters/ch2_vector_spaces/src/`, bám sát giáo trình Chương 2 và tuân thủ [RULES.md](../../flow/RULES.md).

## 1. Mục tiêu
Cài đặt từ đầu bằng Python 3.10+ và NumPy (chỉ dùng mảng và các phép toán phần tử/tích ma trận `@`; **tuyệt đối không** dùng `np.linalg.*`, `scipy.linalg.*`, `np.roots`, `np.poly`):
1. **Hệ véc tơ, độc lập tuyến tính, hạng, trích cơ sở và số chiều** trong $\mathbb{R}^n$.
2. **Các chuẩn trong không gian $\mathbb{R}^n$ và $\mathbb{R}^{m \times n}$:** chuẩn Euclid $\|x\|_2$, chuẩn Max $\|x\|_\infty$, chuẩn $\ell_p$ $\|x\|_p$ ($p \ge 1$), chuẩn Frobenius $\|A\|_F$; kèm script vẽ hình cầu đơn vị $\bar{B}(0, 1)$ và mặt cầu $S(0, 1)$ trong $\mathbb{R}^2$.
3. **Đổi cơ sở trong $\mathbb{R}^n$:** tìm ma trận chuyển $P_{(B \to S)}$ bằng thuật toán khử hàng $(B^* \mid S^*) \to (I \mid A)$ và kiểm tra $[u]_B = A \cdot [u]_S$.
4. **Quá trình trực chuẩn hóa Gram–Schmidt** (cả bản cổ điển theo bài giảng và bản cải tiến MGS để đối chiếu ổn định số học).
5. **Ánh xạ tuyến tính:** lập ma trận chính tắc $A = ([f(e_1)], \dots, [f(e_n)])$, tìm cơ sở của $\mathrm{Ker}(f)$ và $\mathrm{Im}(f)$ bằng RREF, kiểm chứng định lý hạng–số khuyết $\dim \mathrm{Im}(f) + \dim \mathrm{Ker}(f) = n$, và công thức ma trận đồng dạng khi đổi cơ sở $A' = P^{-1} A P$.
6. **Trị riêng, vector riêng và chéo hóa trực giao:** đa thức đặc trưng (Faddeev–LeVerrier), không gian riêng $N_\lambda$, tìm trị riêng/vector riêng (Jacobi cho ma trận đối xứng thực; Hessenberg + Francis QR + RREF phức cho ma trận tổng quát), chéo hóa trực giao $P^T A P = D$ và lũy thừa $A^k = P D^k P^{-1}$.
7. **Ma trận xác định dương & Vết:** kiểm tra bằng tiêu chuẩn Sylvester ($\det(A_k) > 0$), tự cài khai triển Cholesky $A = L L^H$, và `matrix_trace(A)`.

## 2. Quy ước chung & Ràng buộc toàn chương
- **Kiểu dữ liệu:** Mặc định chuẩn hóa mảng thực về `np.float64` (tạo bản sao `copy=True`, **không** sửa đổi in-place mảng đầu vào). Riêng các hàm hỗ trợ số phức (`norm_frobenius`, `cholesky_decomposition`, `eigenvalues_eigenvectors`, `eigenspace`) chuyển mảng phức về `np.complex128`.
- **Quy ước vector và cơ sở (theo giáo trình Chương 2):**
  - “Ngưỡng sai số tol được quy về ngưỡng tương đối theo độ lớn ma trận threshold = tol * _scale(A) với _scale(A) = max|a_ij| (hoặc 1.0 nếu ma trận toàn 0) để ổn định trên ma trận có phần tử rất lớn hoặc rất nhỏ.” Áp dụng cho pivot, phần dưới căn và độ lệch đối xứng; riêng Gram–Schmidt so `||u'_j||` với `tol * ||u_j||`. Đánh đổi: `diag(1e12, 1)` được xem là hạng 1.
  - Tọa độ véc tơ $u \in \mathbb{R}^n$ trong NumPy biểu diễn bằng mảng 1D `shape (n,)` (tương ứng cột tọa độ $[u]$ khi nhân ma trận).
  - Trong `is_linearly_independent`, `vector_system_rank`, `extract_basis`: mặc định `row_vectors=True` (mỗi **hàng** của mảng 2D `(m, n)` là một véc tơ trong $\mathbb{R}^n$, khớp với ma trận liên kết hàng $B^*$ ở VD1 trang 9); hỗ trợ `row_vectors=False` khi các véc tơ xếp theo cột `(n, m)`.
  - Trong `change_of_basis_matrix(B, S)`, `gram_schmidt(V)`, `linear_map_kernel_image(A)`, `orthogonal_diagonalize(A)`, `eigenvalues_eigenvectors(A)`: mỗi véc tơ là một **cột** (khớp ký hiệu $B^* = ([u_1]\ \dots\ [u_n])$ và $P = ([p_1]\ \dots\ [p_n])$ ở trang 10–11, 31–32).
- **Thư viện bị cấm trong `mlmath/ch2.py`:** `np.linalg.{inv, solve, det, matrix_rank, qr, eig, eigh, eigvals, cholesky, svd, lstsq, pinv}`, `scipy.linalg.*`, `np.roots`, `np.poly`, `np.linalg.norm`. Được tái sử dụng các hàm đã tự cài ở `mlmath/ch1.py` (`det_gauss`, `inverse_gj`, `matrix_rank`, `is_symmetric`, `is_hermitian`).
- **Xử lý lỗi:** Đầu vào sai số chiều, kích thước rỗng, không khớp chiều, `tol <= 0`, `p < 1`, ma trận suy biến / không khả nghịch / không xác định dương đều ném `ValueError` (hoặc `TypeError` khi sai kiểu không phải số thực/phức như `bool`).

## 3. Đặc tả chi tiết các hàm trong `mlmath/ch2.py`

### 3.1. Hệ vector, hạng và cơ sở
1. `vector_system_rank(vectors, tol=1e-10, *, row_vectors=True) -> int`
   - Đưa ma trận liên kết $B^*$ về dạng bậc thang bằng khử Gauss có partial pivoting, đếm số cột/hàng trụ có $|u_{pi}| > \mathrm{tol} \cdot \max|a_{ij}|$.
   - Biên: hệ toàn véc tơ $0 \implies 0$; hệ $m > n \implies \mathrm{rank} \le n$; mảng 1D hoặc rỗng $\implies$ `ValueError`.
2. `is_linearly_independent(vectors, tol=1e-10, *, row_vectors=True) -> bool`
   - Hệ gồm $m$ véc tơ trong $\mathbb{R}^n$ độc lập tuyến tính $\iff m \le n$ và $\mathrm{rank}(B^*) = m$.
   - Biên: chứa véc tơ $0 \implies$ `False`; $m = 1$ với $v \neq 0 \implies$ `True`; $m > n \implies$ `False`.
3. `extract_basis(vectors, tol=1e-10, *, row_vectors=True) -> np.ndarray`
   - Tìm các chỉ số cột trụ (pivot columns) khi khử Gauss trên ma trận liên kết cột $([v_1]\ \dots\ [v_m])$, giữ nguyên các véc tơ gốc ứng với các chỉ số trụ đó theo đúng thứ tự xuất hiện.
   - Đầu ra: mảng 2D các véc tơ cơ sở (hệ hàng shape `(r, n)` nếu `row_vectors=True`, hệ cột shape `(n, r)` nếu `row_vectors=False`). Nếu hệ toàn véc tơ $0$ (`rank == 0`), trả về mảng có 0 véc tơ (shape `(0, n)` hoặc `(n, 0)`).
- **Oracle:** Khớp `np.linalg.matrix_rank`; các véc tơ trong `extract_basis` có số lượng bằng `rank`, độc lập tuyến tính, và mọi véc tơ gốc nằm trong không gian sinh của chúng.

### 3.2. Các chuẩn trong $\mathbb{R}^n$ và $\mathbb{R}^{m \times n}$
1. `norm_l2(x) -> float`: $\|x\|_2 = \sqrt{\sum_{i=1}^n |x_i|^2}$ (dùng scaling theo `max(|x_i|)` để tránh overflow/underflow).
2. `norm_linf(x) -> float`: $\|x\|_\infty = \max_{1 \le i \le n} |x_i|$.
3. `norm_lp(x, p) -> float`: với $p \ge 1$, $\|x\|_p = \left(\sum_{i=1}^n |x_i|^p\right)^{1/p}$ (nếu $p = \infty$ quy về `norm_linf`; nếu $p < 1$ hoặc `bool`/`NaN` ném `ValueError`; dùng scaling $m \cdot (\sum |x_i / m|^p)^{1/p}$).
4. `norm_frobenius(A) -> float`: với $A \in \mathbb{R}^{m \times n}$ (hoặc $\mathbb{C}^{m \times n}$), $\|A\|_F = \sqrt{\sum_{i=1}^m \sum_{j=1}^n |a_{ij}|^2}$.
- **Biên:** `x = 0` trả về `0.0`; `n = 1`; mảng sai chiều (`ndim != 1` cho chuẩn véc tơ, `ndim != 2` cho Frobenius) hoặc rỗng $\implies$ `ValueError`.
- **Oracle:** So sánh với `np.linalg.norm(x, ord=...)` và `np.linalg.norm(A, 'fro')` (`atol=1e-12`); kiểm chứng 3 tiên đề chuẩn và VD trang 8 ($\|A\|_F = \sqrt{31}$).

### 3.3. Ma trận chuyển cơ sở `change_of_basis_matrix(B, S)`
- **Công thức (mục 2.3.3, trang 10–11):** Cho 2 cơ sở sắp thứ tự $B = \{u_1, \dots, u_n\}$ và $S = \{s_1, \dots, s_n\}$ xếp theo cột thành $B^*, S^* \in \mathbb{R}^{n \times n}$. Ma trận chuyển từ $B$ sang $S$ là:
  $$P_{(B \to S)} = ([s_1]_B\ [s_2]_B\ \dots\ [s_n]_B)$$
  tìm bằng biến đổi sơ cấp trên hàng (Gauss–Jordan có partial pivoting) trên ma trận bổ sung:
  $$(B^* \mid S^*) \longrightarrow (I_n \mid A) \implies P_{(B \to S)} = A.$$
- **Tính chất:** $[u]_B = A \cdot [u]_S$ và $P_{(S \to B)} = A^{-1}$.
- **Biên:** `B` hoặc `S` không vuông, khác kích thước, hoặc suy biến (không phải cơ sở) $\implies$ `ValueError`.
- **Oracle:**
  1. VD2 trang 11–12: $B = \{(1,0,1),(1,1,0),(0,1,1)\}$, $S = \{(1,2,3),(0,1,0),(0,0,1)\}$ $\implies A = \begin{pmatrix} 1 & -0.5 & 0.5 \\ 0 & 0.5 & -0.5 \\ 2 & 0.5 & 0.5 \end{pmatrix}$ và $[u]_S = (2,-3,5)^T \implies [u]_B = (6,-4,1)^T$.
  2. VD3 trang 12 trong $\mathbb{R}^4$.
  3. Đối chiếu `np.linalg.solve(B, S)`, kiểm tra $B \cdot P_{(B \to S)} = S$ và $P_{(B \to S)} \cdot P_{(S \to B)} = I_n$.

### 3.4. Trực chuẩn hóa Gram–Schmidt `gram_schmidt(V, tol=1e-10, *, method="classical")`
- **Công thức (mục 2.3.4, trang 13):** Cho $V = ([v_1]\ \dots\ [v_k]) \in \mathbb{R}^{n \times k}$ gồm $k \le n$ véc tơ độc lập tuyến tính:
  - `method="classical"` (CGS đúng theo giáo trình):
    $$u'_j = v_j - \sum_{i=1}^{j-1} \langle v_j, u_i \rangle u_i, \quad u_j = \frac{u'_j}{\|u'_j\|_2}.$$
  - `method="modified"` (MGS tùy chọn so sánh ổn định số học): trừ lần lượt trên bản sao $w \leftarrow w - \langle w, u_i \rangle u_i$.
- **Biên:** Nếu $k > n$ hoặc $\|u'_j\|_2 \le \mathrm{tol}$ (hệ phụ thuộc tuyến tính) $\implies$ ném `ValueError`.
- **Oracle:**
  1. VD7 trang 14: $B = \{(1,1,1), (1,1,0), (0,1,1)\} \implies u_1 = \frac{1}{\sqrt{3}}(1,1,1), u_2 = \frac{1}{\sqrt{6}}(1,1,-2), u_3 = \frac{1}{\sqrt{2}}(-1,1,0)$.
  2. VD8 trang 14: $B = \{(1,-1,1), (-1,1,1), (1,1,-1)\}$.
  3. Đối chiếu `np.linalg.qr(V)` (khớp đến sai khác dấu mỗi cột), kiểm tra $Q^T Q = I_k$ và $\mathrm{rank}([V\ Q]) = \mathrm{rank}(V) = k$ (bảo toàn không gian sinh).

### 3.5. Ánh xạ tuyến tính & Ma trận đồng dạng
1. `linear_map_matrix(f, dim_in) -> np.ndarray`:
   - Tính $f(e_j)$ với $j = 0, \dots, \text{dim\_in}-1$ và xếp thành các cột của $A \in \mathbb{R}^{m \times n}$.
   - Kiểm tra bổ sung: `dim_in >= 1`, các ảnh $f(e_j)$ phải có cùng kích thước $m \ge 1$.
2. `linear_map_kernel_image(A, tol=1e-10) -> tuple[np.ndarray, np.ndarray]`:
   - Đưa $A \in \mathbb{R}^{m \times n}$ về RREF có partial pivoting, thu được danh sách cột trụ `pivots` (độ dài $r$) và cột tự do `free_cols` (độ dài $n - r$).
   - `im_basis` (shape `(m, r)`): lấy các cột `pivots` của $A$ gốc.
   - `ker_basis` (shape `(n, n - r)`): với mỗi $f_k \in \text{free\_cols}$, đặt $x_{f_k} = 1$, các biến tự do khác $= 0$, và $x_{p_i} = -R_{i, f_k}$.
   - Thỏa mãn $A \cdot \text{ker\_basis} = 0$, $\dim \mathrm{Im}(f) + \dim \mathrm{Ker}(f) = n$.
3. `similar_matrix(A, P, tol=1e-12) -> np.ndarray`:
   - Tính $A' = P^{-1} A P$ với $P^{-1}$ tính bằng `mlmath.ch1.inverse_gj(P)`.
- **Oracle:**
  1. VD8 trang 18–19: $f(x,y,z) = (2x, x+y, x-y, x+z) \implies \dim \mathrm{Im} = 3, \dim \mathrm{Ker} = 0$.
  2. VD10 trang 21: $f(x,y) = (x+y, 4y-2x)$ trong cơ sở $B' = \{(1,1), (1,2)\} \implies A' = \mathrm{diag}(2, 3)$.
  3. Đối chiếu `scipy.linalg.null_space(A)` (không gian sinh của `ker_basis` khớp hoàn toàn với `null_space(A)`), `np.linalg.matrix_rank`, và $P^{-1} A P$ với `np.linalg.inv(P) @ A @ P`.

### 3.6. Trị riêng, vector riêng và chéo hóa trực giao
1. `characteristic_polynomial(A) -> np.ndarray`:
   - Dùng thuật toán Faddeev–LeVerrier tự cài để trả về hệ số đa thức đặc trưng $p(\lambda) = \det(\lambda I - A) = \lambda^n + c_{n-1}\lambda^{n-1} + \dots + c_0$ dưới dạng mảng `[1, c_{n-1}, ..., c_0]`.
2. `eigenspace(A, eigenvalue, tol=1e-8) -> np.ndarray`:
   - Tìm cơ sở không gian riêng $N_\lambda = \mathrm{Ker}(A - \lambda I)$ bằng RREF (hỗ trợ cả số thực và phức).
3. `orthogonal_diagonalize(A, tol=1e-10) -> tuple[np.ndarray, np.ndarray]`:
   - Kiểm tra $A$ vuông và đối xứng thực (`|A - A^T|_max <= tol`; nếu không ném `ValueError`).
   - Tự cài **thuật toán Jacobi quay đối xứng (Classical/Cyclic Jacobi)** để tìm trực tiếp $(P, D)$ với $P^T P = I_n$, $D = \mathrm{diag}(\lambda_1, \dots, \lambda_n)$ sắp xếp theo $\lambda$ tăng dần (hoặc giữ trực chuẩn chính xác với cả trị riêng bội) và $P^T A P = D$.
4. `eigenvalues_eigenvectors(A, tol=1e-8) -> tuple[np.ndarray, np.ndarray]`:
   - Nếu $A$ đối xứng thực: dùng `orthogonal_diagonalize(A)`.
   - Nếu $A$ không đối xứng (tổng quát $n \times n$): đưa về dạng Hessenberg trên bằng phản xạ Householder tự cài, sau đó chạy **thuật toán Francis Double-Shift QR** tự cài (dùng phép quay Givens/Householder, không dùng `np.linalg.qr`) để thu được dạng Schur thực, trích trị riêng thực/phức từ các khối $1 \times 1$ và $2 \times 2$; sau đó giải $(A - \lambda I)x = 0$ bằng RREF phức cho từng trị riêng phân biệt để tạo ma trận vector riêng chuẩn hóa đơn vị.
5. `matrix_power_diagonalized(A, k, tol=1e-10) -> np.ndarray`:
   - Với ma trận đối xứng thực $A$, dùng $A = P D P^T$ từ `orthogonal_diagonalize` để tính $A^k = P D^k P^T$ ($k \in \mathbb{Z}_{\ge 0}$, hoặc $k < 0$ nếu $A$ khả nghịch).
- **Oracle:**
  1. VD2 trang 25–26: $\begin{pmatrix} -2 & 5 \\ -1 & 2 \end{pmatrix}$ có $\lambda = \pm i$.
  2. VD3 & VD5 trang 26–27, 32: $B = \begin{pmatrix} 3 & -2 & 0 \\ -2 & 3 & 0 \\ 0 & 0 & 5 \end{pmatrix}$ có $\lambda = 1$ (đơn), $\lambda = 5$ (bội 2), $P^T P = I_3$, $P^T B P = \mathrm{diag}(1, 5, 5)$.
  3. VD4 trang 28–30: ma trận chuyển vị $M_{2\times 2}$ ($4 \times 4$) có $\lambda = -1$ (đơn) và $\lambda = 1$ (bội 3).
  4. Đối chiếu `np.linalg.eig`, `np.linalg.eigh`, `np.poly(A)`, $A v_j = \lambda_j v_j$, $\sum \lambda_i = \mathrm{trace}(A)$, $\prod \lambda_i = \det(A)$, và $A^k$ khớp `np.linalg.matrix_power`.

### 3.7. Ma trận xác định dương, Cholesky và Vết
1. `is_positive_definite_sylvester(A, tol=1e-10) -> bool`:
   - Nếu `A` không vuông hoặc rỗng $\implies$ `ValueError`.
   - Nếu `A` không đối xứng (`max|A - A^T| > tol * max|A|`) $\implies$ `False`.
   - Trên ma trận chuẩn hóa $A / \max|a_{ij}|$, kiểm tra $\Delta_k / \Delta_{k-1} > \text{tol}$ ($\Delta_0 = 1$, $\Delta_k = \det A[:k,:k]$ tính bằng `mlmath.ch1.det_gauss`) với mọi $k$.
2. `cholesky_decomposition(A, tol=1e-10) -> np.ndarray`:
   - Hỗ trợ ma trận đối xứng thực và Hermitian phức ($A = A^H$ trong sai số `tol`). Nếu không vuông/không đối xứng (Hermitian) $\implies$ `ValueError`.
   - Tính ma trận tam giác dưới $L$ theo từng cột/hàng:
     $$L_{jj} = \sqrt{\mathrm{Re}(A_{jj}) - \sum_{k=0}^{j-1} |L_{jk}|^2}, \quad L_{ij} = \frac{1}{L_{jj}} \left(A_{ij} - \sum_{k=0}^{j-1} L_{ik} \overline{L_{jk}}\right) \quad (i > j).$$
   - Nếu biểu thức dưới căn $\le \mathrm{tol} \cdot \max|a_{ij}|$ (ma trận không xác định dương) $\implies$ `ValueError`.
3. `matrix_trace(A) -> float`:
   - Tổng đường chéo chính $\sum_{i=0}^{n-1} A_{ii}$ (yêu cầu ma trận vuông khác rỗng).
- **Oracle:**
  1. VD6 & VD7 trang 33–35: $A = \begin{pmatrix} 5 & 2 & -1 \\ 2 & 1 & -1 \\ -1 & -1 & 3 \end{pmatrix}$ ($\det A_k = 5, 1, 1 > 0 \implies$ PD), $B = \begin{pmatrix} 1 & -1 \\ -1 & 1 \end{pmatrix}$ (PSD $\to$ không PD), $C = -A$ (ND $\to$ không PD), $U = D^H D = \begin{pmatrix} 2 & 1 \\ 1 & 4 \end{pmatrix}$ (PD).
  2. Đối chiếu `np.linalg.cholesky(A)`, kiểm tra $L L^H = A$, $L$ tam giác dưới với đường chéo dương, và $\mathrm{trace}(A)$ khớp `np.trace(A)` và $\sum \lambda_i$.

## 4. Đặc tả bài tập mẫu & 2 bài tự đặt (`chapters/ch2_vector_spaces/src/`)
1. **Ví dụ mẫu & Hình cầu đơn vị:**
   - Script `demo_ch2.py`: tái hiện đầy đủ các ví dụ từ tài liệu (VD1 hạng, VD2–VD3 đổi cơ sở, VD7–VD8 Gram–Schmidt, VD8–VD10 ánh xạ tuyến tính, VD2–VD5 trị riêng & chéo hóa, VD6–VD7 Sylvester & Cholesky, vết ma trận).
   - Script `plot_unit_balls.py`: vẽ hình cầu đơn vị $\bar{B}(0, 1)$ trong $\mathbb{R}^2$ cho các chuẩn $\ell_1, \ell_2, \ell_4, \ell_\infty$ ra ảnh `unit_balls_r2.png`.
2. **Bài tự đặt 1 (Cơ bản — `ex1_polynomial_space.py`):** Không gian đa thức $P_3[x]$ ($\dim = 4$) với toán tử tuyến tính $T(p)(x) = p'(x) + p(x)$, chuyển cơ sở từ chính tắc $\Phi = \{1, x, x^2, x^3\}$ sang cơ sở Taylor tại $x=1$ là $B = \{1, (x-1), (x-1)^2, (x-1)^3\}$, kiểm chứng $A' = P^{-1} A P$, tính $\mathrm{Ker}(T), \mathrm{Im}(T)$ và nghiệm tính tay.
3. **Bài tự đặt 2 (Ứng dụng ML — `ex2_pca_from_scratch.py`):** Cài đặt **PCA (Principal Component Analysis)** hoàn toàn từ đầu bằng `mlmath.ch2`: chuẩn hóa tâm dữ liệu $X_c$, tính ma trận hiệp phương sai $\Sigma$, kiểm tra xác định dương/bán xác định dương, chéo hóa trực giao $\Sigma = P D P^T$ bằng Jacobi tự cài, chiếu giảm chiều $Z = X_c P_k$, tính tỷ lệ phương sai giải thích và sai số tái tạo; đối chiếu `np.linalg.eigh` và `np.linalg.svd`.

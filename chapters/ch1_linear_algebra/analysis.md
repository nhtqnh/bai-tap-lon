[Uploading analysis.md…]()# Phân tích & Đánh giá Chương 1 (`analysis.md`)

Tài liệu này tổng hợp kết quả thực nghiệm, so sánh hiệu năng, phân tích thuật toán và giải thích mã nguồn cho các hàm cốt lõi Chương 1 trong [ch1.py](../../mlmath/ch1.py) theo đúng [spec.md](spec.md) và [RULES.md](../../flow/RULES.md).

---

## 1. Kết quả thực nghiệm so sánh `det_laplace` $O(n!)$ và `det_gauss` $O(n^3)$

### 1.1. Thiết lập thí nghiệm
- **Script thực thi:** `.\.venv\Scripts\python.exe chapters\ch1_linear_algebra\src\demo_ch1.py --max-n 9 --plot` (mã nguồn tại [demo_ch1.py](src/demo_ch1.py)).
- **Dữ liệu thử nghiệm:** Ma trận vuông $A \in \mathbb{R}^{n \times n}$ sinh bằng `np.random.default_rng(42)` với phần tử đồng nhất trên $[-5, 5]$, cộng $+10$ vào đường chéo chính để đảm bảo không suy biến.
- **Cách đo:** Dùng `time.perf_counter()`, lấy trung vị của 3 lần chạy (riêng `det_laplace` với $n \ge 9$ chạy 1 lần).

### 1.2. Bảng số liệu đo được

| Kích thước $n$ | `det_laplace` (giây) | `det_gauss` (giây) | Hệ số tăng tốc (`Laplace / Gauss`) | Sai lệch tuyệt đối $\|\det_{\mathrm{laplace}} - \det_{\mathrm{gauss}}\|$ | Tỷ lệ tăng thời gian Laplace $T(n)/T(n-1)$ |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 2 | 0.000003 | 0.000028 | 0.1x | `2.842e-14` | — |
| 3 | 0.000023 | 0.000022 | 1.0x | `5.684e-14` | 7.67x |
| 4 | 0.000094 | 0.000024 | 3.9x | `3.638e-12` | 4.09x |
| 5 | 0.000495 | 0.000032 | 15.5x | `1.455e-11` | 5.27x |
| 6 | 0.002887 | 0.000075 | 38.4x | `0.000e+00` | 5.83x |
| 7 | 0.020094 | 0.000061 | 328.3x | `9.313e-10` | 6.96x |
| 8 | 0.172157 | 0.000076 | 2265.2x | `2.980e-08` | 8.57x |
| 9 | 1.564307 | 0.000102 | 15336.4x | `2.384e-07` | 9.09x |

### 1.3. Biểu đồ so sánh thời gian chạy (thang logarit)

![So sánh thời gian tính định thức: Laplace O(n!) vs Gauss O(n^3)](src/det_benchmark.png)

### 1.4. Nhận xét từ số liệu & biểu đồ
1. **Về độ phức tạp thời gian:**
   - Ở $n = 2, 3$, `det_laplace` nhanh tương đương hoặc hơn nhẹ `det_gauss` do công thức cơ sở $2 \times 2$ (`a00*a11 - a01*a10`) không cần cấp phát thêm mảng hoặc vòng lặp tìm `argmax`.
   - Từ $n \ge 5$, `det_laplace` bùng nổ rất nhanh: tỷ lệ $T(n)/T(n-1)$ tăng đúng xấp xỉ $n$ (`5.83x` tại $n=6$, `6.96x` tại $n=7$, `8.57x` tại $n=8$, `9.09x` tại $n=9$), khẳng định hành vi **$O(n!)$**. Đến $n = 9$ đã mất ~`1.56s` (nếu lên $n = 12$ sẽ mất cỡ vài trăm giây).
   - Ngược lại, `det_gauss` có độ phức tạp **$O(n^3)$**, thời gian chạy đến $n = 9$ chỉ khoảng `0.000102s` (~`0.1 ms`), nhanh hơn **15,336.4 lần** so với khai triển Laplace.
2. **Về độ chính xác số học (`float64`):**
   - Giá trị định thức từ hai phương pháp khớp chặt chẽ với sai số tương đối rất nhỏ (ở $n = 9$, định thức cỡ $10^9$ nên sai số tuyệt đối `2.384e-07` tương ứng sai số tương đối chỉ cỡ $10^{-16}$).
   - Do biên độ định thức tăng mạnh theo $n$, kiểm thử tự động cần dùng ngưỡng kết hợp (`rtol=1e-9, atol=1e-10` như trong [test_ch1.py](tests/test_ch1.py)) thay vì chỉ cố định một ngưỡng tuyệt đối `atol`.

---

## 2. Giải thích thuật toán & đối chiếu công thức cho các hàm cốt lõi

### 2.1. `det_laplace(A)` — Khai triển Laplace đệ quy
- **Công thức:** $\det(A) = \sum_{j=0}^{n-1} (-1)^{j} a_{0j} \det(M_{0j})$.
- **Cách cài đặt trong `ch1.py`:**
  - Hàm `_as_square_array(A)` kiểm tra 2D, vuông, khác rỗng và tạo bản sao `float64`.
  - `_det_laplace_recursive` xử lý trường hợp cơ sở $n = 1$ và $n = 2$; với $n \ge 3$ duyệt cột $j$ của hàng $0$, bỏ qua nếu `a_0j == 0.0`, tạo ma trận con `M_0j` qua `_minor_matrix(A, 0, j)` và cộng dồn `sign * a_0j * _det_laplace_recursive(sub)`.

### 2.2. `det_gauss(A, tol=1e-12)` — Tam giác hóa sơ cấp
- **Công thức:** Đưa $A \to U$ (tam giác trên) bằng các phép biến đổi hàng: đổi 2 hàng làm `sign *= -1`; phép cộng $R_r \leftarrow R_r - \alpha R_i$ không làm đổi định thức. Kết quả $\det(A) = \mathrm{sign} \cdot \prod_{i=0}^{n-1} U_{ii}$.
- **Điểm then chốt:**
  - Dùng **partial pivoting** (`np.argmax(np.abs(U[i:, i]))`) chọn phần tử trụ có trị tuyệt đối lớn nhất ở cột $i$ để tránh chia cho $0$ và giảm sai số làm tròn.
  - Nếu `abs(U[pivot_row, i]) <= tol`, cột phụ thuộc tuyến tính $\implies$ trả về `0.0` ngay lập tức.

### 2.3. `matrix_rank(A, tol=1e-10)` — Hạng ma trận bằng biến đổi bậc thang
- **Nguyên lý:** Hạng của ma trận bất kỳ $m \times n$ bằng số hàng khác $0$ (tức số cột trụ `row`) sau khi đưa về dạng bậc thang hàng.
- **Cách cài đặt:** Con trỏ `row` bắt đầu từ `0`, duyệt từng cột `col` từ `0` đến `n - 1`:
  - Tìm pivot lớn nhất từ hàng `row` trở xuống. Nếu `<= tol` thì cột `col` không có pivot, giữ nguyên `row` và xét cột tiếp theo.
  - Ngược lại, đổi hàng `row` với `pivot_row`, khử các phần tử bên dưới ở cột `col` và tăng `row += 1`.

### 2.4. `inverse_gj(A, tol=1e-12)` vs `inverse_adjugate(A, tol=1e-12)`
- **Gauss–Jordan trên $(A \mid I_n)$:**
  - Ghép thành ma trận mở rộng `aug` kích thước $n \times 2n$, nửa phải là $I_n$.
  - Ở mỗi bước $i$: chọn pivot theo trị tuyệt đối lớn nhất ở cột $i$; nếu `<= tol` thì ném `ValueError` (ma trận suy biến $\det(A) = 0$). Sau khi chuẩn hóa hàng $i$ để `aug[i, i] == 1`, khử **tất cả các hàng $r \neq i$** (cả trên lẫn dưới). Kết thúc, lấy nửa phải `aug[:, n:]`. Độ phức tạp **$O(n^3)$**.
- **Công thức ma trận phụ hợp $A^{-1} = \frac{1}{\det(A)} \mathrm{adj}(A)$:**
  - Tính $\det(A)$ bằng `det_gauss`; nếu $|\det(A)| \le \mathrm{tol}$ ném `ValueError`.
  - Với $n = 1$ trả về `[[1.0 / A[0, 0]]]`. Với $n \ge 2$, tính từng phần bù đại số $C_{ij} = (-1)^{i+j} \det(M_{ij})$ và gán vào vị trí chuyển vị `inv[j, i] = cofactor / det_val`. Độ phức tạp **$O(n^5)$** khi dùng `det_gauss` (chậm hơn Gauss–Jordan rất nhiều với $n$ lớn, chủ yếu dùng để đối chiếu lý thuyết và oracle).
- **Đối chiếu thực nghiệm:** Trên ma trận $3 \times 3$ có $a_{00} = 0$ trong `demo_ch1.py`, độ sai lệch cực đại giữa hai phương pháp chỉ là `8.882e-16`.

---

## 3. Đối chiếu Oracle, Ma trận suy biến/gần suy biến & Vai trò của Pivot

### 3.1. Đối chiếu trực tiếp với Oracle (`np.linalg.*`) và tính chất đại số ($n = 5$)

| Hạng mục kiểm chứng | Kết quả đo được |
| :--- | :--- |
| `\|det_laplace(A) - np.linalg.det(A)\|` | `1.137e-13` |
| `\|det_gauss(A) - np.linalg.det(A)\|` | `1.137e-13` |
| `matrix_rank(A)` vs `np.linalg.matrix_rank(A)` | `5 == 5` |
| `max \|inverse_gj(A) - np.linalg.inv(A)\|` | `2.776e-16` |
| `max \|inverse_adjugate(A) - np.linalg.inv(A)\|` | `1.665e-16` |
| Tính chất $A \cdot A^{-1} = I_5$ (`max \|A * A^-1 - I\|`) | `2.984e-16` |
| Tính chất $\det(AB) = \det(A)\det(B)$ (`\|det(AB) - det(A)det(B)\|`) | `9.095e-13` |

### 3.2. Thử nghiệm ma trận suy biến, gần suy biến & `pivot = 0`

| Trường hợp thử nghiệm | Kết quả quan sát | Giải thích ngắn gọn |
| :--- | :--- | :--- |
| **Ma trận suy biến** (`[[1,2,3],[2,4,6],[0,1,-1]]`) | `det_gauss = 0.0`, `rank = 2`; `inverse_gj` & `inverse_adjugate` ném `ValueError` | Hàng 2 = $2\times$ hàng 1 nên cột trụ thứ 3 $\le \mathrm{tol}$. |
| **Gần suy biến** $A_\varepsilon = \begin{pmatrix} 1 & 2 \\ 1 & 2 + \varepsilon \end{pmatrix}$, $\varepsilon = 10^{-8}$ | `det_gauss = 1e-08`, `rank = 2`, `inv_gj` khớp `np.linalg.inv` (`diff = 0.0`) | Số điều kiện $\mathrm{cond} \approx 10^9$, vẫn lớn hơn ngưỡng `tol`. |
| **Gần suy biến** ($\varepsilon = 10^{-11}$, $\mathrm{cond} \approx 10^{12}$) | `det_gauss = 1e-11`, `inv_gj` (`tol=1e-12`) chạy đúng; `rank = 1` | Vì `matrix_rank` mặc định `tol=1e-10` coi pivot $10^{-11} \le 10^{-10}$ là $0$. |
| **Gần suy biến** ($\varepsilon = 10^{-13}$, $\mathrm{cond} \approx 10^{14}$) | `det_gauss = 0.0`, `rank = 1`, `inverse_gj` ném `ValueError` | Pivot $\le \mathrm{tol} = 10^{-12}$, ma trận bị xem là suy biến số học. |
| **Pivot bằng 0** (`[[0,1,2],[1,0,3],[4,-3,8]]`) | `det_gauss = -2.0` và `inv_gj` khớp `np.linalg` (`diff = 0.0`) | Tự động đổi hàng có phần tử trụ khác $0$ lên trên (đổi dấu `sign`). |
| **Pivot rất nhỏ** (`[[1e-14, 1], [1, 1]]`) | `inv_gj` khớp `np.linalg.inv` (`diff = 0.0`) | Đưa hàng có pivot `1.0` lên trên thay vì chia cho `1e-14`. |

### 3.3. Tóm tắt 3 điểm cốt lõi cần nhớ
1. **Vì sao Laplace không dùng được khi $n$ lớn:**
   - Do độ phức tạp **$O(n!)$**, mỗi lần tăng $n$ lên $1$ thì thời gian chạy tăng gần gấp $n$ lần. Từ mốc thực đo $n = 9$ mất `1.564s`, ước tính $n = 15$ sẽ mất $1.56\text{s} \times \frac{15!}{9!} \approx 5.6 \times 10^6$ giây (~65 ngày), không thể dùng trong thực tế (trong khi `det_gauss` $O(n^3)$ chỉ mất `0.000102s` ở $n = 9$).
2. **Vai trò chọn pivot lớn nhất (Partial Pivoting):**
   - **Tránh chia cho $0$** khi phần tử đường chéo bằng $0$ nhưng bên dưới vẫn còn phần tử khác $0$.
   - **Giữ ổn định số học (`float64`):** Chọn phần tử trụ có trị tuyệt đối lớn nhất giúp hệ số khử $|\alpha| \le 1$, tránh chia cho số quá nhỏ (như $10^{-14}$) gây khuếch đại sai số làm tròn.
3. **Cách xử lý khi `pivot = 0` trong `ch1.py`:**
   - Ở mỗi bước $i$, thuật toán tìm `pivot_row = i + argmax(|U[i:, i]|)` từ hàng hiện tại trở xuống.
   - Chỉ khi **toàn bộ** cột dưới đều $\le \mathrm{tol}$ mới kết luận suy biến (`det_gauss` trả `0.0`, `matrix_rank` bỏ qua cột, `inverse_gj` ném `ValueError`). Nếu có phần tử khác $0$ ở dưới, thuật toán hoán vị hàng (và `det_gauss` cập nhật `sign *= -1.0`) rồi tiếp tục bình thường.

---

## 4. Kiểm chứng tự động (`pytest`) & Trạng thái hoàn thành
- Lệnh kiểm thử: `.\.venv\Scripts\python.exe -m pytest -v`
- Kết quả: **33/33 test PASS** (gồm 25 test Chương 1 trong [test_ch1.py](tests/test_ch1.py) và 8 test trong [test_pilot.py](../../pilot/test_pilot.py)).
- Đã kiểm tra đầy đủ: ví dụ tính tay, đối chiếu `np.linalg.det` / `np.linalg.matrix_rank` / `np.linalg.inv` / `np.linalg.matrix_power`, bất biến đầu vào (`copy=True`), trường hợp `pivot = 0` và báo lỗi `ValueError` khi $\det(A) = 0$.

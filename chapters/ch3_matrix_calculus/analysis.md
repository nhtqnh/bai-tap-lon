### Kết quả thực nghiệm — Chương 3

#### 1. Kiểm chứng đạo hàm định thức `grad_det`
- Thử nghiệm trên ma trận không đối xứng `X = [[12, 13], [14, 15]]`: hàm `grad_det(X)` trả về `[[4, -3], [-2, 1]]`, khớp với công thức `det(X) * (X^-1)^T` và kết quả `SymPy` [16].

#### 2. Sai số tương đối theo bước `delta` (`f = sin(x1) * exp(0.5 * x2)` tại `(1.1, 0.7)`)
| delta | Sai phân tiến | Sai phân trung tâm |
| :--- | :--- | :--- |
| 1e-2 | 7.2e-03 | 1.2e-05 |
| 1e-4 | 7.2e-05 | 1.2e-09 |
| 1e-6 | 7.2e-07 | 6.1e-11 |
| 1e-8 | 1.6e-08 | 8.4e-09 |
| 1e-12 | 2.9e-04 | 5.3e-05 |

#### 3. Sai số thực tế của `numerical_hessian` khi `|x|` lớn
- Thử nghiệm với `f(x) = ||x||^2 + x1 * x2` tại vùng `|x|` cỡ `7e3`:
  - `delta = 1e-4` (mặc định): sai số `0.51` [17].
  - `delta = 1e-2`: sai số `1.2e-4` [17].
  - `delta = 1`: sai số `0` [17].

#### 4. Bậc hội tụ thực tế của khai triển Taylor
- Khi giảm `||dx||` đi `10` lần, sai số xấp xỉ bậc `1` giảm khoảng `100` lần (độ dốc `~2`) và bậc `2` giảm khoảng `1000` lần (độ dốc `~3`) [18].
# Spec (Pilot A7): `matrix_mul` — Nhân hai ma trận

## 1. Mục tiêu
Cài đặt hàm nhân hai ma trận thực từ đầu bằng Python/NumPy, không sử dụng toán tử `@`, `np.dot`, `np.matmul` hay bất kỳ hàm nhân ma trận có sẵn nào khác, nhằm chạy thử toàn bộ quy trình 9 bước (Phần A – mục A7) trước khi triển khai Phần B.

## 2. Công thức toán học
Cho hai ma trận thực $A = (a_{ik}) \in \mathbb{R}^{m \times p}$ và $B = (b_{kj}) \in \mathbb{R}^{p \times n}$. Tích $C = A \cdot B \in \mathbb{R}^{m \times n}$ có các phần tử xác định bởi:

$$c_{ij} = \sum_{k=0}^{p-1} a_{ik} \cdot b_{kj}, \quad \forall i \in \{0,\dots,m-1\},\; j \in \{0,\dots,n-1\}$$

## 3. Đầu vào / Đầu ra
- **Đầu vào:**
  - `A`: `np.ndarray` 2 chiều kích thước `(m, p)`, chuyển về `float64`.
  - `B`: `np.ndarray` 2 chiều kích thước `(p, n)`, chuyển về `float64`.
- **Đầu ra:**
  - `C`: `np.ndarray` 2 chiều kích thước `(m, n)`, kiểu `float64`.

## 4. Ràng buộc & Điều kiện biên
- **Ràng buộc thư viện:** Chỉ dùng NumPy để tạo/lưu mảng (`np.asarray`, `np.zeros`), tuyệt đối **không** dùng `@`, `np.dot`, `np.matmul`, `np.einsum` trong phần cài đặt.
- **Không sửa dữ liệu gốc:** Không làm thay đổi mảng `A` và `B` truyền vào.
- **Trường hợp biên cần xử lý:**
  1. `A` hoặc `B` không phải mảng 2 chiều (`ndim != 2`) $\rightarrow$ ném `ValueError`.
  2. Số cột của `A` khác số hàng của `B` (`A.shape[1] != B.shape[0]`) $\rightarrow$ ném `ValueError`.
  3. Ma trận kích thước $1 \times 1$, vector hàng/cột 2D `(1, 4) x (4, 1)` và `(4, 1) x (1, 4)`, ma trận chữ nhật `(2, 3) x (3, 4)`, ma trận chứa số âm và số $0$.

## 5. Oracle kiểm chứng (Xác lập trước khi sinh mã)
1. **Ví dụ tính tay:**
   $$A = \begin{pmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{pmatrix},\quad B = \begin{pmatrix} 7 & 8 \\ 9 & 10 \\ 11 & 12 \end{pmatrix} \implies A \cdot B = \begin{pmatrix} 58 & 64 \\ 139 & 154 \end{pmatrix}$$
2. **Thư viện chuẩn (Oracle):** Đối chiếu giá trị từng phần tử với toán tử `A @ B` bằng `np.allclose(..., atol=1e-12)` trên ma trận vuông, ma trận chữ nhật `(2, 3) x (3, 4)` và nhiều kích thước ngẫu nhiên.
3. **Tính chất toán học:** $A \cdot I_p = A$, $I_m \cdot A = A$, $A \cdot \mathcal{O} = \mathcal{O}$, và tính kết hợp $(AB)C = A(BC)$.

## 6. Tiêu chí hoàn thành (Definition of Done)
- Toàn bộ unit test trong `test_pilot.py` pass khi chạy `pytest` từ thư mục gốc.
- Đã đối chiếu độc lập cả giá trị (không chỉ kiểm tra `shape`) với 3 oracle trên.
- Thành viên tự giải thích lại được 3 vòng lặp và độ phức tạp $O(m \cdot p \cdot n)$ trong `pilot_report.md`.
- Đã ghi nhận đầy đủ prompt, lỗi test lần đầu và bài học vào `PROMPT_LOG.md` mục `[Pilot-A7]`.

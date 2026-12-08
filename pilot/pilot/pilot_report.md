## 1. Tóm tắt vòng lặp 9 bước đã chạy
1. **Bước 1–2 (Đặc tả & Oracle):** Lập `flow/pilot/spec.md` với công thức $c_{ij} = \sum_{k=0}^{p-1} a_{ik} b_{kj}$, chốt 3 oracle trước khi sinh mã (tính tay $(2\times 3) \times (3\times 2)$, đối chiếu `A @ B` với sai số `< 1e-12`, tính chất $A\cdot I = A$, $A\cdot \mathcal{O} = \mathcal{O}$ và $(AB)C = A(BC)$).
2. **Bước 3–4 (Prompt & Sinh mã):** Gửi prompt theo mẫu `flow/prompt_templates.md` (yêu cầu nêu thuật toán trước khi code và đề xuất 5 test case sau khi code), lưu đầy đủ tại mục `[Pilot-A7]` trong `PROMPT_LOG.md`. Sinh hàm `matrix_mul` vào `pilot_mul.py` và commit nhỏ lên Git.
3. **Bước 5 (Đọc – Hiểu – Giải thích — Quality Gate 1):**
   - *Giải thích bằng lời:* Hàm ép kiểu đầu vào về `float64` bằng `np.asarray` để tránh sửa mảng gốc và tránh sai kiểu nếu đầu vào là số nguyên. Sau khi kiểm tra cả hai đều là mảng 2D và số cột của $A$ bằng số hàng của $B$, hàm dùng 3 vòng lặp `for`: `i` duyệt hàng của $A$ ($0 \dots m-1$), `j` duyệt cột của $B$ ($0 \dots n-1$), `k` tích lũy tích vô hướng hàng $i$ của $A$ với cột $j$ của $B$. Độ phức tạp thời gian là $O(m \cdot p \cdot n)$ và bộ nhớ kết quả là $O(m \cdot n)$.
4. **Bước 6–7 (Kiểm chứng & Gỡ lỗi — Quality Gate 2):**
   - *Phát hiện trong lần chạy đầu:* Bộ test ban đầu mới chỉ kiểm tra `shape` đầu ra (lỗi phổ biến khi AI tự sinh test). TV1 đã đọc lại và bổ sung đối chiếu giá trị từng phần tử bằng `np.allclose(matrix_mul(A, B), A @ B, atol=1e-12)` trên ma trận vuông, ma trận chữ nhật `(2, 3) x (3, 4)`, ma trận `1x1`, vector 2D và kiểm tra lỗi lệch chiều.
   - *Kết quả cuối:* Pass 100% toàn bộ 5 nhóm test case với sai số `< 1e-12`.
5. **Bước 8 (Tái cấu trúc):** Đã chuẩn hóa docstring, type hint và thêm `sys.path` trong `test_pilot.py` để chạy `pytest` từ thư mục gốc trên cả macOS và Windows.


## 2. Phản tư & Điều chỉnh quy trình (Bước 9 — Quality Gate 3)
- **Thời gian thực hiện:** ~15–20 phút cho trọn vòng lặp 9 bước.
- **Bài học rút ra:** Pilot chứng minh flow 9 bước vận hành tốt và nhấn mạnh tầm quan trọng của bước **con người tự đọc lại test do AI sinh** — không để lọt test chỉ kiểm tra `shape` hoặc test thiếu trường hợp biên.
- **Điều chỉnh trước khi sang Phần B:** Thống nhất mọi file test trong `chapters/*/tests/` đều đảm bảo import được `mlmath` khi đứng ở thư mục gốc gõ `pytest`.

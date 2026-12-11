# Lịch Sử Prompt Của Nhóm (`PROMPT_LOG.md`)

## 1. Khai báo công cụ AI và phiên bản đã sử dụng
| Thành viên | Công cụ AI | Phiên bản / Model | Vai trò chính |
| :--- | :--- | :--- | :--- |
| TV1 | [Điền tên công cụ, vd: Cursor / Claude] | [Điền phiên bản/model] | Repo, Phần A (A5, A7), Chương 1, Mini-pipeline |
| TV2 | [Điền tên công cụ] | [Điền phiên bản/model] | Phần A (A1, A4), Chương 2, Chương 5, Thống kê C2 |
| TV3 | [Điền tên công cụ] | [Điền phiên bản/model] | Phần A (A2, A3), Chương 3, Chương 6, Báo cáo PDF |
| TV4 | [Điền tên công cụ] | [Điền phiên bản/model] | Phần A (A6), Chương 4 (tự học), QA test, `reflection.pdf` |

## 2. Lịch sử thực hiện (Pilot A7 & Các chương Phần B)

### [Pilot-A7] Chạy thử quy trình với phép nhân ma trận cơ bản
- **Người thực hiện & Công cụ:** TV1 — [Gemini 4 Hydrogen]
- **Mục tiêu:** Chạy thử đủ 9 bước của flow cho hàm `matrix_mul(A, B)` không dùng `@` hay `np.dot`.
- **Prompt:** "Vai trò: trợ giảng lập trình toán cho ML. Tôi cần viết `matrix_mul(A, B)` bằng Python và NumPy nhưng không dùng `@`, `np.dot`, `np.matmul`. Đầu vào 2 mảng 2D `float64` kích thước `(m, p)` và `(p, n)`, đầu ra `(m, n)`. Nêu các bước thuật toán trước khi code và đề xuất 5 test case sau khi code."
- **Kết quả AI:** AI sinh 3 vòng lặp lồng nhau tính `c_ij = sum_k a_ik * b_kj` và đề xuất 5 test case.
- **Kiểm chứng:** Đối chiếu với `A @ B` trên ma trận vuông, ma trận chữ nhật `(2, 3) x (3, 4)` và ma trận không khớp chiều -> Pass 100%, sai số `< 1e-12`.
- **Nguyên nhân (nếu lỗi):** Lần chạy đầu test chỉ check `shape`, TV1 đã bổ sung kiểm tra giá trị bằng `np.allclose(matrix_mul(A, B), A @ B)`.
- **Bài học:** Pilot chứng minh flow 9 bước vận hành tốt và nhấn mạnh tầm quan trọng của bước đọc lại test do AI sinh.
---

### [Ch3-07] Gradient của hàm mất mát hồi quy logistic (Mẫu tham khảo)
- **Người thực hiện & Công cụ:** TV3 — [Công cụ + Phiên bản]
- **Mục tiêu:** Sinh hàm `grad_logistic(X, y, w)`.
- **Prompt:** "..."
- **Kết quả AI:** (tóm tắt / đoạn mã AI trả về)
- **Kiểm chứng:** Gradient checking bằng `numerical_gradient_central`, sai số tương đối = `3e-2` -> **SAI**.
- **Nguyên nhân:** AI quên chia cho số lượng mẫu `n` / nhầm dấu đạo hàm.
- **Prompt sửa lỗi:** "Khi kiểm tra bằng sai phân trung tâm, sai số tương đối đang là 3e-2. Hãy kiểm tra lại xem đã chia cho `n` và đúng dấu theo công thức mất mát chưa."
- **Kết quả cuối:** Đúng, sai số tương đối `2e-9` (< `1e-6`).
- **Bài học:** Luôn yêu cầu AI giải thích công thức đạo hàm trước khi viết mã và đối chiếu bằng đạo hàm số.

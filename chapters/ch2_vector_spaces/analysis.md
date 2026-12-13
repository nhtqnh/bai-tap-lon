# Phân tích phản biện — Chương 2

## 1. Vì sao ngưỡng `tol` phải tương đối?
Bản đầu so pivot với một số tuyệt đối. Stress test cho thấy hạng sai khi nhân ma trận với 1e9 hoặc 1e-9, Sylvester từ chối ma trận xác định dương cỡ 1e-8, và ma trận không đối xứng cỡ 1e-8 bị coi là đối xứng. Bản hiện tại so với `tol * max|A|`.

Đánh đổi: `diag(1e12, 1)` cho hạng 1, vì phần tử 1 nhỏ hơn ngưỡng 100. Muốn giữ cả hai hướng thì truyền `tol` nhỏ hơn hoặc cân bằng thang trước.

## 2. Gram–Schmidt cổ điển hay cải tiến?
Đo `||Q^T Q - I||_F` trên ma trận Hilbert (`tol=1e-14`):

| n | cond | cổ điển | cải tiến |
|---|---|---|---|
| 4 | 1.6e4 | 5.4e-11 | 4.0e-13 |
| 6 | 1.5e7 | 7.2e-05 | 2.7e-10 |
| 8 | 1.5e10 | 1.4 | 7.6e-07 |

Hai cách giống nhau về đại số, nhưng bản cổ điển mất hẳn tính trực giao khi cột gần phụ thuộc. Nên dùng `method="modified"` cho dữ liệu điều kiện xấu.

## 3. Vì sao không tính trị riêng từ đa thức đặc trưng?
Nghiệm đa thức rất nhạy với sai số hệ số. Với ma trận đối xứng dùng Jacobi, với ma trận tổng quát dùng Hessenberg và QR Francis. `characteristic_polynomial` chỉ để minh họa và đối chiếu.

## 4. QR có luôn hội tụ?
Không. Ma trận hoán vị có các trị riêng cùng môđun, bản cũ không hội tụ và trả kết quả rỗng mà không báo lỗi. Bản sửa dùng dịch ngoại lệ, giải trực tiếp khối 2x2 cô lập, và ném `ValueError` nếu vẫn không hội tụ. Đã kiểm tra mọi ma trận hoán vị cỡ n <= 7.

## 5. Ma trận khuyết thì sao?
Khối Jordan 3x3 với trị riêng 2 chỉ có một vector riêng, nên hàm trả 1 trị riêng và ma trận `(3, 1)`. Số lượng trả về là số vector riêng độc lập, không phải bội đại số. Với ma trận khuyết, trị riêng tính bằng số có thể tách thành cụm lệch nhau đáng kể, nên việc gom cụm không đảm bảo đúng trong mọi trường hợp.

## 6. Hạn chế của Sylvester và Cholesky
Sylvester tính lại định thức cho từng k nên tốn O(n^4), còn Cholesky chỉ O(n^3). Với n lớn nên dùng Cholesky để kiểm tra xác định dương.

## 7. PCA qua ma trận hiệp phương sai
Lập `X^T X` làm bình phương số điều kiện. Cách này đủ cho bài tập ít chiều; dữ liệu điều kiện xấu nên dùng SVD.

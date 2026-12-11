# Danh Mục Rủi Ro Vibe Coding Trong Toán & ML (`risks.md`)

| STT | Rủi ro đặc thù Toán / ML | Biểu hiện thường gặp ở AI | Cách phòng ngừa & Phát hiện |
| :-: | :--- | :--- | :--- |
| 1 | **Sai công thức đạo hàm và quy ước bố trí ma trận** | AI nhầm gradient dạng cột và dạng hàng, quên chia cho `n`, hoặc tự ý giao hoán tích hai ma trận trong quy tắc chuỗi/tích (Ch3). | Kiểm tra gradient, Jacobian và Hessian giải tích bằng phương pháp đạo hàm số tương ứng và đối chiếu SymPy khi phù hợp. |
| 2 | **Nhầm chiều ma trận & Broadcasting âm thầm** | NumPy tự động broadcast mảng (n,) với (n, 1), có thể tạo ra kết quả (n, n) thay vì báo lỗi kích thước. | Thống nhất quy ước shape trong `RULES.md`, kiểm tra `ndim` và `shape` rõ ràng ở đầu hàm, viết test với các ma trận chữ nhật `m != n`. |
| 3 | **Bỏ qua ổn định số học & trường hợp suy biến** | Khử Gauss không chọn pivot dẫn đến chia cho 0 hoặc sai số lớn; không đổi dấu định thức khi hoán vị hàng; Gram-Schmidt mất tính trực giao; `delta` quá nhỏ gây sai số triệt tiêu; tính trực tiếp `n!` có thể gây tràn số (Ch1–Ch4). | Kiểm tra ma trận cần đổi hàng (`pivot=0`), ma trận gần suy biến, kiểm tra `Q^T Q = I`, khảo sát sai số theo `delta`, dùng truy hồi/log-gamma cho các phép tính tổ hợp. |
| 4 | **"Tự bịa" API hoặc sử dụng hàm thư viện bị cấm** | AI gọi API không tồn tại, dùng sai tham số của SciPy/CVXOPT hoặc sử dụng @, np.dot, np.linalg.inv, np.linalg.det... để thay thế thuật toán tự cài đặt. | Khai báo rõ hàm bị cấm trong prompt (`A3`), review code từng dòng trước khi commit (`Bước 5`), chạy kiểm thử thực tế với phiên bản thư viện trong `requirements.txt`. |
| 5 | **Test tự sinh "cho có" hoặc tự đối chiếu chính mình** | Test chỉ kiểm tra kích thước hoặc kiểu dữ liệu đầu ra; dùng chính hàm đang kiểm tra để tạo đáp án đối chiếu; thiếu trường hợp biên và dữ liệu có khả năng làm lộ lỗi. | Xác lập Oracle độc lập trước khi sinh mã; đọc và đánh giá từng test do AI đề xuất; đối chiếu với kết quả tính tay, công thức lý thuyết hoặc hàm chuẩn NumPy/SciPy khi phù hợp; bổ sung test cho trường hợp thông thường, biên và đầu vào không hợp lệ. |
| 6 | **Nhầm lẫn xác suất có điều kiện, phương sai mẫu & rò rỉ dữ liệu ước lượng** | AI nhầm `P(A\|B)` với `P(B\|A)` (Ch4); nhầm phương sai mẫu `S^2` (chia `n`) với hiệu chỉnh `S'^2` (chia `n-1`); tính thống kê chuẩn hóa trên cả tập test gây rò rỉ dữ liệu (Ch6). | Đối chiếu Bayes bằng mô phỏng Monte Carlo, kiểm tra `ddof=0` vs `ddof=1` bằng mô phỏng kỳ vọng, tách rạch ròi tập train/test trước khi fit tham số. |
| 7 | **Nhầm hướng ma trận chuyển cơ sở & thứ tự nhân** | AI nhầm `P(B -> S)` với `P(S -> B)`, dẫn đến sử dụng ma trận chuyển cơ sở hoặc công thức tọa độ ngược chiều (Chương 2). | Xác định rõ cơ sở nguồn, cơ sở đích và quy ước tọa độ trong đặc tả; kiểm tra bằng ví dụ có thể tính tay, dựng lại vector từ tọa độ ở hai cơ sở và đối chiếu kết quả chuyển đổi. |

### **Nguyên tắc xử lý rủi ro**
- Không chấp nhận kết quả chỉ vì mã chạy thành công; phải kiểm tra tính đúng đắn về toán học và số học.

- Mỗi rủi ro cần được xem xét trong quá trình thiết kế đặc tả, sinh mã, kiểm thử và gỡ lỗi.

- Khi phát hiện lỗi, ghi lại đầu vào gây lỗi, nguyên nhân, cách khắc phục và kết quả kiểm chứng trong PROMPT_LOG.md hoặc tài liệu phân tích tương ứng.

# Checklist "Definition of Done" cho một hàm / một bài tập (`checklist.md`)

Mỗi hàm trong `mlmath/` và mỗi bài tập trong `chapters/` chỉ được đánh dấu **Hoàn thành (Done)** khi đạt đủ toàn bộ các tiêu chí dưới đây:

## 1. Đặc tả & Oracle (Trước khi code)
- [ ] Đã viết mục đặc tả trong `spec.md` (đầu vào, đầu ra, ký hiệu toán, ràng buộc, trường hợp biên).
- [ ] Đã xác lập các **oracle độc lập** (đáp án tính tay, công thức đóng, kết quả đã biết hoặc hàm chuẩn từ NumPy/SciPy/SymPy).
- [ ] Oracle không phụ thuộc vào chính hàm đang được kiểm tra và có cơ sở để xác nhận tính đúng đắn của kết quả.

## 2. Cài đặt mã nguồn
- [ ] Tuân thủ `flow/RULES.md`: không dùng hàm thư viện bị cấm thay cho thuật toán tự cài.
- [ ] Có đầy đủ type hints và docstring mô tả chức năng, tham số, giá trị trả về, công thức toán và độ phức tạp khi phù hợp.
- [ ] Không làm biến đổi (mutate) dữ liệu đầu vào; xử lý biên bằng ngoại lệ có thông điệp rõ ràng.

## 3. Kiểm thử & Đối chiếu
- [ ] Có unit test tương ứng trong tests/ và tất cả test liên quan đều chạy thành công bằng lệnh pytest tại thư mục gốc.
- [ ] Đã tự đọc và đánh giá các test do AI sinh; test không chỉ kiểm tra shape, không sử dụng chính hàm đang kiểm tra để tạo đáp án đối chiếu.
- [ ] Đã kiểm tra trường hợp biên (như `n=1`, `det=0`, `pivot=0`, `x=0`) và sai số số học đạt ngưỡng (ví dụ `atol=1e-8` hoặc sai số tương đối `< 1e-6`).
- [ ] Test ngẫu nhiên có seed cố định; ngưỡng dựa trên sai số lý thuyết (O(δ²), 1/√N, κ·eps …).

## 4. Hiểu mã, Nhật ký & Git
- [ ] Mỗi thành viên tự giải thích được toàn bộ mã bằng lời của mình.
- [ ] Đã ghi nhận prompt vào `PROMPT_LOG.md` (và trích lọc vào `chapters/chX_.../prompts.md` nếu là prompt tiêu biểu/prompt lỗi).
- [ ] Đã commit lên Git theo từng bước nhỏ với commit message rõ ràng.

# Checklist "Definition of Done" (`checklist.md`)

Mỗi hàm trong `mlmath/` và mỗi bài tập trong `chapters/` chỉ được đánh dấu **Hoàn thành (Done)** khi đạt đủ toàn bộ các tiêu chí dưới đây:

## 1. Đặc tả & Oracle (Trước khi code)
- [ ] Đã viết mục đặc tả trong `spec.md` (đầu vào, đầu ra, ký hiệu toán, ràng buộc, trường hợp biên).
- [ ] Đã xác lập **oracle độc lập** (đáp án tính tay, công thức đóng, hoặc hàm chuẩn từ NumPy/SciPy/SymPy).

## 2. Cài đặt mã nguồn
- [ ] Tuân thủ `flow/RULES.md`: không dùng hàm thư viện bị cấm thay cho thuật toán tự cài.
- [ ] Có đầy đủ type hints và docstring nêu công thức toán + độ phức tạp.
- [ ] Không làm biến đổi (mutate) dữ liệu đầu vào; ném `ValueError` đúng khi đầu vào không hợp lệ.

## 3. Kiểm thử & Đối chiếu
- [ ] Có unit test trong `tests/` và chạy pass 100% qua lệnh `pytest` ở thư mục gốc.
- [ ] Đã tự đọc lại test AI sinh: không chỉ kiểm tra `shape`, không tự lấy hàm đang test làm đáp án.
- [ ] Đã kiểm tra trường hợp biên (như `n=1`, `det=0`, `pivot=0`, `x=0`) và sai số số học đạt ngưỡng (ví dụ `atol=1e-8` hoặc sai số tương đối `< 1e-6`).

## 4. Hiểu mã, Nhật ký & Git
- [ ] Thành viên phụ trách tự giải thích được toàn bộ mã bằng lời của mình (sẵn sàng vấn đáp).
- [ ] Đã ghi nhận prompt vào `PROMPT_LOG.md` (và trích lọc vào `chapters/chX_.../prompts.md` nếu là prompt tiêu biểu/prompt lỗi).
- [ ] Đã commit lên Git theo từng bước nhỏ với commit message rõ ràng.

# Các Mẫu Prompt Chuẩn (`prompt_templates.md`)

Nhóm sử dụng tối thiểu 4 mẫu prompt dưới đây trong suốt quá trình làm Phần B.

## Mẫu 1: Sinh hàm mới từ `spec.md`
```text
Vai trò: Trợ giảng lập trình toán cho Machine Learning.
Bối cảnh: Tôi đang tự cài đặt hàm [tên_hàm] cho [Chương X] bằng Python 3.10+ và NumPy, KHÔNG được dùng [liệt kê hàm bị cấm, ví dụ: @, np.dot, np.linalg.inv].
Bài toán:
- Công thức toán: [ghi công thức, ký hiệu]
- Đầu vào: [tên tham số, kiểu, shape]
- Đầu ra: [kiểu, shape]
Yêu cầu bắt buộc:
1. Có đầy đủ type hint và docstring nêu rõ công thức toán, độ phức tạp.
2. Không làm thay đổi (mutate) mảng đầu vào.
3. Xử lý các trường hợp biên: [liệt kê, ví dụ: ma trận suy biến, n=1, pivot=0].
Trước khi viết mã: Hãy nêu tóm tắt các bước thuật toán và các giả định toán học.
Sau khi viết mã: Hãy đề xuất 5 test case kiểm chứng bằng pytest, trong đó có ít nhất 2 trường hợp biên và có đối chiếu với oracle độc lập (NumPy/SciPy/tính tay).
```

## Mẫu 2: Giải thích mã và đối chiếu công thức toán
```text
Vai trò: Gia sư toán cho Machine Learning.
Bối cảnh: Tôi vừa nhận được đoạn mã Python dưới đây cho hàm [tên_hàm] ứng với công thức [ghi công thức].
Mã nguồn:
[dán đoạn mã]
Yêu cầu:
1. Giải thích từng khối lệnh/dòng code tương ứng với bước nào trong công thức toán.
2. Chỉ ra các điểm dễ nhầm lẫn về chỉ số, chiều ma trận hoặc sai số số học trong đoạn mã này.
3. Đặt cho tôi 2 câu hỏi kiểm tra nhanh để tôi tự kiểm chứng xem mình đã hiểu thật sự chưa.
```

## Mẫu 3: Gỡ lỗi (Debugging) có kiểm soát
```text
Vai trò: Kỹ sư kiểm thử và gỡ lỗi thuật toán số học.
Bối cảnh: Hàm [tên_hàm] đang bị lỗi khi chạy unit test với oracle [tên oracle].
Thông tin lỗi:
- Đầu vào tối thiểu gây lỗi: [dán mảng/giá trị nhỏ nhất làm test fail]
- Kết quả hàm trả về: [giá trị sai hoặc Traceback]
- Kết quả kỳ vọng từ oracle: [giá trị đúng]
Yêu cầu:
1. Chỉ ra nguyên nhân gốc (toán học, chỉ số, hay ổn định số học) gây ra lỗi này.
2. Đề xuất cách sửa tối thiểu và giải thích vì sao cách sửa đó khắc phục được lỗi.
3. Đề xuất thêm 1 regression test để lỗi này không lặp lại.
```

---

## Mẫu 4: Tái cấu trúc (Refactor) và Tối ưu
```text
Vai trò: Senior Python Engineer chuyên về thư viện tính toán khoa học.
Bối cảnh: Hàm [tên_hàm] đã pass toàn bộ unit test hiện tại, nhưng cần làm sạch để đưa vào thư viện dùng chung `mlmath/`.
Mã nguồn hiện tại:
[dán đoạn mã]
Yêu cầu:
1. Kiểm tra lại quy ước: dùng `float64`, không mutate đầu vào, không dùng hàm thư viện bị cấm.
2. Cải thiện độ rõ ràng (tách hàm phụ nếu cần), bổ sung type hint và docstring chuẩn.
3. Kiểm tra xem có nguy cơ tràn số/mất ổn định số học ở kích thước lớn hoặc dữ liệu đặc biệt không.
4. Giữ nguyên hành vi để toàn bộ test oracle hiện tại vẫn pass.
```

---

## Mẫu 5: Kiểm tra đặc tả và các quy ước toán để đối chiếu
```text
Vai trò: Gia sư toán cho Machine Learning.
Bối cảnh: Đọc spec sau và liệt kê mọi chỗ mơ hồ về quy ước, ví dụ như: bố trí đạo hàm, ma trận chuyển cơ sở, phân vị mức α hay 1−α,... Với mỗi chỗ, nêu 2 cách hiểu và hệ quả nếu chọn sai.
[dán spec]
```

---

## Mẫu 6: Phân tích, nhận xét
```text
Vai trò: Gia sư toán cho Machine Learning.
Bối cảnh: Xét riêng phần A, bạn hãy bám sát thật kĩ các yêu cầu trong file docx trên cùng với đó đọc và phân tích các file trong folder... .
Yêu cầu:
Bạn hãy nhận xét và phân tích tổng quan xét riêng folder ... thôi, đưa ra những điểm chưa được hợp lí, cần sửa và đưa ra hướng sửa và vẫn bám sát theo các yêu cầu.
[dán file docx]
[mã nguồn folder ...]
```
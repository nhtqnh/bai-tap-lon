# Prompt Tiêu Biểu — Chương 4

## P1: Kiểm tra, đối chiếu kĩ các yêu cầu của đề
```text
Vai trò: Gia sư toán cho Machine Learning.  

Bối cảnh: lỗi và thiếu khá nhiều đó
  Ví dụ: Thiếu phần đề bắt buộc
- Hàm cdf: đề yêu cầu tự cài pmf/pdf/**cdf** cho nhị thức, Poisson, chuẩn, đều, mũ. Spec không có cdf nào, và đều/mũ chỉ có sampler.
- Đề mẫu: thiếu số câu đúng khả năng nhất (mode nhị thức).
- Bài ML: bài spam Bayes với số cho sẵn chưa phải mô hình học từ dữ liệu. Đề gợi ý Naive Bayes categorical có Laplace hoặc bộ phân loại sinh dùng chuẩn nhiều chiều.
Yêu cầu:
bạn xem kĩ lại file word bám sát nội dung và yêu cầu, hãy đưa ra hướng sửa hợp lí hơn.
```
---

## P2: Phân tích bài toán
```text
Vai trò: Gia sư toán cho Machine Learning.
Yêu cầu: cấu trúc đơn giản, dựa trên bốn file đã có sẵn trong chapters/ch4_probability, không cần quan tâm đến selfstudy.md và prompts.md, hãy đưa ra idea phân tích bài toán dựa trên spec.md đã viết.
```
---

## P3: Triển khai hàm cho từng phần
```text
Vai trò: Kỹ sư AI về các thuật toán cho máy học.
Yêu cầu: Dựa trên phần ... (Ví dụ: Tổ hợp và xác suất cơ bản) của file spec.md, bạn hãy triển khai các hàm cho chapters/ch4_probability/tests đi, bám sát nội dung file spec và đáp ứng đầy đủ các yêu cầu của bài toán.
```

---

## P4: Sửa lỗi và bổ sung tests
```text
Vai trò: Kỹ sư AI về các thuật toán cho máy học.  
Bối cảnh: nhiều chỗ còn khá mơ hồ, chưa rõ ràng về mục đích và chưa đáp ứng đủ yêu cầu trong spec.md.
  - Ví dụ: ở dòng 801–805 chỉ kiểm kết quả is not None , kiểm tra như này thì quá hời hợt, chỉ cần hàm trả về một giá trị khác None (kể cả số sai hoàn toàn) thì test vẫn pass, như thế sẽ làm không phát hiện các lỗi tính toán và giảm độ tin cậy của bộ kiểm thử.
  - Ví dụ 2: trong spec.md phần 5.2 có yêu cầu tính toán ổn định khi n lớn nhưng trong test thì chưa có phần đấy.
Yêu cầu:
- bạn bám sát theo spec.md và các hướng lỗi ở trên, hãy sửa những lỗi đấy và triển khai từng hàm tôi yêu cầu để có bản tests hoàn chỉnh nhất.
- ghi lại các lỗi hiện có, giải thích và chỉ rõ cụ thể.
```
---

## P5: Triển khai hàm cho mlmath/ch4
```text
Vai trò: Kỹ sư AI về các thuật toán cho máy học.
Yêu cầu: Dựa trên spec.md và tests_ch4.py đã xây dựng, bạn hãy đưa ra hướng triển khai các hàm cho mlmath/ch4.py đi.
```

## P6: Triển khai hàm cụ thể cho mlmath/ch4
```text
Vai trò: Kỹ sư AI về các thuật toán cho máy học.
Bối cảnh: Bám sát công thức toán học trong spec, không tự ý thay đổi tên hàm, tham số hoặc kiểu trả về, viết docstring rõ ràng về công thức, tham số, kết quả và ngoại lệ.
Yêu cầu: Dựa trên hướng triển khai đó, hãy triển khai xây dựng các hàm .....(Ví dụ: Xây dựng các hàm hỗ trợ) đi.
- Quy trình triển khai mỗi hàm đáp ứng các bước:
  Đọc spec và tests tương ứng.
  Kiểm tra điều kiện đầu vào
  Triển khai thuật toán
  Xử lí trường hợp biên
  Viết docstring
  Chạy pytest tương ứng
```
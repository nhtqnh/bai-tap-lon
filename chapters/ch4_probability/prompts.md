## P1: Sinh hàm mới từ `spec.md`
```
Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ RULES.md.
Bối cảnh: Bắt đầu triển khai chương 4, nên làm gì trước tiên và triển khai các bước theo hướng như thế nào.
- Đối với chapters/ch4_probability hãy triển khai spec.md, bám sát các quy tắc và yêu cầu của bài toán.
```


## P2: Kiểm tra, đối chiếu kĩ các yêu cầu của đề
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

## P3: Phân tích bài toán
```text
Vai trò: Gia sư toán cho Machine Learning.
Bối cảnh: cấu trúc đơn giản, dựa trên bốn file đã có sẵn trong chapters/ch4_probability, không cần quan tâm đến selfstudy.md và prompts.md, hãy đưa ra idea phân tích bài toán dựa trên spec.md đã viết
```

---

## P4: Viết mã nguồn dựa trên phân tích
```text
Vai trò: Kỹ sư AI về các thuật toán cho máy học
Bối cảnh: Dựa trên bản phân tích đó, bạn hãy viết src triển khai các bài tập và cài đặt của chương, bao gồm các cài đặt bắt buộc và các bài toán tự đặt dựa theo đề mẫu (tối thiểu 2 bài: 1 bài cơ bản và 1 bài ứng dụng ML), đặc biệt phải bám sát theo các nội dung đã triển khai trước đó và giáo trình chương 4
```
---

## P5: Dựa trên P2 -> bổ sung các phần cần thiết
```text
Vai trò: trợ giảng lập trình toán cho ML. Tuân thủ RULES.md.
Bối cảnh: Các ..... (vd: kí hiệu) liên quan đến các công thức hơi mơ hồ và chưa có phần triển khai cái này, nên làm rõ ràng và cụ thể.
Ví dụ: N là kích thước quần thể, n là cỡ mẫu,... 
Yêu cầu: viết thêm một phần giải thích các ... (vd: kí hiệu) để thống nhất trong các bài toán đi.
```
---

## P6: Triển khai mẫu các hàm tests
```text
Vai trò: Kỹ sư AI về các thuật toán cho máy học.
Yêu cầu: Dựa trên bản spec.md, bạn hãy triển khai mẫu một số hàm cho chapters/ch4_probability/tests đi.
```
---

## P7: Triển khai hàm cho từng phần
```text
Vai trò: Kỹ sư AI về các thuật toán cho máy học.
Yêu cầu: Dựa trên phần ... (Ví dụ: Tổ hợp và xác suất cơ bản) của file spec.md, bạn hãy triển khai các hàm cho chapters/ch4_probability/tests đi, bám sát nội dung file spec và đáp ứng đầy đủ các yêu cầu của bài toán.
```

## P8: Sửa lỗi và bổ sung tests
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

## P9: Triển khai hàm cho mlmath/ch4
```text
Vai trò: Kỹ sư AI về các thuật toán cho máy học.
Yêu cầu: Dựa trên spec.md và tests_ch4.py đã xây dựng, bạn hãy đưa ra hướng triển khai các hàm cho mlmath/ch4.py đi.
```

## P10: Triển khai hàm cụ thể cho mlmath/ch4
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
# Prompt Tiêu Biểu — Chương [X] (`prompts.md`)

*(Mỗi chương cần trích tối thiểu **2 prompt tiêu biểu**, trong đó **bắt buộc có ít nhất 1 prompt mà AI trả lời sai hoặc chưa tốt** kèm quá trình gỡ lỗi.)*

## 1. Prompt tiêu biểu 1 (Thành công có kiểm soát)
- **Hàm mục tiêu:** `[tên_hàm]`
- **Người thực hiện & Công cụ:** [TV...] — [Công cụ + phiên bản]
- **Prompt đã gửi:**
  > "..."
- **Tóm tắt kết quả AI:** ...
- **Cách kiểm chứng & Oracle:** So sánh với `[tên hàm oracle / đáp án tính tay]`, kết quả khớp với sai số `...`.


## 2. Prompt tiêu biểu 2 (BẮT BUỘC: AI trả lời sai hoặc chưa tốt & quá trình gỡ lỗi)
- **Hàm mục tiêu:** `[tên_hàm]`
- **Người thực hiện & Công cụ:** [TV...] — [Công cụ + phiên bản]
- **Prompt ban đầu:**
  > "..."
- **Lỗi phát hiện ở bước Kiểm chứng:** (ví dụ: sai với ma trận cần hoán vị hàng `pivot = 0`, hoặc sai số gradient checking `> 1e-6`)
- **Nguyên nhân gốc:** (ví dụ: AI quên đổi dấu định thức khi hoán vị 2 hàng / quên chia cho `n`)
- **Prompt sửa lỗi đã gửi:**
  > "..."
- **Kết quả sau sửa & Bài học rút ra:** ...

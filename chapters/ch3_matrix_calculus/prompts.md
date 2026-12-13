# Prompt tiêu biểu — Chương 3

*Các prompt dưới đây lấy từ phiên rà soát và sửa lỗi, không phải phiên viết code ban đầu. Nếu nhóm còn lịch sử prompt lúc viết code, hãy bổ sung.*

## 1. Rà soát repo
- **Hàm mục tiêu:** bảng đạo hàm và Taylor
- **Người thực hiện & Công cụ:** [ĐIỀN TÊN] — Claude Sonnet 5.5
- **Prompt đã gửi:**
  > "Rà soát toàn bộ repo (BÁO CÁO ĐI KÈM VỚI GỢI Ý SỬA CODE, ...)" (trích phần đầu)
- **Tóm tắt kết quả AI:** Báo cáo bảng đạo hàm chỉ đối chiếu đạo hàm số, và test hội tụ Taylor không kiểm tra hội tụ.
- **Cách kiểm chứng:** Đọc test và đối chiếu với yêu cầu trong spec.md.

## 2. Ca AI trả lời chưa tốt và cách sửa
- **Hàm mục tiêu:** `numerical_hessian`
- **Người thực hiện & Công cụ:** [ĐIỀN TÊN] — Claude Sonnet 5.5
- **Prompt ban đầu:** prompt ở mục 1.
- **Lỗi phát hiện ở bước kiểm chứng:** Lần rà đầu không phát hiện Hessian số sai 0.51 khi |x| cỡ 7e3.
- **Nguyên nhân gốc:** Delta tuyệt đối, sai số làm tròn lớn khi giá trị f lớn.
- **Prompt sửa lỗi đã gửi:**
  > "chỉ tập trung sửa, rà soát, bổ sung chương 2 và chương 3"
- **Cách sửa:** Stress test nhiều thang; bổ sung test SymPy và test bậc hội tụ; ghi hạn chế delta vào analysis.md (chưa đổi code).
- **Bài học:** Người gọi phải chọn delta theo thang của biến.

# Prompt tiêu biểu — Chương 2

*Các prompt dưới đây lấy từ phiên rà soát và sửa lỗi, không phải phiên viết code ban đầu. Nếu nhóm còn lịch sử prompt lúc viết code, hãy bổ sung.*

## 1. Rà soát repo
- **Hàm mục tiêu:** test và toàn bộ hàm của ch2
- **Người thực hiện & Công cụ:** [ĐIỀN TÊN] — Claude Sonnet 5.5
- **Prompt đã gửi:**
  > "Rà soát toàn bộ repo (BÁO CÁO ĐI KÈM VỚI GỢI Ý SỬA CODE, ...)" (trích phần đầu)
- **Tóm tắt kết quả AI:** Báo cáo trạng thái, chỉ ra test cấm hàm để lọt và hai assertion chỉ kiểm tra kích thước.
- **Cách kiểm chứng:** Chèn lỗi cố ý vào bản sao: cơ sở ảnh toàn 0 và không gian riêng lặp cột đều qua test cũ.

## 2. Ca AI trả lời chưa tốt và cách sửa
- **Hàm mục tiêu:** `vector_system_rank`, `eigenvalues_eigenvectors`, `is_positive_definite_sylvester`
- **Người thực hiện & Công cụ:** [ĐIỀN TÊN] — Claude Sonnet 5.5
- **Prompt ban đầu:** prompt ở mục 1.
- **Lỗi phát hiện ở bước kiểm chứng:** Lần rà đầu báo 21/21 pass, không phát hiện lỗi theo thang ma trận, QR không hội tụ trên ma trận hoán vị, và kết luận tên/tham số khớp spec mà bỏ sót giá trị `tol` mặc định bị lệch.
- **Nguyên nhân gốc:** Ngưỡng tuyệt đối; QR âm thầm lấy đường chéo khi hết số vòng lặp; chỉ so tên, không so giá trị mặc định.
- **Prompt sửa lỗi đã gửi:**
  > "chỉ tập trung sửa, rà soát, bổ sung chương 2 và chương 3"
- **Cách sửa:** Stress test đối chiếu NumPy, ngưỡng tương đối, sửa deflation và dịch ngoại lệ, thêm test hồi quy.
- **Bài học:** Test pass chưa đủ: cần thử nhiều thang và nhiều lớp ma trận đặc biệt.

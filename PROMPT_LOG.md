# Lịch Sử Prompt Của Nhóm (`PROMPT_LOG.md`)

## 1. Khai báo công cụ AI và phiên bản đã sử dụng
| Thành viên | Công cụ AI | Phiên bản / Model | Vai trò chính |
| :--- | :--- | :--- | :--- |
| Dương Nhật Quỳnh | [Gemini, Claude, GPT] | [ Hydrogen 4, Sonnet 5.5, GPT-6] | Repo, Chương 2, Chương 3, Mini-pipeline, gộp PROMPT_LOG.md |
| Trương Đình 
Bảo Dương | [Gemini] | [Hydrogen 4, Carbon 4] | Sơ đồ flow (A1), 
Checklist (A4), Chương 1, Chương 6, Thống kê & 5 lỗi AI (C2)|
| Ngô Anh Khôi | [Chat GPT, Gemini, Claude] | [GPT thường, GPT-6.2, Hydrogen 4, Claude Free] | Prisks.md (A6), rà soát Phần A, Chương 4 (tự học + code), )
Biên tập báo cáo PDF tổng hợp |
| Nguyễn Minh Nhật | [Điền tên công cụ] | [Điền phiên bản/model] | PRULES.md (A2), Mẫu prompt (A3), QA chéo tests/, reflection.pdf (C2) |
    
## 2. Lịch sử thực hiện (Pilot A7 & Các chương Phần B)

### [Pilot-A7] Chạy thử quy trình với phép nhân ma trận cơ bản
- **Người thực hiện & Công cụ:** TV1 — [Gemini 4 Hydrogen]
- **Mục tiêu:** Chạy thử đủ 9 bước của flow cho hàm `matrix_mul(A, B)` không dùng `@` hay `np.dot`.
- **Prompt:** "Vai trò: trợ giảng lập trình toán cho ML. Tôi cần viết `matrix_mul(A, B)` bằng Python và NumPy nhưng không dùng `@`, `np.dot`, `np.matmul`. Đầu vào 2 mảng 2D `float64` kích thước `(m, p)` và `(p, n)`, đầu ra `(m, n)`. Nêu các bước thuật toán trước khi code và đề xuất 5 test case sau khi code."
- **Kết quả AI:** AI sinh 3 vòng lặp lồng nhau tính `c_ij = sum_k a_ik * b_kj` và đề xuất 5 test case.
- **Kiểm chứng:** Đối chiếu với `A @ B` trên ma trận vuông, ma trận chữ nhật `(2, 3) x (3, 4)` và ma trận không khớp chiều -> Pass 100%, sai số `< 1e-12`.
- **Nguyên nhân (nếu lỗi):** Lần chạy đầu test chỉ check `shape`, TV1 đã bổ sung kiểm tra giá trị bằng `np.allclose(matrix_mul(A, B), A @ B)`.
- **Bài học:** Pilot chứng minh flow 9 bước vận hành tốt và nhấn mạnh tầm quan trọng của bước đọc lại test do AI sinh.
---
#### [Ch2-01] Xây dựng bộ hàm và bài tập Chương 2 (Không gian vector & Ánh xạ tuyến tính)
- **Người thực hiện & Công cụ:** [TV1] — Gemini 4 Hydrogen
- **Mục tiêu:** Sinh `mlmath/ch2.py` (7 nhóm hàm bắt buộc), `spec_ch2.md`, các script trong `src/` (gồm bài tập không gian đa thức `P_3[x]` và PCA từ đầu) cùng bộ test đối chiếu oracle.
- **Prompt:** "Hoàn thiện Chương 2 (`chapters/ch2_vector_spaces/` và `mlmath/ch2.py`) theo quy trình 9 bước. Tự cài bằng Python/NumPy, không dùng `np.linalg.qr`, `np.linalg.eigh`, `np.linalg.cholesky`, `np.linalg.inv` trong code lõi; chỉ dùng làm oracle trong `tests/`. Viết `analysis.md` trả lời 3 câu phản biện."
- **Kết quả AI:** AI sinh đầy đủ `spec_ch2.md`, `mlmath/ch2.py`, script PCA và bộ test khởi tạo ban đầu.
- **Kiểm chứng:** Đối chiếu với `np.linalg.qr`, `np.linalg.eigh`, `np.linalg.cholesky`, `scipy.linalg.null_space`, kiểm tra các bất biến `Q^T Q = I`, `dim Im + dim Ker = n`, `Av = λv` và các ví dụ tính tay trong giáo trình.
- **Bài học:** Cần tách rõ các hàm tự cài trong `mlmath/ch2.py` để tái sử dụng cho Chương 3, 4, 5 và phần tích hợp.

#### [Ch2-02] Rà soát lỗi theo thang ma trận, QR trên ma trận hoán vị và sai lệch `tol` mặc định
- **Người thực hiện & Công cụ:** [TV1] — Claude Sonnet 5.5
- **Mục tiêu:** Stress-test và sửa lỗi cho `vector_system_rank`, `eigenvalues_eigenvectors`, `is_positive_definite_sylvester` trong `mlmath/ch2.py`.
- **Prompt:** Dùng prompt mục `[Ch2-01]` và yêu cầu rà soát lỗi toán học/số học ẩn của Chương 2.
- **Kết quả AI:** Lần rà đầu AI báo 21/21 test pass, bỏ sót các ca lỗi ở thang số cực trị và ma trận đặc biệt.
- **Kiểm chứng:** Stress-test với ma trận nhân hệ số `1e9` / `1e-9` và các ma trận hoán vị -> **SAI** (sai hạng, Sylvester từ chối ma trận PD cỡ `1e-8`, QR không hội tụ trên ma trận hoán vị và trả rỗng không báo lỗi, `tol` mặc định lệch `spec_ch2.md`).
- **Nguyên nhân:** Dùng ngưỡng `tol` tuyệt đối; thuật toán QR âm thầm lấy đường chéo khi hết số vòng lặp thay vì báo lỗi; chỉ đối chiếu tên hàm/tham số mà bỏ qua giá trị mặc định.
- **Prompt sửa lỗi:** "Chỉ tập trung sửa, rà soát, bổ sung chương 2 và chương 3" (chuyển ngưỡng `tol` sang tương đối theo `max|A|`, sửa deflation và dịch ngoại lệ QR, đồng bộ `tol` mặc định với spec).
- **Kết quả cuối:** Pass toàn bộ bộ test mới và test hồi quy; thuật toán QR được kiểm chứng vét cạn trên mọi ma trận hoán vị cỡ `n <= 7`.
- **Bài học:** Bộ test pass ở thang số bình thường là chưa đủ; phải stress-test ở nhiều thang độ lớn, nhiều lớp ma trận đặc biệt và đối chiếu cả giá trị tham số mặc định.

#### [Ch3-01] Bộ hàm Giải tích ma trận & Phát hiện lỗi đánh máy đạo hàm định thức
- **Người thực hiện & Công cụ:** [TV1] — Gemini 4 Hydrogen
- **Mục tiêu:** Cài `numerical_gradient_forward/central`, `numerical_jacobian/hessian`, bảng >= 8 đạo hàm giải tích, quy tắc tích/chuỗi, Taylor bậc 1–2 và ứng dụng ML trong `mlmath/ch3.py`.
- **Prompt:** "Hoàn thiện Chương 3 (`chapters/ch3_matrix_calculus/` và `mlmath/ch3.py`) theo quy ước bố trí mẫu số của giáo trình. Sai số giải tích vs sai phân trung tâm < 1e-6. Bài ứng dụng ML gọi lại hàm kiểm tra xác định dương từ `mlmath/ch2.py`."
- **Kết quả AI:** Sinh đủ bộ hàm, kiểm chứng đúng bố trí mẫu số (`grad f @ grad g` trong quy tắc chuỗi) và sửa đúng công thức `grad_det(X) = det(X) * (X^-1)^T` (slide trang 48–49 ghi thiếu dấu chuyển vị).
- **Kiểm chứng:** Sai phân trung tâm (`delta=1e-5`) cho sai số tương đối `< 1e-6`, kết hợp đối chiếu độc lập bằng `SymPy` cho toàn bộ bảng đạo hàm và Jacobian.
- **Bài học:** Cần dùng thêm oracle độc lập như `SymPy` để tránh trường hợp hàm giải tích và hàm số tự cài cùng sai chung một quy ước bố trí.

#### [Ch3-02] Stress-test ổn định số học `numerical_hessian` và kiểm tra bậc hội tụ Taylor
- **Người thực hiện & Công cụ:** [Tv1] — Claude Sonnet 5.5
- **Mục tiêu:** Rà soát ổn định số học `numerical_hessian`, bổ sung test `SymPy` và kiểm tra bậc hội tụ Taylor bậc 1–2.
- **Prompt:** "Rà soát cấu trúc thư mục, chất lượng kiểm thử và stress-test ổn định số học cho `mlmath/ch3.py` và `chapters/ch3_matrix_calculus/`."
- **Kiểm chứng:** Khi stress-test `numerical_hessian` với `delta=1e-4` mặc định trên đầu vào lớn `|x| ~ 7e3`, sai số lên tới `0.51` (do triệt tiêu dấu phẩy động và chia cho `delta^2`); phát hiện thiếu test bậc hội tụ Taylor.
- **Prompt sửa lỗi:** "Bổ sung test đối chiếu bảng đạo hàm với SymPy, kiểm tra bậc hội tụ Taylor và hồi quy theo thang ma trận; giữ nguyên `delta` mặc định theo `spec_ch3.md` nhưng ghi rõ giới hạn sai số khi `|x|` lớn vào `analysis_ch3.md`."
- **Kết quả cuối:** Toàn bộ test đối chiếu SymPy và độ dốc hội tụ Taylor (bậc 2 và 3) đều pass; hạn chế sai số được ghi nhận minh bạch trong `analysis_ch3.md`.
- **Bài học:** Sai phân hữu hạn với bước `delta` cố định luôn có vùng mất ổn định khi `|x|` lớn; cần stress-test để khoanh vùng giới hạn áp dụng.

#### [Int-01] Xây dựng Mini-pipeline ML end-to-end nối 6 chương (`integration/`)
- **Người thực hiện & Công cụ:** [TV1] — GPT-6, Gemini Hydrogen 4
- **Mục tiêu:** Tạo `integration/pipeline.py`, `run_pipeline.py`, `tests/test_integration.py` nối 6 chương: sinh dữ liệu Gaussian (Ch4 + Cholesky Ch2) -> chuẩn hóa train-only (Ch6) -> PCA (Ch2) -> Logistic GD (Ch5 + grad check Ch3 + Sylvester Ch2) -> KTC 95% (Ch6) & OLS baseline (`inverse_gj` Ch1).
- **Prompt:** "Tạo `integration/pipeline.py`, `run_pipeline.py` và `test_integration.py` nối `mlmath.ch1..ch6`. Cấm `np.linalg.*`, `scipy`, `sklearn` trong code lõi; chỉ fit chuẩn hóa và PCA trên tập train."
- **Kết quả AI:** Sinh đủ 3 file nối trọn 6 chương, kèm AST guard và đối chiếu oracle (`np.linalg.eigh`, `scipy.optimize.minimize` BFGS, `np.linalg.solve`).
- **Kiểm chứng & Gỡ lỗi:** Phát hiện 3 lỗi khi kiểm tra chéo: (1) `require_both=True` bị đặt nhầm ở `check_gradient` trong khi `fit_logistic_regression` bị đổi thành `False`; (2) `FileNotFoundError` ở AST guard do lệch cấp `.parents` khi đặt file test; (3) `TypeError` thiếu `` sau `.split(".")` trong `_forbidden_uses_integration`.
- **Kết quả cuối:** Đã sửa 3 lỗi trên; 10 test tích hợp đối chiếu oracle và kiểm tra chống rò rỉ dữ liệu đều pass.
- **Bài học:** Sau khi sinh test tích hợp, phải đọc kỹ lại các hàm kiểm tra biên và hàm AST guard để chắc chắn không có lỗ hổng hoặc lỗi cú pháp.
# Prompt Tiêu Biểu — Chương 6: Đặc trưng mẫu, Khoảng tin cậy & Ước lượng

*(Theo mẫu chuẩn của dự án, mỗi chương trích tối thiểu **2 prompt tiêu biểu**, trong đó **bắt buộc có ít nhất 1 prompt mà AI trả lời chưa tốt / chưa hoàn thành khi kiểm chứng** kèm quá trình rà soát và điều chỉnh.)*

## 1. Prompt tiêu biểu 1 (Thành công có kiểm soát — Đặc trưng mẫu, Khoảng tin cậy & Mô phỏng độ phủ)
- **Hàm mục tiêu:** Các hàm trong `mlmath/ch6.py`: `sample_mean`, `sample_variance`, `sample_stats_grouped`, `sample_mean_and_cov_matrix`, `ci_mean_known_var`, `ci_mean_unknown_var`, `ci_proportion`, `ci_variance`, `simulate_ci_coverage`.
- **Người thực hiện & Công cụ:** TV3 *(điền tên thành viên)* — Antigravity (Gemini 4).
- **Prompt đã gửi:**
  > "Vai trò: Trợ giảng thống kê cho Machine Learning và Kỹ sư kiểm thử Python. Dựa trên `chapters/ch6_estimation/spec.md`, hãy triển khai nhóm hàm đặc trưng mẫu và khoảng tin cậy trong `mlmath/ch6.py`. Bám sát công thức trong spec, hỗ trợ phương sai chệch và không chệch, thống kê dữ liệu phân nhóm, ma trận hiệp phương sai mẫu, KTC cho trung bình (biết / chưa biết phương sai), tỷ lệ và phương sai; hỗ trợ khoảng hai phía và một phía. Bổ sung kiểm tra đầu vào, xử lý trường hợp biên, docstring và test đối chiếu với NumPy/SciPy. Viết script mô phỏng độ phủ Monte Carlo tối thiểu 10.000 lần lặp và trình bày kết quả thực nghiệm. Không thay đổi chữ ký hàm và không làm thay đổi dữ liệu đầu vào."
- **Tóm tắt kết quả AI:**
  - Hoàn thiện nhóm hàm thống kê mẫu và khoảng tin cậy; sử dụng phân vị `norm.ppf`, `t.ppf`, `chi2.ppf` để tính các khoảng tin cậy tương ứng.
  - Tạo script `demo_ch6_stats_ci.py` để mô phỏng độ phủ và biểu diễn sự khác biệt giữa phương sai chia cho `n` và `n-1`.
- **Cách kiểm chứng & Oracle:**
  - Đối chiếu trung bình, phương sai và hiệp phương sai với NumPy; đối chiếu các khoảng tin cậy với công thức và phân vị SciPy.
  - Với mô phỏng 20.000 mẫu từ phân phối chuẩn có `mu = 10`, `sigma^2 = 4`, các giá trị kỳ vọng của `S^2` gần với `((n-1)/n)*sigma^2`, còn `S'^2` gần `sigma^2` tại các cỡ mẫu `n = 5, 10, 20, 50`.
  - Kiểm tra độ phủ KTC Student với `n_sim = 10.000`: các mức danh nghĩa 0.90, 0.95, 0.99 lần lượt cho độ phủ thực nghiệm 0.9019, 0.9507, 0.9906.

## 2. Prompt tiêu biểu 2 (Thành công có kiểm soát — MLE đa chiều & Bộ phân loại sinh Gaussian)
- **Hàm mục tiêu:** `mle_normal_multivariate`, `mle_categorical` trong `mlmath/ch6.py` và lớp `GaussianGenerativeClassifier` trong `chapters/ch6_estimation/src/solve_bai2_gda.py`.
- **Người thực hiện & Công cụ:** TV3 *(điền tên thành viên)* — Antigravity (Gemini 4).
- **Prompt đã gửi:**
  > "Dựa trên `spec.md` Chương 6 và các module đã hoàn thành ở Chương 1, 5, hãy triển khai MLE cho phân phối chuẩn nhiều chiều và phân phối Categorical trong `mlmath/ch6.py`. Sau đó xây dựng bài ứng dụng bộ phân loại sinh Gaussian theo từng lớp: ước lượng prior, vector trung bình và ma trận hiệp phương sai từ dữ liệu huấn luyện; tính xác suất hậu nghiệm bằng log-posterior và chuẩn hóa log-sum-exp; dự đoán nhãn cho tập kiểm thử. Tái sử dụng `transpose`, `matrix_mul`, `det_gauss`, `inverse_gj` của Chương 1, đồng thời dùng `is_convex_by_hessian` của Chương 5 để kiểm chứng dạng toàn phương. Bổ sung kiểm thử và đối chiếu xác suất với `scipy.stats.multivariate_normal`."
- **Tóm tắt kết quả AI:**
  - Cài đặt MLE chuẩn nhiều chiều và Categorical; xây dựng `GaussianGenerativeClassifier` theo phương pháp QDA, cho phép mỗi lớp có ma trận hiệp phương sai riêng.
  - Bổ sung regularization cho ma trận hiệp phương sai khi định thức gần 0; dùng log-sum-exp để ổn định phép chuẩn hóa xác suất hậu nghiệm.
- **Cách kiểm chứng & Oracle:**
  - Chạy trên tập huấn luyện 90 mẫu và tập kiểm thử 15 mẫu thuộc 3 lớp.
  - Prior của ba lớp đều bằng `0.3333`; kiểm tra các dạng toàn phương đều được xác nhận lồi.
  - Kết quả phân loại đạt **93.33% (14/15)**; sai lệch xác suất hậu nghiệm cực đại so với `scipy.stats.multivariate_normal` là `3.331e-16`.

## 3. Prompt tiêu biểu 3 (BẮT BUỘC: Các hàm ước lượng chưa hoàn thiện khi đối chiếu với `spec.md`)
- **Hàm mục tiêu:** `ols_simple`, `ols_general`, `mle_normal_1d`, `mle_poisson`, `map_beta_bernoulli` trong `mlmath/ch6.py`.
- **Người thực hiện & Công cụ:** TV3 *(điền tên thành viên)* — Antigravity (Gemini 4).
- **Prompt ban đầu:**
  > "Dựa trên `chapters/ch6_estimation/spec.md`, hãy rà soát và hoàn thiện các hàm OLS, MLE và MAP trong `mlmath/ch6.py`: hồi quy tuyến tính đơn giản, hồi quy tuyến tính tổng quát bằng phương trình chuẩn, MLE cho phân phối chuẩn một chiều, MLE cho Poisson và MAP liên hợp Beta–Bernoulli. Giữ nguyên chữ ký hàm, kiểu trả về và quy ước của spec; tái sử dụng các phép toán ma trận từ Chương 1 khi cần. Bổ sung kiểm tra đầu vào, trường hợp biên, docstring và test đối chiếu độc lập với NumPy/SciPy hoặc kết quả tính tay. Với MLE chuẩn một chiều, đối chiếu thêm nghiệm đóng với tối ưu hóa số từ Chương 5."
- **Vấn đề phát hiện ở bước kiểm chứng:**
  - Khi rà soát trực tiếp mã nguồn `mlmath/ch6.py`, năm hàm `ols_simple`, `ols_general`, `mle_normal_1d`, `mle_poisson`, `map_beta_bernoulli` vẫn đang phát sinh `NotImplementedError`.
  - Vì vậy, dù các nhóm thống kê mẫu, khoảng tin cậy, MLE đa chiều và Categorical đã có phần cài đặt, Chương 6 vẫn chưa hoàn thiện toàn bộ phạm vi được mô tả trong `spec.md`.
- **Nguyên nhân:**
  - Phần triển khai và kiểm thử tập trung trước vào Bài 1 (đặc trưng mẫu, KTC, mô phỏng độ phủ) và Bài 2 (bộ phân loại sinh Gaussian); các hàm OLS, MLE Poisson và MAP Beta–Bernoulli chưa được hoàn tất trong mã nguồn.
- **Prompt yêu cầu chỉnh sửa tiếp:**
  > "Chỉ tập trung hoàn thiện năm hàm còn thiếu trong `mlmath/ch6.py`: `ols_simple`, `ols_general`, `mle_normal_1d`, `mle_poisson`, `map_beta_bernoulli`. Đọc kỹ từng mục tương ứng trong `chapters/ch6_estimation/spec.md`, triển khai đúng công thức và chữ ký hàm, xử lý đầy đủ đầu vào không hợp lệ và trường hợp biên. Bổ sung test cho từng hàm, đối chiếu OLS với `np.polyfit` / `np.linalg.lstsq`, MLE với kết quả giải tích hoặc tối ưu hóa số, MAP với công thức hậu nghiệm Beta–Bernoulli. Chạy lại toàn bộ test Chương 6 và cập nhật `analysis.md` theo kết quả thực tế; không đánh dấu hoàn thành nếu hàm vẫn còn `NotImplementedError`."
- **Kết quả & Bài học rút ra:**
  - Theo trạng thái mã nguồn được rà soát, năm hàm trên vẫn chưa được triển khai; đây là phần công việc còn tồn đọng cần xử lý trước khi kết luận Chương 6 hoàn tất.
  - **Bài học:** Không nên đánh giá mức độ hoàn thành của một chương chỉ dựa trên số lượng test hiện tại đang PASS. Cần đối chiếu danh sách hàm trong `spec.md` với mã nguồn thực tế để phát hiện các chức năng chưa được triển khai hoặc chưa có kiểm thử.

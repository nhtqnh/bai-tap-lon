# Phân tích và kiểm chứng kết quả – Chương 4

## 1. Kết quả chính
**Kiểm chứng thuật toán:**
- Tổ hợp: $P_5=120$, $A_5^2=20$, $C_5^2=10$. Với $n=10000$, tính được $\log C_{10000}^{5000}\approx6926.6408$ mà không gây tràn số thực.
- Nhị thức: $P(X=2)=0.3125$ với $X\sim B(5,0.5)$, khớp kết quả lý thuyết.
- VD2 (ba phân xưởng): $P(A)=4.1/13\approx0.315385$; hậu nghiệm $(0.390244,0.365854,0.243902)$, suy ra phân xưởng 1 có khả năng cao nhất. Mô phỏng $2\times10^5$ mẫu cho $P(A)=0.314205$, sai số hậu nghiệm lớn nhất khoảng $0.00447$.
- VD3 (trắc nghiệm): $(n+1)p=2.2$, số câu đúng có xác suất lớn nhất là 2, tương ứng 4 điểm.
- VD5: $E[X]=13.25$, $Var(X)=135.6875$, $\sigma_X\approx11.6485$, mode và trung vị đều bằng 20; $CV\approx0.8791$, $P(X>10)=0.55$.
- VD12: xác suất sản phẩm hỏng trong năm đầu là $0.221199$; lợi nhuận kỳ vọng khoảng $113.6402$; thời hạn ứng với xác suất hỏng 20% là $0.892574$ năm.
- VD16: $Cov(X,Y)=-8$, $Corr(X,Y)\approx-0.6704$. Tỷ trọng tối ưu $s^*=48/533\approx0.090056$, khớp đáp án lý thuyết. Mô phỏng $4\times10^5$ mẫu cho phương sai thực nghiệm danh mục (`ddof=0`) $0.734393$, gần giá trị lý thuyết $0.735460$.

**Kiểm chứng phương pháp sinh mẫu:** Sinh $10^5$ mẫu cho mỗi phân phối với seed 2026:

| Phân phối | Kỳ vọng lý thuyết | Trung bình mẫu | Phương sai lý thuyết | Phương sai thực nghiệm (`ddof=0`) |
|---|---:|---:|---:|---:|
| Đều U(0,4) | 2 | 1.993018 | 1.333333 | 1.335351 |
| Mũ Exp(0.25) | 4 | 3.980630 | 16 | 15.971615 |
| Chuẩn N(0,1) | 0 | 0.002416 | 1 | 1.000725 |

Đối với phân phối chuẩn đa biến, vector trung bình mẫu $(1.005801,-2.000980,0.500371)$ gần vector lý thuyết $(1,-2,0.5)$. Sai lệch tuyệt đối lớn nhất giữa các phần tử của ma trận hiệp phương sai mẫu (`ddof=1`) và lý thuyết khoảng $0.01187$. Giá trị log PDF tại vector kỳ vọng là $-3.6576705$.

**Kiểm chứng bài toán tự đặt:**
- Bài 1 (siêu bội): lấy 5 sản phẩm từ hộp chứa 20 sản phẩm, trong đó có 6 sản phẩm lỗi. Xác suất lấy đúng 2 sản phẩm lỗi là $0.352167$; xác suất lấy ít nhất 1 sản phẩm lỗi là $0.870872$. Mô phỏng $2\times10^5$ lượt cho xác suất đúng 2 sản phẩm lỗi bằng $0.352105$, sai số tuyệt đối khoảng $6.22\times10^{-5}$.
- Bài 1b (Bayes): tỷ lệ thư rác 20%, xác suất gắn cờ đúng 90% và gắn cờ nhầm 5%. Xác suất thư bị gắn cờ là $0.22$; xác suất thư thực sự là spam khi bị gắn cờ là $0.818182$. Mô phỏng $2.5\times10^5$ mẫu cho hậu nghiệm $0.818348$, sai số khoảng $0.000166$.
- Bài 2 (ML – Categorical Naive Bayes): phân loại thư dựa trên ba đặc trưng nhị phân. Với mẫu $(1,1,0)$, xác suất spam là $0.75$ khi $\alpha=0$ và $0.666667$ khi $\alpha=1$. Cả hai trường hợp đều dự đoán nhãn spam và khớp đáp án tính tay.

**Kết quả kiểm thử:**
Bộ `tests_ch4.py` kiểm chứng các thuật toán bằng oracle độc lập, thư viện tham chiếu, trường hợp biên, dữ liệu không hợp lệ và tính ổn định số học.

| Giai đoạn | Passed | Failed | Skipped |
|---|---:|---:|---:|
| Triển khai ban đầu | 476 | 1 | 9 |
| Điều chỉnh tolerance Naive Bayes | 477 | 0 | 9 |
| Chốt spec và kích hoạt các test còn lại | 485 | 1 | 0 |
| Khắc phục lỗi phân vị | 486 | 0 | 0 |

| Mở rộng kiểm tra RULES và oracle | 500 | 3 | 0 |
| Tự cài Cholesky, thế tiến và bổ sung tài liệu | 503 | 0 | 0 |
| Hoàn thiện `src/` và docstring | 503 | 0 | 0 |

Ba test thất bại ở giai đoạn mở rộng phát hiện việc sử dụng `np.linalg.cholesky` và `np.linalg.solve`, thiếu type hints và thiếu docstring. Sau khi sửa mã triển khai, toàn bộ test đều vượt qua mà không cần nới lỏng điều kiện kiểm thử.

Trên máy Windows của thành viên, bộ test đạt 503/503 trong 5.63 giây sau khi sửa thuật toán. Sau khi hoàn thiện `src/` và docstring, lần kiểm thử trên môi trường kiểm chứng đạt 503/503 trong 6.70 giây, không có test thất bại hoặc bị bỏ qua. Chương trình minh họa cũng chạy thành công.

## 2. Câu hỏi phản biện
1. **Có thể nhầm $P(A|B)$ với $P(B|A)$ không?**  
   Hai xác suất này không tương đương. Trong bài toán thư rác, xác suất gắn cờ khi thư là spam bằng 90%, nhưng xác suất thư thực sự là spam khi bị gắn cờ chỉ khoảng 81.82%. Công thức Bayes phải xét cả xác suất tiên nghiệm và xác suất xuất hiện evidence.

2. **$Cov(X,Y)=0$ có suy ra X và Y độc lập không?**  
   Không. Xét $X$ phân phối đều trên $\{-1,0,1\}$ và $Y=X^2$. Khi đó $Cov(X,Y)=0$ do tính đối xứng, nhưng Y phụ thuộc hoàn toàn vào X. Ngược lại, nếu hai biến độc lập và có moment bậc hai hữu hạn thì hiệp phương sai bằng 0.

3. **Các cận Markov, Chebyshev và Chernoff chặt đến mức nào?**  
   Với $X\sim Exp(1)$, tại $u=4$, xác suất thực tế khoảng $0.018316$, trong khi cận Markov bằng $0.25$.

   Với $Z\sim N(0,1)$, tại $u=3$, xác suất hai phía $P(|Z|\geq3)\approx0.002700$, trong khi cận Chebyshev bằng $1/9\approx0.111111$.

   Đối với xác suất một phía $P(Z\geq3)\approx0.001350$, cận Chernoff bằng $0.011109$.

   Các bất đẳng thức cung cấp cận trên, không phải giá trị xác suất chính xác. Độ chặt phụ thuộc vào thông tin và giả thiết về phân phối.

## 3. Lưu ý số học và khắc phục lỗi

- **Tổ hợp lớn:** sử dụng truy hồi số nguyên để tính tổ hợp chính xác và `math.lgamma` để tính log tổ hợp, hạn chế giá trị trung gian quá lớn.
- **Phân phối xác suất:** tính PMF trong miền logarit; sử dụng `erfc`, `expm1` và `log1p` để hạn chế mất độ chính xác tại các vùng nhạy cảm về số học.
- **Chuẩn đa biến:** tự triển khai phân rã Cholesky $\Sigma=LL^T$ và phương pháp thế tiến để giải $Lz=x-\mu$. Tính log định thức từ đường chéo của $L$, không tính nghịch đảo trực tiếp và không sử dụng `np.linalg.cholesky` hoặc `np.linalg.solve`.
- **Naive Bayes:** cộng log xác suất thay vì nhân trực tiếp để tránh underflow khi số lượng đặc trưng lớn. Test với 1000 đặc trưng phát hiện sai lệch tuyệt đối khoảng $9.12\times10^{-14}$ khi đối chiếu sklearn. Điều chỉnh `atol` từ 0 thành `1e-11`, giữ nguyên `rtol=1e-9` sau khi phân tích sai số.
- **Phân vị:** phép cộng tích lũy thông thường có thể khiến chương trình chọn sai phân vị tại điểm biên xác suất. Thay bằng `math.fsum` kết hợp tìm kiếm nhị phân, khắc phục trường hợp $Q(0.5)$ trả về 4 thay vì 3.
- **Trường hợp biên:** thống nhất các quy ước về shape, giá trị không xác định, ngoại lệ và danh mục chưa biết trong `spec.md`; kích hoạt lại toàn bộ 9 test từng bị bỏ qua.

- **Tuân thủ quy định:** bổ sung type hints và hoàn thiện docstring về công thức, tham số, kết quả, trường hợp biên và độ phức tạp. Kiểm tra tự động sự hiện diện của tài liệu và các lời gọi thư viện bị cấm; nội dung tài liệu vẫn cần được thành viên đọc hiểu và đối chiếu.

## 4. Kết luận

Các thuật toán trong `mlmath/ch4.py` đã vượt qua toàn bộ 503 test hiện có. Kết quả chạy `src/excercises.py` phù hợp với các đáp án lý thuyết và cho thấy sai số mô phỏng nhỏ trong các trường hợp khảo sát.

Việc kiểm chứng kết hợp công thức toán học, oracle độc lập, thư viện tham chiếu và mô phỏng Monte Carlo giúp đánh giá tính đúng đắn, độ ổn định số học và khả năng ứng dụng của các thuật toán. Tuy nhiên, kết quả kiểm thử không phải là chứng minh tính đúng đắn đối với mọi đầu vào. Các kết quả Monte Carlo phụ thuộc vào kích thước mẫu và seed; việc vượt qua kiểm thử không thay thế việc đối chiếu toàn bộ checklist nghiệm thu.
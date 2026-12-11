# Phân tích – Chương 4

**Kết quả chính**
- VD2 (3 phân xưởng): P(không đạt loại 1) = 4.1/13 ≈ 0.3154; P(Hᵢ | A) = (0.390, 0.366, 0.244) ⇒ **phân xưởng 1**.
  Monte Carlo N = 10⁶ khớp tới 3e-3; sai số giảm theo 1/√N.
- VD3 (trắc nghiệm): (n+1)p = 2.2 ⇒ 2 câu đúng có khả năng nhất ⇒ điểm 4.
- VD5: EX = 13.25, DX = 135.69, σ = 11.65, ModX = MedX = 20, P(X ≥ 20) = 0.55, P(lỗ) = 0.1.
- VD16: EX = 9%, se(X) = 9.434%, EY = 8%, **se(Y) = 1.2649%** (slide ghi 24.3311 – sai; DY = 65.6 − 64 = 1.6);
  cov = −8; Var(sX + (1−s)Y) = 106.6s² − 19.2s + 1.6, nhỏ nhất tại s* = 48/533 ≈ 0.090 (khớp slide).
- VD6 bổ sung: k = 1/4500, EY = 15, DY = 45, P(Y ≥ 25) = 2/27.
- Phân phối tự cài khớp scipy tới ~1e-16; bộ sinh mẫu có tỷ lệ bác bỏ KS 4–5.5% (≈ 5% như mong đợi).
- Luật số lớn/CLT: phương sai X̄ khớp σ²/n (n = 30: 0.1344 vs 0.1333); độ lệch (skew) giảm 1.42 → 0.37 khi n từ 2 lên 30.
- Tự đặt (cơ bản): xét nghiệm bệnh hiếm – P(bệnh | dương tính) chỉ **3.8%** dù độ nhạy 99%.
- Tự đặt (ML): Naive Bayes PlayTennis – (Sunny, Cool, High, Strong) → No với P = 0.795 (α = 0, khớp tính tay) và 0.720 (α = 1);
  α = 0 cho P(No | Overcast, …) = 0 tuyệt đối ⇒ lý do làm trơn Laplace. Dữ liệu tổng hợp: khớp sklearn `CategoricalNB`, độ chính xác 0.926.

**Câu hỏi phản biện**
1. *AI có nhầm P(A|B) với P(B|A)?* Đây là "ngụy biện cơ số" (base-rate fallacy): P(dương tính | bệnh) = 99% nhưng
   P(bệnh | dương tính) = 3.8% vì P(bệnh) = 0.2%. Test `test_bayes_not_symmetric` khoá lại.
2. *cov = 0 có suy ra độc lập?* Không. X ~ U(−1,1), Y = X²: cov = E X³ = 0 nhưng Y là hàm của X
   (P(Y > 0.25 | |X| > 0.5) = 1 ≠ P(Y > 0.25) = 0.5). Bảng rời rạc X ∈ {−1,0,1}, Y = X² cũng cho p_ij ≠ p_i·p_j. Ngược lại độc lập ⇒ cov = 0.
3. *Cận Chebyshev chặt đến mức nào?* Với N(0,1): P(|Z| ≥ 2) = 0.046 trong khi cận 1/4 = 0.25 (lỏng ~5 lần), u = 3: 0.0027 vs 0.111 (~40 lần).
   Markov với Exp(1), u = 4: 0.018 vs 0.25. Chernoff (dùng mọi moment) chặt hơn nhiều: P(Z ≥ 3) = 0.00135 vs 0.011.
   Cận chặt chỉ đạt được với phân phối "xấu nhất" (dồn khối lượng tại ±u) – đó là cái giá của việc chỉ dùng EX, VarX.

**Lưu ý số học:** tổ hợp lớn tính trong log-space (C(10000, 5000) tràn float nếu tính trực tiếp); Naive Bayes cộng log thay vì nhân xác suất;
Simpson trên hàm gián đoạn mất chính xác (PROMPT_LOG [Ch4-01]).

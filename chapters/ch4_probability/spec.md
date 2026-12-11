# Spec – Chương 4: Tổ hợp và xác suất  (`mlmath/ch4.py`)

Ràng buộc: pmf/pdf/cdf/sinh mẫu tự cài (được dùng `math.lgamma`, `math.erf`, `numpy.random.Generator.random()` làm nguồn U(0,1));
`scipy.stats` chỉ trong tests. Quy ước: F(x) = P(X ≤ x); phân phối mũ tham số λ (EX = 1/λ); siêu bội H(n, M, N) như slide.

| Hàm | Công thức | Biên | Oracle |
|---|---|---|---|
| `permutations`, `arrangements`, `comb`, `log_comb` | n!, n!/(n−k)!, nhân dần r·(n−i)/(i+1) (số nguyên chính xác); lgamma | k > n, k < 0, n = 0; n = 10⁴ | `math.comb/perm/factorial` |
| `total_probability`, `bayes_posterior`, `simulate_bayes` | (7), (8); Monte Carlo | Σ P(Hᵢ) ≠ 1 → lỗi | tính tay VD2; mô phỏng (sai số ~ 1/√N) |
| `most_likely_successes` | (n+1)p ∉ N → ⌊(n+1)p⌋; ∈ N → hai giá trị | p nhỏ, (n+1)p nguyên | argmax pmf scipy |
| `binom_pmf/cdf`, `hypergeom_pmf`, `poisson_pmf/cdf`, `poisson_mode` | log-space: exp(log C + k log p + (n−k) log(1−p)) | p = 0, 1; n = 1000; λ = 200 | `scipy.stats.binom/hypergeom/poisson` |
| `normal_pdf/cdf`, `uniform_*`, `expon_*`, `laplace_function` | Φ = ½[1 + erf(·/√2)]; Φ₀ = Φ − ½ | ngoài miền xác định | `scipy.stats.norm/uniform/expon` |
| `sample_uniform`, `sample_exponential`, `sample_normal`, `sample_mvn` | biến đổi ngược; −ln(1 − U)/λ; Box–Muller; μ + LZ (Cholesky Ch.2) | U = 0 (dùng 1 − U) | KS test (tỷ lệ bác bỏ ≈ 5% qua 200 lần); μ̂, Λ̂ từ 10⁵ mẫu |
| `mvn_logpdf` | −½[k log 2π + 2Σ log Lᵢᵢ + ‖L⁻¹(x − μ)‖²] | | `scipy.stats.multivariate_normal.logpdf` |
| `DiscreteRV` (mean, var, std, mode, quantiles, median, cdf, cv) | EX, DX = EX² − (EX)², phân vị F(x−0) ≤ α ≤ F(x) | trung vị là cả một đoạn; bảng không hợp lệ | `scipy.stats.rv_discrete`; VD5 |
| `JointDiscrete` (marginals, E_XY, cov, corr, cond_expectation, portfolio_variance, min_variance_share) | cov = E(XY) − EX·EY; s* = (VarY − cov)/(VarX + VarY − 2cov) cắt về [0,1] | P(X = xᵢ) = 0 | VD16 (s* = 48/533); mô phỏng 4·10⁵ mẫu |
| `markov_bound`, `chebyshev_bound`, `chernoff_bound_normal` | EX/u; Var/u²; exp(−(u−μ)²/2σ²) | u ≤ 0 | xác suất thực nghiệm ≤ cận |
| `CategoricalNaiveBayes` | (N_cjv + α)/(N_c + αK_j), log-space | giá trị chưa gặp; α = 0 | `sklearn.naive_bayes.CategoricalNB`; tính tay PlayTennis |

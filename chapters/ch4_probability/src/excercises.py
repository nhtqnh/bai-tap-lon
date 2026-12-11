"""Chương 4 – Đề mẫu + đề tự đặt. Chạy:  python chapters/ch4_probability/src/exercises.py"""

import math

import numpy as np
from scipy import stats

from mlmath import ch4
from mlmath._report import check, plt, save, section, sub

F = __file__
rng = np.random.default_rng(4)

# =========================================================================== ĐỀ MẪU
section("Đề mẫu 1 – Ba phân xưởng (tỷ lệ 4:5:4, tỷ lệ loại 1: 0.6; 0.7; 0.75) – sp không đạt loại 1")
pri = np.array([4, 5, 4]) / 13
lik = 1 - np.array([0.6, 0.7, 0.75])
pA = ch4.total_probability(pri, lik)
post = ch4.bayes_posterior(pri, lik)
print(f"P(không đạt loại 1) = Σ P(H_i)P(A|H_i) = {pA:.6f} (= 4.1/13)")
print("P(H_i | A) =", post.round(6), "→ khả năng cao nhất: phân xưởng", int(np.argmax(post)) + 1)
for N in (1_000, 10_000, 100_000, 1_000_000):
    f, pmc = ch4.simulate_bayes(pri, lik, n=N, seed=N)
    print(f"   Monte Carlo N = {N:>9,}: P(A) ≈ {f:.5f} (sai số {abs(f - pA):.1e}, 1/√N = {1 / math.sqrt(N):.1e}); P(H|A) ≈ {pmc.round(4)}")
check("posterior giải tích khớp mô phỏng N = 10⁶", np.allclose(pmc, post, atol=3e-3))

section("Đề mẫu 2 – Trắc nghiệm 10 câu, 5 phương án, đúng +10, sai −2")
k = ch4.most_likely_successes(10, 0.2)
pm = ch4.binom_pmf(np.arange(11), 10, 0.2)
print("P(X = k), k = 0..10:", pm.round(4))
print(f"(n+1)p = 2.2 ∉ N → số câu đúng có khả năng nhất k* = {k}, điểm = 10·2 − 2·8 = {10 * k[0] - 2 * (10 - k[0])}")
check("khớp argmax của pmf (scipy)", k == [int(np.argmax(stats.binom.pmf(range(11), 10, 0.2)))])

section("Đề mẫu 3 – Lãi đầu tư 300 triệu vào dự án A (bảng phân phối)")
X = ch4.DiscreteRV([-15, -10, 0, 10, 20, 30], [0.05, 0.05, 0.1, 0.25, 0.45, 0.1])
print(f"EX = {X.mean()}, DX = {X.var():.4f}, σ = {X.std():.4f}, ModX = {X.mode()}, MedX = {X.median()}, V(X) = {X.cv():.1f}%")
print(f"P(X ≥ 20) = {1 - X.cdf(19.999):.2f};  P(lỗ) = P(X < 0) = {X.cdf(-1e-9):.2f}")
Y = ch4.DiscreteRV([5, 10, 15, 20], [0.1, 0.3, 0.4, 0.2])
Y = ch4.DiscreteRV(Y.values + (X.mean() - Y.mean()), Y.probs)  # dự án B: cùng EX, khác phương sai
print(f"Dự án B (tự đặt cùng kỳ vọng): EY = {Y.mean():.2f}, DY = {Y.var():.2f} < DX → B ít rủi ro hơn, nên chọn B nếu ngại rủi ro")
ref = stats.rv_discrete(values=(X.values, X.probs))
check("EX, DX khớp scipy.stats.rv_discrete", np.isclose(X.mean(), ref.mean()) and np.isclose(X.var(), ref.var()))

section("Đề mẫu 4 – Cổ phiếu (X) và trái phiếu (Y): bảng phân phối đồng thời")
J = ch4.JointDiscrete([-10, 0, 10, 20], [6, 8, 10], [[0, 0, 0.1], [0, 0.1, 0.1], [0.1, 0.3, 0], [0.1, 0.2, 0]])
mx, my = J.marginal_x(), J.marginal_y()
print(f"a) EX = {mx.mean()}%, se(X) = {mx.std():.4f}%   b) EY = {my.mean()}%, se(Y) = {my.std():.4f}%  (slide ghi 24.3311 – SAI: √1.6 = 1.2649)")
print(f"   E(XY) = {J.E_XY():.2f}, cov = {J.cov():.2f}, ρ = {J.corr():.4f}")
print("c) E[sX + (1−s)Y] = s + 8 tăng theo s → kỳ vọng lớn nhất khi s = 1 (100% cổ phiếu), 9%")
s_star = J.min_variance_share()
print(f"d) Var(sX + (1−s)Y) = 106.6s² − 19.2s + 1.6 → nhỏ nhất tại s* = {s_star:.6f} (= 48/533 = {48 / 533:.6f}), Var = {J.portfolio_variance(s_star):.6f}")
print("   E(Y | X = x):", J.cond_expectation_y_given_x())
idx = rng.choice(12, 300_000, p=J.P.ravel())
xs, ys = J.x[idx // 3], J.y[idx % 3]
check("cov khớp mô phỏng 300 000 mẫu", abs(np.cov(xs, ys, ddof=0)[0, 1] - J.cov()) < 0.1)
s = np.linspace(0, 1, 201)
fig, ax = plt.subplots(figsize=(5.5, 3.6))
ax.plot(s, [J.portfolio_variance(t) for t in s])
ax.axvline(s_star, ls="--", c="k")
ax.set_xlabel("s = tỷ lệ vốn vào cổ phiếu")
ax.set_ylabel("Var lãi suất")
ax.set_title("Rủi ro danh mục nhỏ nhất tại s* = 48/533")
save(fig, F, "ch4_portfolio_variance.png")

section("Đề mẫu 5 (bổ sung) – Nhu cầu Y có mật độ f(y) = k·y(30 − y) trên [0, 30]")
yy = np.linspace(0, 30, 30_001)
simpson = lambda v: (yy[1] - yy[0]) / 3 * (v[0] + v[-1] + 4 * v[1:-1:2].sum() + 2 * v[2:-1:2].sum())  # noqa: E731
kk = 1 / simpson(yy * (30 - yy))
fy = kk * yy * (30 - yy)
EY = simpson(yy * fy)
VY = simpson(yy**2 * fy) - EY**2
# Sai lầm đã gặp: Simpson trên hàm có bước nhảy np.where(y ≥ 25, f, 0) sai ~1e-4 vì cặp khoảng
# Simpson vắt qua điểm gián đoạn. Cách đúng: lấy tích phân trực tiếp trên [25, 30].
y25 = np.linspace(25, 30, 5001)
P25 = (y25[1] - y25[0]) / 3 * np.sum(np.array([1] + [4, 2] * 2499 + [4, 1]) * kk * y25 * (30 - y25))
P25_closed = (1 / 4500) * (15 * (30**2 - 25**2) - (30**3 - 25**3) / 3)  # ∫_25^30 k y(30 − y) dy
print(f"k = {kk:.8f} (= 1/4500), EY = {EY:.4f}, DY = {VY:.4f} (= 45), ModY = 15, P(Y ≥ 25) = {P25:.6f} (đóng: {P25_closed:.6f} = 2/27)")
check("k = 1/4500, EY = 15, DY = 45, P(Y ≥ 25) = 2/27", np.isclose(kk, 1 / 4500) and np.isclose(EY, 15) and np.isclose(VY, 45) and np.isclose(P25, 2 / 27))

# =========================================================================== CÀI ĐẶT BẮT BUỘC: PHÂN PHỐI
section("Phân phối tự cài vs scipy.stats; bộ sinh mẫu biến đổi ngược")
grid = np.arange(0, 21)
print("   max |pmf nhị thức B(20, 0.3) − scipy| =", np.max(np.abs(ch4.binom_pmf(grid, 20, 0.3) - stats.binom.pmf(grid, 20, 0.3))))
print("   max |pmf Poisson(4) − scipy|          =", np.max(np.abs(ch4.poisson_pmf(grid, 4) - stats.poisson.pmf(grid, 4))))
print("   max |pmf siêu bội H(4, 7, 10) − scipy| =", np.max(np.abs(ch4.hypergeom_pmf(range(5), 10, 7, 4) - stats.hypergeom.pmf(range(5), 10, 7, 4))))
fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
for ax, (name, smp, pdf, xs_) in zip(axes, [
    ("Đều U(−1, 3)", ch4.sample_uniform(-1, 3, 50_000, rng), lambda t: ch4.uniform_pdf(t, -1, 3), np.linspace(-1.5, 3.5, 300)),
    ("Mũ λ = 0.5", ch4.sample_exponential(0.5, 50_000, rng), lambda t: ch4.expon_pdf(t, 0.5), np.linspace(0, 12, 300)),
    ("Chuẩn N(1, 2²) Box–Muller", ch4.sample_normal(1, 2, 50_000, rng), lambda t: ch4.normal_pdf(t, 1, 2), np.linspace(-7, 9, 300)),
]):
    ax.hist(smp, bins=60, density=True, alpha=0.5)
    ax.plot(xs_, pdf(xs_), "r")
    ax.set_title(name, fontsize=9)
save(fig, F, "ch4_samplers_hist.png")
print("   Kiểm định KS: MỘT p-value < 0.05 chưa chứng minh có lỗi (dưới H0, p-value ~ U(0,1)).")
print("   → lặp 200 lần, n = 2000 mỗi lần: nếu bộ sinh đúng, tỷ lệ bác bỏ ở mức 5% phải ≈ 5%.")
for name, gen, cdf in (("Đều U(−1, 3)", lambda r: ch4.sample_uniform(-1, 3, 2000, r), stats.uniform(-1, 4).cdf),
                       ("Mũ λ = 0.5", lambda r: ch4.sample_exponential(0.5, 2000, r), stats.expon(scale=2).cdf),
                       ("Chuẩn Box–Muller", lambda r: ch4.sample_normal(1, 2, 2000, r), stats.norm(1, 2).cdf)):
    pvals = np.array([stats.kstest(gen(np.random.default_rng(1000 + i)), cdf).pvalue for i in range(200)])
    print(f"   {name:18s}: tỷ lệ p < 0.05 = {np.mean(pvals < 0.05):.3f}")
    check(f"{name}: tỷ lệ bác bỏ trong [0.01, 0.10]", 0.01 <= np.mean(pvals < 0.05) <= 0.10)

section("Bất đẳng thức Markov, Chebyshev, Chernoff vs xác suất thực nghiệm")
Z = ch4.sample_normal(0, 1, 400_000, rng)
E = ch4.sample_exponential(1.0, 400_000, rng)
print("   u   | P(E ≥ u) thực  | Markov EX/u | P(|Z| ≥ u) thực | Chebyshev 1/u² | P(Z ≥ u) | Chernoff")
for u in (1.0, 1.5, 2.0, 3.0, 4.0):
    print(f"   {u:3.1f} | {np.mean(E >= u):14.5f} | {ch4.markov_bound(1, u):11.4f} | {np.mean(np.abs(Z) >= u):15.5f} |"
          f" {ch4.chebyshev_bound(1, u):14.4f} | {np.mean(Z >= u):8.5f} | {ch4.chernoff_bound_normal(0, 1, u):.5f}")
print("   VD14 (σ = 8, EX = 100): P(80 < X < 120) ≥ 1 − 64/400 =", 1 - ch4.chebyshev_bound(64, 20))

section("Luật số lớn và xấp xỉ chuẩn của trung bình mẫu")
xs_e = ch4.sample_exponential(0.5, 20_000, rng)  # EX = 2
run = np.cumsum(xs_e) / np.arange(1, xs_e.size + 1)
fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
axes[0].semilogx(run)
axes[0].axhline(2, c="r", ls="--")
axes[0].set_title("Trung bình chạy của X ~ Exp(λ = 0.5) → EX = 2")
for n_, col in ((2, "C0"), (30, "C1")):
    means = ch4.sample_exponential(0.5, (20_000, n_), rng).mean(axis=1)
    axes[1].hist(means, bins=80, density=True, alpha=0.45, color=col, label=f"n = {n_}")
    t = np.linspace(0, 6, 400)
    axes[1].plot(t, ch4.normal_pdf(t, 2, 2 / math.sqrt(n_)), color=col)
    print(f"   n = {n_:>2}: E X̄ = {means.mean():.4f} (2), Var X̄ = {means.var():.4f} (σ²/n = {4 / n_:.4f}), độ lệch (skew) = {stats.skew(means):.3f}")
axes[1].set_title("X̄_n ≈ N(μ, σ²/n): n = 30 gần chuẩn hơn n = 2")
axes[1].legend()
save(fig, F, "ch4_lln_clt.png")

section("Vector ngẫu nhiên chuẩn N(μ, Λ) sinh bằng Cholesky (Chương 2) và ước lượng lại")
mu = np.array([1.0, -2.0, 0.5])
Lam = np.array([[2.0, 0.6, 0.2], [0.6, 1.0, -0.3], [0.2, -0.3, 0.5]])
Xs = ch4.sample_mvn(mu, Lam, 200_000, rng)
print("   μ̂ =", Xs.mean(0).round(4), "\n   Λ̂ =\n", np.cov(Xs.T).round(4))
check("ước lượng lại gần tham số thật", np.allclose(Xs.mean(0), mu, atol=0.02) and np.allclose(np.cov(Xs.T), Lam, atol=0.02))

# =========================================================================== TỰ ĐẶT ĐỀ
section("Tự đặt đề 1 (cơ bản) – Xét nghiệm bệnh hiếm: nhầm P(A|B) với P(B|A)")
prev, sens, spec = 0.002, 0.99, 0.95
post = ch4.bayes_posterior([prev, 1 - prev], [sens, 1 - spec])
print(f"Tỷ lệ mắc 0.2%, độ nhạy 99%, độ đặc hiệu 95% → P(bệnh | dương tính) = {post[0]:.4f} (≈ 3.8%, KHÔNG phải 99%)")
errs, Ns = [], np.logspace(3, 6.5, 8).astype(int)
for N in Ns:
    sick = rng.random(N) < prev
    pos = np.where(sick, rng.random(N) < sens, rng.random(N) < 1 - spec)
    errs.append(abs(sick[pos].mean() - post[0]))
print("   sai số Monte Carlo theo N:", [f"{e:.1e}" for e in errs])
fig, ax = plt.subplots(figsize=(5.5, 3.6))
ax.loglog(Ns, errs, "o-", label="|ước lượng MC − Bayes|")
ax.loglog(Ns, 0.5 / np.sqrt(Ns * prev * sens + Ns * (1 - prev) * (1 - spec)) ** 1 * 0.2, "k--", label="∝ 1/√(số ca dương tính)")
ax.set_xlabel("N")
ax.legend(fontsize=8)
save(fig, F, "ch4_bayes_mc_error.png")

section("Tự đặt đề 2 (ứng dụng ML) – Naive Bayes categorical có làm trơn Laplace")
cols = ["Outlook", "Temp", "Humidity", "Wind"]
raw = """Sunny Hot High Weak No|Sunny Hot High Strong No|Overcast Hot High Weak Yes|Rain Mild High Weak Yes|
Rain Cool Normal Weak Yes|Rain Cool Normal Strong No|Overcast Cool Normal Strong Yes|Sunny Mild High Weak No|
Sunny Cool Normal Weak Yes|Rain Mild Normal Weak Yes|Sunny Mild Normal Strong Yes|Overcast Mild High Strong Yes|
Overcast Hot Normal Weak Yes|Rain Mild High Strong No"""
rows = [r.split() for r in raw.replace("\n", "").split("|")]
vocab = [sorted({r[j] for r in rows}) for j in range(5)]
Xc = np.array([[vocab[j].index(r[j]) for j in range(4)] for r in rows])
yc = np.array([vocab[4].index(r[4]) for r in rows])
q = ["Sunny", "Cool", "High", "Strong"]
xq = np.array([[vocab[j].index(q[j]) for j in range(4)]])
for alpha in (0.0, 1.0):
    with np.errstate(divide="ignore"):
        nb = ch4.CategoricalNaiveBayes(alpha=alpha).fit(Xc, yc, [len(v) for v in vocab[:4]])
        pr = nb.predict_proba(xq)[0]
    print(f"   α = {alpha}: P(Play | Sunny, Cool, High, Strong) = {dict(zip(vocab[4], map(float, pr.round(4))))} → dự đoán {vocab[4][int(np.argmax(pr))]}")
hand_no, hand_yes = 5 / 14 * 3 / 5 * 1 / 5 * 4 / 5 * 3 / 5, 9 / 14 * 2 / 9 * 3 / 9 * 3 / 9 * 3 / 9
print(f"   Tính tay (α = 0): P(No)·Π = {hand_no:.5f}, P(Yes)·Π = {hand_yes:.5f} → P(No|x) = {hand_no / (hand_no + hand_yes):.4f}")
nb0 = ch4.CategoricalNaiveBayes(alpha=0.0)
with np.errstate(divide="ignore"):
    nb0.fit(Xc, yc, [len(v) for v in vocab[:4]])
    check("khớp tính tay", np.isclose(nb0.predict_proba(xq)[0][0], hand_no / (hand_no + hand_yes)))
xq2 = np.array([[vocab[0].index("Overcast"), vocab[1].index("Hot"), vocab[2].index("High"), vocab[3].index("Strong")]])
with np.errstate(divide="ignore"):
    print("   Overcast chưa từng đi với 'No' → α = 0 cho P(No | Overcast, …) =", nb0.predict_proba(xq2)[0][0], "(xác suất 0 tuyệt đối – lý do cần Laplace)")

from sklearn.naive_bayes import CategoricalNB  # noqa: E402

n, K = 3000, [3, 4, 2, 5, 3]
yy_ = rng.integers(0, 3, n)
Xb = np.column_stack([np.where(rng.random(n) < 0.6, (yy_ + j) % k, rng.integers(0, k, n)) for j, k in enumerate(K)])
tr, te = slice(0, 2000), slice(2000, None)
ours = ch4.CategoricalNaiveBayes(1.0).fit(Xb[tr], yy_[tr], K)
sk = CategoricalNB(alpha=1.0, min_categories=K).fit(Xb[tr], yy_[tr])
acc = (ours.predict(Xb[te]) == yy_[te]).mean()
print(f"   Dữ liệu tổng hợp n = 3000, 5 đặc trưng: độ chính xác tập kiểm tra = {acc:.3f}")
check("predict_proba khớp sklearn CategoricalNB", np.allclose(ours.predict_proba(Xb[te]), sk.predict_proba(Xb[te])))

section("Câu hỏi phản biện – hiệp phương sai bằng 0 có suy ra độc lập?")
U = rng.uniform(-1, 1, 200_000)
V = U**2
print(f"   X ~ U(−1, 1), Y = X²: cov(X, Y) mẫu = {np.cov(U, V)[0, 1]:.5f} ≈ 0 (lý thuyết E X³ = 0)")
print(f"   nhưng P(Y > 0.25 | |X| > 0.5) = {np.mean(V[np.abs(U) > 0.5] > 0.25):.2f} ≠ P(Y > 0.25) = {np.mean(V > 0.25):.2f} → KHÔNG độc lập")

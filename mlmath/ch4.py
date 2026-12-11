"""Chương 4 – Tổ hợp và xác suất.

Hàm phân phối tự cài; scipy.stats CHỈ dùng trong tests/bài tập để đối chiếu.
Hàm đặc biệt dùng từ thư viện chuẩn Python: math.lgamma, math.erf, math.exp/log.
Quy ước bài giảng: F(x) = P(X ≤ x) (liên tục phải).
"""
from __future__ import annotations

import math
from typing import Sequence, overload

import numpy as np
from numpy.typing import ArrayLike

from . import ch1, ch2


# ---------------------------------------------------------------------------
# 4.0  Công thức đếm — an toàn số học
# ---------------------------------------------------------------------------
def permutations(n: int) -> int:
    """P_n = n! (số nguyên chính xác, tự nhân dần)."""
    if n < 0:
        raise ValueError("n ≥ 0")
    r = 1
    for k in range(2, n + 1):
        r *= k
    return r


def arrangements(n: int, k: int) -> int:
    """A_n^k = n!/(n−k)! = n(n−1)…(n−k+1), không tính giai thừa lớn."""
    if not 0 <= k <= n:
        return 0
    r = 1
    for i in range(k):
        r *= n - i
    return r


def comb(n: int, k: int) -> int:
    """C_n^k bằng công thức nhân dần r ← r·(n−i)/(i+1) — mỗi bước là số nguyên."""
    if not 0 <= k <= n:
        return 0
    k = min(k, n - k)
    r = 1
    for i in range(k):
        r = r * (n - i) // (i + 1)
    return r


def log_comb(n: float, k: float) -> float:
    """log C_n^k = lgamma(n+1) − lgamma(k+1) − lgamma(n−k+1) — dùng khi n rất lớn."""
    if k < 0 or k > n:
        return -math.inf
    return math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)


# ---------------------------------------------------------------------------
# 4.1  Xác suất đầy đủ, Bayes, Bernoulli
# ---------------------------------------------------------------------------
def total_probability(priors: ArrayLike, likelihoods: ArrayLike) -> float:
    """P(A) = Σ_i P(H_i) P(A|H_i)   (7). {H_i} phải là hệ đầy đủ (Σ P(H_i) = 1)."""
    p, l = np.asarray(priors, float), np.asarray(likelihoods, float)
    if not np.isclose(p.sum(), 1.0):
        raise ValueError("Các P(H_i) phải có tổng bằng 1 (hệ đầy đủ)")
    return float(np.sum(p * l))


def bayes_posterior(priors: ArrayLike, likelihoods: ArrayLike) -> np.ndarray:
    """P(H_k|A) = P(H_k) P(A|H_k) / Σ_i P(H_i) P(A|H_i)   (8)."""
    p, l = np.asarray(priors, float), np.asarray(likelihoods, float)
    return p * l / total_probability(p, l)


def simulate_bayes(priors: ArrayLike, likelihoods: ArrayLike, n: int = 200_000, seed: int = 0) -> tuple[float, np.ndarray]:
    """Monte Carlo: chọn H theo priors, cho A xảy ra với xác suất P(A|H).

    Trả (tần suất A, tần suất H_k trong các lần A xảy ra) để so với (7), (8).
    """
    rng = np.random.default_rng(seed)
    p, l = np.asarray(priors, float), np.asarray(likelihoods, float)
    H = rng.choice(len(p), size=n, p=p)
    A = rng.random(n) < l[H]
    post = np.bincount(H[A], minlength=len(p)) / A.sum()
    return float(A.mean()), post


def bernoulli_prob(n: int, k: int, p: float) -> float:
    """P_n(k, p) = C_n^k p^k (1−p)^{n−k}   (9)."""
    return binom_pmf(int(k), n, p)


def most_likely_successes(n: int, p: float) -> list[int]:
    """Số thành công có khả năng nhất (Mệnh đề mục 4.1.3 b4):
    (n+1)p ∉ N → [(n+1)p];  (n+1)p ∈ N → (n+1)p − 1 và (n+1)p.
    """
    t = (n + 1) * p
    if abs(t - round(t)) < 1e-12:
        t = int(round(t))
        return [t - 1, t] if t >= 1 else [0]
    return [int(math.floor(t))]


# ---------------------------------------------------------------------------
# 4.3  Phân phối: pmf / pdf / cdf tự cài
# ---------------------------------------------------------------------------
@overload
def binom_pmf(k: int, n: int, p: float) -> float: ...
@overload
def binom_pmf(k: np.ndarray | Sequence[int], n: int, p: float) -> np.ndarray: ...
def binom_pmf(k, n: int, p: float):  # noqa: E302
    """C_n^k p^k (1−p)^{n−k} tính trong log-space (không tràn số với n lớn)."""
    k_arr = np.atleast_1d(np.asarray(k))
    out = np.zeros(k_arr.shape, dtype=float)
    for idx, kk in np.ndenumerate(k_arr):
        kk = int(kk)
        if kk < 0 or kk > n:
            continue
        if p == 0.0:
            out[idx] = 1.0 if kk == 0 else 0.0
        elif p == 1.0:
            out[idx] = 1.0 if kk == n else 0.0
        else:
            out[idx] = math.exp(log_comb(n, kk) + kk * math.log(p) + (n - kk) * math.log1p(-p))
    return out if np.ndim(k) else float(out[0])


def binom_cdf(k, n: int, p: float) -> float:
    return float(sum(binom_pmf(i, n, p) for i in range(0, int(math.floor(k)) + 1))) if k >= 0 else 0.0


@overload
def hypergeom_pmf(k: int, N: int, M: int, n: int) -> float: ...
@overload
def hypergeom_pmf(k: np.ndarray | Sequence[int] | range, N: int, M: int, n: int) -> np.ndarray: ...
def hypergeom_pmf(k, N: int, M: int, n: int):  # noqa: E302
    """X ~ H(n, M, N): lấy n từ N phần tử (M phần tử có tính chất A), không hoàn lại.

    P(X = k) = C_M^k C_{N−M}^{n−k} / C_N^n,  max(0, n+M−N) ≤ k ≤ min(n, M).
    """
    k_arr = np.atleast_1d(np.asarray(k))
    out = np.zeros(k_arr.shape, dtype=float)
    lo, hi = max(0, n + M - N), min(n, M)
    for idx, kk in np.ndenumerate(k_arr):
        kk = int(kk)
        if lo <= kk <= hi:
            out[idx] = math.exp(log_comb(M, kk) + log_comb(N - M, n - kk) - log_comb(N, n))
    return out if np.ndim(k) else float(out[0])


@overload
def poisson_pmf(k: int, lam: float) -> float: ...
@overload
def poisson_pmf(k: np.ndarray | Sequence[int], lam: float) -> np.ndarray: ...
def poisson_pmf(k, lam: float):  # noqa: E302
    """P(X = k) = λ^k e^{−λ} / k!  = exp(k log λ − λ − lgamma(k+1))."""
    k_arr = np.atleast_1d(np.asarray(k))
    out = np.zeros(k_arr.shape, dtype=float)
    for idx, kk in np.ndenumerate(k_arr):
        kk = int(kk)
        if kk >= 0:
            out[idx] = math.exp(kk * math.log(lam) - lam - math.lgamma(kk + 1)) if lam > 0 else float(kk == 0)
    return out if np.ndim(k) else float(out[0])


def poisson_cdf(k, lam: float) -> float:
    return float(sum(poisson_pmf(i, lam) for i in range(0, int(math.floor(k)) + 1))) if k >= 0 else 0.0


def poisson_mode(lam: float) -> list[int]:
    """ModX của Poisson: λ ∈ N* → {λ−1, λ}; ngược lại ⌊λ⌋."""
    if lam >= 1 and abs(lam - round(lam)) < 1e-12:
        return [int(round(lam)) - 1, int(round(lam))]
    return [int(math.floor(lam))]


def normal_pdf(x, mu: float = 0.0, sigma: float = 1.0):
    x = np.asarray(x, dtype=float)
    return np.exp(-0.5 * ((x - mu) / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))


def normal_cdf(x, mu: float = 0.0, sigma: float = 1.0):
    """Φ((x−μ)/σ) = ½[1 + erf((x−μ)/(σ√2))]."""
    x = np.asarray(x, dtype=float)
    z = (x - mu) / (sigma * math.sqrt(2.0))
    return 0.5 * (1.0 + np.vectorize(math.erf)(z))


def laplace_function(x):
    """Hàm Laplace Φ0(x) = Φ(x) − 0.5 (như bảng trong giáo trình)."""
    return normal_cdf(x) - 0.5


def uniform_pdf(x, a: float, b: float):
    x = np.asarray(x, dtype=float)
    return np.where((x >= a) & (x <= b), 1.0 / (b - a), 0.0)


def uniform_cdf(x, a: float, b: float):
    x = np.asarray(x, dtype=float)
    return np.clip((x - a) / (b - a), 0.0, 1.0)


def expon_pdf(x, lam: float):
    """f(x) = λ e^{−λx} (x > 0). Tham số λ là cường độ, EX = 1/λ."""
    x = np.asarray(x, dtype=float)
    return np.where(x > 0, lam * np.exp(-lam * np.clip(x, 0, None)), 0.0)


def expon_cdf(x, lam: float):
    x = np.asarray(x, dtype=float)
    return np.where(x > 0, 1.0 - np.exp(-lam * np.clip(x, 0, None)), 0.0)


# ---------------------------------------------------------------------------
# Sinh mẫu
# ---------------------------------------------------------------------------
def sample_uniform(a: float, b: float, size, rng: np.random.Generator) -> np.ndarray:
    """Biến đổi ngược: U ~ U(0,1) → X = a + (b − a) U."""
    return a + (b - a) * rng.random(size)


def sample_exponential(lam: float, size, rng: np.random.Generator) -> np.ndarray:
    """Biến đổi ngược: F(x) = 1 − e^{−λx} ⇒ X = −ln(1 − U)/λ (dùng 1−U để tránh log 0)."""
    return -np.log1p(-rng.random(size)) / lam


def sample_normal(mu: float, sigma: float, size, rng: np.random.Generator) -> np.ndarray:
    """Box–Muller: Z = sqrt(−2 ln U1) cos(2π U2) ~ N(0,1)."""
    n = int(np.prod(size))
    u1 = 1.0 - rng.random(n)  # (0, 1]
    u2 = rng.random(n)
    z = np.sqrt(-2.0 * np.log(u1)) * np.cos(2 * math.pi * u2)
    return (mu + sigma * z).reshape(size)


def sample_mvn(mu, Sigma, n: int, rng: np.random.Generator) -> np.ndarray:
    """X = μ + L Z với Σ = L L^T (Cholesky Chương 2), Z ~ N(0, I). Trả (n, k)."""
    mu = np.asarray(mu, dtype=float)
    L = np.real(ch2.cholesky(np.asarray(Sigma, dtype=float)))
    Z = sample_normal(0.0, 1.0, (n, mu.size), rng)
    return mu + Z @ L.T


def mvn_logpdf(X, mu, Sigma) -> np.ndarray:
    """log N(x | μ, Σ) = −½[k log 2π + log det Σ + (x−μ)^T Σ^{-1} (x−μ)].

    Dùng Cholesky: log det Σ = 2 Σ log L_ii; (x−μ)^T Σ^{-1}(x−μ) = ||L^{-1}(x−μ)||².
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    mu = np.asarray(mu, dtype=float)
    L = np.real(ch2.cholesky(np.asarray(Sigma, dtype=float)))
    k = mu.size
    D = (X - mu).T  # (k, n)
    Y = ch1.solve_lower_triangular(L, D)
    maha = np.sum(Y**2, axis=0)
    logdet = 2 * np.sum(np.log(np.diag(L)))
    return -0.5 * (k * math.log(2 * math.pi) + logdet + maha)


# ---------------------------------------------------------------------------
# 4.2.3  Biến ngẫu nhiên rời rạc từ bảng phân phối
# ---------------------------------------------------------------------------
class DiscreteRV:
    """Biến ngẫu nhiên rời rạc cho bằng bảng phân phối (x_i, p_i)."""

    def __init__(self, values: ArrayLike, probs: ArrayLike):
        self.values: np.ndarray = np.asarray(values, dtype=float)
        self.probs: np.ndarray = np.asarray(probs, dtype=float)
        if self.values.shape != self.probs.shape:
            raise ValueError("values và probs phải cùng độ dài")
        if np.any(self.probs < 0) or not np.isclose(self.probs.sum(), 1.0):
            raise ValueError("Xác suất phải ≥ 0 và có tổng bằng 1")
        order = np.argsort(self.values)
        self.values, self.probs = self.values[order], self.probs[order]

    def mean(self) -> float:
        return float(np.sum(self.values * self.probs))

    def expect(self, g) -> float:
        """E g(X) = Σ g(x_i) p_i  (T/c 5)."""
        return float(np.sum(g(self.values) * self.probs))

    def var(self) -> float:
        """DX = E X² − (EX)²  (4a)."""
        return self.expect(lambda v: v**2) - self.mean() ** 2

    def std(self) -> float:
        return math.sqrt(self.var())

    def cdf(self, x: float) -> float:
        return float(self.probs[self.values <= x].sum())

    def mode(self) -> list[float]:
        m = self.probs.max()
        return [float(v) for v, p in zip(self.values, self.probs) if np.isclose(p, m)]

    def quantiles(self, alpha: float) -> list[float]:
        """Mọi x thỏa F(x − 0) ≤ α ≤ F(x) trong tập giá trị (định nghĩa (5)).

        Có thể có cả một đoạn trung vị khi F(x_i) = α đúng bằng — trả về các
        giá trị đầu mút thuộc tập giá trị.
        """
        out = []
        for v in self.values:
            F_left = float(self.probs[self.values < v].sum())
            F_v = float(self.probs[self.values <= v].sum())
            if F_left - 1e-12 <= alpha <= F_v + 1e-12:
                out.append(float(v))
        return out

    def median(self) -> list[float]:
        return self.quantiles(0.5)

    def cv(self) -> float:
        """Hệ số phân tán V(X) = σ/|EX| · 100% (6)."""
        return self.std() / abs(self.mean()) * 100


# ---------------------------------------------------------------------------
# 4.5.5  Vector ngẫu nhiên rời rạc 2 chiều
# ---------------------------------------------------------------------------
class JointDiscrete:
    """Bảng phân phối đồng thời p_ij = P(X = x_i, Y = y_j)."""

    def __init__(self, x: ArrayLike, y: ArrayLike, P: ArrayLike):
        self.x: np.ndarray = np.asarray(x, float)
        self.y: np.ndarray = np.asarray(y, float)
        self.P: np.ndarray = np.asarray(P, float)
        if self.P.shape != (self.x.size, self.y.size):
            raise ValueError("Kích thước bảng phải là len(x) × len(y)")
        if np.any(self.P < 0) or not np.isclose(self.P.sum(), 1.0):
            raise ValueError("Bảng xác suất không hợp lệ")

    def marginal_x(self) -> DiscreteRV:
        return DiscreteRV(self.x, self.P.sum(axis=1))

    def marginal_y(self) -> DiscreteRV:
        return DiscreteRV(self.y, self.P.sum(axis=0))

    def E_XY(self) -> float:
        return float(np.sum(self.P * np.outer(self.x, self.y)))

    def cov(self) -> float:
        """cov(X,Y) = E(XY) − EX·EY."""
        return self.E_XY() - self.marginal_x().mean() * self.marginal_y().mean()

    def corr(self) -> float:
        return self.cov() / (self.marginal_x().std() * self.marginal_y().std())

    def cond_dist_y_given_x(self, i: int) -> DiscreteRV:
        row = self.P[i]
        if row.sum() == 0:
            raise ValueError("P(X = x_i) = 0: phân phối có điều kiện không xác định")
        return DiscreteRV(self.y, row / row.sum())

    def cond_expectation_y_given_x(self) -> dict[float, float]:
        """Hàm hồi quy g(x_i) = E(Y | X = x_i) = Σ_j p_ij y_j / p_i*."""
        return {float(xi): self.cond_dist_y_given_x(i).mean() for i, xi in enumerate(self.x) if self.P[i].sum() > 0}

    def portfolio_variance(self, s: float) -> float:
        """Var(sX + (1−s)Y) = s² VarX + (1−s)² VarY + 2s(1−s) cov(X,Y)."""
        vx, vy, c = self.marginal_x().var(), self.marginal_y().var(), self.cov()
        return s * s * vx + (1 - s) ** 2 * vy + 2 * s * (1 - s) * c

    def min_variance_share(self) -> float:
        """s* = (VarY − cov)/(VarX + VarY − 2cov), cắt về [0, 1] (đạo hàm = 0)."""
        vx, vy, c = self.marginal_x().var(), self.marginal_y().var(), self.cov()
        denom = vx + vy - 2 * c
        if denom <= 0:
            return 0.0 if vy <= vx else 1.0
        return float(np.clip((vy - c) / denom, 0.0, 1.0))


# ---------------------------------------------------------------------------
# 4.4  Bất đẳng thức
# ---------------------------------------------------------------------------
def markov_bound(mean: float, u: float) -> float:
    """P(X ≥ u) ≤ EX/u, X ≥ 0, u > 0  (1)."""
    return min(1.0, mean / u)


def chebyshev_bound(var: float, u: float) -> float:
    """P(|X − EX| ≥ u) ≤ VarX/u²  (2)."""
    return min(1.0, var / u**2)


def chernoff_bound_normal(mu: float, sigma: float, u: float) -> float:
    """Cận Chernoff (4) cho X ~ N(μ,σ²): inf_s e^{−su} M(s) = exp(−(u−μ)²/(2σ²)), u ≥ μ."""
    return 1.0 if u <= mu else math.exp(-((u - mu) ** 2) / (2 * sigma**2))


# ---------------------------------------------------------------------------
# Ứng dụng ML: Naive Bayes cho dữ liệu categorical (làm trơn Laplace)
# ---------------------------------------------------------------------------
class CategoricalNaiveBayes:
    """P(y | x) ∝ P(y) Π_j P(x_j | y),  P(x_j = v | y = c) = (N_cjv + α)/(N_c + α·K_j).

    α = 1: làm trơn Laplace (tránh xác suất 0 khi một giá trị chưa gặp trong lớp).
    Tính trong log-space để tránh underflow khi có nhiều đặc trưng.
    Đặc trưng phải được mã hoá thành số nguyên 0..K_j−1.
    """

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha
        self.classes_: np.ndarray = np.empty(0)
        self.feature_log_prob_: list[np.ndarray] = []

    def fit(self, X, y, n_categories: Sequence[int] | None = None):
        X = np.asarray(X, dtype=int)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n, d = X.shape
        self.n_categories_ = list(n_categories) if n_categories is not None else [int(X[:, j].max()) + 1 for j in range(d)]
        self.class_log_prior_ = np.log(np.array([(y == c).mean() for c in self.classes_]))
        self.feature_log_prob_ = []
        for j in range(d):
            K = self.n_categories_[j]
            table = np.zeros((len(self.classes_), K))
            for ci, c in enumerate(self.classes_):
                counts = np.bincount(X[y == c, j], minlength=K)
                table[ci] = (counts + self.alpha) / (counts.sum() + self.alpha * K)
            self.feature_log_prob_.append(np.log(table))
        return self

    def joint_log_likelihood(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=int)
        jll = np.tile(self.class_log_prior_, (X.shape[0], 1))
        for j, logp in enumerate(self.feature_log_prob_):
            jll += logp[:, X[:, j]].T
        return jll

    def predict_proba(self, X) -> np.ndarray:
        jll = self.joint_log_likelihood(X)
        jll -= jll.max(axis=1, keepdims=True)  # log-sum-exp ổn định
        P = np.exp(jll)
        return P / P.sum(axis=1, keepdims=True)

    def predict(self, X) -> np.ndarray:
        return self.classes_[np.argmax(self.joint_log_likelihood(X), axis=1)]

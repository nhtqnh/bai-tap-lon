"""Tests Chương 4. Oracle: scipy.stats, math.comb, sklearn CategoricalNB, mô phỏng Monte Carlo,
đáp án tính tay trong slide.
"""
import math
from typing import Any, cast

import numpy as np
import pytest
from scipy import stats

from mlmath import ch4

RNG = np.random.default_rng(4)


# ------------------------------------------------------------------ đếm
@pytest.mark.parametrize("n,k", [(0, 0), (5, 2), (10, 10), (52, 5), (100, 37)])
def test_counting_exact(n, k):
    assert ch4.comb(n, k) == math.comb(n, k)
    assert ch4.arrangements(n, k) == math.perm(n, k)
    assert ch4.permutations(n) == math.factorial(n)


def test_log_comb_large_no_overflow():
    v = ch4.log_comb(10_000, 5_000)
    assert np.isfinite(v) and np.isclose(v, math.log(math.comb(10_000, 5_000)))


# ------------------------------------------------------------------ Bayes
def test_bayes_factory_lecture_vd2():
    priors = np.array([4, 5, 4]) / 13
    lik_defect = 1 - np.array([0.6, 0.7, 0.75])
    post = ch4.bayes_posterior(priors, lik_defect)
    assert np.isclose(ch4.total_probability(priors, lik_defect), 4.1 / 13)
    assert np.allclose(post, np.array([1.6, 1.5, 1.0]) / 4.1)
    assert int(np.argmax(post)) == 0  # phân xưởng 1
    pA, post_mc = ch4.simulate_bayes(priors, lik_defect, n=200_000)
    assert abs(pA - 4.1 / 13) < 4 / math.sqrt(200_000) and np.allclose(post_mc, post, atol=0.01)


def test_bayes_not_symmetric():
    """P(H|A) ≠ P(A|H): xét nghiệm nhạy 99%, bệnh hiếm 1% → P(bệnh|dương tính) chỉ ~ 50%."""
    post = ch4.bayes_posterior([0.01, 0.99], [0.99, 0.01])
    assert np.isclose(post[0], 0.5)


def test_total_probability_requires_partition():
    with pytest.raises(ValueError):
        ch4.total_probability([0.5, 0.4], [0.1, 0.2])


@pytest.mark.parametrize("n,p", [(10, 0.2), (9, 0.5), (24, 0.2), (1, 0.3)])
def test_most_likely_successes_vs_argmax(n, p):
    pmf = stats.binom.pmf(np.arange(n + 1), n, p)
    best = set(np.flatnonzero(np.isclose(pmf, pmf.max())))
    assert set(ch4.most_likely_successes(n, p)) == best


def test_multiple_choice_lecture_vd3():
    k = ch4.most_likely_successes(10, 0.2)
    assert k == [2] and 10 * 2 - 2 * 8 == 4  # điểm có khả năng nhất = 4


# ------------------------------------------------------------------ phân phối
@pytest.mark.parametrize("n,p", [(5, 0.6), (30, 0.1), (1000, 0.37), (7, 0.0), (7, 1.0)])
def test_binomial_vs_scipy(n, p):
    k = np.arange(-1, n + 2)
    assert np.allclose(ch4.binom_pmf(k, n, p), stats.binom.pmf(k, n, p))
    assert np.isclose(ch4.binom_cdf(n // 2, n, p), stats.binom.cdf(n // 2, n, p))


def test_binomial_lecture_vd7():
    assert np.isclose(ch4.binom_pmf(4, 5, 0.6) + ch4.binom_pmf(5, 5, 0.6), 0.33696)


@pytest.mark.parametrize("N,M,n", [(10, 7, 4), (50, 5, 10), (20, 20, 3)])
def test_hypergeom_vs_scipy(N, M, n):
    k = np.arange(0, n + 1)
    assert np.allclose(ch4.hypergeom_pmf(k, N, M, n), stats.hypergeom.pmf(k, N, M, n))


@pytest.mark.parametrize("lam", [0.5, 4.0, 30.0, 200.0])
def test_poisson_vs_scipy(lam):
    k = np.arange(0, int(lam * 3) + 5)
    assert np.allclose(ch4.poisson_pmf(k, lam), stats.poisson.pmf(k, lam))
    assert np.isclose(ch4.poisson_cdf(lam, lam), stats.poisson.cdf(lam, lam))


@pytest.mark.parametrize("lam,mode", [(4.0, [3, 4]), (2.5, [2]), (0.3, [0])])
def test_poisson_mode(lam, mode):
    assert ch4.poisson_mode(lam) == mode


def test_continuous_vs_scipy():
    x = np.linspace(-5, 12, 41)
    assert np.allclose(ch4.normal_pdf(x, 2, 3), stats.norm.pdf(x, 2, 3))
    assert np.allclose(ch4.normal_cdf(x, 2, 3), stats.norm.cdf(x, 2, 3))
    assert np.allclose(ch4.uniform_pdf(x, -1, 4), stats.uniform.pdf(x, -1, 5))
    assert np.allclose(ch4.uniform_cdf(x, -1, 4), stats.uniform.cdf(x, -1, 5))
    assert np.allclose(ch4.expon_pdf(x, 0.5), stats.expon.pdf(x, scale=2))
    assert np.allclose(ch4.expon_cdf(x, 0.5), stats.expon.cdf(x, scale=2))


def test_normal_lecture_vd11():
    """T ~ N(18, 16): P(12 ≤ T ≤ 18), P(T < 8), P(T > 30)."""
    a = ch4.normal_cdf(18, 18, 4) - ch4.normal_cdf(12, 18, 4)
    assert np.isclose(a, stats.norm.cdf(0) - stats.norm.cdf(-1.5))
    assert np.isclose(ch4.normal_cdf(8, 18, 4), stats.norm.cdf(-2.5))
    assert np.isclose(1 - ch4.normal_cdf(30, 18, 4), stats.norm.sf(3))


# ------------------------------------------------------------------ sinh mẫu (KS test)
@pytest.mark.parametrize("sampler,ref", [
    (lambda r: ch4.sample_uniform(-1, 3, 20_000, r), stats.uniform(-1, 4).cdf),
    (lambda r: ch4.sample_exponential(0.25, 20_000, r), stats.expon(scale=4).cdf),
    (lambda r: ch4.sample_normal(1.0, 2.0, 20_000, r), stats.norm(1, 2).cdf),
])
def test_samplers_ks(sampler, ref):
    x = sampler(np.random.default_rng(11))
    assert stats.kstest(x, ref).pvalue > 0.01


def test_mvn_sampling_and_reestimation():
    mu = np.array([1.0, -2.0, 0.5])
    S = np.array([[2.0, 0.6, 0.2], [0.6, 1.0, -0.3], [0.2, -0.3, 0.5]])
    X = ch4.sample_mvn(mu, S, 100_000, np.random.default_rng(5))
    assert np.allclose(X.mean(axis=0), mu, atol=0.03)
    assert np.allclose(np.cov(X.T), S, atol=0.03)


def test_mvn_logpdf_vs_scipy():
    mu = np.array([0.5, -1.0])
    S = np.array([[1.5, 0.4], [0.4, 0.8]])
    X = RNG.normal(size=(20, 2))
    # cast: SciPy tự suy kiểu tham số cov = int từ giá trị mặc định cov=1 (giới hạn của thư viện)
    assert np.allclose(ch4.mvn_logpdf(X, mu, S), stats.multivariate_normal.logpdf(X, mean=mu, cov=cast(Any, S)))


# ------------------------------------------------------------------ biến rời rạc
def test_investment_lecture_vd5():
    X = ch4.DiscreteRV([-15, -10, 0, 10, 20, 30], [0.05, 0.05, 0.1, 0.25, 0.45, 0.1])
    ref = stats.rv_discrete(values=([-15, -10, 0, 10, 20, 30], [0.05, 0.05, 0.1, 0.25, 0.45, 0.1]))
    assert np.isclose(X.mean(), ref.mean()) and np.isclose(X.var(), ref.var())
    assert X.mode() == [20.0] and X.median() == [20.0]
    assert np.isclose(1 - X.cdf(19.999), 0.55)  # P(X ≥ 20)
    assert np.isclose(X.cdf(-0.001), 0.1)  # P(lỗ) = P(X < 0)


def test_median_interval_case():
    X = ch4.DiscreteRV([1, 2, 3, 4], [0.25, 0.25, 0.25, 0.25])
    assert X.median() == [2.0, 3.0]  # F(2) = 0.5 đúng bằng → mọi điểm trong [2, 3] là trung vị


def test_invalid_distribution():
    with pytest.raises(ValueError):
        ch4.DiscreteRV([1, 2], [0.5, 0.6])


# ------------------------------------------------------------------ vector ngẫu nhiên 2 chiều
TABLE = ch4.JointDiscrete([-10, 0, 10, 20], [6, 8, 10],
                          [[0, 0, 0.1], [0, 0.1, 0.1], [0.1, 0.3, 0], [0.1, 0.2, 0]])


def test_stock_bond_lecture_vd16():
    mx, my = TABLE.marginal_x(), TABLE.marginal_y()
    assert np.isclose(mx.mean(), 9) and np.isclose(mx.std(), 9.433981)
    assert np.isclose(my.mean(), 8)
    assert np.isclose(my.std(), np.sqrt(1.6))  # = 1.2649; slide ghi se(Y) = 24.3311 → SAI
    assert np.isclose(TABLE.E_XY(), 64) and np.isclose(TABLE.cov(), -8)
    assert np.isclose(TABLE.min_variance_share(), 48 / 533)  # khớp slide
    s = np.linspace(0, 1, 10_001)
    v = 106.6 * s**2 - 19.2 * s + 1.6  # biểu thức của slide
    assert np.allclose([TABLE.portfolio_variance(t) for t in s[::500]], v[::500])


def test_joint_vs_sampling():
    r = np.random.default_rng(9)
    idx = r.choice(12, size=400_000, p=TABLE.P.ravel())
    xs, ys = TABLE.x[idx // 3], TABLE.y[idx % 3]
    assert np.isclose(np.cov(xs, ys, ddof=0)[0, 1], TABLE.cov(), atol=0.15)
    assert np.isclose(np.corrcoef(xs, ys)[0, 1], TABLE.corr(), atol=0.01)
    ce = TABLE.cond_expectation_y_given_x()
    assert np.isclose(ys[xs == 10].mean(), ce[10.0], atol=0.02)


def test_zero_covariance_not_independent():
    """X đều trên {−1, 0, 1}, Y = X²: cov = 0 nhưng Y phụ thuộc hoàn toàn vào X."""
    J = ch4.JointDiscrete([-1, 0, 1], [0, 1], [[0, 1 / 3], [1 / 3, 0], [0, 1 / 3]])
    assert np.isclose(J.cov(), 0)
    px, py = J.P.sum(1), J.P.sum(0)
    assert not np.allclose(J.P, np.outer(px, py))


# ------------------------------------------------------------------ bất đẳng thức
def test_markov_chebyshev_hold_empirically():
    x = ch4.sample_exponential(1.0, 200_000, np.random.default_rng(1))
    for u in (1.5, 3, 5):
        assert (x >= u).mean() <= ch4.markov_bound(1.0, u)
        assert (np.abs(x - 1) >= u).mean() <= ch4.chebyshev_bound(1.0, u)


def test_lecture_vd14_chebyshev():
    assert np.isclose(1 - ch4.chebyshev_bound(64, 20), 0.84)  # σ = 8, |X − 100| < 20


# ------------------------------------------------------------------ Naive Bayes
def test_naive_bayes_vs_sklearn():
    from sklearn.naive_bayes import CategoricalNB

    r = np.random.default_rng(0)
    n, K = 400, [3, 4, 2, 5]
    y = r.integers(0, 3, n)
    X = np.column_stack([(r.integers(0, k, n) + y) % k for k in K])
    ours = ch4.CategoricalNaiveBayes(alpha=1.0).fit(X, y, K)
    ref = CategoricalNB(alpha=1.0, min_categories=K).fit(X, y)
    assert np.allclose(ours.predict_proba(X), ref.predict_proba(X))
    assert np.array_equal(ours.predict(X), ref.predict(X))


def test_naive_bayes_laplace_unseen_value():
    X = np.array([[0], [0], [1]])
    y = np.array([0, 0, 1])
    nb = ch4.CategoricalNaiveBayes(alpha=1.0).fit(X, y, [3])
    P = nb.predict_proba(np.array([[2]]))  # giá trị 2 chưa từng xuất hiện
    assert np.all(P > 0) and np.isclose(P.sum(), 1)
    nb0 = ch4.CategoricalNaiveBayes(alpha=0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        nb0.fit(X, y, [3])
        assert np.all(np.isnan(nb0.predict_proba(np.array([[2]]))))  # α = 0 → 0/0

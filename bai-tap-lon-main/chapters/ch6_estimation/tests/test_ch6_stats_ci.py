"""Kiểm thử đơn vị và đối chiếu oracle cho nhóm đặc trưng mẫu & KTC trong `mlmath.ch6`."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

# Đảm bảo import được `mlmath` dù chạy pytest từ thư mục bất kỳ
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlmath import ch6


# ---------------------------------------------------------------------------
# 1. Đặc trưng mẫu thô, dữ liệu phân nhóm & ma trận hiệp phương sai
# ---------------------------------------------------------------------------


def test_sample_mean_and_variance_match_numpy():
    rng = np.random.default_rng(10)
    x = rng.normal(loc=3.5, scale=2.0, size=25)
    x_orig = x.copy()

    assert np.isclose(ch6.sample_mean(x), float(np.mean(x)), atol=1e-12)
    assert np.isclose(ch6.sample_variance(x, unbiased=False), float(np.var(x, ddof=0)), atol=1e-12)
    assert np.isclose(ch6.sample_variance(x, unbiased=True), float(np.var(x, ddof=1)), atol=1e-12)
    assert np.array_equal(x, x_orig)

    # Biên n = 1 với unbiased=False hợp lệ, unbiased=True phải báo ValueError
    assert np.isclose(ch6.sample_mean(np.array([7.0])), 7.0, atol=1e-12)
    assert np.isclose(ch6.sample_variance(np.array([7.0]), unbiased=False), 0.0, atol=1e-12)
    with pytest.raises(ValueError):
        ch6.sample_variance(np.array([7.0]), unbiased=True)
    with pytest.raises(ValueError):
        ch6.sample_mean(np.array([]))
    with pytest.raises(ValueError):
        ch6.sample_mean(np.array([[1.0, 2.0]]))
    with pytest.raises(ValueError):
        ch6.sample_variance(np.array([1.0, np.nan]))


def test_sample_stats_grouped_matches_expanded_oracle():
    midpoints = np.array([10.0, 20.0, 30.0, 40.0])
    freqs = np.array([3, 7, 5, 5])
    expanded = np.repeat(midpoints, freqs)

    res = ch6.sample_stats_grouped(midpoints, freqs)
    assert np.isclose(res["mean"], float(np.mean(expanded)), atol=1e-12)
    assert np.isclose(res["var_biased"], float(np.var(expanded, ddof=0)), atol=1e-12)
    assert np.isclose(res["var_unbiased"], float(np.var(expanded, ddof=1)), atol=1e-12)

    with pytest.raises(ValueError):
        ch6.sample_stats_grouped(np.array([1.0, 2.0]), np.array([1, -1]))
    with pytest.raises(ValueError):
        ch6.sample_stats_grouped(np.array([1.0, 2.0]), np.array([1, 0]))
    with pytest.raises(ValueError):
        ch6.sample_stats_grouped(np.array([1.0, 2.0]), np.array([1, 2, 3]))


def test_sample_mean_and_cov_matrix_matches_numpy():
    rng = np.random.default_rng(21)
    X = rng.normal(size=(30, 4))
    X_orig = X.copy()

    mu_hat, cov_hat = ch6.sample_mean_and_cov_matrix(X)
    assert mu_hat.shape == (4,)
    assert cov_hat.shape == (4, 4)
    assert np.allclose(mu_hat, np.mean(X, axis=0), atol=1e-12)
    assert np.allclose(cov_hat, np.cov(X, rowvar=False, ddof=1), atol=1e-11)
    assert np.array_equal(X, X_orig)

    # Biên k = 1 (shape (n, 1))
    X_1d = X[:, :1]
    mu_1, cov_1 = ch6.sample_mean_and_cov_matrix(X_1d)
    assert mu_1.shape == (1,) and cov_1.shape == (1, 1)
    assert np.isclose(cov_1[0, 0], float(np.var(X_1d[:, 0], ddof=1)), atol=1e-11)

    with pytest.raises(ValueError):
        ch6.sample_mean_and_cov_matrix(np.ones((1, 3)))
    with pytest.raises(ValueError):
        ch6.sample_mean_and_cov_matrix(np.ones((5,)))


def test_simulation_shows_s2_biased_and_sp2_unbiased():
    """Chứng minh mô phỏng: E[S^2] gần (n-1)/n * sigma^2 (chệch âm), E[S'^2] gần sigma^2."""
    rng = np.random.default_rng(77)
    n = 6
    true_sigma2 = 9.0
    n_sim = 8000

    s2_vals = np.empty(n_sim, dtype=np.float64)
    sp2_vals = np.empty(n_sim, dtype=np.float64)
    for i in range(n_sim):
        sample = rng.normal(loc=0.0, scale=3.0, size=n)
        s2_vals[i] = ch6.sample_variance(sample, unbiased=False)
        sp2_vals[i] = ch6.sample_variance(sample, unbiased=True)

    mean_s2 = ch6.sample_mean(s2_vals)
    mean_sp2 = ch6.sample_mean(sp2_vals)
    expected_biased = ((n - 1) / n) * true_sigma2  # 7.5

    assert abs(mean_s2 - expected_biased) < 0.2
    assert abs(mean_sp2 - true_sigma2) < 0.25
    assert mean_s2 < true_sigma2 - 1.0  # S^2 đánh giá thấp hơn sigma^2 rõ rệt


# ---------------------------------------------------------------------------
# 2. Khoảng tin cậy (Normal, Student, Tỷ lệ, Chi-square) & độ phủ >= 10.000
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("confidence", [0.90, 0.95, 0.99])
def test_ci_mean_known_and_unknown_var_match_scipy(confidence: float):
    rng = np.random.default_rng(33)
    x = rng.normal(loc=10.0, scale=2.5, size=20)
    sigma = 2.5

    # Biết sigma -> đối chiếu scipy.stats.norm.interval
    lo_k, hi_k = ch6.ci_mean_known_var(x, sigma=sigma, confidence=confidence, side="two")
    exp_lo_k, exp_hi_k = stats.norm.interval(confidence, loc=np.mean(x), scale=sigma / np.sqrt(len(x)))
    assert np.isclose(lo_k, exp_lo_k, atol=1e-11)
    assert np.isclose(hi_k, exp_hi_k, atol=1e-11)

    # Chưa biết sigma -> đối chiếu scipy.stats.t.interval
    lo_u, hi_u = ch6.ci_mean_unknown_var(x, confidence=confidence, side="two")
    exp_lo_u, exp_hi_u = stats.t.interval(
        confidence, df=len(x) - 1, loc=np.mean(x), scale=stats.sem(x)
    )
    assert np.isclose(lo_u, exp_lo_u, atol=1e-11)
    assert np.isclose(hi_u, exp_hi_u, atol=1e-11)


def test_ci_one_sided_and_errors():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    lo_l, hi_l = ch6.ci_mean_known_var(x, sigma=1.5, confidence=0.95, side="left")
    lo_r, hi_r = ch6.ci_mean_known_var(x, sigma=1.5, confidence=0.95, side="right")
    assert np.isposinf(hi_l) and np.isfinite(lo_l)
    assert np.isneginf(lo_r) and np.isfinite(hi_r)

    lo_ul, hi_ul = ch6.ci_mean_unknown_var(x, confidence=0.95, side="left")
    lo_ur, hi_ur = ch6.ci_mean_unknown_var(x, confidence=0.95, side="right")
    assert np.isposinf(hi_ul) and lo_ul < np.mean(x)
    assert np.isneginf(lo_ur) and hi_ur > np.mean(x)

    with pytest.raises(ValueError):
        ch6.ci_mean_known_var(x, sigma=-1.0)
    with pytest.raises(ValueError):
        ch6.ci_mean_unknown_var(np.array([1.0]))
    with pytest.raises(ValueError):
        ch6.ci_mean_unknown_var(x, confidence=1.0)
    with pytest.raises(ValueError):
        ch6.ci_mean_unknown_var(x, side="invalid")


def test_ci_proportion_hand_calculated_and_bounds():
    # k=50, n=100, 95% -> 0.5 +- 1.959964 * 0.05
    lo, hi = ch6.ci_proportion(50, 100, confidence=0.95, side="two")
    z = stats.norm.ppf(0.975)
    assert np.isclose(lo, 0.5 - z * 0.05, atol=1e-12)
    assert np.isclose(hi, 0.5 + z * 0.05, atol=1e-12)

    # Biên k=0 và k=n (nằm gọn trong [0, 1])
    assert ch6.ci_proportion(0, 50) == (0.0, 0.0)
    assert ch6.ci_proportion(50, 50) == (1.0, 1.0)
    assert ch6.ci_proportion(10, 100, side="left")[1] == 1.0
    assert ch6.ci_proportion(10, 100, side="right")[0] == 0.0

    with pytest.raises(ValueError):
        ch6.ci_proportion(11, 10)
    with pytest.raises(ValueError):
        ch6.ci_proportion(True, 10)


def test_ci_variance_matches_scipy_chi2():
    rng = np.random.default_rng(55)
    x = rng.normal(loc=0.0, scale=2.0, size=15)
    df = len(x) - 1
    s2 = float(np.var(x, ddof=1))

    lo, hi = ch6.ci_variance(x, confidence=0.95, side="two")
    exp_lo = df * s2 / stats.chi2.ppf(0.975, df=df)
    exp_hi = df * s2 / stats.chi2.ppf(0.025, df=df)
    assert np.isclose(lo, exp_lo, atol=1e-11)
    assert np.isclose(hi, exp_hi, atol=1e-11)

    lo_l, hi_l = ch6.ci_variance(x, confidence=0.95, side="left")
    lo_r, hi_r = ch6.ci_variance(x, confidence=0.95, side="right")
    assert np.isposinf(hi_l) and np.isclose(lo_l, df * s2 / stats.chi2.ppf(0.95, df=df), atol=1e-11)
    assert lo_r == 0.0 and np.isclose(hi_r, df * s2 / stats.chi2.ppf(0.05, df=df), atol=1e-11)

    with pytest.raises(ValueError):
        ch6.ci_variance(np.array([3.0, 3.0, 3.0]))  # Phương sai mẫu = 0


def test_simulate_ci_coverage_at_least_10000():
    cov = ch6.simulate_ci_coverage(true_mu=5.0, true_sigma=2.0, n=20, confidence=0.95, n_sim=10000)
    assert abs(cov - 0.95) <= 0.015

    with pytest.raises(ValueError):
        ch6.simulate_ci_coverage(true_mu=5.0, true_sigma=2.0, n=20, confidence=0.95, n_sim=9999)
    with pytest.raises(ValueError):
        ch6.simulate_ci_coverage(true_mu=5.0, true_sigma=0.0, n=20, confidence=0.95, n_sim=10000)

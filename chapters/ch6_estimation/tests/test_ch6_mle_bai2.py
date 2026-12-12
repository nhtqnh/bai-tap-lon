"""Kiểm thử đơn vị cho `mle_categorical` và `mle_normal_multivariate` trong `mlmath.ch6`."""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlmath import ch6


def test_mle_categorical_hand_calculated_and_edges():
    counts = np.array([10, 20, 30, 40])
    counts_orig = counts.copy()
    lam = ch6.mle_categorical(counts)
    assert np.allclose(lam, np.array([0.1, 0.2, 0.3, 0.4]), atol=1e-12)
    assert np.isclose(np.sum(lam), 1.0, atol=1e-12)
    assert np.array_equal(counts, counts_orig)

    # Có lớp xuất hiện 0 lần và K=1
    assert np.allclose(ch6.mle_categorical(np.array([0, 5, 5])), np.array([0.0, 0.5, 0.5]), atol=1e-12)
    assert np.allclose(ch6.mle_categorical(np.array([7])), np.array([1.0]), atol=1e-12)

    with pytest.raises(ValueError):
        ch6.mle_categorical(np.array([0, 0, 0]))
    with pytest.raises(ValueError):
        ch6.mle_categorical(np.array([1, -2, 3]))
    with pytest.raises(ValueError):
        ch6.mle_categorical(np.array([]))


def test_mle_normal_multivariate_matches_numpy_ddof0():
    rng = np.random.default_rng(123)
    X = rng.normal(loc=2.0, scale=1.5, size=(40, 3))
    X_orig = X.copy()

    mu_hat, cov_hat = ch6.mle_normal_multivariate(X)
    assert mu_hat.shape == (3,)
    assert cov_hat.shape == (3, 3)
    assert np.allclose(mu_hat, np.mean(X, axis=0), atol=1e-12)
    assert np.allclose(cov_hat, np.cov(X, rowvar=False, ddof=0), atol=1e-11)
    assert np.array_equal(X, X_orig)

    # Biên n = 1 -> Lambda_hat = 0; k = 1 -> shape (1,) và (1, 1)
    mu_1, cov_1 = ch6.mle_normal_multivariate(np.array([[3.0, -1.0]]))
    assert np.allclose(mu_1, np.array([3.0, -1.0]), atol=1e-12)
    assert np.allclose(cov_1, np.zeros((2, 2)), atol=1e-12)

    mu_k1, cov_k1 = ch6.mle_normal_multivariate(X[:, :1])
    assert mu_k1.shape == (1,) and cov_k1.shape == (1, 1)
    assert np.isclose(cov_k1[0, 0], float(np.var(X[:, 0], ddof=0)), atol=1e-11)

    with pytest.raises(ValueError):
        ch6.mle_normal_multivariate(np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        ch6.mle_normal_multivariate(np.empty((0, 2)))

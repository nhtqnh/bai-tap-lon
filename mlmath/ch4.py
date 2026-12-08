"""Chương 4: Tổ hợp và Xác suất."""

import numpy as np


def permutation_safe(n: int) -> int:
    """Tính hoán vị P_n = n! an toàn."""
    raise NotImplementedError


def variation_safe(n: int, k: int) -> int:
    """Tính chỉnh hợp A_n^k an toàn."""
    raise NotImplementedError


def combination_safe(n: int, k: int) -> int:
    """Tính tổ hợp C_n^k an toàn về số học (dùng công thức truy hồi hoặc log-gamma)."""
    raise NotImplementedError


def total_probability(priors: np.ndarray, likelihoods: np.ndarray) -> float:
    """Công thức xác suất đầy đủ P(A) = sum_j P(A_j) P(A | A_j)."""
    raise NotImplementedError


def bayes_rule(priors: np.ndarray, likelihoods: np.ndarray) -> np.ndarray:
    """Công thức Bayes trả về xác suất hậu nghiệm P(A_k | A) cho mọi k."""
    raise NotImplementedError


def binomial_pmf(k: int, n: int, p: float) -> float:
    """PMF của phân phối nhị thức B(n, p)."""
    raise NotImplementedError


def poisson_pmf(k: int, lam: float) -> float:
    """PMF của phân phối Poisson P(lam)."""
    raise NotImplementedError


def normal_pdf(x: np.ndarray | float, mu: float = 0.0, sigma: float = 1.0) -> np.ndarray | float:
    """PDF của phân phối chuẩn N(mu, sigma^2)."""
    raise NotImplementedError


def uniform_sample(a: float, b: float, size: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """Sinh mẫu phân phối đều U[a, b] bằng biến đổi ngược."""
    raise NotImplementedError


def exponential_sample(lam: float, size: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """Sinh mẫu phân phối mũ Exp(lam) bằng biến đổi ngược."""
    raise NotImplementedError


def discrete_stats(values: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    """Từ bảng phân phối rời rạc tính EX, DX, ModX, MedX."""
    raise NotImplementedError


def markov_bound(ex: float, u: float) -> float:
    """Cận trên Markov P(X >= u) <= EX / u (với X >= 0, u > 0)."""
    raise NotImplementedError


def chebyshev_bound(dx: float, u: float) -> float:
    """Cận trên Chebyshev P(|X - EX| >= u) <= DX / u^2 (với u > 0)."""
    raise NotImplementedError


def joint_2d_analysis(
    x_vals: np.ndarray, y_vals: np.ndarray, joint_probs: np.ndarray
) -> dict[str, object]:
    """Tính phân phối biên, EX, EY, DX, DY, cov(X,Y), corr(X,Y) và E(Y|X=x) từ bảng đồng thời 2D."""
    raise NotImplementedError


def min_risk_portfolio_weight(dx: float, dy: float, cov_xy: float) -> float:
    """Tìm tỷ trọng s in [0, 1] tối thiểu hóa Var(sX + (1-s)Y)."""
    raise NotImplementedError


def multivariate_normal_sample(
    mu: np.ndarray, cov: np.ndarray, size: int, rng: np.random.Generator | None = None
) -> np.ndarray:
    """Sinh mẫu chuẩn nhiều chiều N(mu, cov) dùng khai triển Cholesky từ mlmath.ch2."""
    raise NotImplementedError

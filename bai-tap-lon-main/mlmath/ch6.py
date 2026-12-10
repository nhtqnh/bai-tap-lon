"""Chương 6: Các đặc trưng mẫu và các phương pháp ước lượng."""

import numpy as np


def sample_mean(x: np.ndarray) -> float:
    """Tính trung bình mẫu X_bar."""
    raise NotImplementedError


def sample_variance(x: np.ndarray, unbiased: bool = True) -> float:
    """Tính phương sai mẫu: unbiased=False -> S^2 (chia n); unbiased=True -> S'^2 (chia n-1)."""
    raise NotImplementedError


def sample_stats_grouped(midpoints: np.ndarray, frequencies: np.ndarray) -> dict[str, float]:
    """Tính trung bình mẫu, S^2 và S'^2 từ bảng tần số / bảng khoảng."""
    raise NotImplementedError


def sample_mean_and_cov_matrix(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tính vector trung bình mẫu và ma trận hiệp phương sai mẫu cho ma trận dữ liệu X (n x k)."""
    raise NotImplementedError


def ci_mean_known_var(x: np.ndarray, sigma: float, confidence: float = 0.95, side: str = "two") -> tuple[float, float]:
    """Khoảng tin cậy cho trung bình khi đã biết phương sai tổng thể sigma^2."""
    raise NotImplementedError


def ci_mean_unknown_var(x: np.ndarray, confidence: float = 0.95, side: str = "two") -> tuple[float, float]:
    """Khoảng tin cậy cho trung bình khi chưa biết sigma^2 (dùng phân vị Student)."""
    raise NotImplementedError


def ci_proportion(k: int, n: int, confidence: float = 0.95, side: str = "two") -> tuple[float, float]:
    """Khoảng tin cậy cho tỷ lệ tổng thể."""
    raise NotImplementedError


def ci_variance(x: np.ndarray, confidence: float = 0.95, side: str = "two") -> tuple[float, float]:
    """Khoảng tin cậy cho phương sai tổng thể dùng phân phối Chi-bình phương."""
    raise NotImplementedError


def simulate_ci_coverage(
    true_mu: float, true_sigma: float, n: int, confidence: float = 0.95, n_sim: int = 10000
) -> float:
    """Mô phỏng độ phủ thực nghiệm của KTC qua ít nhất 10.000 mẫu lặp."""
    raise NotImplementedError


def ols_simple(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Hồi quy tuyến tính đơn giản f(x) = a + bx bằng công thức đóng."""
    raise NotImplementedError


def ols_general(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """OLS tổng quát bằng phương trình chuẩn w = (X^T X)^-1 X^T y (dùng inverse_gj ở Ch1)."""
    raise NotImplementedError


def mle_normal_1d(x: np.ndarray) -> tuple[float, float]:
    """Ước lượng MLE cho phân phối chuẩn 1D: (mu_hat, sigma2_hat = S^2)."""
    raise NotImplementedError


def mle_normal_multivariate(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ước lượng MLE cho phân phối chuẩn nhiều chiều: (mu_hat, Lambda_hat)."""
    raise NotImplementedError


def mle_categorical(counts: np.ndarray) -> np.ndarray:
    """Ước lượng MLE cho phân phối categorical: lambda_i = X_i / n."""
    raise NotImplementedError


def mle_poisson(x: np.ndarray) -> float:
    """Ước lượng MLE cho phân phối Poisson: lambda_hat = X_bar."""
    raise NotImplementedError


def map_beta_bernoulli(m: int, n: int, alpha: float, beta: float) -> float:
    """Ước lượng MAP cho mô hình Beta-Bernoulli: (m + alpha - 1) / (n + alpha + beta - 2)."""
    raise NotImplementedError

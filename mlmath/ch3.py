"""Chương 3: Giải tích ma trận."""

from typing import Callable
import numpy as np


def numerical_gradient_forward(
    f: Callable[[np.ndarray], float], x: np.ndarray, delta: float = 1e-5
) -> np.ndarray:
    """Tính gradient xấp xỉ bằng sai phân tiến: (f(x + delta*e_i) - f(x)) / delta, sai số o(delta)."""
    raise NotImplementedError


def numerical_gradient_central(
    f: Callable[[np.ndarray], float], x: np.ndarray, delta: float = 1e-5
) -> np.ndarray:
    """Tính gradient xấp xỉ bằng sai phân trung tâm: (f(x+delta*e_i)-f(x-delta*e_i))/(2*delta), o(delta^2)."""
    raise NotImplementedError


def numerical_jacobian(
    f: Callable[[np.ndarray], np.ndarray], x: np.ndarray, delta: float = 1e-5
) -> np.ndarray:
    """Tính ma trận Jacobian bằng sai phân trung tâm cho hàm vector f: R^n -> R^m."""
    raise NotImplementedError


def numerical_hessian(
    f: Callable[[np.ndarray], float], x: np.ndarray, delta: float = 1e-4
) -> np.ndarray:
    """Tính ma trận Hessian bằng sai phân trung tâm cho hàm f: R^n -> R.

    Công thức:
        - Đường chéo (i == j):
          H_{ii} = (f(x + delta*e_i) - 2*f(x) + f(x - delta*e_i)) / delta^2
        - Ngoài đường chéo (i != j):
          H_{ij} = (f(x+d*e_i+d*e_j) - f(x+d*e_i-d*e_j) - f(x-d*e_i+d*e_j) + f(x-d*e_i-d*e_j)) / (4*delta^2)

    Tham số:
        f: Hàm vô hướng nhận vector 1D shape (n,) và trả về float.
        x: Điểm cần tính Hessian, mảng 1D shape (n,).
        delta: Bước sai phân (> 0).

    Giá trị trả về:
        Ma trận Hessian đối xứng kích thước (n, n) kiểu float64.

    Trường hợp biên:
        Ném ValueError nếu x không phải mảng 1D, rỗng, chứa NaN/inf hoặc delta <= 0.

    Độ phức tạp:
        Thời gian O(n^2) lần gọi f, không gian O(n^2).
    """
    raw = np.asarray(x)
    if raw.ndim != 1 or raw.shape[0] == 0:
        raise ValueError(f"Tham số `x` phải là vector 1D khác rỗng, nhận được shape={raw.shape}.")
    x_arr = np.array(raw, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(x_arr)):
        raise ValueError("Vector `x` chứa NaN hoặc inf.")
    if isinstance(delta, bool) or not isinstance(delta, (int, float, np.floating)):
        raise ValueError(f"Tham số `delta` phải là số thực dương, nhận được {delta!r}.")
    d = float(delta)
    if not np.isfinite(d) or d <= 0.0:
        raise ValueError(f"Tham số `delta` phải > 0 và hữu hạn, nhận được {delta}.")

    n = x_arr.shape[0]
    H = np.zeros((n, n), dtype=np.float64)
    fx = float(f(x_arr))

    for i in range(n):
        x_plus = x_arr.copy()
        x_minus = x_arr.copy()
        x_plus[i] += d
        x_minus[i] -= d
        H[i, i] = (float(f(x_plus)) - 2.0 * fx + float(f(x_minus))) / (d * d)

    denom = 4.0 * d * d
    for i in range(n):
        for j in range(i + 1, n):
            x_pp = x_arr.copy()
            x_pm = x_arr.copy()
            x_mp = x_arr.copy()
            x_mm = x_arr.copy()
            x_pp[i] += d
            x_pp[j] += d
            x_pm[i] += d
            x_pm[j] -= d
            x_mp[i] -= d
            x_mp[j] += d
            x_mm[i] -= d
            x_mm[j] -= d
            val = (float(f(x_pp)) - float(f(x_pm)) - float(f(x_mp)) + float(f(x_mm))) / denom
            H[i, j] = val
            H[j, i] = val

    return H


def grad_linear(a: np.ndarray) -> np.ndarray:
    """Đạo hàm của f(x) = a^T x theo x -> a."""
    raise NotImplementedError


def grad_quadratic(A: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Đạo hàm của f(x) = x^T A x theo x -> (A + A^T)x."""
    raise NotImplementedError


def grad_least_squares(A: np.ndarray, x: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Đạo hàm của f(x) = ||Ax - b||_2^2 theo x -> 2 A^T (Ax - b)."""
    raise NotImplementedError


def grad_trace_ax(A: np.ndarray) -> np.ndarray:
    """Đạo hàm của f(X) = trace(A X) theo X -> A^T."""
    raise NotImplementedError


def grad_trace_xtax(A: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Đạo hàm của f(X) = trace(X^T A X) theo X -> (A + A^T)X."""
    raise NotImplementedError


def grad_bilinear(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Đạo hàm của f(X) = a^T X b theo X -> a b^T."""
    raise NotImplementedError


def grad_frobenius_sq(X: np.ndarray) -> np.ndarray:
    """Đạo hàm của f(X) = ||X||_F^2 theo X -> 2X."""
    raise NotImplementedError


def grad_det(X: np.ndarray) -> np.ndarray:
    """Đạo hàm của f(X) = det(X) theo X khả nghịch -> det(X) * (X^-1)^T."""
    raise NotImplementedError


def taylor_approx_2d(
    f_val: float, grad: np.ndarray, hess: np.ndarray, delta_x: np.ndarray, order: int = 2
) -> float:
    """Khai triển Taylor bậc 1 hoặc bậc 2 tại tâm x cho độ dịch chuyển delta_x."""
    raise NotImplementedError

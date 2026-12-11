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
    """Tính ma trận Hessian bằng sai phân trung tâm cho hàm f: R^n -> R."""
    raise NotImplementedError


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

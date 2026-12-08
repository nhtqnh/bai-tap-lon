"""Chương 5: Các bài toán tối ưu."""

from typing import Callable
import numpy as np


def is_convex_by_definition(
    f: Callable[[np.ndarray], float],
    bounds: tuple[np.ndarray, np.ndarray],
    n_trials: int = 500,
    tol: float = 1e-8,
    rng: np.random.Generator | None = None,
) -> bool:
    """Kiểm tra tính lồi bằng bất đẳng thức Jensen trên các cặp điểm lấy mẫu ngẫu nhiên."""
    raise NotImplementedError


def is_convex_by_hessian(
    f: Callable[[np.ndarray], float], points: np.ndarray, tol: float = 1e-8
) -> bool:
    """Kiểm tra tính lồi bằng Hessian (dùng ch3) và trị riêng/Sylvester (dùng ch2) tại các điểm thử."""
    raise NotImplementedError


def solve_lp_standard(c: np.ndarray, A_ub: np.ndarray, b_ub: np.ndarray, A_eq: np.ndarray | None = None, b_eq: np.ndarray | None = None) -> dict[str, object]:
    """Giải bài toán quy hoạch tuyến tính bằng scipy.optimize.linprog hoặc CVXOPT."""
    raise NotImplementedError


def gradient_descent(
    f: Callable[[np.ndarray], float],
    grad_f: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    lr: float = 0.01,
    max_iter: int = 1000,
    tol: float = 1e-6,
    strategy: str = "fixed",
    momentum: float = 0.0,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Gradient Descent hỗ trợ bước cố định, giảm dần, backtracking line search và momentum."""
    raise NotImplementedError


def newton_method(
    f: Callable[[np.ndarray], float],
    grad_f: Callable[[np.ndarray], np.ndarray],
    hess_f: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    max_iter: int = 100,
    tol: float = 1e-8,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Phương pháp Newton tối ưu không ràng buộc."""
    raise NotImplementedError


def solve_qp_nearest_polytope(a: np.ndarray, G: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Tìm điểm gần nhất với điểm a trên đa diện lồi {x : Gx <= h} bằng CVXOPT."""
    raise NotImplementedError

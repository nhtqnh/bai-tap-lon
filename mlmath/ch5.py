"""Chương 5: Các bài toán tối ưu."""

from typing import Callable

import numpy as np
from scipy.optimize import linprog

from mlmath.ch1 import inverse_gj, matrix_mul
from mlmath.ch2 import is_positive_definite_sylvester
from mlmath.ch3 import numerical_hessian


def _validate_positive_tol(tol: float) -> float:
    """Kiểm tra ngưỡng sai số tol > 0 hợp lệ."""
    if isinstance(tol, bool) or not isinstance(tol, (int, float, np.floating)):
        raise ValueError(f"Tham số `tol` phải là số thực dương, nhận được {tol!r}.")
    val = float(tol)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"Tham số `tol` phải > 0 và hữu hạn, nhận được {tol}.")
    return val


def is_convex_by_definition(
    f: Callable[[np.ndarray], float],
    bounds: tuple[np.ndarray, np.ndarray],
    n_trials: int = 500,
    tol: float = 1e-8,
    rng: np.random.Generator | None = None,
) -> bool:
    """Kiểm tra tính lồi bằng bất đẳng thức Jensen trên các cặp điểm lấy mẫu ngẫu nhiên.

    Công thức (Bất đẳng thức Jensen):
        f(t * x + (1 - t) * y) <= t * f(x) + (1 - t) * f(y) + tol
        với mọi cặp x, y trong hộp [low, high] và mọi t in (0, 1).

    Tham số:
        f: Hàm mục tiêu vô hướng nhận mảng 1D shape (d,) trả về float.
        bounds: Bộ (low, high) gồm 2 mảng 1D cùng kích thước d với low < high.
        n_trials: Số phép thử ngẫu nhiên (>= 1).
        tol: Ngưỡng dung sai số học (> 0).
        rng: Bộ sinh số ngẫu nhiên np.random.Generator (tùy chọn).

    Giá trị trả về:
        True nếu mọi cặp mẫu thử thỏa bất đẳng thức Jensen, False nếu tìm thấy phản ví dụ.

    Trường hợp biên:
        Ném ValueError nếu bounds không hợp lệ (lệch chiều, low >= high), n_trials < 1, hoặc tol <= 0.

    Độ phức tạp:
        Thời gian O(n_trials) lần gọi f, không gian O(d).
    """
    if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
        raise ValueError("Tham số `bounds` phải là tuple gồm 2 mảng (low, high).")
    low = np.array(bounds[0], dtype=np.float64, copy=True)
    high = np.array(bounds[1], dtype=np.float64, copy=True)
    if low.ndim != 1 or high.ndim != 1 or low.shape != high.shape or low.shape[0] == 0:
        raise ValueError(
            f"`low` và `high` phải là mảng 1D khác rỗng cùng kích thước, nhận được {low.shape} và {high.shape}."
        )
    if not (np.all(np.isfinite(low)) and np.all(np.isfinite(high))):
        raise ValueError("Các giá trị trong `bounds` phải hữu hạn.")
    if np.any(low >= high):
        raise ValueError("Yêu cầu low < high trên mọi chiều của `bounds`.")
    if isinstance(n_trials, bool) or not isinstance(n_trials, (int, np.integer)) or int(n_trials) < 1:
        raise ValueError(f"Tham số `n_trials` phải là số nguyên >= 1, nhận được {n_trials!r}.")
    tol_val = _validate_positive_tol(tol)

    gen = rng if rng is not None else np.random.default_rng()
    trials = int(n_trials)

    for _ in range(trials):
        x = gen.uniform(low, high)
        y = gen.uniform(low, high)
        t = float(gen.uniform(0.0, 1.0))
        z = t * x + (1.0 - t) * y
        lhs = float(f(z))
        rhs = t * float(f(x)) + (1.0 - t) * float(f(y))
        if lhs > rhs + tol_val:
            return False
    return True


def is_convex_by_hessian(
    f: Callable[[np.ndarray], float], points: np.ndarray, tol: float = 1e-8
) -> bool:
    """Kiểm tra tính lồi bằng Hessian (dùng ch3) và tiêu chuẩn Sylvester (dùng ch2) tại các điểm thử.

    Công thức:
        Hàm khả vi bậc 2 là lồi khi và chỉ khi Hessian H(x) nửa xác định dương (H(x) >= 0) tại mọi x.
        Với ngưỡng dịch chuyển tau = max(tol, 1e-6), điều kiện H(x) >= -tau * I tương đương với
        ma trận chuẩn hóa M = H_sym(x) / tau + I xác định dương chặt (kiểm tra bằng
        `mlmath.ch2.is_positive_definite_sylvester`), trong đó H(x) tính bằng `mlmath.ch3.numerical_hessian`.

    Tham số:
        f: Hàm vô hướng nhận vector 1D shape (d,) trả về float.
        points: Mảng 2D shape (m, d) chứa m điểm thử (hoặc mảng 1D shape (d,) cho 1 điểm).
        tol: Ngưỡng dung sai (> 0).

    Giá trị trả về:
        True nếu Hessian nửa xác định dương tại mọi điểm thử, ngược lại False.

    Trường hợp biên:
        Ném ValueError nếu points rỗng, ndim không thuộc {1, 2}, chứa NaN/inf, hoặc tol <= 0.

    Độ phức tạp:
        Thời gian O(m * (d^2 * cost(f) + d^4)), không gian O(d^2).
    """
    tol_val = _validate_positive_tol(tol)
    raw = np.asarray(points)
    if raw.ndim == 1:
        if raw.shape[0] == 0:
            raise ValueError("Mảng `points` không được rỗng.")
        pts = np.array(raw, dtype=np.float64, copy=True).reshape(1, -1)
    elif raw.ndim == 2:
        if raw.shape[0] == 0 or raw.shape[1] == 0:
            raise ValueError(f"Mảng `points` không được rỗng, nhận được shape={raw.shape}.")
        pts = np.array(raw, dtype=np.float64, copy=True)
    else:
        raise ValueError(f"Tham số `points` phải là mảng 1D hoặc 2D, nhận được ndim={raw.ndim}.")

    if not np.all(np.isfinite(pts)):
        raise ValueError("Mảng `points` chứa giá trị NaN hoặc inf.")

    d = pts.shape[1]
    eye_d = np.eye(d, dtype=np.float64)
    # Bù sai số sai phân bậc 2 O(delta^2) của numerical_hessian trên hàm tuyến tính/affine
    tau = max(tol_val, 1e-6)

    for i in range(pts.shape[0]):
        H = numerical_hessian(f, pts[i])
        H_sym = 0.5 * (H + H.T)
        M = (H_sym / tau) + eye_d
        if not is_positive_definite_sylvester(M, tol=1e-10):
            return False
    return True


def solve_lp_standard(
    c: np.ndarray,
    A_ub: np.ndarray | None,
    b_ub: np.ndarray | None,
    A_eq: np.ndarray | None = None,
    b_eq: np.ndarray | None = None,
) -> dict[str, object]:
    """Giải bài toán quy hoạch tuyến tính dạng chuẩn bằng `scipy.optimize.linprog` (HiGHS).

    Bài toán:
        min_{x >= 0}  c^T x
        s.t.          A_ub @ x <= b_ub
                      A_eq @ x == b_eq  (nếu có)

    Tham số:
        c: Vector hệ số hàm mục tiêu 1D shape (n,).
        A_ub: Ma trận ràng buộc bất đẳng thức 2D shape (m_ub, n) (hoặc None nếu không có).
        b_ub: Vector vế phải bất đẳng thức 1D shape (m_ub,) (hoặc None nếu không có).
        A_eq: Ma trận ràng buộc đẳng thức 2D shape (m_eq, n) (tùy chọn).
        b_eq: Vector vế phải đẳng thức 1D shape (m_eq,) (tùy chọn).

    Giá trị trả về:
        Dict gồm các khóa: `'x'`, `'fun'`, `'success'`, `'status'`, `'message'`.

    Trường hợp biên:
        Ném ValueError nếu lệch kích thước giữa c, A_ub, b_ub, A_eq, b_eq hoặc chứa NaN/inf.

    Độ phức tạp:
        Phụ thuộc bộ giải HiGHS (simplex / điểm trong) của SciPy.
    """
    c_arr = np.array(c, dtype=np.float64, copy=True)
    if c_arr.ndim != 1 or c_arr.shape[0] == 0 or not np.all(np.isfinite(c_arr)):
        raise ValueError(f"Vector `c` phải là mảng 1D hữu hạn khác rỗng, nhận được shape={c_arr.shape}.")
    n = c_arr.shape[0]

    A_ub_arr = None
    b_ub_arr = None
    if (A_ub is None) != (b_ub is None):
        raise ValueError("Phải cung cấp đồng thời cả `A_ub` và `b_ub`, hoặc cả hai đều là None.")
    if A_ub is not None and b_ub is not None:
        A_ub_arr = np.array(A_ub, dtype=np.float64, copy=True)
        b_ub_arr = np.array(b_ub, dtype=np.float64, copy=True)
        if A_ub_arr.ndim != 2 or A_ub_arr.shape[1] != n:
            raise ValueError(f"`A_ub` phải có shape (m_ub, {n}), nhận được {A_ub_arr.shape}.")
        if b_ub_arr.ndim != 1 or b_ub_arr.shape[0] != A_ub_arr.shape[0]:
            raise ValueError(
                f"`b_ub` phải có shape ({A_ub_arr.shape[0]},), nhận được {b_ub_arr.shape}."
            )
        if not (np.all(np.isfinite(A_ub_arr)) and np.all(np.isfinite(b_ub_arr))):
            raise ValueError("`A_ub` và `b_ub` không được chứa NaN hoặc inf.")

    A_eq_arr = None
    b_eq_arr = None
    if (A_eq is None) != (b_eq is None):
        raise ValueError("Phải cung cấp đồng thời cả `A_eq` và `b_eq`, hoặc cả hai đều là None.")
    if A_eq is not None and b_eq is not None:
        A_eq_arr = np.array(A_eq, dtype=np.float64, copy=True)
        b_eq_arr = np.array(b_eq, dtype=np.float64, copy=True)
        if A_eq_arr.ndim != 2 or A_eq_arr.shape[1] != n:
            raise ValueError(f"`A_eq` phải có shape (m_eq, {n}), nhận được {A_eq_arr.shape}.")
        if b_eq_arr.ndim != 1 or b_eq_arr.shape[0] != A_eq_arr.shape[0]:
            raise ValueError(
                f"`b_eq` phải có shape ({A_eq_arr.shape[0]},), nhận được {b_eq_arr.shape}."
            )
        if not (np.all(np.isfinite(A_eq_arr)) and np.all(np.isfinite(b_eq_arr))):
            raise ValueError("`A_eq` và `b_eq` không được chứa NaN hoặc inf.")

    res = linprog(
        c=c_arr,
        A_ub=A_ub_arr,
        b_ub=b_ub_arr,
        A_eq=A_eq_arr,
        b_eq=b_eq_arr,
        bounds=(0.0, None),
        method="highs",
    )
    return {
        "x": None if res.x is None else np.array(res.x, dtype=np.float64, copy=True),
        "fun": None if res.fun is None else float(res.fun),
        "success": bool(res.success),
        "status": int(res.status),
        "message": str(res.message),
    }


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
    """Gradient Descent hỗ trợ bước cố định, giảm dần, backtracking line search và momentum.

    Công thức:
        v_{k+1} = momentum * v_k - alpha_k * grad_f(x_k),
        x_{k+1} = x_k + v_{k+1}.
        Dừng khi ||grad_f(x_k)||_2 < tol hoặc đạt max_iter.

    Tham số:
        f: Hàm mục tiêu vô hướng nhận vector 1D shape (d,).
        grad_f: Hàm gradient trả về vector 1D shape (d,).
        x0: Điểm khởi tạo 1D shape (d,).
        lr: Tốc độ học ban đầu (> 0).
        max_iter: Số vòng lặp tối đa (>= 1).
        tol: Ngưỡng dừng theo chuẩn gradient (> 0).
        strategy: Chiến lược bước học thuộc {'fixed', 'decay', 'backtracking'}.
        momentum: Hệ số quán tính thuộc [0, 1).

    Giá trị trả về:
        Tuple (x_opt, history) với x_opt shape (d,) và history là list các bản sao điểm lặp.

    Trường hợp biên:
        Ném ValueError nếu x0, lr, max_iter, tol, strategy, momentum không hợp lệ hoặc thuật toán phân kỳ.

    Độ phức tạp:
        Thời gian O(K * (cost(grad_f) + d)), không gian O(K * d).
    """
    raw_x0 = np.asarray(x0)
    if raw_x0.ndim != 1 or raw_x0.shape[0] == 0:
        raise ValueError(f"Điểm khởi tạo `x0` phải là vector 1D khác rỗng, nhận được shape={raw_x0.shape}.")
    x = np.array(raw_x0, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(x)):
        raise ValueError("Điểm khởi tạo `x0` chứa NaN hoặc inf.")
    lr_val = _validate_positive_tol(lr)
    tol_val = _validate_positive_tol(tol)
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or int(max_iter) < 1:
        raise ValueError(f"Tham số `max_iter` phải là số nguyên >= 1, nhận được {max_iter!r}.")
    if strategy not in {"fixed", "decay", "backtracking"}:
        raise ValueError(
            f"Tham số `strategy` phải thuộc {{'fixed', 'decay', 'backtracking'}}, nhận được {strategy!r}."
        )
    if isinstance(momentum, bool) or not isinstance(momentum, (int, float, np.floating)):
        raise ValueError(f"Tham số `momentum` phải là số thực thuộc [0, 1), nhận được {momentum!r}.")
    beta = float(momentum)
    if not np.isfinite(beta) or beta < 0.0 or beta >= 1.0:
        raise ValueError(f"Tham số `momentum` phải thuộc [0, 1), nhận được {momentum}.")

    v = np.zeros_like(x)
    history: list[np.ndarray] = [x.copy()]
    iters = int(max_iter)

    for k in range(iters):
        g = np.array(grad_f(x), dtype=np.float64, copy=True)
        if g.shape != x.shape or not np.all(np.isfinite(g)):
            raise ValueError("Gradient không hợp lệ hoặc đã phân kỳ (NaN/inf).")
        g_norm_sq = float(np.sum(g * g))
        if float(np.sqrt(g_norm_sq)) < tol_val:
            break

        if strategy == "fixed":
            alpha = lr_val
        elif strategy == "decay":
            alpha = lr_val / (1.0 + 0.01 * k)
        else:
            # Backtracking line search theo điều kiện Armijo
            fx = float(f(x))
            alpha = max(lr_val, 1.0)
            c1 = 1e-4
            for _ in range(60):
                x_try = x - alpha * g
                if np.all(np.isfinite(x_try)):
                    f_try = float(f(x_try))
                    if np.isfinite(f_try) and f_try <= fx - c1 * alpha * g_norm_sq:
                        break
                alpha *= 0.5

        v = beta * v - alpha * g
        x = x + v
        if not np.all(np.isfinite(x)):
            raise ValueError("Gradient Descent đã phân kỳ (NaN/inf); hãy giảm `lr`.")
        history.append(x.copy())

    return x.copy(), history


def newton_method(
    f: Callable[[np.ndarray], float],
    grad_f: Callable[[np.ndarray], np.ndarray],
    hess_f: Callable[[np.ndarray], np.ndarray],
    x0: np.ndarray,
    max_iter: int = 100,
    tol: float = 1e-8,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Phương pháp Newton tối ưu không ràng buộc (dùng `mlmath.ch1.inverse_gj`).

    Công thức:
        d_k = -H(x_k)^{-1} * grad_f(x_k),
        x_{k+1} = x_k + alpha_k * d_k (alpha_k = 1.0 nếu giảm hàm mục tiêu, ngược lại backtracking).
        Dừng khi ||grad_f(x_k)||_2 < tol hoặc ||alpha_k * d_k||_2 < tol.

    Tham số:
        f: Hàm mục tiêu vô hướng.
        grad_f: Hàm gradient trả về 1D shape (d,).
        hess_f: Hàm Hessian trả về 2D shape (d, d).
        x0: Điểm khởi tạo 1D shape (d,).
        max_iter: Số vòng lặp tối đa (>= 1).
        tol: Ngưỡng dừng (> 0).

    Giá trị trả về:
        Tuple (x_opt, history).

    Trường hợp biên:
        Ném ValueError nếu x0/max_iter/tol không hợp lệ hoặc Hessian suy biến.

    Độ phức tạp:
        Thời gian O(K * d^3), không gian O(d^2 + K * d).
    """
    raw_x0 = np.asarray(x0)
    if raw_x0.ndim != 1 or raw_x0.shape[0] == 0:
        raise ValueError(f"Điểm khởi tạo `x0` phải là vector 1D khác rỗng, nhận được shape={raw_x0.shape}.")
    x = np.array(raw_x0, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(x)):
        raise ValueError("Điểm khởi tạo `x0` chứa NaN hoặc inf.")
    tol_val = _validate_positive_tol(tol)
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or int(max_iter) < 1:
        raise ValueError(f"Tham số `max_iter` phải là số nguyên >= 1, nhận được {max_iter!r}.")

    d = x.shape[0]
    history: list[np.ndarray] = [x.copy()]

    for _ in range(int(max_iter)):
        g = np.array(grad_f(x), dtype=np.float64, copy=True)
        if g.shape != (d,) or not np.all(np.isfinite(g)):
            raise ValueError("Gradient không hợp lệ hoặc phân kỳ (NaN/inf).")
        if float(np.sqrt(np.sum(g * g))) < tol_val:
            break

        H = np.array(hess_f(x), dtype=np.float64, copy=True)
        if H.shape != (d, d) or not np.all(np.isfinite(H)):
            raise ValueError(f"Hessian phải có shape ({d}, {d}) hữu hạn, nhận được {H.shape}.")
        H_inv = inverse_gj(H)
        step = -matrix_mul(H_inv, g.reshape(d, 1)).reshape(d)

        alpha = 1.0
        fx = float(f(x))
        slope = float(np.sum(g * step))
        if slope >= 0.0:
            # Nếu H không xác định dương tại điểm hiện tại, chuyển sang hướng giảm -g
            step = -g
            slope = -float(np.sum(g * g))
        for _ in range(40):
            x_try = x + alpha * step
            if np.all(np.isfinite(x_try)):
                f_try = float(f(x_try))
                if np.isfinite(f_try) and f_try <= fx + 1e-4 * alpha * slope:
                    break
            alpha *= 0.5

        delta_x = alpha * step
        x = x + delta_x
        if not np.all(np.isfinite(x)):
            raise ValueError("Phương pháp Newton đã phân kỳ (NaN/inf).")
        history.append(x.copy())
        if float(np.sqrt(np.sum(delta_x * delta_x))) < tol_val:
            break

    return x.copy(), history


def solve_qp_nearest_polytope(a: np.ndarray, G: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Tìm điểm gần nhất với điểm a trên đa diện lồi {x : Gx <= h} bằng CVXOPT."""
    raise NotImplementedError

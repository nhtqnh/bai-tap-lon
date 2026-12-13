"""Chương 3: Giải tích ma trận (theo quy ước bố trí mẫu số của giáo trình)."""

from __future__ import annotations

from typing import Callable

import numpy as np

from mlmath.ch1 import det_gauss, inverse_gj


def _validate_delta(delta: float) -> float:
    """Kiểm tra bước sai phân delta > 0 hữu hạn."""
    if isinstance(delta, (bool, np.bool_)) or not isinstance(delta, (int, float, np.integer, np.floating)):
        raise ValueError(f"Tham số delta phải là số thực dương, nhận được {type(delta).__name__}.")
    d = float(delta)
    if not np.isfinite(d) or d <= 0.0:
        raise ValueError(f"Tham số delta phải lớn hơn 0 và hữu hạn, nhận được delta={delta}.")
    return d


def _validate_scalar(val: object, name: str = "f(x)") -> float:
    """Kiểm tra giá trị vô hướng thực hữu hạn (từ chối bool và NaN/inf)."""
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"Giá trị `{name}` phải là số thực vô hướng, nhận được {type(val).__name__}.")
    fval = float(val)
    if not np.isfinite(fval):
        raise ValueError(f"Giá trị `{name}` phải hữu hạn (không NaN/inf), nhận được {val}.")
    return fval


def _as_float_array(
    arr: np.ndarray, *, ndim: int | tuple[int, ...] | None = None, name: str = "x"
) -> np.ndarray:
    """Chuẩn hóa đầu vào thành bản sao float64 khác rỗng và hữu hạn."""
    raw = np.asarray(arr)
    if ndim is not None:
        allowed = (ndim,) if isinstance(ndim, int) else ndim
        if raw.ndim not in allowed:
            raise ValueError(f"Tham số `{name}` yêu cầu ndim thuộc {allowed}, nhận được ndim={raw.ndim}.")
    if raw.size == 0:
        raise ValueError(f"Tham số `{name}` không được rỗng.")
    if np.issubdtype(raw.dtype, np.bool_) or raw.dtype == object:
        for v in raw.flat:
            if isinstance(v, (bool, np.bool_)):
                raise TypeError(f"Tham số `{name}` không được chứa kiểu bool.")
    if np.iscomplexobj(raw):
        raise ValueError(f"Tham số `{name}` chỉ hỗ trợ số thực, nhận được mảng phức.")
    out = np.array(raw, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(out)):
        raise ValueError(f"Tham số `{name}` chứa giá trị NaN hoặc vô cực (inf).")
    return out


def _as_square_float(A: np.ndarray, name: str = "A") -> np.ndarray:
    """Chuẩn hóa đầu vào thành bản sao ma trận vuông 2D float64 khác rỗng."""
    mat = _as_float_array(A, ndim=2, name=name)
    if mat.shape[0] != mat.shape[1]:
        raise ValueError(f"Ma trận `{name}` phải vuông (n x n), nhận được shape={mat.shape}.")
    return mat


def numerical_gradient_forward(
    f: Callable[[np.ndarray], float], x: np.ndarray, delta: float = 1e-5
) -> np.ndarray:
    """Tính gradient xấp xỉ bằng sai phân tiến: (f(x + delta*e_i) - f(x)) / delta, sai số o(delta).

    Công thức (3.16):
        (grad f(x))_i ≈ (f(x + delta * e_i) - f(x)) / delta.
        Hỗ trợ cả biến vector (shape (n,)) lẫn biến ma trận (shape (m, n)).

    Tham số:
        f: Hàm vô hướng nhận mảng cùng shape với x và trả về một số thực.
        x: Điểm cần tính đạo hàm (mảng 1D hoặc 2D float64).
        delta: Bước sai phân dương (mặc định 1e-5).

    Giá trị trả về:
        Mảng float64 cùng shape với x là gradient xấp xỉ.

    Trường hợp biên:
        Không sửa x truyền vào; ném ValueError nếu delta <= 0, x rỗng/0D, hoặc f trả về NaN/inf.

    Độ phức tạp:
        (N + 1) lần gọi f, với N = x.size.
    """
    if not callable(f):
        raise ValueError("Tham số `f` phải là một callable.")
    d = _validate_delta(delta)
    x_arr = _as_float_array(x, ndim=(1, 2), name="x")
    fx = _validate_scalar(f(x_arr.copy()), "f(x)")
    grad = np.zeros_like(x_arr, dtype=np.float64)

    for idx in np.ndindex(x_arr.shape):
        x_plus = x_arr.copy()
        x_plus[idx] += d
        f_plus = _validate_scalar(f(x_plus), f"f(x + delta*e_{idx})")
        grad[idx] = (f_plus - fx) / d
    return grad


def numerical_gradient_central(
    f: Callable[[np.ndarray], float], x: np.ndarray, delta: float = 1e-5
) -> np.ndarray:
    """Tính gradient xấp xỉ bằng sai phân trung tâm: (f(x+delta*e_i)-f(x-delta*e_i))/(2*delta), o(delta^2).

    Công thức (3.18):
        (grad f(x))_i ≈ (f(x + delta * e_i) - f(x - delta * e_i)) / (2 * delta).
        Hỗ trợ cả biến vector (shape (n,)) lẫn biến ma trận (shape (m, n)).

    Tham số:
        f: Hàm vô hướng nhận mảng cùng shape với x và trả về một số thực.
        x: Điểm cần tính đạo hàm (mảng 1D hoặc 2D float64).
        delta: Bước sai phân dương (mặc định 1e-5).

    Giá trị trả về:
        Mảng float64 cùng shape với x là gradient xấp xỉ bậc hai.

    Trường hợp biên:
        Không sửa x truyền vào; ném ValueError nếu delta <= 0, x rỗng/0D, hoặc f trả về NaN/inf.

    Độ phức tạp:
        2 * N lần gọi f, với N = x.size.
    """
    if not callable(f):
        raise ValueError("Tham số `f` phải là một callable.")
    d = _validate_delta(delta)
    x_arr = _as_float_array(x, ndim=(1, 2), name="x")
    grad = np.zeros_like(x_arr, dtype=np.float64)

    for idx in np.ndindex(x_arr.shape):
        x_plus = x_arr.copy()
        x_minus = x_arr.copy()
        x_plus[idx] += d
        x_minus[idx] -= d
        f_plus = _validate_scalar(f(x_plus), f"f(x + delta*e_{idx})")
        f_minus = _validate_scalar(f(x_minus), f"f(x - delta*e_{idx})")
        grad[idx] = (f_plus - f_minus) / (2.0 * d)
    return grad


def numerical_jacobian(
    f: Callable[[np.ndarray], np.ndarray], x: np.ndarray, delta: float = 1e-5
) -> np.ndarray:
    """Tính ma trận Jacobian bằng sai phân trung tâm cho hàm vector f: R^m -> R^n.

    Công thức (3.9 — Bố trí mẫu số theo giáo trình):
        (grad f(x))_{ij} = df_j(x) / dx_i ≈ (f_j(x + delta*e_i) - f_j(x - delta*e_i)) / (2 * delta),
        kết quả có shape (m, n) với i là chỉ số hàng (đầu vào) và j là chỉ số cột (đầu ra).

    Tham số:
        f: Hàm vector nhận mảng 1D shape (m,) và trả về mảng 1D shape (n,).
        x: Vector đầu vào 1D shape (m,).
        delta: Bước sai phân dương (mặc định 1e-5).

    Giá trị trả về:
        Ma trận 2D float64 shape (m, n) là Jacobian bố trí mẫu số của f tại x.

    Trường hợp biên:
        Ném ValueError nếu x không phải 1D, rỗng, delta <= 0, hoặc đầu ra của f không nhất quán.

    Độ phức tạp:
        2 * m lần gọi f, không gian O(m * n).
    """
    if not callable(f):
        raise ValueError("Tham số `f` phải là một callable.")
    d = _validate_delta(delta)
    x_arr = _as_float_array(x, ndim=1, name="x")
    f0 = _as_float_array(np.asarray(f(x_arr.copy())), ndim=1, name="f(x)")
    m = x_arr.shape[0]
    n = f0.shape[0]
    J = np.zeros((m, n), dtype=np.float64)

    for i in range(m):
        x_plus = x_arr.copy()
        x_minus = x_arr.copy()
        x_plus[i] += d
        x_minus[i] -= d
        f_plus = _as_float_array(np.asarray(f(x_plus)), ndim=1, name="f(x + delta*e_i)")
        f_minus = _as_float_array(np.asarray(f(x_minus)), ndim=1, name="f(x - delta*e_i)")
        if f_plus.shape[0] != n or f_minus.shape[0] != n:
            raise ValueError("Kích thước vector đầu ra của f không nhất quán khi nhiễu biến.")
        J[i, :] = (f_plus - f_minus) / (2.0 * d)
    return J


def numerical_hessian(
    f: Callable[[np.ndarray], float], x: np.ndarray, delta: float = 1e-4
) -> np.ndarray:
    """Tính ma trận Hessian bằng sai phân trung tâm cho hàm f: R^n -> R.

    Công thức (3.7):
        - Đường chéo (i = j): H_{ii} ≈ (f(x + d*e_i) - 2*f(x) + f(x - d*e_i)) / d^2.
        - Ngoài đường chéo (i != j):
          H_{ij} ≈ (f(x+d*e_i+d*e_j) - f(x+d*e_i-d*e_j) - f(x-d*e_i+d*e_j) + f(x-d*e_i-d*e_j)) / (4*d^2).

    Tham số:
        f: Hàm vô hướng nhận vector 1D shape (n,) và trả về số thực.
        x: Điểm cần tính Hessian 1D shape (n,).
        delta: Bước sai phân dương (mặc định 1e-4).

    Giá trị trả về:
        Ma trận đối xứng 2D float64 shape (n, n).

    Trường hợp biên:
        Ném ValueError nếu x không phải 1D, rỗng, delta <= 0, hoặc f trả về NaN/inf.

    Độ phức tạp:
        O(n^2) lần gọi f, không gian O(n^2).
    """
    if not callable(f):
        raise ValueError("Tham số `f` phải là một callable.")
    d = _validate_delta(delta)
    x_arr = _as_float_array(x, ndim=1, name="x")
    n = x_arr.shape[0]
    fx = _validate_scalar(f(x_arr.copy()), "f(x)")
    H = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        xp = x_arr.copy()
        xm = x_arr.copy()
        xp[i] += d
        xm[i] -= d
        fp = _validate_scalar(f(xp), f"f(x + d*e_{i})")
        fm = _validate_scalar(f(xm), f"f(x - d*e_{i})")
        H[i, i] = (fp - 2.0 * fx + fm) / (d * d)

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
            f_pp = _validate_scalar(f(x_pp), "f(x++ )")
            f_pm = _validate_scalar(f(x_pm), "f(x+-)")
            f_mp = _validate_scalar(f(x_mp), "f(x-+)")
            f_mm = _validate_scalar(f(x_mm), "f(x--)")
            val = (f_pp - f_pm - f_mp + f_mm) / (4.0 * d * d)
            H[i, j] = val
            H[j, i] = val
    return H


def grad_linear(a: np.ndarray) -> np.ndarray:
    """Đạo hàm của f(x) = a^T x theo x -> a (mục 3.6.1)."""
    a_arr = _as_float_array(a, ndim=1, name="a")
    return a_arr


def grad_linear_map(A: np.ndarray) -> np.ndarray:
    """Đạo hàm của ánh xạ f(x) = A x theo x -> A^T (mục 3.6.2, bố trí mẫu số)."""
    A_arr = _as_float_array(A, ndim=2, name="A")
    return A_arr.T.copy()


def grad_quadratic(A: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Đạo hàm của f(x) = x^T A x theo x -> (A + A^T) x (mục 3.6.3)."""
    A_arr = _as_square_float(A, name="A")
    x_arr = _as_float_array(x, ndim=1, name="x")
    if A_arr.shape[0] != x_arr.shape[0]:
        raise ValueError(f"Kích thước A {A_arr.shape} không khớp với x {x_arr.shape}.")
    return (A_arr + A_arr.T) @ x_arr


def grad_norm_sq(x: np.ndarray) -> np.ndarray:
    """Đạo hàm của f(x) = ||x||_2^2 = x^T x theo x -> 2 x (bảng trang 49)."""
    x_arr = _as_float_array(x, ndim=1, name="x")
    return 2.0 * x_arr


def grad_least_squares(A: np.ndarray, x: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Đạo hàm của f(x) = ||A x - b||_2^2 theo x -> 2 A^T (A x - b) (mục 3.6.4)."""
    A_arr = _as_float_array(A, ndim=2, name="A")
    x_arr = _as_float_array(x, ndim=1, name="x")
    b_arr = _as_float_array(b, ndim=1, name="b")
    m, n = A_arr.shape
    if x_arr.shape[0] != n or b_arr.shape[0] != m:
        raise ValueError(
            f"Kích thước không khớp: A={A_arr.shape}, x={x_arr.shape}, b={b_arr.shape}."
        )
    return 2.0 * (A_arr.T @ (A_arr @ x_arr - b_arr))


def grad_bilinear_vec(a: np.ndarray, x: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Đạo hàm của f(x) = (a^T x)(x^T b) theo x -> (a b^T + b a^T) x (mục 3.6.5)."""
    a_arr = _as_float_array(a, ndim=1, name="a")
    x_arr = _as_float_array(x, ndim=1, name="x")
    b_arr = _as_float_array(b, ndim=1, name="b")
    if not (a_arr.shape == x_arr.shape == b_arr.shape):
        raise ValueError(
            f"Các vector a, x, b phải cùng kích thước, nhận được {a_arr.shape}, {x_arr.shape}, {b_arr.shape}."
        )
    return (np.outer(a_arr, b_arr) + np.outer(b_arr, a_arr)) @ x_arr


def grad_trace_x(X: np.ndarray) -> np.ndarray:
    """Đạo hàm của f(X) = trace(X) theo X vuông (n x n) -> I_n (bảng trang 49)."""
    X_arr = _as_square_float(X, name="X")
    return np.eye(X_arr.shape[0], dtype=np.float64)


def grad_trace_ax(A: np.ndarray) -> np.ndarray:
    """Đạo hàm của f(X) = trace(A X) theo X -> A^T (mục 3.6.6)."""
    A_arr = _as_float_array(A, ndim=2, name="A")
    return A_arr.T.copy()


def grad_trace_xtax(A: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Đạo hàm của f(X) = trace(X^T A X) theo X -> (A + A^T) X (mục 3.6.9)."""
    A_arr = _as_square_float(A, name="A")
    X_arr = _as_float_array(X, ndim=2, name="X")
    if A_arr.shape[0] != X_arr.shape[0]:
        raise ValueError(f"Kích thước A {A_arr.shape} không khớp số hàng của X {X_arr.shape}.")
    return (A_arr + A_arr.T) @ X_arr


def grad_trace_axb(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Đạo hàm của f(X) = trace(A^T X B) theo X -> A B^T (bảng trang 49)."""
    A_arr = _as_float_array(A, ndim=2, name="A")
    B_arr = _as_float_array(B, ndim=2, name="B")
    if A_arr.shape[1] != B_arr.shape[1]:
        raise ValueError(
            f"A và B phải cùng số cột k trong trace(A^T X B), nhận được {A_arr.shape} và {B_arr.shape}."
        )
    return A_arr @ B_arr.T


def grad_bilinear(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Đạo hàm của f(X) = a^T X b theo X (m x n) -> a b^T (mục 3.6.7)."""
    a_arr = _as_float_array(a, ndim=1, name="a")
    b_arr = _as_float_array(b, ndim=1, name="b")
    return np.outer(a_arr, b_arr)


def grad_frobenius_sq(X: np.ndarray) -> np.ndarray:
    """Đạo hàm của f(X) = ||X||_F^2 theo X -> 2 X (mục 3.6.8)."""
    X_arr = _as_float_array(X, ndim=2, name="X")
    return 2.0 * X_arr


def grad_frobenius_axb(A: np.ndarray, X: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Đạo hàm của f(X) = ||A X - B||_F^2 theo X -> 2 A^T (A X - B) (mục 3.6.11)."""
    A_arr = _as_float_array(A, ndim=2, name="A")
    X_arr = _as_float_array(X, ndim=2, name="X")
    B_arr = _as_float_array(B, ndim=2, name="B")
    if A_arr.shape[1] != X_arr.shape[0] or B_arr.shape != (A_arr.shape[0], X_arr.shape[1]):
        raise ValueError(
            f"Kích thước không khớp cho ||AX - B||_F^2: A={A_arr.shape}, X={X_arr.shape}, B={B_arr.shape}."
        )
    return 2.0 * (A_arr.T @ (A_arr @ X_arr - B_arr))


def grad_det(X: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Đạo hàm của f(X) = det(X) theo X khả nghịch -> det(X) * (X^-1)^T (mục 3.6.10).

    Lưu ý:
        Sử dụng `det_gauss` và `inverse_gj` tự cài ở Chương 1.
        Đúng theo định nghĩa (grad_X det(X))_{ij} = phần phụ đại số X_{ij} = det(X) * (X^-1)^T_{ij}.
    """
    X_arr = _as_square_float(X, name="X")
    d = det_gauss(X_arr, tol=tol)
    if abs(d) <= tol:
        raise ValueError("Ma trận X suy biến (det(X) = 0), không khả nghịch để tính det(X)*(X^-1)^T.")
    X_inv = inverse_gj(X_arr, tol=tol)
    return d * X_inv.T


def product_rule_grad(
    f_val: np.ndarray, g_val: np.ndarray, grad_f: np.ndarray, grad_g: np.ndarray
) -> np.ndarray:
    """Quy tắc tích (công thức 3.11): grad(f(x)^T g(x)) = (grad f(x)) g(x) + (grad g(x)) f(x)."""
    fv = _as_float_array(f_val, ndim=1, name="f_val")
    gv = _as_float_array(g_val, ndim=1, name="g_val")
    gf = _as_float_array(grad_f, ndim=2, name="grad_f")
    gg = _as_float_array(grad_g, ndim=2, name="grad_g")
    if fv.shape != gv.shape or gf.shape != gg.shape or gf.shape[1] != fv.shape[0]:
        raise ValueError(
            f"Kích thước không khớp cho quy tắc tích: f={fv.shape}, g={gv.shape}, grad_f={gf.shape}, grad_g={gg.shape}."
        )
    return gf @ gv + gg @ fv


def chain_rule_grad(grad_f: np.ndarray, grad_g: np.ndarray) -> np.ndarray:
    """Quy tắc chuỗi bố trí mẫu số (công thức 3.13): grad_x g(f(x)) = grad_x f(x) @ grad_f g(f)."""
    gf = _as_float_array(grad_f, ndim=2, name="grad_f")
    gg = _as_float_array(grad_g, ndim=(1, 2), name="grad_g")
    if gf.shape[1] != gg.shape[0]:
        raise ValueError(
            f"Không thể nhân chuỗi grad_f {gf.shape} với grad_g {gg.shape}: chiều trung gian không khớp."
        )
    return gf @ gg


def taylor_approx_2d(
    f_val: float, grad: np.ndarray, hess: np.ndarray | None, delta_x: np.ndarray, order: int = 2
) -> float:
    """Khai triển Taylor bậc 1 hoặc bậc 2 tại tâm x cho độ dịch chuyển delta_x.

    Công thức (3.19)–(3.20):
        - order = 1: f(x) + grad^T delta_x.
        - order = 2: f(x) + grad^T delta_x + 0.5 * delta_x^T hess delta_x.

    Tham số:
        f_val: Giá trị hàm f(x) tại tâm khai triển.
        grad: Vector gradient 1D shape (n,) (với hàm 2 biến là (2,)).
        hess: Ma trận Hessian 2D shape (n, n) (bắt buộc khi order = 2, có thể None khi order = 1).
        delta_x: Vector dịch chuyển 1D shape (n,).
        order: Bậc khai triển (1 hoặc 2, mặc định 2).

    Giá trị trả về:
        Số thực float là giá trị xấp xỉ Taylor tại x + delta_x.

    Trường hợp biên:
        Ném ValueError nếu order không thuộc {1, 2}, shape không khớp, hoặc thiếu hess khi order = 2.

    Độ phức tạp:
        Thời gian O(n) với order = 1, O(n^2) với order = 2.
    """
    if isinstance(order, (bool, np.bool_)) or order not in {1, 2}:
        raise ValueError(f"Tham số `order` phải là 1 hoặc 2, nhận được {order!r}.")
    f0 = _validate_scalar(f_val, "f_val")
    g = _as_float_array(grad, ndim=1, name="grad")
    dx = _as_float_array(delta_x, ndim=1, name="delta_x")
    if g.shape != dx.shape:
        raise ValueError(f"Kích thước grad {g.shape} không khớp delta_x {dx.shape}.")

    linear_term = float(np.sum(g * dx))
    if order == 1:
        if hess is not None:
            h_check = _as_square_float(hess, name="hess")
            if h_check.shape[0] != g.shape[0]:
                raise ValueError(f"Kích thước hess {h_check.shape} không khớp grad {g.shape}.")
        return f0 + linear_term

    if hess is None:
        raise ValueError("Cần cung cấp ma trận Hessian `hess` cho khai triển Taylor bậc 2.")
    H = _as_square_float(hess, name="hess")
    if H.shape[0] != g.shape[0]:
        raise ValueError(f"Kích thước hess {H.shape} không khớp grad {g.shape}.")
    quad_term = 0.5 * float(np.sum(dx * (H @ dx)))
    return f0 + linear_term + quad_term
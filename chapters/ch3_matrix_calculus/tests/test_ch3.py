"""Kiểm thử đơn vị và đối chiếu oracle cho `mlmath.ch3` và bài tập Chương 3."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CH3_SRC = Path(__file__).resolve().parents[1] / "src"
if str(CH3_SRC) not in sys.path:
    sys.path.insert(0, str(CH3_SRC))

from mlmath import ch2, ch3
import ex1_matrix_and_composite
import ex2_ml_loss_gradients


# ---------------------------------------------------------------------------
# 0. Kiểm tra tuân thủ RULES.md: không dùng hàm bị cấm trong mlmath/ch3.py
# ---------------------------------------------------------------------------


def _forbidden_uses(source: str) -> list[str]:
    """Liệt kê mọi lời gọi/import bị cấm: *.linalg.*, dot, matmul, roots, poly, autodiff."""
    banned_attrs = {"linalg", "dot", "vdot", "matmul", "einsum", "tensordot", "roots", "poly"}
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Attribute) and node.attr in banned_attrs:
            found.append(node.attr)
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""] + [a.name for a in node.names]
            if any("linalg" in x or x in banned_attrs for x in names):
                found.append(f"from {node.module}")
        elif isinstance(node, ast.Import):
            found += [a.name for a in node.names if "linalg" in a.name or a.name.split(".")[0] in {"torch", "jax"}]
    return found


def test_no_forbidden_calls_in_ch3():
    source = (REPO_ROOT / "mlmath" / "ch3.py").read_text(encoding="utf-8")
    assert _forbidden_uses(source) == []


@pytest.mark.parametrize(
    "bad",
    [
        "np.dot(a, a)",
        "np.linalg.matrix_power(a, 2)",
        "np.linalg.matrix_norm(a)",
        "from scipy.linalg import inv",
        "from numpy import dot",
        "import scipy.linalg",
    ],
)
def test_forbidden_guard_detects_ch3(bad):
    assert _forbidden_uses(bad)


# ---------------------------------------------------------------------------
# 1. Numerical Gradient: sai phân tiến o(delta) & trung tâm o(delta^2)
# ---------------------------------------------------------------------------


def test_numerical_gradients_accuracy_and_immutability():
    # VD7 trang 42: f(x1, x2) = x1^2 - 2*x1*x2 + 2*x2^2
    f = lambda v: float(v[0] ** 2 - 2.0 * v[0] * v[1] + 2.0 * v[1] ** 2)
    x = np.array([1.7, -2.3], dtype=np.float64)
    x_orig = x.copy()
    grad_true = np.array([2.0 * x[0] - 2.0 * x[1], 4.0 * x[1] - 2.0 * x[0]])

    g_fwd = ch3.numerical_gradient_forward(f, x, delta=1e-5)
    g_cnt = ch3.numerical_gradient_central(f, x, delta=1e-5)

    assert np.array_equal(x, x_orig)
    assert np.linalg.norm(g_fwd - grad_true) / np.linalg.norm(grad_true) < 1e-4
    assert np.linalg.norm(g_cnt - grad_true) / np.linalg.norm(grad_true) < 1e-9

    # Kiểm chứng bậc hội tụ: sai phân trung tâm giảm bậc 2, sai phân tiến giảm bậc 1
    g_nl = lambda v: float(np.sin(v[0]) * np.exp(0.5 * v[1]))
    g_nl_true = np.array([np.cos(1.1) * np.exp(0.35), 0.5 * np.sin(1.1) * np.exp(0.35)])
    pt = np.array([1.1, 0.7])
    err_fwd_big = np.linalg.norm(ch3.numerical_gradient_forward(g_nl, pt, delta=1e-2) - g_nl_true)
    err_fwd_small = np.linalg.norm(ch3.numerical_gradient_forward(g_nl, pt, delta=1e-3) - g_nl_true)
    err_cnt_big = np.linalg.norm(ch3.numerical_gradient_central(g_nl, pt, delta=1e-2) - g_nl_true)
    err_cnt_small = np.linalg.norm(ch3.numerical_gradient_central(g_nl, pt, delta=1e-3) - g_nl_true)
    assert 8.0 < err_fwd_big / err_fwd_small < 12.0      # ~10x (bậc 1)
    assert 80.0 < err_cnt_big / err_cnt_small < 120.0    # ~100x (bậc 2)

    # Trường hợp biên: n = 1, x = 0, f trả int
    assert np.isclose(ch3.numerical_gradient_central(lambda v: int(3 * v[0] ** 2), np.array([0.0]))[0], 0.0)
    with pytest.raises(ValueError):
        ch3.numerical_gradient_central(f, x, delta=0.0)
    with pytest.raises(ValueError):
        ch3.numerical_gradient_forward(f, x, delta=-1e-5)


# ---------------------------------------------------------------------------
# 2. Numerical Jacobian (bố trí mẫu số) & Hessian, đối chiếu SymPy
# ---------------------------------------------------------------------------


def test_numerical_jacobian_and_hessian_against_sympy():
    # VD9 trang 43: f(x, y) = (x + y, x*y, x - y) -> Jacobian (2 x 3)
    x_s, y_s = sp.symbols("x y")
    exprs = sp.Matrix([x_s + y_s, x_s * y_s, x_s - y_s])
    # SymPy jacobian dùng bố trí tử số (3 x 2), nên chuyển vị để khớp bố trí mẫu số (2 x 3)
    sym_jac_denom = exprs.jacobian([x_s, y_s]).T

    f_vec = lambda v: np.array([v[0] + v[1], v[0] * v[1], v[0] - v[1]], dtype=np.float64)
    pt = np.array([2.5, -1.4])
    J_num = ch3.numerical_jacobian(f_vec, pt)
    J_sym = np.array(sym_jac_denom.subs({x_s: pt[0], y_s: pt[1]}).tolist(), dtype=np.float64)
    assert J_num.shape == (2, 3)
    assert np.allclose(J_num, J_sym, atol=1e-9)

    # Hessian hàm phi tuyến đối chiếu SymPy
    f_sym = sp.exp(0.5 * x_s) * sp.cos(y_s) + x_s**2 * y_s
    sym_hess = sp.hessian(f_sym, (x_s, y_s))
    f_nl = lambda v: float(np.exp(0.5 * v[0]) * np.cos(v[1]) + (v[0] ** 2) * v[1])
    H_num = ch3.numerical_hessian(f_nl, pt, delta=1e-4)
    H_sym = np.array(sym_hess.subs({x_s: pt[0], y_s: pt[1]}).tolist(), dtype=np.float64)
    assert np.allclose(H_num, H_num.T, atol=1e-12)
    assert np.allclose(H_num, H_sym, atol=1e-6)


# ---------------------------------------------------------------------------
# 3. Kiểm chứng tự động toàn bộ bảng đạo hàm cơ bản (< 1e-6)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 42])
def test_derivative_table_automated(seed: int):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=4)
    a = rng.normal(size=4)
    b = rng.normal(size=4)
    A_sq = rng.normal(size=(4, 4))
    A_rect = rng.normal(size=(3, 4))
    b_rect = rng.normal(size=3)

    X_rect = rng.normal(size=(3, 2))
    A_tr = rng.normal(size=(2, 3))
    A_xtax = rng.normal(size=(3, 3))
    a_m = rng.normal(size=3)
    b_n = rng.normal(size=2)
    A_trb = rng.normal(size=(3, 4))
    B_trb = rng.normal(size=(2, 4))
    A_frob = rng.normal(size=(4, 3))
    B_frob = rng.normal(size=(4, 2))
    X_sq = rng.normal(size=(3, 3)) + 3.0 * np.eye(3)

    table = [
        ("a^T x", ch3.grad_linear(a), ch3.numerical_gradient_central(lambda v: float(a @ v), x)),
        ("A x", ch3.grad_linear_map(A_rect), ch3.numerical_jacobian(lambda v: A_rect @ v, x)),
        ("x^T A x", ch3.grad_quadratic(A_sq, x), ch3.numerical_gradient_central(lambda v: float(v @ A_sq @ v), x)),
        ("||x||_2^2", ch3.grad_norm_sq(x), ch3.numerical_gradient_central(lambda v: float(v @ v), x)),
        (
            "||Ax - b||_2^2",
            ch3.grad_least_squares(A_rect, x, b_rect),
            ch3.numerical_gradient_central(lambda v: float(np.sum((A_rect @ v - b_rect) ** 2)), x),
        ),
        (
            "(a^T x)(x^T b)",
            ch3.grad_bilinear_vec(a, x, b),
            ch3.numerical_gradient_central(lambda v: float((a @ v) * (v @ b)), x),
        ),
        ("trace(X)", ch3.grad_trace_x(X_sq), ch3.numerical_gradient_central(lambda M: float(np.trace(M)), X_sq)),
        (
            "trace(A X)",
            ch3.grad_trace_ax(A_tr),
            ch3.numerical_gradient_central(lambda M: float(np.trace(A_tr @ M)), X_rect),
        ),
        (
            "trace(X^T A X)",
            ch3.grad_trace_xtax(A_xtax, X_rect),
            ch3.numerical_gradient_central(lambda M: float(np.trace(M.T @ A_xtax @ M)), X_rect),
        ),
        (
            "trace(A^T X B)",
            ch3.grad_trace_axb(A_trb, B_trb),
            ch3.numerical_gradient_central(lambda M: float(np.trace(A_trb.T @ M @ B_trb)), X_rect),
        ),
        ("a^T X b", ch3.grad_bilinear(a_m, b_n), ch3.numerical_gradient_central(lambda M: float(a_m @ M @ b_n), X_rect)),
        ("||X||_F^2", ch3.grad_frobenius_sq(X_rect), ch3.numerical_gradient_central(lambda M: float(np.sum(M * M)), X_rect)),
        (
            "||A X - B||_F^2",
            ch3.grad_frobenius_axb(A_frob, X_rect, B_frob),
            ch3.numerical_gradient_central(lambda M: float(np.sum((A_frob @ M - B_frob) ** 2)), X_rect),
        ),
        ("det(X)", ch3.grad_det(X_sq), ch3.numerical_gradient_central(lambda M: float(np.linalg.det(M)), X_sq)),
    ]

    for name, g_exact, g_num in table:
        rel_err = np.linalg.norm(g_exact - g_num) / max(1.0, np.linalg.norm(g_exact))
        assert rel_err < 1e-6, f"{name} có sai số tương đối {rel_err:.3e} >= 1e-6"

    # Kiểm chứng biên det(X) suy biến ném ValueError và công thức đúng det(X)*(X^-1)^T trên ma trận không đối xứng
    X_asym = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert np.allclose(ch3.grad_det(X_asym), np.array([[4.0, -3.0], [-2.0, 1.0]]), atol=1e-12)
    with pytest.raises(ValueError):
        ch3.grad_det(np.array([[1.0, 2.0], [2.0, 4.0]]))


# ---------------------------------------------------------------------------
# 4. Quy tắc tích & Quy tắc chuỗi (VD10 & VD11 trang 44-45)
# ---------------------------------------------------------------------------


def test_product_and_chain_rules_lecture_examples():
    # VD10 trang 44
    f_fn = lambda v: np.array([v[0], v[0] + v[1], v[1]], dtype=np.float64)
    g_fn = lambda v: np.array([v[0], v[0] - v[1], v[1]], dtype=np.float64)
    x = np.array([2.1, -0.9])
    gf = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
    gg = np.array([[1.0, 1.0, 0.0], [0.0, -1.0, 1.0]])
    res_prod = ch3.product_rule_grad(f_fn(x), g_fn(x), gf, gg)
    num_prod = ch3.numerical_gradient_central(lambda v: float(f_fn(v) @ g_fn(v)), x)
    assert np.allclose(res_prod, np.array([4.0 * x[0], 0.0]), atol=1e-12)
    assert np.allclose(res_prod, num_prod, atol=1e-8)

    # VD11 trang 44-45
    f11 = lambda v: np.array([v[1], v[2], v[0]], dtype=np.float64)
    g11 = lambda u: np.array([u[0] + u[2], u[1] - u[2]], dtype=np.float64)
    x11 = np.array([1.2, -0.5, 2.3])
    gf11 = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    gg11 = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]])
    res_chain = ch3.chain_rule_grad(gf11, gg11)
    expected_chain = np.array([[1.0, -1.0], [1.0, 0.0], [0.0, 1.0]])
    num_chain = ch3.numerical_jacobian(lambda v: g11(f11(v)), x11)
    assert np.allclose(res_chain, expected_chain, atol=1e-12)
    assert np.allclose(res_chain, num_chain, atol=1e-8)


# ---------------------------------------------------------------------------
# 5. Khai triển Taylor bậc 1 & bậc 2
# ---------------------------------------------------------------------------


def test_taylor_approx_2d_exact_quadratic_and_convergence():
    # Với đa thức bậc 2 (VD7), Taylor bậc 2 cho kết quả chính xác tuyệt đối
    f_quad = lambda v: float(v[0] ** 2 - 2.0 * v[0] * v[1] + 2.0 * v[1] ** 2)
    x0 = np.array([1.0, -1.0])
    A = np.array([[1.0, -1.0], [-1.0, 2.0]])
    g0 = ch3.grad_quadratic(A, x0)
    H0 = 2.0 * A
    dx = np.array([0.4, -0.3])
    t2 = ch3.taylor_approx_2d(f_quad(x0), g0, H0, dx, order=2)
    assert np.isclose(t2, f_quad(x0 + dx), atol=1e-12)

    t1 = ch3.taylor_approx_2d(f_quad(x0), g0, None, dx, order=1)
    assert np.isclose(t1, f_quad(x0) + float(g0 @ dx), atol=1e-12)

    with pytest.raises(ValueError):
        ch3.taylor_approx_2d(1.0, g0, None, dx, order=2)
    with pytest.raises(ValueError):
        ch3.taylor_approx_2d(1.0, g0, H0, dx, order=3)


# ---------------------------------------------------------------------------
# 6. Bài tập tự đặt (Cơ bản & Ứng dụng ML liên kết Chương 2)
# ---------------------------------------------------------------------------


def test_self_authored_ex1_matrix_and_composite():
    rng = np.random.default_rng(15)
    X0 = np.array([[2.0, -0.5, 1.0], [0.3, 1.8, -0.4], [-0.2, 0.7, 2.5]])
    A0, B0, C0 = rng.normal(size=(3, 3)), rng.normal(size=(3, 3)), rng.normal(size=(3, 3))
    _, g_mat = ex1_matrix_and_composite.matrix_3x3_objective_and_grad(X0, A0, B0, C0)
    g_mat_num = ch3.numerical_gradient_central(
        lambda M: ex1_matrix_and_composite.matrix_3x3_objective_and_grad(M, A0, B0, C0)[0], X0
    )
    assert np.linalg.norm(g_mat - g_mat_num) / np.linalg.norm(g_mat) < 1e-7

    x_in = rng.normal(size=3)
    W1 = rng.normal(size=(4, 3))
    b1 = rng.normal(size=4)
    W2 = rng.normal(size=(2, 4))
    b2 = rng.normal(size=2)
    y_t = rng.normal(size=2)
    _, g_mlp = ex1_matrix_and_composite.composite_mlp_loss_and_grad(x_in, W1, b1, W2, b2, y_t)
    g_mlp_num = ch3.numerical_gradient_central(
        lambda v: ex1_matrix_and_composite.composite_mlp_loss_and_grad(v, W1, b1, W2, b2, y_t)[0], x_in
    )
    assert np.linalg.norm(g_mlp - g_mlp_num) / np.linalg.norm(g_mlp) < 1e-7


def test_self_authored_ex2_ml_losses_and_ch2_pd():
    rng = np.random.default_rng(77)
    X = rng.normal(size=(30, 4))
    y_reg = X @ np.array([1.0, -1.5, 0.5, 2.0]) + 0.1 * rng.normal(size=30)
    w = rng.normal(size=4)

    g_r = ex2_ml_loss_gradients.ridge_grad(X, y_reg, w, reg_lambda=0.5)
    g_r_num = ch3.numerical_gradient_central(lambda u: ex2_ml_loss_gradients.ridge_loss(X, y_reg, u, 0.5), w)
    assert np.linalg.norm(g_r - g_r_num) / np.linalg.norm(g_r) < 1e-7

    H_r = ex2_ml_loss_gradients.ridge_hessian(X, reg_lambda=0.5)
    assert ch2.is_positive_definite_sylvester(H_r) is True
    w_opt = ex2_ml_loss_gradients._solve_cholesky(H_r, 2.0 * (X.T @ y_reg))
    assert np.allclose(w_opt, np.linalg.solve(H_r, 2.0 * (X.T @ y_reg)), atol=1e-10)
    assert ch2.norm_linf(ex2_ml_loss_gradients.ridge_grad(X, y_reg, w_opt, 0.5)) < 1e-10

    y_bin = (rng.uniform(size=30) > 0.5).astype(np.float64)
    g_l = ex2_ml_loss_gradients.logistic_grad(X, y_bin, w, reg_lambda=0.2)
    g_l_num = ch3.numerical_gradient_central(lambda u: ex2_ml_loss_gradients.logistic_loss(X, y_bin, u, 0.2), w)
    H_l = ex2_ml_loss_gradients.logistic_hessian(X, w, reg_lambda=0.2)
    H_l_num = ch3.numerical_hessian(lambda u: ex2_ml_loss_gradients.logistic_loss(X, y_bin, u, 0.2), w)
    assert np.linalg.norm(g_l - g_l_num) / np.linalg.norm(g_l) < 1e-7
    assert np.max(np.abs(H_l - H_l_num)) < 1e-6
    assert ch2.is_positive_definite_sylvester(H_l) is True


# ---------------------------------------------------------------------------
# Bảng đạo hàm: oracle độc lập bằng SymPy (không dùng đạo hàm số tự cài)
# ---------------------------------------------------------------------------


def _symbols(name, shape):
    return sp.Matrix(shape[0], shape[1], lambda i, j: sp.Symbol(f"{name}_{i}_{j}", real=True))


def _sym_grad(expr, var, value):
    point = {var[i, j]: value[i, j] for i in range(var.rows) for j in range(var.cols)}
    grad = var.applyfunc(lambda s: sp.diff(expr, s))
    return np.array(grad.subs(point).tolist(), dtype=np.float64)


def test_derivative_table_against_sympy():
    rng = np.random.default_rng(5)
    r = lambda *shape: rng.integers(-3, 4, size=shape).astype(np.float64)
    M = lambda a: sp.Matrix(a.tolist())

    a, b, x = r(3), r(3), r(3)
    S, R, br = r(3, 3), r(2, 3), r(2)
    X = r(3, 2)
    A_tr, A_xx, am, bn = r(2, 3), r(3, 3), r(3), r(2)
    A_t, B_t, A_f, B_f = r(3, 4), r(2, 4), r(4, 3), r(4, 2)
    Xsq = r(3, 3) + 9.0 * np.eye(3)

    v = _symbols("v", (3, 1))
    W = _symbols("W", (3, 2))
    Z = _symbols("Z", (3, 3))
    av, bv, amv, bnv = M(a[:, None]), M(b[:, None]), M(am[:, None]), M(bn[:, None])
    sq = lambda m: sum(e**2 for e in m)

    scalar_cases = [
        ("a^T x", ch3.grad_linear(a), (av.T * v)[0], v, x[:, None]),
        ("x^T A x", ch3.grad_quadratic(S, x), (v.T * M(S) * v)[0], v, x[:, None]),
        ("||x||^2", ch3.grad_norm_sq(x), sq(v), v, x[:, None]),
        ("||Ax-b||^2", ch3.grad_least_squares(R, x, br), sq(M(R) * v - M(br[:, None])), v, x[:, None]),
        ("a^T x x^T b", ch3.grad_bilinear_vec(a, x, b), (av.T * v)[0] * (v.T * bv)[0], v, x[:, None]),
        ("trace(X)", ch3.grad_trace_x(Xsq), Z.trace(), Z, Xsq),
        ("trace(AX)", ch3.grad_trace_ax(A_tr), (M(A_tr) * W).trace(), W, X),
        ("trace(X^T A X)", ch3.grad_trace_xtax(A_xx, X), (W.T * M(A_xx) * W).trace(), W, X),
        ("trace(A^T X B)", ch3.grad_trace_axb(A_t, B_t), (M(A_t).T * W * M(B_t)).trace(), W, X),
        ("a^T X b", ch3.grad_bilinear(am, bn), (amv.T * W * bnv)[0], W, X),
        ("||X||_F^2", ch3.grad_frobenius_sq(X), sq(W), W, X),
        ("||AX-B||_F^2", ch3.grad_frobenius_axb(A_f, X, B_f), sq(M(A_f) * W - M(B_f)), W, X),
        ("det(X)", ch3.grad_det(Xsq), Z.det(), Z, Xsq),
    ]
    for name, got, expr, var, value in scalar_cases:
        expected = _sym_grad(expr, var, value).reshape(np.shape(got))
        assert np.allclose(got, expected, rtol=1e-10, atol=1e-10), name

    # Ax: Jacobian bố trí mẫu số = chuyển vị của Jacobian SymPy
    jac = (M(R) * v).jacobian(v).T
    assert np.array_equal(ch3.grad_linear_map(R), np.array(jac.tolist(), dtype=np.float64))


@pytest.mark.parametrize("order,expected_slope", [(1, 2.0), (2, 3.0)])
def test_taylor_error_convergence_order(order, expected_slope):
    f = lambda v: float(np.exp(v[0]) * np.sin(v[1]))
    x0 = np.array([0.3, 0.7])
    e, s, c = np.exp(0.3), np.sin(0.7), np.cos(0.7)
    g = np.array([e * s, e * c])
    H = np.array([[e * s, e * c], [e * c, -e * s]])
    errors = [
        abs(f(x0 + h) - ch3.taylor_approx_2d(f(x0), g, H, h, order=order))
        for h in (np.array([1.0, 0.8]) * t for t in (1e-1, 1e-2))
    ]
    assert np.isclose(np.log10(errors[0] / errors[1]), expected_slope, atol=0.2)
# ---------------------------------------------------------------------------
# 7. Bổ sung ca biên & đối chiếu SymPy cho ex1
# ---------------------------------------------------------------------------

def test_numerical_gradient_forward_2d_and_edge_cases():
    X = np.array([[1.2, -0.7], [0.5, 2.1], [-1.1, 0.4]], dtype=np.float64)
    X_orig = X.copy()
    g_fwd = ch3.numerical_gradient_forward(lambda M: float(np.sum(M * M)), X, delta=1e-6)
    assert np.array_equal(X, X_orig)
    assert g_fwd.shape == X.shape
    assert np.linalg.norm(g_fwd - 2.0 * X) / np.linalg.norm(2.0 * X) < 1e-4

    # Biên rỗng / 0D / NaN / inf
    for bad_x in [np.array([]), np.array(2.0)]:
        with pytest.raises(ValueError):
            ch3.numerical_gradient_central(lambda v: float(np.sum(v)), bad_x)
        with pytest.raises(ValueError):
            ch3.numerical_hessian(lambda v: float(np.sum(v)), bad_x)

    with pytest.raises(ValueError):
        ch3.numerical_gradient_forward(lambda v: np.nan, np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        ch3.numerical_hessian(lambda v: float(v ** 2), np.array([1.0]), delta=0.0)
    with pytest.raises(ValueError):
        ch3.numerical_jacobian(lambda v: float(v.sum()), np.array([1.0]))  # trả 0D thay vì 1D

def test_product_chain_and_grad_det_tol_edge_cases():
    with pytest.raises(ValueError):
        ch3.product_rule_grad(np.ones(2), np.ones(3), np.ones((2, 2)), np.ones((2, 2)))
    with pytest.raises(ValueError):
        ch3.chain_rule_grad(np.ones((3, 2)), np.ones((4, 1)))

    # grad_det nhận tham số tol theo spec 3.2.14
    X_small = np.array([[1e-5, 0.0], [0.0, 1e-5]])
    with pytest.raises(ValueError):
        ch3.grad_det(X_small, tol=1e-9)
    assert np.allclose(ch3.grad_det(X_small, tol=1e-12), np.array([[1e-5, 0.0], [0.0, 1e-5]]), atol=1e-12)


def test_self_authored_ex1_composite_matches_sympy():
    rng = np.random.default_rng(15)
    x_in = rng.normal(size=3)
    W1 = rng.normal(size=(4, 3))
    b1 = rng.normal(size=4)
    W2 = rng.normal(size=(2, 4))
    b2 = rng.normal(size=2)
    y_t = rng.normal(size=2)

    _, g_mlp = ex1_matrix_and_composite.composite_mlp_loss_and_grad(x_in, W1, b1, W2, b2, y_t)

    v = _symbols("v", (3, 1))
    z1 = sp.Matrix(W1.tolist()) * v + sp.Matrix(b1[:, None].tolist())
    a1 = z1.applyfunc(sp.tanh)
    diff = sp.Matrix(W2.tolist()) * a1 + sp.Matrix(b2[:, None].tolist()) - sp.Matrix(y_t[:, None].tolist())
    expr = sum(e**2 for e in diff)
    g_sym = _sym_grad(expr, v, x_in[:, None]).reshape(-1)
    assert np.allclose(g_mlp, g_sym, rtol=1e-10, atol=1e-10)
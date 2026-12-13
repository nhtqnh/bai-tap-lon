"""Minh họa ví dụ bài giảng Chương 3 và kiểm chứng tự động bảng đạo hàm cơ bản."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlmath import ch1, ch2, ch3


def run_lecture_examples() -> None:
    """Chạy các ví dụ mẫu VD7–VD11 trong giáo trình Chương 3."""
    print("=== 1. VD7 (trang 42): Gradient & Hessian của f(x1, x2) = x1^2 - 2*x1*x2 + 2*x2^2 ===")
    f7 = lambda x: float(x[0] ** 2 - 2.0 * x[0] * x[1] + 2.0 * x[1] ** 2)
    x7 = np.array([1.5, -2.0])
    A7 = np.array([[1.0, -1.0], [-1.0, 2.0]])
    g7_exact = ch3.grad_quadratic(A7, x7)
    g7_num = ch3.numerical_gradient_central(f7, x7)
    H7_exact = np.array([[2.0, -2.0], [-2.0, 4.0]])
    H7_num = ch3.numerical_hessian(f7, x7)
    print(f"grad giai tich = {g7_exact}, grad so = {g7_num}, sai so = {np.max(np.abs(g7_exact - g7_num)):.3e}")
    print(f"Hessian sai so max = {np.max(np.abs(H7_exact - H7_num)):.3e}")

    print("\n=== 2. VD8 (trang 43): f(X) = ||X||_F^2 trên R^{2x3} ===")
    X8 = np.array([[1.0, -2.0, 0.5], [3.0, 4.0, -1.5]])
    f8 = lambda X: float(np.sum(X * X))
    g8_exact = ch3.grad_frobenius_sq(X8)
    g8_num = ch3.numerical_gradient_central(f8, X8)
    print(f"||grad_exact - grad_num||_max = {np.max(np.abs(g8_exact - g8_num)):.3e}")

    print("\n=== 3. VD9 (trang 43): Jacobian bố trí mẫu số của f(x, y) = (x + y, x*y, x - y) ===")
    f9 = lambda v: np.array([v[0] + v[1], v[0] * v[1], v[0] - v[1]], dtype=np.float64)
    x9 = np.array([2.0, -3.0])
    J9_exact = np.array([[1.0, x9[1], 1.0], [1.0, x9[0], -1.0]])
    J9_num = ch3.numerical_jacobian(f9, x9)
    print(f"Jacobian (2x3) theo mau so:\n{J9_num}")
    print(f"Sai lech voi giai tich: {np.max(np.abs(J9_exact - J9_num)):.3e}")

    print("\n=== 4. VD10 (trang 44): Quy tắc tích grad(f(X)^T g(X)) ===")
    f10 = lambda v: np.array([v[0], v[0] + v[1], v[1]], dtype=np.float64)
    g10 = lambda v: np.array([v[0], v[0] - v[1], v[1]], dtype=np.float64)
    x10 = np.array([2.5, -1.3])
    gf10 = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])
    gg10 = np.array([[1.0, 1.0, 0.0], [0.0, -1.0, 1.0]])
    prod_exact = ch3.product_rule_grad(f10(x10), g10(x10), gf10, gg10)
    prod_direct = np.array([4.0 * x10[0], 0.0])
    prod_num = ch3.numerical_gradient_central(lambda v: float(f10(v) @ g10(v)), x10)
    print(f"Quy tac tich: {prod_exact} | Truc tiep [4x, 0]: {prod_direct} | Sai lech so: {np.max(np.abs(prod_exact - prod_num)):.3e}")

    print("\n=== 5. VD11 (trang 44-45): Quy tắc chuỗi grad_X g(f(X)) ===")
    f11 = lambda v: np.array([v[1], v[2], v[0]], dtype=np.float64)
    g11 = lambda u: np.array([u[0] + u[2], u[1] - u[2]], dtype=np.float64)
    x11 = np.array([1.2, -0.7, 3.4])
    grad_f11 = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    grad_g11 = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]])
    chain_exact = ch3.chain_rule_grad(grad_f11, grad_g11)
    chain_num = ch3.numerical_jacobian(lambda v: g11(f11(v)), x11)
    print(f"Quy tac chuoi (3x2):\n{chain_exact}")
    print(f"Sai lech voi Jacobian so: {np.max(np.abs(chain_exact - chain_num)):.3e}")


def verify_derivative_table(seed: int = 7) -> list[tuple[str, float]]:
    """Kiểm tra tự động toàn bộ bảng đạo hàm cơ bản (trang 49) với đạo hàm số."""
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
    a_mat = rng.normal(size=3)
    b_mat = rng.normal(size=2)
    A_trb = rng.normal(size=(3, 4))
    B_trb = rng.normal(size=(2, 4))
    A_frob = rng.normal(size=(4, 3))
    B_frob = rng.normal(size=(4, 2))
    X_sq = np.array([[3.0, 1.0, -0.5], [0.5, 2.5, 1.0], [-1.0, 0.2, 4.0]])

    cases: list[tuple[str, np.ndarray, np.ndarray]] = [
        (
            "a^T x",
            ch3.grad_linear(a),
            ch3.numerical_gradient_central(lambda v: float(a @ v), x),
        ),
        (
            "A x (Jacobian)",
            ch3.grad_linear_map(A_rect),
            ch3.numerical_jacobian(lambda v: A_rect @ v, x),
        ),
        (
            "x^T A x",
            ch3.grad_quadratic(A_sq, x),
            ch3.numerical_gradient_central(lambda v: float(v @ A_sq @ v), x),
        ),
        (
            "||x||_2^2",
            ch3.grad_norm_sq(x),
            ch3.numerical_gradient_central(lambda v: float(v @ v), x),
        ),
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
        (
            "trace(X)",
            ch3.grad_trace_x(X_sq),
            ch3.numerical_gradient_central(lambda M: float(ch2.matrix_trace(M)), X_sq),
        ),
        (
            "trace(A X)",
            ch3.grad_trace_ax(A_tr),
            ch3.numerical_gradient_central(lambda M: float(ch2.matrix_trace(A_tr @ M)), X_rect),
        ),
        (
            "trace(X^T A X)",
            ch3.grad_trace_xtax(A_xtax, X_rect),
            ch3.numerical_gradient_central(lambda M: float(ch2.matrix_trace(M.T @ A_xtax @ M)), X_rect),
        ),
        (
            "trace(A^T X B)",
            ch3.grad_trace_axb(A_trb, B_trb),
            ch3.numerical_gradient_central(lambda M: float(ch2.matrix_trace(A_trb.T @ M @ B_trb)), X_rect),
        ),
        (
            "a^T X b",
            ch3.grad_bilinear(a_mat, b_mat),
            ch3.numerical_gradient_central(lambda M: float(a_mat @ M @ b_mat), X_rect),
        ),
        (
            "||X||_F^2",
            ch3.grad_frobenius_sq(X_rect),
            ch3.numerical_gradient_central(lambda M: float(np.sum(M * M)), X_rect),
        ),
        (
            "||A X - B||_F^2",
            ch3.grad_frobenius_axb(A_frob, X_rect, B_frob),
            ch3.numerical_gradient_central(lambda M: float(np.sum((A_frob @ M - B_frob) ** 2)), X_rect),
        ),
        (
            "det(X)",
            ch3.grad_det(X_sq),
            ch3.numerical_gradient_central(lambda M: ch1.det_gauss(M), X_sq),
        ),
    ]

    print("\n=== 6. Kiểm tra bảng đạo hàm cơ bản (14 công thức) ===")
    summary: list[tuple[str, float]] = []
    for name, g_exact, g_num in cases:
        rel_err = float(ch2.norm_frobenius(np.atleast_2d(g_exact - g_num)) / max(1.0, ch2.norm_frobenius(np.atleast_2d(g_exact))))
        print(f"  {name:<18} | sai so tuong doi = {rel_err:.3e}")
        summary.append((name, rel_err))
    return summary


if __name__ == "__main__":
    run_lecture_examples()
    verify_derivative_table()

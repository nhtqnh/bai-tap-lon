"""Bài tự đặt 1 (Cơ bản — Chương 3): Hàm biến ma trận 3x3 và hàm hợp nhiều lớp.

Phần A (Hàm ma trận 3x3):
    f(X) = 0.5 * ||A X - B||_F^2 + alpha * trace(X^T C X) + beta * det(X), với X in R^{3x3} khả nghịch.
    Gradient giải tích:
        grad_X f(X) = A^T (A X - B) + alpha * (C + C^T) X + beta * det(X) * (X^-1)^T.

Phần B (Hàm hợp 2 tầng — Quy tắc chuỗi bố trí mẫu số):
    z1 = W1 x + b1  (R^3 -> R^4)
    a1 = tanh(z1)   (R^4 -> R^4)
    z2 = W2 a1 + b2 (R^4 -> R^2)
    L(x) = ||z2 - y||_2^2.
    Tính grad_x L = (grad_x z1) @ (grad_z1 a1) @ (grad_a1 z2) @ (grad_z2 L).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlmath import ch1, ch2, ch3


def matrix_3x3_objective_and_grad(
    X: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    alpha: float = 0.3,
    beta: float = 0.2,
) -> tuple[float, np.ndarray]:
    """Tính giá trị và gradient giải tích của hàm ma trận 3x3 bằng các hàm bảng đạo hàm `mlmath.ch3`."""
    diff = A @ X - B
    val = 0.5 * float(np.sum(diff * diff)) + alpha * ch2.matrix_trace(X.T @ C @ X) + beta * ch1.det_gauss(X)
    grad = (
        0.5 * ch3.grad_frobenius_axb(A, X, B)
        + alpha * ch3.grad_trace_xtax(C, X)
        + beta * ch3.grad_det(X)
    )
    return val, grad


def composite_mlp_loss_and_grad(
    x: np.ndarray,
    W1: np.ndarray,
    b1: np.ndarray,
    W2: np.ndarray,
    b2: np.ndarray,
    y: np.ndarray,
) -> tuple[float, np.ndarray]:
    """Tính loss và gradient theo quy tắc chuỗi bố trí mẫu số cho mạng 2 tầng."""
    z1 = W1 @ x + b1
    a1 = np.tanh(z1)
    z2 = W2 @ a1 + b2
    loss = float(np.sum((z2 - y) ** 2))

    # Các Jacobian bố trí mẫu số:
    grad_x_z1 = ch3.grad_linear_map(W1)             # (3, 4)
    grad_z1_a1 = np.diag(1.0 - a1 * a1)             # (4, 4)
    grad_a1_z2 = ch3.grad_linear_map(W2)            # (4, 2)
    grad_z2_loss = ch3.grad_norm_sq(z2 - y)         # (2,)

    grad_x_a1 = ch3.chain_rule_grad(grad_x_z1, grad_z1_a1)
    grad_x_z2 = ch3.chain_rule_grad(grad_x_a1, grad_a1_z2)
    grad_x_loss = ch3.chain_rule_grad(grad_x_z2, grad_z2_loss)
    return loss, grad_x_loss


if __name__ == "__main__":
    rng = np.random.default_rng(10)
    X0 = np.array([[2.0, -0.5, 1.0], [0.3, 1.8, -0.4], [-0.2, 0.7, 2.5]])
    A0 = rng.normal(size=(3, 3))
    B0 = rng.normal(size=(3, 3))
    C0 = rng.normal(size=(3, 3))

    _, g_mat_exact = matrix_3x3_objective_and_grad(X0, A0, B0, C0)
    g_mat_num = ch3.numerical_gradient_central(
        lambda M: matrix_3x3_objective_and_grad(M, A0, B0, C0)[0], X0
    )
    rel_mat = ch2.norm_frobenius(g_mat_exact - g_mat_num) / ch2.norm_frobenius(g_mat_exact)

    x_in = rng.normal(size=3)
    W1 = rng.normal(size=(4, 3))
    b1 = rng.normal(size=4)
    W2 = rng.normal(size=(2, 4))
    b2 = rng.normal(size=2)
    y_t = rng.normal(size=2)

    _, g_mlp_exact = composite_mlp_loss_and_grad(x_in, W1, b1, W2, b2, y_t)
    g_mlp_num = ch3.numerical_gradient_central(
        lambda v: composite_mlp_loss_and_grad(v, W1, b1, W2, b2, y_t)[0], x_in
    )
    rel_mlp = ch2.norm_l2(g_mlp_exact - g_mlp_num) / ch2.norm_l2(g_mlp_exact)

    print("=== Bài tự đặt 1: Hàm ma trận 3x3 & Hàm hợp nhiều lớp ===")
    print(f"Phan A (ma tran 3x3) sai so tuong doi: {rel_mat:.3e}")
    print(f"Phan B (ham hop 2 tang) sai so tuong doi: {rel_mlp:.3e}")

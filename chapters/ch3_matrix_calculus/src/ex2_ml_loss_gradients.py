"""Bài tự đặt 2 (Ứng dụng ML — Chương 3): Gradient, Hessian của hàm mất mát Ridge & Logistic Regression.

Kết hợp liên chương:
    - Dùng `mlmath.ch3` tính gradient & Hessian giải tích và kiểm tra bằng `numerical_gradient_central`, `numerical_hessian`.
    - Dùng `mlmath.ch2.is_positive_definite_sylvester` và `mlmath.ch2.cholesky_decomposition`
      để kiểm tra Hessian xác định dương (tính lồi chặt) và giải nghiệm tối ưu Ridge bằng Cholesky.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlmath import ch2, ch3


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Hàm sigmoid ổn định số học cho mảng 1D."""
    z_clip = np.clip(z, -500.0, 500.0)
    return np.where(
        z_clip >= 0.0,
        1.0 / (1.0 + np.exp(-z_clip)),
        np.exp(z_clip) / (1.0 + np.exp(z_clip)),
    )


def _solve_cholesky(A: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Giải hệ A x = b với A xác định dương bằng Cholesky A = L L^T từ `mlmath.ch2`."""
    L = ch2.cholesky_decomposition(A)
    n = L.shape[0]
    # Thế xuôi L y = b
    y = np.zeros(n, dtype=np.float64)
    for i in range(n):
        y[i] = (b[i] - float(np.sum(L[i, :i] * y[:i]))) / L[i, i]
    # Thế ngược L^T x = y
    x = np.zeros(n, dtype=np.float64)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - float(np.sum(L[i + 1 :, i] * x[i + 1 :]))) / L[i, i]
    return x


def ridge_loss(X: np.ndarray, y: np.ndarray, w: np.ndarray, reg_lambda: float = 0.5) -> float:
    """Hàm mất mát hồi quy Ridge: L(w) = ||X w - y||_2^2 + lambda * ||w||_2^2."""
    resid = X @ w - y
    return float(np.sum(resid * resid) + reg_lambda * np.sum(w * w))


def ridge_grad(X: np.ndarray, y: np.ndarray, w: np.ndarray, reg_lambda: float = 0.5) -> np.ndarray:
    """Gradient giải tích: 2 X^T (X w - y) + 2 lambda w."""
    return ch3.grad_least_squares(X, w, y) + reg_lambda * ch3.grad_norm_sq(w)


def ridge_hessian(X: np.ndarray, reg_lambda: float = 0.5) -> np.ndarray:
    """Hessian giải tích: H = 2 X^T X + 2 lambda I."""
    d = X.shape[1]
    return 2.0 * (X.T @ X) + 2.0 * reg_lambda * np.eye(d, dtype=np.float64)


def logistic_loss(X: np.ndarray, y: np.ndarray, w: np.ndarray, reg_lambda: float = 0.1) -> float:
    """Hàm mất mát hồi quy Logistic nhị phân có L2:
    L(w) = -(1/n) * sum(y_i log(p_i) + (1 - y_i) log(1 - p_i)) + (lambda / 2) ||w||_2^2.
    """
    n = X.shape[0]
    z = X @ w
    # log(1 + exp(z)) - y * z ổn định số học
    loss_vec = np.logaddexp(0.0, z) - y * z
    return float(np.sum(loss_vec) / float(n) + 0.5 * reg_lambda * np.sum(w * w))


def logistic_grad(X: np.ndarray, y: np.ndarray, w: np.ndarray, reg_lambda: float = 0.1) -> np.ndarray:
    """Gradient giải tích: (1/n) X^T (sigmoid(X w) - y) + lambda w."""
    n = X.shape[0]
    p = _sigmoid(X @ w)
    return (X.T @ (p - y)) / float(n) + reg_lambda * w


def logistic_hessian(X: np.ndarray, w: np.ndarray, reg_lambda: float = 0.1) -> np.ndarray:
    """Hessian giải tích: (1/n) X^T diag(p * (1 - p)) X + lambda I."""
    n, d = X.shape
    p = _sigmoid(X @ w)
    weights = p * (1.0 - p)
    Xw = X * weights[:, None]
    return (X.T @ Xw) / float(n) + reg_lambda * np.eye(d, dtype=np.float64)


if __name__ == "__main__":
    rng = np.random.default_rng(2026)
    X_reg = rng.normal(size=(40, 4))
    w_true = np.array([1.5, -2.0, 0.7, 3.0])
    y_reg = X_reg @ w_true + 0.2 * rng.normal(size=40)
    w0 = rng.normal(size=4)

    g_ridge_exact = ridge_grad(X_reg, y_reg, w0, reg_lambda=0.5)
    g_ridge_num = ch3.numerical_gradient_central(lambda w: ridge_loss(X_reg, y_reg, w, 0.5), w0)
    H_ridge = ridge_hessian(X_reg, reg_lambda=0.5)
    H_ridge_pd = ch2.is_positive_definite_sylvester(H_ridge)
    w_opt = _solve_cholesky(H_ridge, 2.0 * (X_reg.T @ y_reg))
    grad_at_opt = ridge_grad(X_reg, y_reg, w_opt, reg_lambda=0.5)

    print("=== Bài tự đặt 2A: Ridge Regression ===")
    print(f"Sai so gradient tuong doi: {np.linalg.norm(g_ridge_exact - g_ridge_num) / np.linalg.norm(g_ridge_exact):.3e}")
    print(f"Hessian xac dinh duong (Sylvester ch2): {H_ridge_pd}")
    print(f"||grad L(w*)||_inf tai nghiem Cholesky: {ch2.norm_linf(grad_at_opt):.3e}")

    y_bin = (rng.uniform(size=40) < _sigmoid(X_reg @ w_true)).astype(np.float64)
    g_log_exact = logistic_grad(X_reg, y_bin, w0, reg_lambda=0.1)
    g_log_num = ch3.numerical_gradient_central(lambda w: logistic_loss(X_reg, y_bin, w, 0.1), w0)
    H_log_exact = logistic_hessian(X_reg, w0, reg_lambda=0.1)
    H_log_num = ch3.numerical_hessian(lambda w: logistic_loss(X_reg, y_bin, w, 0.1), w0)
    H_log_pd = ch2.is_positive_definite_sylvester(H_log_exact)

    print("\n=== Bài tự đặt 2B: Binary Logistic Regression (L2) ===")
    print(f"Sai so gradient tuong doi: {np.linalg.norm(g_log_exact - g_log_num) / np.linalg.norm(g_log_exact):.3e}")
    print(f"Sai so Hessian max: {np.max(np.abs(H_log_exact - H_log_num)):.3e}")
    print(f"Hessian xac dinh duong (Sylvester ch2): {H_log_pd}")

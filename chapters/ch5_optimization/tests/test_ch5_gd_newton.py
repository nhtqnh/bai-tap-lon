"""Kiểm thử đơn vị cho `gradient_descent` và `newton_method` trong `mlmath.ch5`."""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlmath import ch5


def test_gradient_descent_all_strategies_and_momentum():
    # f(x, y) = 0.5 * (x^2 + 4*y^2) - 2*x + 4*y -> x* = [2.0, -1.0]
    f = lambda v: 0.5 * (v[0] ** 2 + 4.0 * v[1] ** 2) - 2.0 * v[0] + 4.0 * v[1]
    grad_f = lambda v: np.array([v[0] - 2.0, 4.0 * v[1] + 4.0], dtype=np.float64)
    x0 = np.array([-3.0, 3.0], dtype=np.float64)
    x0_orig = x0.copy()
    expected = np.array([2.0, -1.0])

    x_fix, hist_fix = ch5.gradient_descent(f, grad_f, x0, lr=0.1, max_iter=500, tol=1e-7, strategy="fixed")
    x_dec, _ = ch5.gradient_descent(f, grad_f, x0, lr=0.2, max_iter=1000, tol=1e-6, strategy="decay")
    x_bt, hist_bt = ch5.gradient_descent(f, grad_f, x0, lr=1.0, max_iter=200, tol=1e-7, strategy="backtracking")
    x_mom, _ = ch5.gradient_descent(
        f, grad_f, x0, lr=0.1, max_iter=500, tol=1e-7, strategy="fixed", momentum=0.7
    )

    assert np.array_equal(x0, x0_orig)
    assert np.allclose(x_fix, expected, atol=1e-5)
    assert np.allclose(x_dec, expected, atol=1e-4)
    assert np.allclose(x_bt, expected, atol=1e-5)
    assert np.allclose(x_mom, expected, atol=1e-5)
    assert len(hist_fix) >= 2
    # Backtracking (momentum=0) giảm đơn điệu giá trị hàm mục tiêu
    f_vals = [f(pt) for pt in hist_bt]
    assert all(f_vals[i + 1] <= f_vals[i] + 1e-12 for i in range(len(f_vals) - 1))


def test_newton_method_quadratic_one_step_and_rosenbrock():
    # Hàm bậc hai lồi chặt -> hội tụ đúng sau 1 bước
    f_q = lambda v: 0.5 * (v[0] ** 2 + 4.0 * v[1] ** 2) - 2.0 * v[0] + 4.0 * v[1]
    g_q = lambda v: np.array([v[0] - 2.0, 4.0 * v[1] + 4.0], dtype=np.float64)
    h_q = lambda v: np.array([[1.0, 0.0], [0.0, 4.0]], dtype=np.float64)
    x_opt, hist = ch5.newton_method(f_q, g_q, h_q, np.array([-5.0, 7.0]))
    assert np.allclose(x_opt, np.array([2.0, -1.0]), atol=1e-10)
    assert len(hist) == 2

    # Hàm Rosenbrock: f(x, y) = (1 - x)^2 + 100*(y - x^2)^2 -> x* = [1.0, 1.0]
    f_r = lambda v: (1.0 - v[0]) ** 2 + 100.0 * (v[1] - v[0] ** 2) ** 2
    g_r = lambda v: np.array(
        [-2.0 * (1.0 - v[0]) - 400.0 * v[0] * (v[1] - v[0] ** 2), 200.0 * (v[1] - v[0] ** 2)],
        dtype=np.float64,
    )
    h_r = lambda v: np.array(
        [[2.0 - 400.0 * v[1] + 1200.0 * v[0] ** 2, -400.0 * v[0]], [-400.0 * v[0], 200.0]],
        dtype=np.float64,
    )
    x_ros, hist_ros = ch5.newton_method(f_r, g_r, h_r, np.array([-1.2, 1.0]), max_iter=100, tol=1e-9)
    assert np.allclose(x_ros, np.array([1.0, 1.0]), atol=1e-7)
    assert len(hist_ros) < 50


def test_gd_and_newton_invalid_inputs_raise():
    f = lambda v: float(np.sum(v ** 2))
    g = lambda v: 2.0 * v
    h_sing = lambda v: np.zeros((2, 2), dtype=np.float64)

    with pytest.raises(ValueError):
        ch5.gradient_descent(f, g, np.array([1.0, 2.0]), lr=-0.1)
    with pytest.raises(ValueError):
        ch5.gradient_descent(f, g, np.array([1.0, 2.0]), strategy="unknown")
    with pytest.raises(ValueError):
        ch5.gradient_descent(f, g, np.array([1.0, 2.0]), momentum=1.0)
    with pytest.raises(ValueError):
        ch5.newton_method(f, g, h_sing, np.array([1.0, 2.0]))

"""Kiểm thử đơn vị cho kiểm tra tính lồi (ch2 + ch3 + ch5) và giải LP trong `mlmath.ch5`."""

import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import linprog

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlmath import ch2, ch3, ch5


# ---------------------------------------------------------------------------
# 1. Kiểm thử hàm phụ trợ ch3.numerical_hessian & ch2.is_positive_definite_sylvester
# ---------------------------------------------------------------------------


def test_numerical_hessian_and_sylvester():
    # f(x, y) = x^2 + 3y^2 + xy -> H = [[2, 1], [1, 6]] (xác định dương)
    f_pd = lambda v: v[0] ** 2 + 3.0 * v[1] ** 2 + v[0] * v[1]
    H_pd = ch3.numerical_hessian(f_pd, np.array([1.5, -0.5]))
    assert np.allclose(H_pd, np.array([[2.0, 1.0], [1.0, 6.0]]), atol=1e-6)
    assert ch2.is_positive_definite_sylvester(H_pd) is True

    # f(x, y) = x^2 - y^2 -> H = [[2, 0], [0, -2]] (không xác định dương)
    f_indef = lambda v: v[0] ** 2 - v[1] ** 2
    H_indef = ch3.numerical_hessian(f_indef, np.array([0.0, 0.0]))
    assert np.allclose(H_indef, np.array([[2.0, 0.0], [0.0, -2.0]]), atol=1e-6)
    assert ch2.is_positive_definite_sylvester(H_indef) is False

    # Không đối xứng -> False
    assert ch2.is_positive_definite_sylvester(np.array([[2.0, 1.0], [0.0, 2.0]])) is False
    with pytest.raises(ValueError):
        ch2.is_positive_definite_sylvester(np.ones((2, 3)))
    with pytest.raises(ValueError):
        ch3.numerical_hessian(f_pd, np.array([]))


# ---------------------------------------------------------------------------
# 2. Kiểm tra tính lồi trên 6 hàm (2 lồi thường, 2 lồi chặt, 2 không lồi)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "fn, expected_convex, expected_strict",
    [
        (lambda v: 2.0 * v[0] - 3.0 * v[1] + 5.0, True, False),
        (lambda v: (v[0] + 2.0 * v[1]) ** 2, True, False),
        (lambda v: v[0] ** 2 + 3.0 * v[1] ** 2 + v[0] * v[1], True, True),
        (lambda v: float(np.exp(v[0]) + np.exp(v[1]) + v[0] ** 2 + v[1] ** 2), True, True),
        (lambda v: v[0] ** 2 - v[1] ** 2, False, False),
        (lambda v: float(np.sin(v[0]) + np.cos(v[1])), False, False),
    ],
)
def test_convexity_6_functions_definition_and_hessian(fn, expected_convex: bool, expected_strict: bool):
    bounds = (np.array([-3.0, -3.0]), np.array([3.0, 3.0]))
    rng = np.random.default_rng(2026)
    points = rng.uniform(-2.5, 2.5, size=(12, 2))

    assert ch5.is_convex_by_definition(fn, bounds=bounds, n_trials=400, rng=np.random.default_rng(11)) is expected_convex
    assert ch5.is_convex_by_hessian(fn, points=points) is expected_convex

    # Kiểm tra lồi chặt qua Sylvester trên Hessian
    is_strict = all(
        ch2.is_positive_definite_sylvester(ch3.numerical_hessian(fn, p), tol=1e-6) for p in points
    )
    assert is_strict is expected_strict


def test_convexity_invalid_inputs_raise():
    f = lambda v: float(np.sum(v ** 2))
    with pytest.raises(ValueError):
        ch5.is_convex_by_definition(f, (np.array([2.0]), np.array([1.0])))
    with pytest.raises(ValueError):
        ch5.is_convex_by_definition(f, (np.array([0.0]), np.array([1.0])), n_trials=0)
    with pytest.raises(ValueError):
        ch5.is_convex_by_hessian(f, np.empty((0, 2)))
    with pytest.raises(ValueError):
        ch5.is_convex_by_hessian(f, np.array([[1.0, np.nan]]))


# ---------------------------------------------------------------------------
# 3. Kiểm thử 2 bài toán Quy hoạch tuyến tính thực tế
# ---------------------------------------------------------------------------


def test_lp_publisher_problem_matches_hand_and_scipy():
    c = np.array([-40.0, -30.0])
    A_ub = np.array([[2.0, 1.0], [1.0, 1.0], [1.0, 0.0]])
    b_ub = np.array([100.0, 80.0, 40.0])

    res = ch5.solve_lp_standard(c, A_ub, b_ub)
    oracle = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=(0, None), method="highs")

    assert res["success"] is True
    assert np.allclose(res["x"], np.array([20.0, 60.0]), atol=1e-8)
    assert np.isclose(-res["fun"], 2600.0, atol=1e-8)
    assert np.allclose(res["x"], oracle.x, atol=1e-10)
    # Kiểm tra thỏa ràng buộc A_ub x <= b_ub và x >= 0
    assert np.all(A_ub @ res["x"] <= b_ub + 1e-9)
    assert np.all(res["x"] >= -1e-9)


def test_lp_closed_transportation_matches_hand_and_scipy():
    c = np.array([4.0, 6.0, 8.0, 5.0, 3.0, 6.0])
    A_eq = np.array(
        [
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
        ]
    )
    b_eq = np.array([30.0, 50.0, 20.0, 35.0, 25.0])

    res = ch5.solve_lp_standard(c, A_ub=None, b_ub=None, A_eq=A_eq, b_eq=b_eq)
    oracle = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=(0, None), method="highs")

    assert res["success"] is True
    assert np.isclose(res["fun"], 355.0, atol=1e-8)
    assert np.isclose(res["fun"], oracle.fun, atol=1e-10)
    assert np.allclose(A_eq @ res["x"], b_eq, atol=1e-8)
    assert np.all(res["x"] >= -1e-9)


def test_lp_invalid_inputs_raise():
    with pytest.raises(ValueError):
        ch5.solve_lp_standard(np.array([1.0, 2.0]), np.ones((2, 3)), np.ones(2))
    with pytest.raises(ValueError):
        ch5.solve_lp_standard(np.array([1.0, 2.0]), np.ones((2, 2)), None)
    with pytest.raises(ValueError):
        ch5.solve_lp_standard(np.array([]), None, None)

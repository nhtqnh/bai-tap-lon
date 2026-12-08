import sys
from pathlib import Path

import numpy as np
import pytest

# Đảm bảo import được pilot_mul dù chạy `pytest` từ thư mục gốc của repo
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot_mul import matrix_mul


def test_matrix_mul_hand_calculated():
    """Oracle 1: Đối chiếu với ví dụ tính tay (2x3) x (3x2)."""
    A = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    B = np.array([[7.0, 8.0], [9.0, 10.0], [11.0, 12.0]])
    expected = np.array([[58.0, 64.0], [139.0, 154.0]])

    result = matrix_mul(A, B)
    assert result.shape == (2, 2)
    assert np.allclose(result, expected, atol=1e-12)


@pytest.mark.parametrize("m,p,n", [(1, 1, 1), (2, 3, 4), (4, 4, 4), (4, 2, 5)])
def test_matrix_mul_matches_numpy_oracle(m: int, p: int, n: int):
    """Oracle 2: Đối chiếu giá trị với toán tử `@` của NumPy (sai số < 1e-12)."""
    rng = np.random.default_rng(42)
    A = rng.normal(size=(m, p))
    B = rng.normal(size=(p, n))

    expected = A @ B
    result = matrix_mul(A, B)
    assert result.shape == (m, n)
    assert np.allclose(result, expected, atol=1e-12)


def test_matrix_mul_identity_zero_and_associativity():
    """Oracle 3: Tính chất A*I = A, A*0 = 0 và tính kết hợp (AB)C = A(BC)."""
    rng = np.random.default_rng(7)
    A = rng.normal(size=(3, 4))
    B = rng.normal(size=(4, 2))
    C = rng.normal(size=(2, 3))

    assert np.allclose(matrix_mul(A, np.eye(4)), A, atol=1e-12)
    assert np.allclose(matrix_mul(np.eye(3), A), A, atol=1e-12)
    assert np.allclose(matrix_mul(A, np.zeros((4, 2))), np.zeros((3, 2)), atol=1e-12)

    left = matrix_mul(matrix_mul(A, B), C)
    right = matrix_mul(A, matrix_mul(B, C))
    assert np.allclose(left, right, atol=1e-12)


def test_matrix_mul_1x1_vectors_and_immutability():
    """Biên 1: Ma trận 1x1, vector hàng/cột 2D, số âm/0 và không sửa mảng gốc."""
    assert np.allclose(
        matrix_mul(np.array([[3.5]]), np.array([[-2.0]])),
        np.array([[-7.0]]),
        atol=1e-12,
    )

    row_vec = np.array([[1.0, -2.0, 3.0, 0.0]])
    col_vec = np.array([[2.0], [0.5], [-1.0], [4.0]])
    assert np.allclose(matrix_mul(row_vec, col_vec), row_vec @ col_vec, atol=1e-12)
    assert np.allclose(matrix_mul(col_vec, row_vec), col_vec @ row_vec, atol=1e-12)

    A_copy = row_vec.copy()
    B_copy = col_vec.copy()
    _ = matrix_mul(row_vec, col_vec)
    assert np.array_equal(row_vec, A_copy)
    assert np.array_equal(col_vec, B_copy)


def test_matrix_mul_invalid_inputs_raise():
    """Biên 2: Đầu vào lệch chiều hoặc sai số chiều phải báo ValueError."""
    with pytest.raises(ValueError):
        matrix_mul(np.ones((2, 3)), np.ones((2, 2)))

    with pytest.raises(ValueError):
        matrix_mul(np.array([1.0, 2.0]), np.ones((2, 2)))

    with pytest.raises(ValueError):
        matrix_mul(np.ones((2, 2, 2)), np.ones((2, 2)))

"""Kiểm thử đơn vị và đối chiếu oracle cho `mlmath.ch1` (Chương 1)."""

import sys
from pathlib import Path

import numpy as np
import pytest

# Đảm bảo import được `mlmath` dù chạy pytest từ thư mục bất kỳ
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlmath import ch1


# ---------------------------------------------------------------------------
# 1. Các phép toán nền tảng & kiểm tra cấu trúc ma trận
# ---------------------------------------------------------------------------


def test_transpose_and_conjugate_transpose_real_complex():
    A_real = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    A_orig = A_real.copy()
    assert np.allclose(ch1.transpose(A_real), A_real.T, atol=1e-12)
    assert np.allclose(ch1.conjugate_transpose(A_real), A_real.T, atol=1e-12)
    assert np.array_equal(A_real, A_orig)

    A_cplx = np.array([[1 + 2j, 3 - 1j], [0 + 4j, 5 + 0j]])
    assert np.allclose(ch1.transpose(A_cplx), A_cplx.T, atol=1e-12)
    assert np.allclose(ch1.conjugate_transpose(A_cplx), A_cplx.conj().T, atol=1e-12)

    with pytest.raises(ValueError):
        ch1.transpose(np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError):
        ch1.conjugate_transpose(np.ones((2, 2, 2)))


def test_matrix_add_mul_power():
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    B = np.array([[5.0, -1.0], [0.5, 2.0]])
    assert np.allclose(ch1.matrix_add(A, B), A + B, atol=1e-12)
    assert np.allclose(ch1.matrix_mul(A, B), A @ B, atol=1e-12)

    # Lũy thừa: k = 0 -> I_n, k = 1 -> A, k = 5 -> np.linalg.matrix_power
    assert np.allclose(ch1.matrix_power(A, 0), np.eye(2), atol=1e-12)
    assert np.allclose(ch1.matrix_power(A, 1), A, atol=1e-12)
    assert np.allclose(ch1.matrix_power(A, 5), np.linalg.matrix_power(A, 5), atol=1e-10)

    with pytest.raises(ValueError):
        ch1.matrix_add(np.ones((2, 3)), np.ones((3, 2)))
    with pytest.raises(ValueError):
        ch1.matrix_mul(np.ones((2, 3)), np.ones((2, 3)))
    with pytest.raises(ValueError):
        ch1.matrix_power(A, -1)
    with pytest.raises(ValueError):
        ch1.matrix_power(A, True)
    with pytest.raises(ValueError):
        ch1.matrix_power(np.ones((2, 3)), 2)


def test_structural_checks():
    # Bậc thang hàng
    echelon_ok = np.array([[2.0, 1.0, 3.0], [0.0, 0.0, 4.0], [0.0, 0.0, 0.0]])
    echelon_bad_zero_mid = np.array([[1.0, 2.0], [0.0, 0.0], [0.0, 3.0]])
    echelon_bad_same_col = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert ch1.is_echelon(echelon_ok) is True
    assert ch1.is_echelon(np.zeros((3, 4))) is True
    assert ch1.is_echelon(echelon_bad_zero_mid) is False
    assert ch1.is_echelon(echelon_bad_same_col) is False

    # Tam giác trên, tam giác dưới, đường chéo
    U = np.array([[1.0, 2.0, -1.0], [0.0, 3.0, 4.0], [0.0, 0.0, 5.0]])
    L = U.T
    D = np.diag([2.0, -3.0, 0.0])
    assert ch1.is_upper_triangular(U) is True
    assert ch1.is_lower_triangular(U) is False
    assert ch1.is_lower_triangular(L) is True
    assert ch1.is_upper_triangular(L) is False
    assert ch1.is_diagonal(D) is True
    assert ch1.is_diagonal(U) is False

    # Đối xứng & Hermitian
    S = np.array([[1.0, 2.0, -3.0], [2.0, 5.0, 0.0], [-3.0, 0.0, 4.0]])
    H = np.array([[2.0 + 0j, 1.0 - 3j], [1.0 + 3j, -4.0 + 0j]])
    H_bad_diag = np.array([[2.0 + 1j, 1.0 - 3j], [1.0 + 3j, -4.0 + 0j]])
    assert ch1.is_symmetric(S) is True
    assert ch1.is_symmetric(U) is False
    assert ch1.is_hermitian(H) is True
    assert ch1.is_hermitian(H_bad_diag) is False

    with pytest.raises(ValueError):
        ch1.is_symmetric(H)
    with pytest.raises(ValueError):
        ch1.is_diagonal(np.ones((2, 3)))
    with pytest.raises(ValueError):
        ch1.is_echelon(echelon_ok, tol=0.0)


# ---------------------------------------------------------------------------
# 2. Định thức: det_laplace O(n!) & det_gauss O(n^3)
# ---------------------------------------------------------------------------


def test_determinants_hand_calculated_oracles():
    """Oracle 1: Ví dụ tính tay cho n = 1, 2, 3 và ma trận suy biến."""
    A1 = np.array([[5.0]])
    assert np.isclose(ch1.det_laplace(A1), 5.0, atol=1e-12)
    assert np.isclose(ch1.det_gauss(A1), 5.0, atol=1e-12)

    A2 = np.array([[3.0, 8.0], [4.0, 6.0]])
    assert np.isclose(ch1.det_laplace(A2), -14.0, atol=1e-12)
    assert np.isclose(ch1.det_gauss(A2), -14.0, atol=1e-12)

    A3 = np.array([[1.0, 2.0, 3.0], [0.0, 1.0, 4.0], [5.0, 6.0, 0.0]])
    assert np.isclose(ch1.det_laplace(A3), 1.0, atol=1e-12)
    assert np.isclose(ch1.det_gauss(A3), 1.0, atol=1e-12)

    A_sing = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 1.0, -1.0]])
    assert np.isclose(ch1.det_laplace(A_sing), 0.0, atol=1e-12)
    assert np.isclose(ch1.det_gauss(A_sing), 0.0, atol=1e-12)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
def test_determinants_match_numpy_and_each_other(n: int):
    """Oracle 2: Đối chiếu chéo det_laplace, det_gauss và np.linalg.det."""
    rng = np.random.default_rng(100 + n)
    A = rng.normal(size=(n, n))
    A_orig = A.copy()

    expected = float(np.linalg.det(A))
    res_lap = ch1.det_laplace(A)
    res_gau = ch1.det_gauss(A)

    assert np.isclose(res_lap, expected, rtol=1e-9, atol=1e-10)
    assert np.isclose(res_gau, expected, rtol=1e-9, atol=1e-10)
    assert np.isclose(res_lap, res_gau, rtol=1e-9, atol=1e-10)
    assert np.array_equal(A, A_orig)


def test_det_gauss_zero_pivot_swap_and_algebraic_properties():
    """Biên & Oracle 3: Pivot = 0 cần đổi hàng, dấu hoán vị, det(AB)=det(A)det(B), det(A^T)=det(A)."""
    # Ma trận có phần tử (0,0) = 0 bắt buộc phải hoán vị hàng; 1 hoán vị -> det = -1
    P_odd = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.isclose(ch1.det_gauss(P_odd), -1.0, atol=1e-12)
    assert np.isclose(ch1.det_laplace(P_odd), -1.0, atol=1e-12)

    rng = np.random.default_rng(7)
    A = rng.normal(size=(15, 15))
    B = rng.normal(size=(15, 15))
    assert np.isclose(ch1.det_gauss(A), float(np.linalg.det(A)), rtol=1e-9, atol=1e-10)
    assert np.isclose(ch1.det_gauss(ch1.transpose(A)), ch1.det_gauss(A), rtol=1e-9, atol=1e-10)
    assert np.isclose(
        ch1.det_gauss(ch1.matrix_mul(A, B)),
        ch1.det_gauss(A) * ch1.det_gauss(B),
        rtol=1e-8,
        atol=1e-9,
    )


def test_determinants_invalid_inputs_raise():
    """Biên lỗi: Ma trận không vuông, sai số chiều, rỗng hoặc tol <= 0."""
    for fn in (ch1.det_laplace, ch1.det_gauss):
        with pytest.raises(ValueError):
            fn(np.ones((2, 3)))
        with pytest.raises(ValueError):
            fn(np.array([1.0, 2.0]))
        with pytest.raises(ValueError):
            fn(np.empty((0, 0)))

    with pytest.raises(ValueError):
        ch1.det_gauss(np.eye(2), tol=0.0)


# ---------------------------------------------------------------------------
# 3. Hạng ma trận: matrix_rank
# ---------------------------------------------------------------------------


def test_matrix_rank_hand_calculated_and_edge_cases():
    """Oracle 1 & Biên: Ma trận 3x3, 3x4 phụ thuộc tuyến tính, ma trận 0, vector 1xn/mx1."""
    A = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 1.0, 1.0]])
    B = np.array([[1.0, 0.0, 2.0, 1.0], [0.0, 1.0, -1.0, 2.0], [2.0, 1.0, 3.0, 4.0]])
    B_orig = B.copy()

    assert ch1.matrix_rank(A) == 2
    assert ch1.matrix_rank(B) == 2
    assert np.array_equal(B, B_orig)

    assert ch1.matrix_rank(np.zeros((4, 5))) == 0
    assert ch1.matrix_rank(np.eye(5)) == 5
    assert ch1.matrix_rank(np.array([[0.0, 0.0, 3.0]])) == 1
    assert ch1.matrix_rank(np.array([[0.0], [2.0], [0.0]])) == 1


@pytest.mark.parametrize("m,n,r", [(5, 3, 2), (3, 6, 2), (6, 6, 4), (4, 4, 4)])
def test_matrix_rank_matches_numpy_known_rank(m: int, n: int, r: int):
    """Oracle 2 & 3: Tạo ma trận hạng r xác định A = U @ V, kiểm tra rank(A) == rank(A^T) == r."""
    rng = np.random.default_rng(2026 + m + n + r)
    U = rng.normal(size=(m, r))
    V = rng.normal(size=(r, n))
    A = U @ V

    assert ch1.matrix_rank(A) == r
    assert ch1.matrix_rank(A) == int(np.linalg.matrix_rank(A))
    assert ch1.matrix_rank(ch1.transpose(A)) == r


def test_matrix_rank_invalid_inputs_raise():
    with pytest.raises(ValueError):
        ch1.matrix_rank(np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        ch1.matrix_rank(np.empty((0, 3)))
    with pytest.raises(ValueError):
        ch1.matrix_rank(np.eye(3), tol=-1e-10)


# ---------------------------------------------------------------------------
# 4. Ma trận nghịch đảo: inverse_gj & inverse_adjugate
# ---------------------------------------------------------------------------


def test_inverse_hand_calculated_and_zero_pivot():
    """Oracle 1 & Biên: Ví dụ tính tay 2x2, 1x1 và ma trận có a_00 = 0 cần chọn pivot."""
    A2 = np.array([[4.0, 7.0], [2.0, 6.0]])
    expected_2 = np.array([[0.6, -0.7], [-0.2, 0.4]])
    A2_orig = A2.copy()

    assert np.allclose(ch1.inverse_gj(A2), expected_2, atol=1e-12)
    assert np.allclose(ch1.inverse_adjugate(A2), expected_2, atol=1e-12)
    assert np.array_equal(A2, A2_orig)

    A1 = np.array([[4.0]])
    assert np.allclose(ch1.inverse_gj(A1), np.array([[0.25]]), atol=1e-12)
    assert np.allclose(ch1.inverse_adjugate(A1), np.array([[0.25]]), atol=1e-12)

    # a_00 = 0 nhưng khả nghịch (cần partial pivoting)
    A_zero_pivot = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [4.0, -3.0, 8.0]])
    expected_zp = np.linalg.inv(A_zero_pivot)
    assert np.allclose(ch1.inverse_gj(A_zero_pivot), expected_zp, atol=1e-10)
    assert np.allclose(ch1.inverse_adjugate(A_zero_pivot), expected_zp, atol=1e-10)


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_inverse_both_methods_match_numpy_and_identity(n: int):
    """Oracle 2 & 3: Đối chiếu inverse_gj, inverse_adjugate, np.linalg.inv và A * A^-1 = I."""
    rng = np.random.default_rng(300 + n)
    A = rng.normal(size=(n, n)) + 3.0 * np.eye(n)

    oracle = np.linalg.inv(A)
    inv_gj = ch1.inverse_gj(A)
    inv_adj = ch1.inverse_adjugate(A)

    assert np.allclose(inv_gj, oracle, rtol=1e-9, atol=1e-10)
    assert np.allclose(inv_adj, oracle, rtol=1e-9, atol=1e-10)
    assert np.allclose(inv_gj, inv_adj, rtol=1e-9, atol=1e-10)
    assert np.allclose(ch1.matrix_mul(A, inv_gj), np.eye(n), atol=1e-10)
    assert np.allclose(ch1.matrix_mul(inv_gj, A), np.eye(n), atol=1e-10)


def test_inverse_singular_and_invalid_inputs_raise():
    """Biên lỗi: Báo ValueError khi det(A) = 0 hoặc sai điều kiện đầu vào."""
    singular_cases = [
        np.array([[0.0]]),
        np.zeros((3, 3)),
        np.array([[1.0, 2.0], [2.0, 4.0]]),
        np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]),
    ]
    for A_sing in singular_cases:
        for fn in (ch1.inverse_gj, ch1.inverse_adjugate):
            with pytest.raises(ValueError, match="suy biến"):
                fn(A_sing)

    for fn in (ch1.inverse_gj, ch1.inverse_adjugate):
        with pytest.raises(ValueError):
            fn(np.ones((2, 3)))
        with pytest.raises(ValueError):
            fn(np.eye(2), tol=0.0)

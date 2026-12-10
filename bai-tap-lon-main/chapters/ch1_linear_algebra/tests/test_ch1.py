"""Bộ kiểm thử tự động (pytest) cho Chương 1: mlmath/ch1.py."""

import numpy as np
import pytest

from mlmath.ch1 import (
    conjugate_transpose,
    det_gauss,
    det_laplace,
    inverse_adjugate,
    inverse_gj,
    is_diagonal,
    is_echelon,
    is_hermitian,
    is_lower_triangular,
    is_symmetric,
    is_upper_triangular,
    matrix_add,
    matrix_mul,
    matrix_power,
    matrix_rank,
    transpose,
)


# ==============================================================================
# 1. KIỂM THỬ CÁC PHÉP TOÁN NỀN TẢNG & PHÂN LOẠI MA TRẬN
# ==============================================================================


def test_transpose_and_conjugate_transpose() -> None:
    """Kiểm tra chuyển vị thực/phức, bất biến mảng gốc và lỗi biên."""
    A_real = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    A_orig = A_real.copy()

    T = transpose(A_real)
    assert np.allclose(T, A_real.T)
    assert np.allclose(transpose(T), A_real)
    assert np.array_equal(A_real, A_orig)  # Không sửa mảng gốc

    # Ma trận số phức: A^H phải đổi dấu phần ảo
    A_cplx = np.array([[1.0 + 2.0j, 3.0 - 4.0j], [5.0 + 0.0j, -1.0j]])
    H = conjugate_transpose(A_cplx)
    assert np.iscomplexobj(H)
    assert np.allclose(H, A_cplx.conj().T)
    assert np.allclose(conjugate_transpose(H), A_cplx)

    # Biên: mảng 1D và mảng rỗng phải ném ValueError
    with pytest.raises(ValueError):
        transpose(np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError):
        conjugate_transpose(np.zeros((0, 3)))


def test_matrix_add_and_mul() -> None:
    """Kiểm tra cộng, nhân ma trận và các tính chất đại số."""
    rng = np.random.default_rng(42)
    A = rng.uniform(-5, 5, size=(3, 4))
    B = rng.uniform(-5, 5, size=(3, 4))
    C = rng.uniform(-5, 5, size=(4, 2))
    O_mat = np.zeros((3, 4))

    # Cộng ma trận & phần tử trung hòa
    assert np.allclose(matrix_add(A, B), A + B)
    assert np.allclose(matrix_add(A, O_mat), A)

    # Nhân ma trận & nhân với ma trận đơn vị I
    assert np.allclose(matrix_mul(A, C), A @ C)
    assert np.allclose(matrix_mul(A, np.eye(4)), A)

    # Lỗi sai kích thước
    with pytest.raises(ValueError):
        matrix_add(A, C)
    with pytest.raises(ValueError):
        matrix_mul(C, A)


def test_matrix_power() -> None:
    """Kiểm tra lũy thừa ma trận A^k (bao gồm k=0 và lũy thừa nhị phân)."""
    A = np.array([[2.0, -1.0], [1.0, 3.0]])

    assert np.allclose(matrix_power(A, 0), np.eye(2))
    assert np.allclose(matrix_power(A, 1), A)
    assert np.allclose(matrix_power(A, 2), matrix_mul(A, A))
    assert np.allclose(matrix_power(A, 5), np.linalg.matrix_power(A, 5))

    # Biên lỗi: số mũ âm, số thực, bool hoặc ma trận không vuông
    with pytest.raises(ValueError):
        matrix_power(A, -1)
    with pytest.raises(ValueError):
        matrix_power(A, True)
    with pytest.raises(ValueError):
        matrix_power(np.ones((2, 3)), 2)


def test_matrix_structure_classifiers() -> None:
    """Kiểm tra nhận dạng bậc thang, tam giác, đường chéo, đối xứng, Hermitian."""
    # 1. Dạng bậc thang (Row Echelon Form)
    echelon_valid = np.array([[2.0, 3.0, 1.0], [0.0, 0.0, 5.0], [0.0, 0.0, 0.0]])
    echelon_zero_middle = np.array([[1.0, 2.0], [0.0, 0.0], [0.0, 3.0]])
    echelon_same_pivot = np.array([[1.0, 2.0], [3.0, 4.0]])

    assert is_echelon(echelon_valid) is True
    assert is_echelon(np.zeros((3, 4))) is True
    assert is_echelon(echelon_zero_middle) is False
    assert is_echelon(echelon_same_pivot) is False

    # 2. Tam giác trên, dưới, đường chéo
    U = np.array([[1.0, 2.0, 3.0], [0.0, 4.0, 5.0], [0.0, 0.0, 6.0]])
    L = np.array([[1.0, 0.0, 0.0], [2.0, 4.0, 0.0], [3.0, 5.0, 6.0]])
    D = np.diag([2.0, -3.0, 5.0])

    assert is_upper_triangular(U) is True
    assert is_lower_triangular(U) is False
    assert is_lower_triangular(L) is True
    assert is_diagonal(D) is True
    assert is_diagonal(np.array([[7.0]])) is True  # Biên 1x1

    # 3. Đối xứng & Hermitian
    S = np.array([[1.0, 2.0, -3.0], [2.0, 5.0, 0.0], [-3.0, 0.0, 9.0]])
    H = np.array([[2.0 + 0.0j, 3.0 - 1.0j], [3.0 + 1.0j, 5.0 + 0.0j]])
    H_invalid_diag = np.array([[2.0 + 1.0j, 3.0 - 1.0j], [3.0 + 1.0j, 5.0 + 0.0j]])

    assert is_symmetric(S) is True
    assert is_symmetric(U) is False
    assert is_hermitian(H) is True
    assert is_hermitian(H_invalid_diag) is False

    with pytest.raises(ValueError):
        is_symmetric(H)  # Ma trận phức không hợp lệ cho hàm thực is_symmetric
    with pytest.raises(ValueError):
        is_echelon(U, tol=0.0)


# ==============================================================================
# 2. KIỂM THỬ ĐỊNH THỨC: det_laplace & det_gauss
# ==============================================================================


@pytest.mark.parametrize("det_fn", [det_laplace, det_gauss])
def test_determinant_hand_calculated_and_edge_cases(det_fn) -> None:
    """Oracle 1 (tính tay) & các trường hợp biên cho cả 2 hàm định thức."""
    # Ca 1: Ma trận 1x1
    assert np.isclose(det_fn(np.array([[5.0]])), 5.0)

    # Ca 2: Ma trận 2x2 trong spec.md -> 3*6 - 8*4 = -14
    A2 = np.array([[3.0, 8.0], [4.0, 6.0]])
    assert np.isclose(det_fn(A2), -14.0)

    # Ca 3: Ma trận 3x3 trong spec.md -> det = 1
    A3 = np.array([[1.0, 2.0, 3.0], [0.0, 1.0, 4.0], [5.0, 6.0, 0.0]])
    assert np.isclose(det_fn(A3), 1.0)

    # Ca 4 (Biên): Phần tử A[0, 0] = 0 bắt buộc phải hoán vị hàng (det = -1)
    P_swap = np.array([[0.0, 1.0], [1.0, 0.0]])
    assert np.isclose(det_fn(P_swap), -1.0)

    # Ca 5 (Biên): Ma trận suy biến (hàng 2 = 2 * hàng 1) -> det = 0
    singular = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [7.0, 8.0, 9.0]])
    assert np.isclose(det_fn(singular), 0.0, atol=1e-12)


def test_determinant_numpy_oracle_and_invariants() -> None:
    """Oracle 2 (NumPy) & Oracle 3 (tính chất đại số + bất biến đầu vào)."""
    rng = np.random.default_rng(123)
    for n in [1, 2, 3, 4, 5, 6]:
        A = rng.uniform(-5.0, 5.0, size=(n, n))
        B = rng.uniform(-5.0, 5.0, size=(n, n))
        A_copy = A.copy()

        d_lap = det_laplace(A)
        d_gau = det_gauss(A)
        d_np = float(np.linalg.det(A))

        # Khớp giữa 2 thuật toán và NumPy
        assert np.isclose(d_lap, d_np, rtol=1e-9, atol=1e-10)
        assert np.isclose(d_gau, d_np, rtol=1e-9, atol=1e-10)
        assert np.array_equal(A, A_copy)  # Mảng gốc không bị sửa

        # Tính chất đại số: det(A^T) = det(A), det(AB) = det(A)*det(B), det(cA) = c^n det(A)
        c = -2.5
        assert np.isclose(det_gauss(transpose(A)), d_gau, rtol=1e-9, atol=1e-10)
        assert np.isclose(det_gauss(matrix_mul(A, B)), d_gau * det_gauss(B), rtol=1e-8)
        assert np.isclose(det_gauss(c * A), (c**n) * d_gau, rtol=1e-8)

    # Kiểm tra riêng det_gauss trên ma trận lớn (n = 30)
    A_large = rng.normal(size=(30, 30))
    assert np.isclose(det_gauss(A_large), float(np.linalg.det(A_large)), rtol=1e-8)


@pytest.mark.parametrize("det_fn", [det_laplace, det_gauss])
def test_determinant_invalid_inputs(det_fn) -> None:
    """Kiểm tra ném ValueError khi ma trận không vuông, rỗng hoặc 1D."""
    with pytest.raises(ValueError):
        det_fn(np.ones((2, 3)))
    with pytest.raises(ValueError):
        det_fn(np.zeros((0, 0)))
    with pytest.raises(ValueError):
        det_fn(np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        det_gauss(np.eye(2), tol=-1e-5)


# ==============================================================================
# 3. KIỂM THỬ HẠNG MA TRẬN: matrix_rank
# ==============================================================================


def test_matrix_rank_comprehensive() -> None:
    """Kiểm tra matrix_rank qua tính tay, biên, NumPy oracle và bất biến."""
    # Ca 1 & 2: Hai ví dụ tính tay trong spec.md -> đều có rank = 2
    A = np.array([[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 1.0, 1.0]])
    B = np.array([[1.0, 0.0, 2.0, 1.0], [0.0, 1.0, -1.0, 2.0], [2.0, 1.0, 3.0, 4.0]])
    A_orig = A.copy()

    assert matrix_rank(A) == 2
    assert matrix_rank(B) == 2
    assert np.array_equal(A, A_orig)

    # Ca 3 (Biên): Ma trận toàn 0 -> rank = 0
    assert matrix_rank(np.zeros((3, 5))) == 0

    # Ca 4 (Biên): Ma trận 1 hàng / 1 cột
    assert matrix_rank(np.array([[0.0, 0.0, 4.0, 0.0]])) == 1
    assert matrix_rank(np.array([[0.0], [0.0], [0.0]])) == 0

    # Ca 5: Ma trận chữ nhật cao (6x3) và dẹt (3x6) có hạng r xác định trước: M = U @ V
    rng = np.random.default_rng(7)
    for m, n, r in [(6, 3, 2), (3, 6, 2), (5, 5, 3)]:
        U = rng.normal(size=(m, r))
        V = rng.normal(size=(r, n))
        M = matrix_mul(U, V)
        assert matrix_rank(M) == r
        assert matrix_rank(M) == int(np.linalg.matrix_rank(M))
        # Bất biến: rank(M) == rank(M^T)
        assert matrix_rank(transpose(M)) == r

    # Ca 6: Lỗi biên
    with pytest.raises(ValueError):
        matrix_rank(np.zeros((0, 3)))
    with pytest.raises(ValueError):
        matrix_rank(np.array([1.0, 2.0]))
    with pytest.raises(ValueError):
        matrix_rank(A, tol=0.0)


# ==============================================================================
# 4. KIỂM THỬ MA TRẬN NGHỊCH ĐẢO: inverse_gj & inverse_adjugate
# ==============================================================================


@pytest.mark.parametrize("inv_fn", [inverse_gj, inverse_adjugate])
def test_inverse_hand_calculated_and_edge_cases(inv_fn) -> None:
    """Oracle 1 (tính tay) & ca biên cho cả 2 phương pháp tìm nghịch đảo."""
    # Ca 1: Ví dụ tính tay trong spec.md
    A = np.array([[4.0, 7.0], [2.0, 6.0]])
    expected = np.array([[0.6, -0.7], [-0.2, 0.4]])
    A_orig = A.copy()

    res = inv_fn(A)
    assert np.allclose(res, expected, atol=1e-10)
    assert np.array_equal(A, A_orig)  # Không sửa mảng gốc

    # Ca 2 (Biên): Ma trận 1x1
    assert np.allclose(inv_fn(np.array([[4.0]])), np.array([[0.25]]))

    # Ca 3 (Biên): A[0, 0] = 0 nhưng ma trận vẫn khả nghịch (cần chọn pivot)
    A_zero_corner = np.array([[0.0, 2.0, 1.0], [1.0, 1.0, 0.0], [2.0, 0.0, 3.0]])
    assert np.allclose(inv_fn(A_zero_corner), np.linalg.inv(A_zero_corner), atol=1e-10)


def test_inverse_cross_check_numpy_and_algebraic_invariants() -> None:
    """Oracle 2 (NumPy) & Oracle 3 (A * A^{-1} = I_n, đối chiếu chéo 2 thuật toán)."""
    rng = np.random.default_rng(99)
    for n in [1, 2, 3, 4, 5]:
        # Tạo ma trận chéo trội để đảm bảo khả nghịch tốt
        M = rng.uniform(-2.0, 2.0, size=(n, n)) + 5.0 * np.eye(n)
        inv_1 = inverse_gj(M)
        inv_2 = inverse_adjugate(M)
        inv_np = np.linalg.inv(M)

        assert np.allclose(inv_1, inv_np, rtol=1e-9, atol=1e-10)
        assert np.allclose(inv_2, inv_np, rtol=1e-9, atol=1e-10)
        assert np.allclose(inv_1, inv_2, rtol=1e-9, atol=1e-10)

        # Kiểm tra định nghĩa nghịch đảo bằng chính hàm matrix_mul tự cài
        I_n = np.eye(n)
        assert np.allclose(matrix_mul(M, inv_1), I_n, atol=1e-10)
        assert np.allclose(matrix_mul(inv_1, M), I_n, atol=1e-10)

    # Kiểm tra riêng inverse_gj trên kích thước lớn hơn (n = 15)
    M_large = rng.uniform(-1.0, 1.0, size=(15, 15)) + 10.0 * np.eye(15)
    assert np.allclose(inverse_gj(M_large), np.linalg.inv(M_large), rtol=1e-9, atol=1e-10)


@pytest.mark.parametrize("inv_fn", [inverse_gj, inverse_adjugate])
def test_inverse_singular_and_invalid_raises(inv_fn) -> None:
    """Bắt buộc ném ValueError khi det(A) = 0 hoặc đầu vào sai."""
    # Ma trận 1x1 bằng 0
    with pytest.raises(ValueError):
        inv_fn(np.array([[0.0]]))

    # Ma trận suy biến (hàng 3 = hàng 1 + hàng 2)
    singular = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [5.0, 7.0, 9.0]])
    with pytest.raises(ValueError, match="suy biến"):
        inv_fn(singular)

    # Ma trận không vuông & tol <= 0
    with pytest.raises(ValueError):
        inv_fn(np.ones((2, 3)))
    with pytest.raises(ValueError):
        inv_fn(np.eye(2), tol=-1e-9)
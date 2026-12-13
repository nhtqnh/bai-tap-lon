"""Kiểm thử đơn vị và đối chiếu oracle cho `mlmath.ch2` và bài tập Chương 2."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.linalg import null_space

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CH2_SRC = Path(__file__).resolve().parents[1] / "src"
if str(CH2_SRC) not in sys.path:
    sys.path.insert(0, str(CH2_SRC))

from mlmath import ch2
import ex1_polynomial_space
import ex2_pca_from_scratch


# ---------------------------------------------------------------------------
# 0. Kiểm tra tuân thủ RULES.md: không dùng hàm linalg bị cấm trong mlmath/ch2.py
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


def test_no_forbidden_calls_in_ch2():
    source = (REPO_ROOT / "mlmath" / "ch2.py").read_text(encoding="utf-8")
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
def test_forbidden_guard_detects_ch2(bad):
    assert _forbidden_uses(bad)


# ---------------------------------------------------------------------------
# 1. Độc lập tuyến tính, hạng hệ vector, trích cơ sở & số chiều
# ---------------------------------------------------------------------------


def test_rank_independence_and_basis_lecture_vd1():
    # VD1 trang 9: B = {(1,0,2,1), (2,2,1,2), (0,2,0,1), (-1,0,1,0)}, rank = 3
    B = np.array(
        [[1.0, 0.0, 2.0, 1.0], [2.0, 2.0, 1.0, 2.0], [0.0, 2.0, 0.0, 1.0], [-1.0, 0.0, 1.0, 0.0]]
    )
    B_orig = B.copy()
    assert ch2.vector_system_rank(B) == 3
    assert ch2.vector_system_rank(B.T, row_vectors=False) == 3
    assert ch2.is_linearly_independent(B) is False

    basis = ch2.extract_basis(B)
    assert basis.shape == (3, 4)
    assert ch2.is_linearly_independent(basis) is True
    assert np.linalg.matrix_rank(basis) == 3
    # Mọi vector trong B phải nằm trong span(basis)
    assert np.linalg.matrix_rank(np.vstack([basis, B])) == 3
    assert np.array_equal(B, B_orig)


def test_rank_and_basis_edge_cases():
    # Hệ toàn 0 -> rank = 0, cơ sở rỗng
    Z = np.zeros((3, 4))
    assert ch2.vector_system_rank(Z) == 0
    assert ch2.is_linearly_independent(Z) is False
    empty_basis = ch2.extract_basis(Z)
    assert empty_basis.shape == (0, 4)

    # m > n -> phụ thuộc tuyến tính
    over = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    assert ch2.is_linearly_independent(over) is False
    assert ch2.vector_system_rank(over) == 2

    # n = 1, 1 vector khác 0
    assert ch2.is_linearly_independent(np.array([[5.0]])) is True
    assert ch2.is_linearly_independent(np.array([[0.0]])) is False

    # Column-vector mode
    cols = np.array([[1.0, 2.0, 3.0], [0.0, 1.0, 1.0]])  # 3 vectors in R^2
    assert ch2.vector_system_rank(cols, row_vectors=False) == 2
    col_basis = ch2.extract_basis(cols, row_vectors=False)
    assert col_basis.shape == (2, 2)


# ---------------------------------------------------------------------------
# 2. Các chuẩn ||x||_2, ||x||_inf, ||x||_p và ||A||_F
# ---------------------------------------------------------------------------


def test_norms_match_numpy_and_lecture_examples():
    rng = np.random.default_rng(1)
    for x in [np.array([0.0, 0.0, 0.0]), np.array([-4.0]), rng.normal(size=7)]:
        assert np.isclose(ch2.norm_l2(x), np.linalg.norm(x, 2), atol=1e-12)
        assert np.isclose(ch2.norm_linf(x), np.linalg.norm(x, np.inf), atol=1e-12)
        for p in [1.0, 1.5, 2.0, 4.0, np.inf]:
            assert np.isclose(ch2.norm_lp(x, p), np.linalg.norm(x, p), atol=1e-12)

    # VD trang 8: ||A||_F = sqrt(31)
    A = np.array([[1.0, 0.0, -2.0], [3.0, -4.0, -1.0]])
    assert np.isclose(ch2.norm_frobenius(A), np.sqrt(31.0), atol=1e-12)
    assert np.isclose(ch2.norm_frobenius(A), np.linalg.norm(A, "fro"), atol=1e-12)

    # Chuẩn cho số lớn tránh overflow
    huge = np.array([1e200, 1e200])
    assert np.isclose(ch2.norm_l2(huge), np.sqrt(2.0) * 1e200, rtol=1e-12)

    with pytest.raises(ValueError):
        ch2.norm_lp(np.array([1.0, 2.0]), 0.5)
    with pytest.raises(ValueError):
        ch2.norm_l2(np.array([[1.0, 2.0]]))
    with pytest.raises(ValueError):
        ch2.norm_frobenius(np.array([1.0, 2.0]))


# ---------------------------------------------------------------------------
# 3. Đổi cơ sở P(B -> S) bằng (B* | S*) -> (I | A)
# ---------------------------------------------------------------------------


def test_change_of_basis_lecture_vd2_and_vd3():
    # VD2 trang 11-12
    B = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0]])
    S = np.array([[1.0, 0.0, 0.0], [2.0, 1.0, 0.0], [3.0, 0.0, 1.0]])
    P_BS = ch2.change_of_basis_matrix(B, S)
    expected = np.array([[1.0, -0.5, 0.5], [0.0, 0.5, -0.5], [2.0, 0.5, 0.5]])
    assert np.allclose(P_BS, expected, atol=1e-12)
    assert np.allclose(B @ P_BS, S, atol=1e-12)

    u_S = np.array([2.0, -3.0, 5.0])
    u_B = P_BS @ u_S
    # Theo định nghĩa: 2*2 + 0.5*(-3) + 0.5*5 = 5 (slide trang 12 ghi nhầm thành 1)
    assert np.allclose(u_B, np.array([6.0, -4.0, 5.0]), atol=1e-12)
    assert np.allclose(B @ u_B, S @ u_S, atol=1e-12)

    # P(S -> B) = P(B -> S)^-1
    P_SB = ch2.change_of_basis_matrix(S, B)
    assert np.allclose(P_BS @ P_SB, np.eye(3), atol=1e-12)

    # VD3 trang 12 trong R^4
    B4 = np.array(
        [[1.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0], [1.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]]
    )
    S4 = np.array(
        [[1.0, 0.0, 0.0, 1.0], [1.0, 1.0, 0.0, 0.0], [0.0, 1.0, 1.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
    )
    P4 = ch2.change_of_basis_matrix(B4, S4)
    assert np.allclose(P4, np.linalg.solve(B4, S4), atol=1e-11)
    u4_S = np.array([1.0, -2.0, 3.0, -4.0])
    u4_B = P4 @ u4_S
    assert np.allclose(B4 @ u4_B, S4 @ u4_S, atol=1e-11)


def test_change_of_basis_singular_raises():
    B_bad = np.array([[1.0, 2.0], [2.0, 4.0]])
    I2 = np.eye(2)
    with pytest.raises(ValueError):
        ch2.change_of_basis_matrix(B_bad, I2)
    with pytest.raises(ValueError):
        ch2.change_of_basis_matrix(I2, B_bad)


# ---------------------------------------------------------------------------
# 4. Trực chuẩn hóa Gram-Schmidt
# ---------------------------------------------------------------------------


def test_gram_schmidt_lecture_vd7_vd8_and_qr_oracle():
    # VD7 trang 14
    V7 = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [1.0, 0.0, 1.0]])
    Q7 = ch2.gram_schmidt(V7)
    expected_Q7 = np.array(
        [
            [1.0 / np.sqrt(3.0), 1.0 / np.sqrt(6.0), -1.0 / np.sqrt(2.0)],
            [1.0 / np.sqrt(3.0), 1.0 / np.sqrt(6.0), 1.0 / np.sqrt(2.0)],
            [1.0 / np.sqrt(3.0), -2.0 / np.sqrt(6.0), 0.0],
        ]
    )
    assert np.allclose(Q7, expected_Q7, atol=1e-12)
    assert np.allclose(Q7.T @ Q7, np.eye(3), atol=1e-12)

    # VD8 trang 14
    V8 = np.array([[1.0, -1.0, 1.0], [-1.0, 1.0, 1.0], [1.0, 1.0, -1.0]])
    Q8 = ch2.gram_schmidt(V8)
    assert np.allclose(Q8.T @ Q8, np.eye(3), atol=1e-12)
    assert np.linalg.matrix_rank(np.hstack([V8, Q8])) == 3

    # Đối chiếu np.linalg.qr trên hệ chữ nhật (5 x 3)
    rng = np.random.default_rng(42)
    V_rect = rng.normal(size=(5, 3))
    Q_gs = ch2.gram_schmidt(V_rect, method="modified")
    Q_qr, _ = np.linalg.qr(V_rect)
    assert np.allclose(Q_gs.T @ Q_gs, np.eye(3), atol=1e-12)
    # Không gian con sinh bởi từng tiền tố k=1..3 khớp nhau -> |diag(Q_gs^T Q_qr)| == 1
    assert np.allclose(np.abs(np.diag(Q_gs.T @ Q_qr)), np.ones(3), atol=1e-11)

    # Hệ phụ thuộc tuyến tính -> ValueError
    V_dep = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
    with pytest.raises(ValueError):
        ch2.gram_schmidt(V_dep)


# ---------------------------------------------------------------------------
# 5. Ánh xạ tuyến tính, Ker/Im, Định lý hạng-số khuyết & Ma trận đồng dạng
# ---------------------------------------------------------------------------


def test_linear_map_kernel_image_and_similarity():
    # VD8 trang 18-19
    f = lambda v: np.array([2.0 * v[0], v[0] + v[1], v[0] - v[1], v[0] + v[2]])
    A = ch2.linear_map_matrix(f, dim_in=3)
    expected_A = np.array(
        [[2.0, 0.0, 0.0], [1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 0.0, 1.0]]
    )
    assert np.allclose(A, expected_A, atol=1e-12)
    ker, im = ch2.linear_map_kernel_image(A)
    assert ker.shape == (3, 0)
    assert im.shape == (4, 3)
    assert im.shape[1] + ker.shape[1] == 3

    # Ma trận có Ker không tầm thường, đối chiếu scipy.linalg.null_space
    A_rank_def = np.array(
        [[1.0, 2.0, 1.0, 0.0], [2.0, 4.0, 0.0, 2.0], [3.0, 6.0, 1.0, 2.0]]
    )
    ker2, im2 = ch2.linear_map_kernel_image(A_rank_def)
    assert im2.shape[1] + ker2.shape[1] == 4
    assert im2.shape[1] == np.linalg.matrix_rank(A_rank_def)
    # Cơ sở ảnh phải độc lập tuyến tính và sinh đúng không gian cột của A
    assert np.linalg.matrix_rank(im2) == im2.shape[1]
    assert np.linalg.matrix_rank(np.hstack([A_rank_def, im2])) == im2.shape[1]
    assert np.allclose(A_rank_def @ ker2, np.zeros((3, ker2.shape[1])), atol=1e-12)
    ns_oracle = null_space(A_rank_def)
    assert ker2.shape[1] == ns_oracle.shape[1]
    assert np.linalg.matrix_rank(np.hstack([ker2, ns_oracle])) == ker2.shape[1]

    # VD10 trang 21: A' = P^-1 A P
    f10 = lambda v: np.array([v[0] + v[1], 4.0 * v[1] - 2.0 * v[0]])
    A10 = ch2.linear_map_matrix(f10, dim_in=2)
    P10 = np.array([[1.0, 1.0], [1.0, 2.0]])
    A10_prime = ch2.similar_matrix(A10, P10)
    assert np.allclose(A10_prime, np.diag([2.0, 3.0]), atol=1e-12)


# ---------------------------------------------------------------------------
# 6. Trị riêng, Vector riêng & Chéo hóa trực giao
# ---------------------------------------------------------------------------


def test_characteristic_poly_eigen_and_orthogonal_diagonalize():
    # VD5 trang 32: B đối xứng có trị riêng 1 (đơn) và 5 (bội 2)
    B = np.array([[3.0, -2.0, 0.0], [-2.0, 3.0, 0.0], [0.0, 0.0, 5.0]])
    poly_B = ch2.characteristic_polynomial(B)
    assert np.allclose(poly_B, np.poly(B), atol=1e-10)

    P, D = ch2.orthogonal_diagonalize(B)
    assert np.allclose(P.T @ P, np.eye(3), atol=1e-12)
    assert np.allclose(P.T @ B @ P, D, atol=1e-12)
    assert np.allclose(np.diag(D), np.array([1.0, 5.0, 5.0]), atol=1e-12)
    assert np.isclose(np.sum(np.diag(D)), ch2.matrix_trace(B), atol=1e-12)
    assert np.isclose(np.prod(np.diag(D)), np.linalg.det(B), atol=1e-12)

    # A^k = P D^k P^-1 (k = 4 và k = -1)
    assert np.allclose(ch2.matrix_power_diagonalized(B, 4), np.linalg.matrix_power(B, 4), atol=1e-9)
    assert np.allclose(ch2.matrix_power_diagonalized(B, -1), np.linalg.inv(B), atol=1e-12)

    # Không gian riêng N_lambda
    N5 = ch2.eigenspace(B, 5.0)
    assert N5.shape == (3, 2)
    assert np.linalg.matrix_rank(N5) == 2
    assert np.allclose(B @ N5, 5.0 * N5, atol=1e-12)

    # VD2 trang 25-26: trị riêng phức +-i
    A_cplx = np.array([[-2.0, 5.0], [-1.0, 2.0]])
    w_c, v_c = ch2.eigenvalues_eigenvectors(A_cplx)
    assert np.allclose(np.sort_complex(w_c), np.sort_complex(np.linalg.eigvals(A_cplx)), atol=1e-8)
    for j in range(v_c.shape[1]):
        assert np.allclose(A_cplx @ v_c[:, j], w_c[j] * v_c[:, j], atol=1e-8)

    # VD4 trang 28-30: phép chuyển vị 4x4 (lambda = -1 đơn, 1 bội 3)
    T4 = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, 0], [0, 0, 0, 1]], dtype=float)
    w4, v4 = ch2.eigenvalues_eigenvectors(T4)
    assert len(w4) == 4
    assert np.allclose(np.sort(w4), np.array([-1.0, 1.0, 1.0, 1.0]), atol=1e-8)
    for j in range(4):
        assert np.allclose(T4 @ v4[:, j], w4[j] * v4[:, j], atol=1e-8)

    # Đối chiếu np.linalg.eigh trên ma trận đối xứng ngẫu nhiên 5x5
    rng = np.random.default_rng(9)
    M = rng.normal(size=(5, 5))
    S = 0.5 * (M + M.T)
    Ps, Ds = ch2.orthogonal_diagonalize(S)
    eig_np, _ = np.linalg.eigh(S)
    assert np.allclose(np.diag(Ds), eig_np, atol=1e-10)
    assert np.allclose(Ps @ Ds @ Ps.T, S, atol=1e-10)

    # Ma trận không đối xứng -> orthogonal_diagonalize ném ValueError
    with pytest.raises(ValueError):
        ch2.orthogonal_diagonalize(A_cplx)


# ---------------------------------------------------------------------------
# 7. Xác định dương (Sylvester), Cholesky & Trace
# ---------------------------------------------------------------------------


def test_sylvester_cholesky_and_trace_lecture_vd6_vd7():
    # VD7 trang 34-35
    A_pd = np.array([[5.0, 2.0, -1.0], [2.0, 1.0, -1.0], [-1.0, -1.0, 3.0]])
    B_psd = np.array([[1.0, -1.0], [-1.0, 1.0]])
    C_nd = -A_pd
    U_cplx = np.array([[2.0 + 0j, 1.0 + 0j], [1.0 + 0j, 4.0 + 0j]])

    assert ch2.is_positive_definite_sylvester(A_pd) is True
    assert ch2.is_positive_definite_sylvester(B_psd) is False
    assert ch2.is_positive_definite_sylvester(C_nd) is False
    assert ch2.is_positive_definite_sylvester(np.array([[1.0, 2.0], [0.0, 1.0]])) is False
    assert ch2.matrix_trace(A_pd) == 9.0

    L = ch2.cholesky_decomposition(A_pd)
    assert np.allclose(L, np.linalg.cholesky(A_pd), atol=1e-12)
    assert np.allclose(L @ L.T, A_pd, atol=1e-12)

    # Hermitian phức xác định dương
    D_mat = np.array([[1.0, 1.0 - 1j], [1j, -1.0], [0.0, 1.0]], dtype=np.complex128)
    U_herm = D_mat.conj().T @ D_mat
    assert np.allclose(U_herm, U_cplx)
    Lh = ch2.cholesky_decomposition(U_herm)
    assert np.allclose(Lh @ Lh.conj().T, U_herm, atol=1e-12)
    assert np.allclose(Lh, np.linalg.cholesky(U_herm), atol=1e-12)

    with pytest.raises(ValueError):
        ch2.cholesky_decomposition(B_psd)
    with pytest.raises(ValueError):
        ch2.cholesky_decomposition(C_nd)


# ---------------------------------------------------------------------------
# 8. Bài tập tự đặt (Cơ bản P_3[x] & Ứng dụng ML PCA)
# ---------------------------------------------------------------------------


def test_self_authored_ex1_polynomial_space():
    res = ex1_polynomial_space.solve_polynomial_space_exercise()
    assert res["rank_B"] == 4
    assert res["is_basis_B"] is True
    assert np.allclose(res["p_B"], np.array([7.0, 11.0, 6.0, 1.0]), atol=1e-11)
    assert res["ker_dim"] == 0 and res["im_dim"] == 4


def test_self_authored_ex2_pca_matches_numpy():
    X = ex2_pca_from_scratch.generate_correlated_dataset(n_samples=60, seed=11)
    res = ex2_pca_from_scratch.pca_from_scratch(X, n_components=2)
    cov_oracle = np.cov(X, rowvar=False, ddof=1)
    eig_oracle = np.linalg.eigh(cov_oracle)[0][::-1]
    assert res["is_pd"] is True
    assert np.allclose(res["eigenvalues"], eig_oracle, atol=1e-10)
    assert np.isclose(np.sum(res["explained_variance_ratio"]) <= 1.0, True)
    assert res["explained_variance_ratio"].sum() > 0.95


# ---------------------------------------------------------------------------
# Hồi quy: kết quả không được phụ thuộc vào tỉ lệ của ma trận
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scale", [1e-9, 1.0, 1e9])
def test_results_are_scale_invariant(scale):
    rng = np.random.default_rng(3)
    low_rank = scale * (rng.normal(size=(6, 2)) @ rng.normal(size=(2, 6)))
    assert ch2.vector_system_rank(low_rank) == 2

    G = rng.normal(size=(5, 5))
    A = scale * (G @ G.T + np.eye(5))
    assert ch2.is_positive_definite_sylvester(A) is True
    assert ch2.is_positive_definite_sylvester(-A) is False
    assert np.allclose(ch2.cholesky_decomposition(A), np.linalg.cholesky(A), rtol=1e-9, atol=0.0)

    for M in (A, scale * rng.normal(size=(5, 5))):
        w, V = ch2.eigenvalues_eigenvectors(M)
        assert w.shape == (5,)
        assert np.max(np.abs(M @ V - V * w)) <= 1e-7 * np.max(np.abs(M))

    Q = ch2.gram_schmidt(scale * G, method="modified")
    assert np.allclose(Q.T @ Q, np.eye(5), atol=1e-10)


@pytest.mark.parametrize(
    "perm",
    [(1, 2, 0), (1, 2, 3, 0), (3, 0, 5, 4, 1, 2), (1, 2, 3, 4, 5, 6, 0)],
)
def test_eigen_of_permutation_matrices(perm):
    # Trị riêng cùng môđun: QR cần dịch ngoại lệ mới hội tụ
    M = np.eye(len(perm))[list(perm)]
    w, V = ch2.eigenvalues_eigenvectors(M)
    assert w.shape == (len(perm),)
    assert np.allclose(M @ V, V * w, atol=1e-8)
    assert np.allclose(np.sort_complex(np.round(w, 8)), np.sort_complex(np.round(np.linalg.eigvals(M), 8)), atol=1e-7)


def test_defective_matrix_returns_only_independent_eigenvectors():
    w, V = ch2.eigenvalues_eigenvectors(np.array([[2.0, 1.0], [0.0, 2.0]]))
    assert np.allclose(w, [2.0])
    assert V.shape == (2, 1)

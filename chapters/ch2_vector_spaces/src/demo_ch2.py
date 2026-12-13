"""Minh họa các ví dụ bài giảng Chương 2 và thí nghiệm mất trực giao Gram-Schmidt."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlmath import ch2


def run_lecture_examples() -> None:
    """Chạy toàn bộ các ví dụ mẫu trong giáo trình Chương 2."""
    print("=== 1. Hạng hệ vector & Cơ sở (VD1, trang 9) ===")
    B_vecs = np.array(
        [[1.0, 0.0, 2.0, 1.0], [2.0, 2.0, 1.0, 2.0], [0.0, 2.0, 0.0, 1.0], [-1.0, 0.0, 1.0, 0.0]]
    )
    rank_B = ch2.vector_system_rank(B_vecs)
    indep_B = ch2.is_linearly_independent(B_vecs)
    basis_B = ch2.extract_basis(B_vecs)
    print(f"rank(B) = {rank_B}, doc lap tuyen tinh = {indep_B}")
    print(f"Co so trich tu B (shape {basis_B.shape}):\n{basis_B}")

    print("\n=== 2. Chuẩn vector & Ma trận (trang 7-8) ===")
    x_sample = np.array([3.0, -4.0, 0.0])
    A_frob = np.array([[1.0, 0.0, -2.0], [3.0, -4.0, -1.0]])
    print(
        f"||x||_2 = {ch2.norm_l2(x_sample):.4f}, ||x||_inf = {ch2.norm_linf(x_sample):.4f}, "
        f"||x||_1 = {ch2.norm_lp(x_sample, 1.0):.4f}, ||x||_4 = {ch2.norm_lp(x_sample, 4.0):.4f}"
    )
    print(f"||A||_F = {ch2.norm_frobenius(A_frob):.6f} (sqrt(31) = {np.sqrt(31.0):.6f})")

    print("\n=== 3. Đổi cơ sở (VD2 & VD3, trang 11-12) ===")
    B_cols = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0]])
    S_cols = np.array([[1.0, 0.0, 0.0], [2.0, 1.0, 0.0], [3.0, 0.0, 1.0]])
    P_BS = ch2.change_of_basis_matrix(B_cols, S_cols)
    u_S = np.array([2.0, -3.0, 5.0])
    u_B = P_BS @ u_S
    print(f"P(B->S) =\n{P_BS}")
    print(f"[u]_B = {u_B} (dung theo dinh nghia: [6, -4, 5]; luu y slide trang 12 in nham thanh [6, -4, 1])")

    print("\n=== 4. Trực chuẩn hóa Gram-Schmidt (VD7, trang 14) ===")
    V7 = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0], [1.0, 0.0, 1.0]])
    Q7 = ch2.gram_schmidt(V7)
    print(f"Q7 =\n{Q7}")
    print(f"||Q7^T Q7 - I||_F = {ch2.norm_frobenius(Q7.T @ Q7 - np.eye(3)):.3e}")

    print("\n=== 5. Ánh xạ tuyến tính & Ma trận đồng dạng (VD8 & VD10, trang 18-21) ===")
    f_map = lambda v: np.array([2.0 * v[0], v[0] + v[1], v[0] - v[1], v[0] + v[2]])
    A_map = ch2.linear_map_matrix(f_map, dim_in=3)
    ker_f, im_f = ch2.linear_map_kernel_image(A_map)
    print(f"Ma tran chinh tac A (4x3):\n{A_map}")
    print(f"dim(Ker f) = {ker_f.shape[1]}, dim(Im f) = {im_f.shape[1]} (tong = 3)")

    f_end = lambda v: np.array([v[0] + v[1], 4.0 * v[1] - 2.0 * v[0]])
    A_end = ch2.linear_map_matrix(f_end, dim_in=2)
    P_prime = np.array([[1.0, 1.0], [1.0, 2.0]])
    A_prime = ch2.similar_matrix(A_end, P_prime)
    print(f"Ma tran dong dang A' = P^-1 A P:\n{A_prime} (ky vong diag(2, 3))")

    print("\n=== 6. Trị riêng, Vector riêng & Chéo hóa trực giao (VD5, trang 32) ===")
    B_sym = np.array([[3.0, -2.0, 0.0], [-2.0, 3.0, 0.0], [0.0, 0.0, 5.0]])
    P_orth, D_orth = ch2.orthogonal_diagonalize(B_sym)
    B_pow3 = ch2.matrix_power_diagonalized(B_sym, 3)
    print(f"Tri rieng: {np.diag(D_orth)}, P^T B P - D max err: {np.max(np.abs(P_orth.T @ B_sym @ P_orth - D_orth)):.3e}")
    print(f"||B^3 (cheo hoa) - B@B@B||_F = {ch2.norm_frobenius(B_pow3 - B_sym @ B_sym @ B_sym):.3e}")
    print(f"trace(B) = {ch2.matrix_trace(B_sym)}, tong tri rieng = {np.sum(np.diag(D_orth))}")

    print("\n=== 7. Xác định dương (Sylvester) & Cholesky (VD7, trang 34-35) ===")
    # Đa thức đặc trưng, trị riêng và không gian riêng của cùng ma trận B_sym
    coeffs = ch2.characteristic_polynomial(B_sym)
    eigvals, _ = ch2.eigenvalues_eigenvectors(B_sym)
    N5 = ch2.eigenspace(B_sym, 5.0)
    print(f"Đa thức đặc trưng: {np.round(coeffs, 6)}")
    print(f"Trị riêng: {np.round(eigvals, 6)}, dim N(5) = {N5.shape[1]}")

    A_pd = np.array([[5.0, 2.0, -1.0], [2.0, 1.0, -1.0], [-1.0, -1.0, 3.0]])
    B_psd = np.array([[1.0, -1.0], [-1.0, 1.0]])
    L_chol = ch2.cholesky_decomposition(A_pd)
    print(f"A_pd xac dinh duong (Sylvester): {ch2.is_positive_definite_sylvester(A_pd)}")
    print(f"B_psd xac dinh duong (Sylvester): {ch2.is_positive_definite_sylvester(B_psd)}")
    print(f"Cholesky ||L L^T - A_pd||_F = {ch2.norm_frobenius(L_chol @ L_chol.T - A_pd):.3e}")


def gram_schmidt_orthogonality_loss_experiment() -> None:
    """Thí nghiệm so sánh độ mất trực giao giữa Gram-Schmidt cổ điển (CGS) và cải tiến (MGS)."""
    print("\n=== 8. Thí nghiệm mất trực giao: CGS vs MGS trên hệ gần phụ thuộc (Lauchli) ===")
    for eps in [1e-4, 1e-6, 1e-8]:
        V = np.array(
            [
                [1.0, 1.0, 1.0],
                [eps, 0.0, 0.0],
                [0.0, eps, 0.0],
                [0.0, 0.0, eps],
            ],
            dtype=np.float64,
        )
        Q_cgs = ch2.gram_schmidt(V, tol=1e-12, method="classical")
        Q_mgs = ch2.gram_schmidt(V, tol=1e-12, method="modified")
        err_cgs = ch2.norm_frobenius(Q_cgs.T @ Q_cgs - np.eye(3))
        err_mgs = ch2.norm_frobenius(Q_mgs.T @ Q_mgs - np.eye(3))
        print(f"eps = {eps:.0e} -> ||Q_CGS^T Q_CGS - I||_F = {err_cgs:.3e} | ||Q_MGS^T Q_MGS - I||_F = {err_mgs:.3e}")


if __name__ == "__main__":
    run_lecture_examples()
    gram_schmidt_orthogonality_loss_experiment()

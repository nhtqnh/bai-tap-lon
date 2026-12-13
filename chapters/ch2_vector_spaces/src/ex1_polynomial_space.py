"""Bài tập tự đặt 1 (Cơ bản — Chương 2): Đổi cơ sở và ánh xạ tuyến tính trên không gian đa thức P_3[x].

Đề bài:
    Trong không gian vector thực P_3[x] (dim = 4), xét cơ sở chính tắc:
        Phi = {1, x, x^2, x^3}
    và cơ sở Taylor tại x = 1:
        B = {1, (x - 1), (x - 1)^2, (x - 1)^3}.
    Xét phép biến đổi tuyến tính T: P_3[x] -> P_3[x] định nghĩa bởi:
        T(p)(x) = p'(x) + p(x).
    Yêu cầu:
        1. Kiểm tra B là một cơ sở của P_3[x] và tìm ma trận chuyển P(Phi -> B) và P(B -> Phi).
        2. Tìm tọa độ của p(x) = 1 + 2x + 3x^2 + x^3 trong cơ sở B bằng [p]_B = P(B -> Phi) @ [p]_Phi.
        3. Lập ma trận A của T trong cơ sở Phi, kiểm tra Ker(T), Im(T) và tính A' = P^{-1} A P trong cơ sở B.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlmath import ch2


def solve_polynomial_space_exercise() -> dict[str, object]:
    """Giải bài toán P_3[x] bằng `mlmath.ch2` và trả về kết quả để đối chiếu."""
    # Cơ sở chính tắc Phi (tọa độ chính tắc = I_4)
    Phi = np.eye(4, dtype=np.float64)

    # Biểu diễn B trong Phi:
    # b_0 = 1                  -> [1,  0,  0, 0]^T
    # b_1 = x - 1              -> [-1, 1,  0, 0]^T
    # b_2 = (x - 1)^2          -> [1, -2,  1, 0]^T
    # b_3 = (x - 1)^3          -> [-1, 3, -3, 1]^T
    B = np.array(
        [
            [1.0, -1.0, 1.0, -1.0],
            [0.0, 1.0, -2.0, 3.0],
            [0.0, 0.0, 1.0, -3.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    rank_B = ch2.vector_system_rank(B, row_vectors=False)
    is_basis_B = ch2.is_linearly_independent(B, row_vectors=False)

    # P(Phi -> B) và P(B -> Phi)
    P_Phi_to_B = ch2.change_of_basis_matrix(Phi, B)
    P_B_to_Phi = ch2.change_of_basis_matrix(B, Phi)

    # p(x) = 1 + 2x + 3x^2 + x^3 -> [p]_Phi = [1, 2, 3, 1]^T
    # Khai triển quanh x = 1: p(1)=7, p'(1)=11, p''(1)=12, p'''(1)=6
    # -> p(x) = 7 + 11(x-1) + 6(x-1)^2 + 1(x-1)^3 -> [p]_B = [7, 11, 6, 1]^T
    p_Phi = np.array([1.0, 2.0, 3.0, 1.0], dtype=np.float64)
    p_B = P_B_to_Phi @ p_Phi

    # Toán tử T(p) = p' + p trên tọa độ Phi:
    # c_0 + c_1 x + c_2 x^2 + c_3 x^3 -> (c_0 + c_1) + (c_1 + 2 c_2) x + (c_2 + 3 c_3) x^2 + c_3 x^3
    T_op = lambda c: np.array([c[0] + c[1], c[1] + 2.0 * c[2], c[2] + 3.0 * c[3], c[3]], dtype=np.float64)
    A_Phi = ch2.linear_map_matrix(T_op, dim_in=4)
    ker_T, im_T = ch2.linear_map_kernel_image(A_Phi)

    # Ma trận A_B trong cơ sở B: A_B = P(Phi -> B)^{-1} A_Phi P(Phi -> B)
    A_B = ch2.similar_matrix(A_Phi, P_Phi_to_B)

    return {
        "rank_B": rank_B,
        "is_basis_B": is_basis_B,
        "P_Phi_to_B": P_Phi_to_B,
        "P_B_to_Phi": P_B_to_Phi,
        "p_B": p_B,
        "A_Phi": A_Phi,
        "ker_dim": ker_T.shape[1],
        "im_dim": im_T.shape[1],
        "A_B": A_B,
    }


if __name__ == "__main__":
    res = solve_polynomial_space_exercise()
    print("=== Bài tự đặt 1: Không gian đa thức P_3[x] ===")
    print(f"rank(B) = {res['rank_B']}, B la co so = {res['is_basis_B']}")
    print(f"P(B -> Phi) =\n{res['P_B_to_Phi']}")
    print(f"[p]_B = {res['p_B']} (dap an tinh tay: [7, 11, 6, 1])")
    print(f"Ma tran T trong Phi:\n{res['A_Phi']}")
    print(f"dim(Ker T) = {res['ker_dim']}, dim(Im T) = {res['im_dim']}")
    print(f"Ma tran T trong co so Taylor B (A' = P^-1 A P):\n{res['A_B']}")

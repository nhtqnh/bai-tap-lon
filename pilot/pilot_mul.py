import numpy as np


def matrix_mul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Nhân hai ma trận A (m x p) và B (p x n) theo định nghĩa đại số.

    Công thức:
        c_{ij} = sum_{k=0}^{p-1} a_{ik} * b_{kj}

    Độ phức tạp:
        - Thời gian: O(m * p * n)
        - Không gian: O(m * n)

    Không sử dụng toán tử `@`, `np.dot` hay `np.matmul`.
    """
    A_arr = np.asarray(A, dtype=np.float64)
    B_arr = np.asarray(B, dtype=np.float64)

    if A_arr.ndim != 2 or B_arr.ndim != 2:
        raise ValueError(
            f"Yêu cầu mảng 2D, nhận được A.ndim={A_arr.ndim}, B.ndim={B_arr.ndim}."
        )

    m, p_a = A_arr.shape
    p_b, n = B_arr.shape
    if p_a != p_b:
        raise ValueError(
            f"Không thể nhân ma trận kích thước ({m}, {p_a}) với ({p_b}, {n})."
        )

    C = np.zeros((m, n), dtype=np.float64)
    for i in range(m):
        for j in range(n):
            acc = 0.0
            for k in range(p_a):
                acc += A_arr[i, k] * B_arr[k, j]
            C[i, j] = acc
    return C

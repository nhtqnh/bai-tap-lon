"""Chương 1: Ma trận và Định thức (tự cài đặt không dùng @, np.dot, np.linalg.*)."""

import numpy as np


def transpose(A: np.ndarray) -> np.ndarray:
    """Chuyển vị ma trận thực hoặc phức A (shape m x n -> n x m)."""
    raise NotImplementedError


def conjugate_transpose(A: np.ndarray) -> np.ndarray:
    """Chuyển vị liên hợp A^H của ma trận phức A."""
    raise NotImplementedError


def matrix_add(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Cộng hai ma trận cùng kích thước."""
    raise NotImplementedError


def matrix_mul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Nhân hai ma trận theo định nghĩa c_ij = sum_k a_ik * b_kj (không dùng @ hay np.dot)."""
    raise NotImplementedError


def matrix_power(A: np.ndarray, k: int) -> np.ndarray:
    """Tính lũy thừa A^k với ma trận vuông A và số nguyên k >= 0."""
    raise NotImplementedError


def is_echelon(A: np.ndarray, tol: float = 1e-10) -> bool:
    """Kiểm tra ma trận A có ở dạng bậc thang hay không."""
    raise NotImplementedError


def is_upper_triangular(A: np.ndarray, tol: float = 1e-10) -> bool:
    """Kiểm tra ma trận vuông A có là tam giác trên hay không."""
    raise NotImplementedError


def is_lower_triangular(A: np.ndarray, tol: float = 1e-10) -> bool:
    """Kiểm tra ma trận vuông A có là tam giác dưới hay không."""
    raise NotImplementedError


def is_diagonal(A: np.ndarray, tol: float = 1e-10) -> bool:
    """Kiểm tra ma trận vuông A có là ma trận đường chéo hay không."""
    raise NotImplementedError


def is_symmetric(A: np.ndarray, tol: float = 1e-10) -> bool:
    """Kiểm tra ma trận vuông thực A có đối xứng (A = A^T) hay không."""
    raise NotImplementedError


def is_hermitian(A: np.ndarray, tol: float = 1e-10) -> bool:
    """Kiểm tra ma trận vuông phức A có là Hermitian (A = A^H) hay không."""
    raise NotImplementedError


def det_laplace(A: np.ndarray) -> float:
    """Tính định thức bằng khai triển Laplace đệ quy (độ phức tạp O(n!))."""
    raise NotImplementedError


def det_gauss(A: np.ndarray, tol: float = 1e-12) -> float:
    """Tính định thức bằng biến đổi sơ cấp về tam giác trên (O(n^3), theo dõi dấu hoán vị)."""
    raise NotImplementedError


def matrix_rank(A: np.ndarray, tol: float = 1e-10) -> int:
    """Tìm hạng của ma trận bằng biến đổi sơ cấp về dạng bậc thang."""
    raise NotImplementedError


def inverse_gj(A: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Tìm nghịch đảo bằng Gauss-Jordan trên (A | I) có chọn pivot; ném ValueError nếu det(A)=0."""
    raise NotImplementedError


def inverse_adjugate(A: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Tìm nghịch đảo bằng công thức A^-1 = adj(A) / det(A); ném ValueError nếu det(A)=0."""
    raise NotImplementedError

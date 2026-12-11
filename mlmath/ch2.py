"""Chương 2: Không gian vector và Ánh xạ tuyến tính."""

from typing import Callable
import numpy as np


def is_linearly_independent(vectors: np.ndarray, tol: float = 1e-10) -> bool:
    """Kiểm tra hệ vector (các hàng hoặc cột tùy quy ước) có độc lập tuyến tính không."""
    raise NotImplementedError


def vector_system_rank(vectors: np.ndarray, tol: float = 1e-10) -> int:
    """Tính hạng của một hệ vector."""
    raise NotImplementedError


def extract_basis(vectors: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Trích một cơ sở độc lập tuyến tính cực đại từ hệ sinh."""
    raise NotImplementedError


def norm_l2(x: np.ndarray) -> float:
    """Tính chuẩn Euclid ||x||_2."""
    raise NotImplementedError


def norm_linf(x: np.ndarray) -> float:
    """Tính chuẩn Max ||x||_inf."""
    raise NotImplementedError


def norm_lp(x: np.ndarray, p: float) -> float:
    """Tính chuẩn l_p ||x||_p với p >= 1."""
    raise NotImplementedError


def norm_frobenius(A: np.ndarray) -> float:
    """Tính chuẩn Frobenius ||A||_F."""
    raise NotImplementedError


def change_of_basis_matrix(B: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Tìm ma trận chuyển cơ sở P(B -> S) bằng thuật toán (B* | S*) -> (I | A)."""
    raise NotImplementedError


def gram_schmidt(V: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Trực chuẩn hóa hệ vector độc lập tuyến tính (các cột của V) bằng Gram-Schmidt."""
    raise NotImplementedError


def linear_map_matrix(f: Callable[[np.ndarray], np.ndarray], dim_in: int) -> np.ndarray:
    """Lập ma trận chính tắc của ánh xạ tuyến tính f: R^n -> R^m."""
    raise NotImplementedError


def linear_map_kernel_image(A: np.ndarray, tol: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    """Tìm cơ sở của Ker(f) và Im(f) từ ma trận ánh xạ A."""
    raise NotImplementedError


def similar_matrix(A: np.ndarray, P: np.ndarray) -> np.ndarray:
    """Tính ma trận ánh xạ trong cơ sở mới theo công thức A' = P^-1 A P."""
    raise NotImplementedError


def eigenvalues_eigenvectors(A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tìm trị riêng và vector riêng của ma trận vuông A."""
    raise NotImplementedError


def orthogonal_diagonalize(A: np.ndarray, tol: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    """Chéo hóa trực giao ma trận đối xứng thực A: trả về (P, D) với P^T A P = D."""
    raise NotImplementedError


def is_positive_definite_sylvester(A: np.ndarray, tol: float = 1e-10) -> bool:
    """Kiểm tra ma trận đối xứng A có xác định dương theo tiêu chuẩn Sylvester không."""
    raise NotImplementedError


def cholesky_decomposition(A: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Khai triển Cholesky A = L L^H cho ma trận xác định dương; trả về ma trận tam giác dưới L."""
    raise NotImplementedError


def matrix_trace(A: np.ndarray) -> float:
    """Tính vết (trace) của ma trận vuông A."""
    raise NotImplementedError

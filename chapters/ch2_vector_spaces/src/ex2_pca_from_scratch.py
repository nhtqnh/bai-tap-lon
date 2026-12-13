"""Bài tập tự đặt 2 (Ứng dụng ML — Chương 2): Cài đặt PCA từ đầu bằng `mlmath.ch2`.

Quy trình:
    1. Chuẩn hóa tâm dữ liệu X_c = X - mean(X).
    2. Lập ma trận hiệp phương sai mẫu Sigma = (1 / (n - 1)) X_c^T X_c (đối xứng, PSD/PD).
    3. Kiểm tra tính xác định dương của Sigma bằng tiêu chuẩn Sylvester và khai triển Cholesky.
    4. Chéo hóa trực giao Sigma bằng thuật toán Jacobi tự cài (`orthogonal_diagonalize`).
    5. Sắp xếp các trị riêng giảm dần, chiếu dữ liệu lên k thành phần chính đầu Z = X_c P_k,
       tính tỷ lệ phương sai giữ lại và sai số tái tạo, đối chiếu với `np.linalg.eigh`.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from mlmath import ch2


def pca_from_scratch(X: np.ndarray, n_components: int) -> dict[str, np.ndarray | float | bool]:
    """Thực hiện PCA từ đầu trên dữ liệu X (n_samples, n_features) chỉ dùng `mlmath.ch2`."""
    X_arr = np.array(X, dtype=np.float64, copy=True)
    if X_arr.ndim != 2:
        raise ValueError("X phải là ma trận 2D (n_samples, n_features).")
    n_samples, n_features = X_arr.shape
    if n_samples < 2:
        raise ValueError("Cần ít nhất 2 mẫu để tính ma trận hiệp phương sai.")
    if not (1 <= n_components <= n_features):
        raise ValueError(f"n_components phải trong [1, {n_features}], nhận được {n_components}.")

    mean = np.sum(X_arr, axis=0) / float(n_samples)
    X_centered = X_arr - mean
    cov = (X_centered.T @ X_centered) / float(n_samples - 1)

    is_pd = ch2.is_positive_definite_sylvester(cov)
    L_chol = ch2.cholesky_decomposition(cov) if is_pd else None

    P, D = ch2.orthogonal_diagonalize(cov)
    eigvals = np.diag(D)
    desc_idx = np.argsort(eigvals)[::-1]
    eigvals_sorted = eigvals[desc_idx]
    components = P[:, desc_idx].copy()

    P_k = components[:, :n_components]
    Z = X_centered @ P_k
    X_reconstructed = Z @ P_k.T + mean

    total_var = ch2.matrix_trace(cov)
    explained_ratio = eigvals_sorted[:n_components] / total_var
    recon_error_frob = ch2.norm_frobenius(X_arr - X_reconstructed)

    return {
        "mean": mean,
        "cov": cov,
        "is_pd": is_pd,
        "cholesky_L": L_chol,
        "eigenvalues": eigvals_sorted,
        "components": components,
        "projected": Z,
        "reconstructed": X_reconstructed,
        "explained_variance_ratio": explained_ratio,
        "total_variance": total_var,
        "reconstruction_error_frobenius": recon_error_frob,
    }


def generate_correlated_dataset(n_samples: int = 80, seed: int = 42) -> np.ndarray:
    """Sinh dữ liệu 4 chiều có tương quan tuyến tính mạnh để kiểm chứng PCA."""
    rng = np.random.default_rng(seed)
    z1 = rng.normal(0.0, 3.0, size=n_samples)
    z2 = rng.normal(0.0, 1.2, size=n_samples)
    x1 = z1 + 0.1 * rng.normal(size=n_samples)
    x2 = 2.0 * z1 - 0.5 * z2 + 0.15 * rng.normal(size=n_samples)
    x3 = -z1 + z2 + 0.1 * rng.normal(size=n_samples)
    x4 = 0.3 * z2 + 0.2 * rng.normal(size=n_samples)
    return np.column_stack([x1, x2, x3, x4]) + np.array([1.0, -2.0, 0.5, 3.0])


if __name__ == "__main__":
    X_data = generate_correlated_dataset()
    res = pca_from_scratch(X_data, n_components=2)
    cov_mat = res["cov"]
    eig_np, vec_np = np.linalg.eigh(cov_mat)
    eig_np_desc = eig_np[::-1]

    print("=== Bài tự đặt 2: PCA từ đầu (mlmath.ch2) ===")
    print(f"Ma tran hiep phuong sai xac dinh duong (Sylvester): {res['is_pd']}")
    print(f"Tri rieng (Jacobi tu cai): {res['eigenvalues']}")
    print(f"Tri rieng (np.linalg.eigh): {eig_np_desc}")
    print(f"Sai lech max tri rieng: {np.max(np.abs(res['eigenvalues'] - eig_np_desc)):.3e}")
    print(f"Ty le phuong sai giu lai (2 thanh phan): {np.sum(res['explained_variance_ratio']) * 100:.2f}%")
    print(f"Sai so tai tao ||X - X_hat||_F: {res['reconstruction_error_frobenius']:.4f}")

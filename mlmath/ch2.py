"""Chương 2: Không gian vector và Ánh xạ tuyến tính.

Quy ước `tol`: ngưỡng tương đối theo độ lớn max|a_ij| của ma trận đầu vào.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

from mlmath.ch1 import det_gauss, inverse_gj, is_hermitian, is_symmetric


def _validate_tol(tol: float) -> float:
    """Kiểm tra ngưỡng sai số tol > 0 hữu hạn."""
    if isinstance(tol, (bool, np.bool_)) or not isinstance(tol, (int, float, np.integer, np.floating)):
        raise ValueError(f"Tham số tol phải là số thực dương, nhận được {type(tol).__name__}.")
    tol_val = float(tol)
    if not np.isfinite(tol_val) or tol_val <= 0.0:
        raise ValueError(f"Tham số tol phải lớn hơn 0 và hữu hạn, nhận được tol={tol}.")
    return tol_val


def _as_1d_array(x: np.ndarray, *, allow_complex: bool = False, name: str = "x") -> np.ndarray:
    """Chuẩn hóa đầu vào thành bản sao mảng 1D khác rỗng (float64 hoặc complex128)."""
    raw = np.asarray(x)
    if raw.ndim != 1:
        raise ValueError(f"Yêu cầu vector 1 chiều cho `{name}`, nhận được ndim={raw.ndim}.")
    if raw.shape[0] == 0:
        raise ValueError(f"Vector `{name}` không được rỗng.")
    if np.issubdtype(raw.dtype, np.bool_) or raw.dtype == object:
        for v in raw.flat:
            if isinstance(v, (bool, np.bool_)):
                raise TypeError(f"Vector `{name}` không được chứa kiểu bool.")
    if np.iscomplexobj(raw):
        if not allow_complex:
            raise ValueError(f"Vector `{name}` chỉ hỗ trợ số thực, nhận được mảng phức.")
        arr = np.array(raw, dtype=np.complex128, copy=True)
    else:
        arr = np.array(raw, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Vector `{name}` chứa giá trị NaN hoặc vô cực (inf).")
    return arr


def _as_2d_array(
    A: np.ndarray, *, allow_complex: bool = False, non_empty: bool = True, name: str = "A"
) -> np.ndarray:
    """Chuẩn hóa đầu vào thành bản sao mảng 2D (float64 hoặc complex128) và kiểm tra hợp lệ."""
    raw = np.asarray(A)
    if raw.ndim != 2:
        raise ValueError(f"Yêu cầu mảng 2 chiều cho `{name}`, nhận được ndim={raw.ndim} với shape={raw.shape}.")
    if non_empty and (raw.shape[0] == 0 or raw.shape[1] == 0):
        raise ValueError(f"Ma trận `{name}` không được rỗng, nhận được shape={raw.shape}.")
    if np.issubdtype(raw.dtype, np.bool_) or raw.dtype == object:
        for v in raw.flat:
            if isinstance(v, (bool, np.bool_)):
                raise TypeError(f"Ma trận `{name}` không được chứa kiểu bool.")
    if np.iscomplexobj(raw):
        if not allow_complex:
            raise ValueError(f"Ma trận `{name}` chỉ hỗ trợ số thực, nhận được mảng phức.")
        arr = np.array(raw, dtype=np.complex128, copy=True)
    else:
        arr = np.array(raw, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Ma trận `{name}` chứa giá trị NaN hoặc vô cực (inf).")
    return arr


def _as_square_array(A: np.ndarray, *, allow_complex: bool = False, name: str = "A") -> np.ndarray:
    """Chuẩn hóa đầu vào thành bản sao ma trận vuông 2D khác rỗng."""
    arr = _as_2d_array(A, allow_complex=allow_complex, non_empty=True, name=name)
    if arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Yêu cầu ma trận vuông (n x n) cho `{name}`, nhận được shape={arr.shape}.")
    return arr


def _rref(
    A: np.ndarray, tol: float = 1e-10, *, allow_complex: bool = False, scale: float | None = None
) -> tuple[np.ndarray, list[int]]:
    """Đưa ma trận A về dạng bậc thang rút gọn (RREF) có chọn pivot cực đại.

    Trả về:
        (R, pivot_cols): Ma trận RREF và danh sách chỉ số các cột trụ.
    """
    tol_val = _validate_tol(tol)
    R = _as_2d_array(A, allow_complex=allow_complex, non_empty=True)
    m, n = R.shape
    threshold = tol_val * (_scale(R) if scale is None else scale)
    pivot_cols: list[int] = []
    row = 0
    for col in range(n):
        if row >= m:
            break
        col_slice = np.abs(R[row:, col])
        rel_pivot = int(np.argmax(col_slice))
        pivot_row = row + rel_pivot
        if abs(R[pivot_row, col]) <= threshold:
            continue
        if pivot_row != row:
            R[[row, pivot_row], :] = R[[pivot_row, row], :]
        pivot_val = R[row, col]
        R[row, :] = R[row, :] / pivot_val
        for r in range(m):
            if r != row and abs(R[r, col]) > 0.0:
                factor = R[r, col]
                R[r, :] = R[r, :] - factor * R[row, :]
        pivot_cols.append(col)
        row += 1
    return R, pivot_cols


def vector_system_rank(
    vectors: np.ndarray, tol: float = 1e-10, *, row_vectors: bool = True
) -> int:
    """Tính hạng của một hệ vector trong R^n.

    Công thức:
        rank(B) = rank(B*) = số phần tử trụ (pivot) sau khi đưa ma trận liên kết B*
        về dạng bậc thang rút gọn (RREF).

    Tham số:
        vectors: Mảng 2D chứa hệ vector. Mặc định mỗi hàng là 1 vector (`row_vectors=True`,
            shape (m, n)); nếu `row_vectors=False` thì mỗi cột là 1 vector (shape (n, m)).
        tol: Ngưỡng nhận biết pivot bằng 0 (mặc định 1e-10).
        row_vectors: True nếu các vector xếp theo hàng, False nếu xếp theo cột.

    Giá trị trả về:
        Số nguyên >= 0 là hạng của hệ vector.

    Trường hợp biên:
        Ném ValueError nếu `vectors` không phải mảng 2D, rỗng, hoặc `tol <= 0`.

    Độ phức tạp:
        Thời gian O(m * n * min(m, n)), không gian O(m * n).
    """
    V = _as_2d_array(vectors, name="vectors")
    mat = V if row_vectors else V.T
    _, pivots = _rref(mat, tol=tol)
    return len(pivots)


def is_linearly_independent(
    vectors: np.ndarray, tol: float = 1e-10, *, row_vectors: bool = True
) -> bool:
    """Kiểm tra hệ vector có độc lập tuyến tính không.

    Công thức:
        Hệ B = {u_1, ..., u_m} độc lập tuyến tính <=> rank(B) == m.

    Tham số:
        vectors: Mảng 2D chứa m vector trong R^n (mỗi hàng là 1 vector khi `row_vectors=True`).
        tol: Ngưỡng nhận biết phụ thuộc tuyến tính (mặc định 1e-10).
        row_vectors: True nếu các vector xếp theo hàng, False nếu xếp theo cột.

    Giá trị trả về:
        True nếu hệ độc lập tuyến tính, False nếu phụ thuộc tuyến tính.

    Trường hợp biên:
        Hệ chứa vector 0 hoặc có m > n luôn trả về False. Ném ValueError nếu đầu vào sai chiều/rỗng.

    Độ phức tạp:
        Thời gian O(m * n * min(m, n)), không gian O(m * n).
    """
    V = _as_2d_array(vectors, name="vectors")
    num_vectors = V.shape[0] if row_vectors else V.shape[1]
    dim_space = V.shape[1] if row_vectors else V.shape[0]
    if num_vectors > dim_space:
        return False
    return vector_system_rank(V, tol=tol, row_vectors=row_vectors) == num_vectors


def extract_basis(
    vectors: np.ndarray, tol: float = 1e-10, *, row_vectors: bool = True
) -> np.ndarray:
    """Trích một cơ sở độc lập tuyến tính cực đại từ hệ sinh.

    Công thức:
        Xếp hệ thành ma trận liên kết cột B* = ([v_1] ... [v_m]). Các cột trụ (pivot columns)
        trong RREF của B* tương ứng với các vector độc lập tuyến tính cực đại trong hệ gốc.

    Tham số:
        vectors: Mảng 2D chứa hệ sinh (mặc định mỗi hàng là 1 vector khi `row_vectors=True`).
        tol: Ngưỡng nhận biết pivot bằng 0 (mặc định 1e-10).
        row_vectors: True nếu mỗi hàng là 1 vector, False nếu mỗi cột là 1 vector.

    Giá trị trả về:
        Mảng 2D chứa các vector cơ sở cùng quy ước hàng/cột với đầu vào
        (shape (r, n) nếu `row_vectors=True`, shape (n, r) nếu `row_vectors=False`).

    Trường hợp biên:
        Nếu mọi vector đều bằng 0 (rank = 0), trả về mảng rỗng có shape (0, n) hoặc (n, 0).

    Độ phức tạp:
        Thời gian O(m * n * min(m, n)), không gian O(m * n).
    """
    V = _as_2d_array(vectors, name="vectors")
    col_mat = V.T if row_vectors else V
    _, pivot_cols = _rref(col_mat, tol=tol)
    basis_cols = col_mat[:, pivot_cols].copy()
    return basis_cols.T if row_vectors else basis_cols


def norm_l2(x: np.ndarray) -> float:
    """Tính chuẩn Euclid ||x||_2.

    Công thức:
        ||x||_2 = sqrt(sum_{i=1}^n |x_i|^2), dùng chuẩn hóa theo phần tử lớn nhất để tránh tràn số.

    Tham số:
        x: Vector 1D thực hoặc phức kích thước (n,).

    Giá trị trả về:
        Số thực >= 0 là chuẩn Euclid của x.

    Trường hợp biên:
        x = 0 trả về 0.0. Ném ValueError nếu x không phải mảng 1D hoặc rỗng.

    Độ phức tạp:
        Thời gian O(n), không gian O(n).
    """
    arr = _as_1d_array(x, allow_complex=True)
    abs_arr = np.abs(arr)
    m = float(np.max(abs_arr))
    if m == 0.0:
        return 0.0
    scaled = abs_arr / m
    return float(m * math.sqrt(float(np.sum(scaled * scaled))))


def norm_linf(x: np.ndarray) -> float:
    """Tính chuẩn Max ||x||_inf.

    Công thức:
        ||x||_inf = max_{i=1..n} |x_i|.

    Tham số:
        x: Vector 1D thực hoặc phức kích thước (n,).

    Giá trị trả về:
        Số thực >= 0 là chuẩn Max của x.

    Trường hợp biên:
        x = 0 trả về 0.0. Ném ValueError nếu x không phải mảng 1D hoặc rỗng.

    Độ phức tạp:
        Thời gian O(n), không gian O(n).
    """
    arr = _as_1d_array(x, allow_complex=True)
    return float(np.max(np.abs(arr)))


def norm_lp(x: np.ndarray, p: float) -> float:
    """Tính chuẩn l_p ||x||_p với p >= 1.

    Công thức:
        ||x||_p = (sum_{i=1}^n |x_i|^p)^(1/p) với 1 <= p < +inf;
        nếu p = +inf quy về ||x||_inf.

    Tham số:
        x: Vector 1D thực hoặc phức kích thước (n,).
        p: Bậc chuẩn (số thực >= 1 hoặc +inf).

    Giá trị trả về:
        Số thực >= 0 là chuẩn l_p của x.

    Trường hợp biên:
        Ném ValueError nếu p < 1, NaN, bool, hoặc x không hợp lệ.

    Độ phức tạp:
        Thời gian O(n), không gian O(n).
    """
    if isinstance(p, (bool, np.bool_)) or not isinstance(p, (int, float, np.integer, np.floating)):
        raise ValueError(f"Bậc chuẩn p phải là số thực >= 1, nhận được {p!r}.")
    p_val = float(p)
    if math.isnan(p_val) or p_val < 1.0:
        raise ValueError(f"Bậc chuẩn p phải >= 1, nhận được p={p}.")
    if math.isinf(p_val) and p_val > 0.0:
        return norm_linf(x)
    arr = _as_1d_array(x, allow_complex=True)
    abs_arr = np.abs(arr)
    m = float(np.max(abs_arr))
    if m == 0.0:
        return 0.0
    scaled = abs_arr / m
    return float(m * (float(np.sum(scaled**p_val)) ** (1.0 / p_val)))


def norm_frobenius(A: np.ndarray) -> float:
    """Tính chuẩn Frobenius ||A||_F.

    Công thức:
        ||A||_F = sqrt(sum_{i=1}^m sum_{j=1}^n |a_{ij}|^2).

    Tham số:
        A: Ma trận 2D thực hoặc phức kích thước (m, n).

    Giá trị trả về:
        Số thực >= 0 là chuẩn Frobenius của A.

    Trường hợp biên:
        A = 0 trả về 0.0. Ném ValueError nếu A không phải mảng 2D hoặc rỗng.

    Độ phức tạp:
        Thời gian O(m * n), không gian O(m * n).
    """
    arr = _as_2d_array(A, allow_complex=True)
    abs_arr = np.abs(arr)
    m = float(np.max(abs_arr))
    if m == 0.0:
        return 0.0
    scaled = abs_arr / m
    return float(m * math.sqrt(float(np.sum(scaled * scaled))))


def change_of_basis_matrix(B: np.ndarray, S: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Tìm ma trận chuyển cơ sở P(B -> S) bằng thuật toán (B* | S*) -> (I | A).

    Công thức (mục 2.3.3):
        Các cột của B (B*) là tọa độ của cơ sở B; các cột của S (S*) là tọa độ của cơ sở S.
        Biến đổi sơ cấp hàng đưa (B* | S*) -> (I_n | A), suy ra P(B -> S) = A
        sao cho cột thứ j của A là [s_j]_B và [u]_B = A @ [u]_S.

    Tham số:
        B: Ma trận vuông (n, n) có các cột là các vector của cơ sở B.
        S: Ma trận vuông (n, n) có các cột là các vector của cơ sở S.
        tol: Ngưỡng kiểm tra phần tử trụ suy biến (mặc định 1e-12).

    Giá trị trả về:
        Ma trận vuông (n, n) là P(B -> S).

    Trường hợp biên:
        Ném ValueError nếu B hoặc S không vuông, khác kích thước, hoặc không độc lập tuyến tính (suy biến).

    Độ phức tạp:
        Thời gian O(n^3), không gian O(n^2).
    """
    tol_val = _validate_tol(tol)
    B_mat = _as_square_array(B, name="B")
    S_mat = _as_square_array(S, name="S")
    if B_mat.shape != S_mat.shape:
        raise ValueError(
            f"Hai cơ sở B và S phải cùng kích thước (n, n), nhận được {B_mat.shape} và {S_mat.shape}."
        )
    n = B_mat.shape[0]
    if vector_system_rank(S_mat, tol=tol_val, row_vectors=False) < n:
        raise ValueError("Hệ S không phải là cơ sở (các cột phụ thuộc tuyến tính).")

    aug = np.hstack([B_mat, S_mat])
    threshold = tol_val * _scale(B_mat)
    for i in range(n):
        rel_pivot = int(np.argmax(np.abs(aug[i:, i])))
        pivot_row = i + rel_pivot
        if abs(aug[pivot_row, i]) <= threshold:
            raise ValueError("Hệ B không phải là cơ sở (ma trận B* suy biến).")
        if pivot_row != i:
            aug[[i, pivot_row], :] = aug[[pivot_row, i], :]
        aug[i, :] = aug[i, :] / aug[i, i]
        for r in range(n):
            if r != i and aug[r, i] != 0.0:
                aug[r, :] = aug[r, :] - aug[r, i] * aug[i, :]
    return aug[:, n:].copy()


def gram_schmidt(V: np.ndarray, tol: float = 1e-10, *, method: str = "classical") -> np.ndarray:
    """Trực chuẩn hóa hệ vector độc lập tuyến tính (các cột của V) bằng Gram-Schmidt.

    Công thức (mục 2.3.4):
        - Classical (theo bài giảng): u'_k = v_k - sum_{j=1}^{k-1} <v_k, u_j> u_j, u_k = u'_k / ||u'_k||_2.
        - Modified (tùy chọn): cập nhật tuần tự w <- w - <w, u_j> u_j để giảm mất trực giao.

    Tham số:
        V: Ma trận 2D kích thước (n, k) với k <= n chứa k vector cột độc lập tuyến tính.
        tol: Ngưỡng nhận biết vector phụ thuộc tuyến tính (||u'_k|| <= tol * ||u_k||).
        method: "classical" (mặc định) hoặc "modified".

    Giá trị trả về:
        Ma trận Q kích thước (n, k) có các cột trực chuẩn: Q^T Q = I_k và span(Q) = span(V).

    Trường hợp biên:
        Ném ValueError nếu V sai chiều, k > n, method không hợp lệ, hoặc hệ phụ thuộc tuyến tính.

    Độ phức tạp:
        Thời gian O(n * k^2), không gian O(n * k).
    """
    tol_val = _validate_tol(tol)
    if method not in {"classical", "modified"}:
        raise ValueError(f"Tham số method phải là 'classical' hoặc 'modified', nhận được {method!r}.")
    V_mat = _as_2d_array(V, name="V")
    n, k = V_mat.shape
    if k > n:
        raise ValueError(f"Số vector k={k} lớn hơn số chiều n={n}, hệ chắc chắn phụ thuộc tuyến tính.")

    Q = np.zeros((n, k), dtype=np.float64)
    for j in range(k):
        v_j = V_mat[:, j]
        u = v_j.copy()
        if method == "classical":
            for i in range(j):
                q_i = Q[:, i]
                proj = float(np.sum(v_j * q_i))
                u = u - proj * q_i
        else:
            for i in range(j):
                q_i = Q[:, i]
                proj = float(np.sum(u * q_i))
                u = u - proj * q_i
        u_norm = norm_l2(u)
        v_norm_j = norm_l2(V_mat[:, j])
        threshold = tol_val * v_norm_j if v_norm_j > 0.0 else 0.0
        if u_norm <= threshold or u_norm == 0.0:
            raise ValueError(
                f"Hệ vector phụ thuộc tuyến tính (hoặc gần phụ thuộc) tại cột {j}: ||u'_j||={u_norm:.3e} <= {threshold:.3e}."
            )
        Q[:, j] = u / u_norm
    return Q


def linear_map_matrix(f: Callable[[np.ndarray], np.ndarray], dim_in: int) -> np.ndarray:
    """Lập ma trận chính tắc của ánh xạ tuyến tính f: R^n -> R^m.

    Công thức (Định nghĩa 4, mục 2.4.2):
        A = ([f(e_1)]  [f(e_2)]  ...  [f(e_n)]) trong R^{m x n},
        sao cho [f(x)] = A @ [x] với mọi x thuộc R^n.

    Tham số:
        f: Hàm nhận vector 1D shape (dim_in,) và trả về vector 1D shape (m,).
        dim_in: Số chiều không gian nguồn n >= 1.

    Giá trị trả về:
        Ma trận A kích thước (m, dim_in) kiểu float64.

    Trường hợp biên:
        Ném ValueError nếu `dim_in < 1`, `f` không khả gọi, hoặc ảnh f(e_j) không đồng nhất kích thước.

    Độ phức tạp:
        n lần gọi f + O(m * n) sao chép.
    """
    if not callable(f):
        raise ValueError("Tham số `f` phải là một callable.")
    if isinstance(dim_in, (bool, np.bool_)) or not isinstance(dim_in, (int, np.integer)) or int(dim_in) < 1:
        raise ValueError(f"Số chiều nguồn `dim_in` phải là số nguyên >= 1, nhận được {dim_in!r}.")
    n = int(dim_in)

    cols: list[np.ndarray] = []
    dim_out: int | None = None
    for j in range(n):
        e_j = np.zeros(n, dtype=np.float64)
        e_j[j] = 1.0
        img = _as_1d_array(np.asarray(f(e_j)), name=f"f(e_{j})")
        if dim_out is None:
            dim_out = img.shape[0]
        elif img.shape[0] != dim_out:
            raise ValueError(
                f"Kích thước ảnh không nhất quán: f(e_0) có chiều {dim_out}, f(e_{j}) có chiều {img.shape[0]}."
            )
        cols.append(img)

    assert dim_out is not None
    A = np.zeros((dim_out, n), dtype=np.float64)
    for j, col in enumerate(cols):
        A[:, j] = col
    return A


def linear_map_kernel_image(A: np.ndarray, tol: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    """Tìm cơ sở của Ker(f) và Im(f) từ ma trận ánh xạ A (m x n).

    Công thức:
        - Đưa A về dạng bậc thang rút gọn RREF.
        - Cơ sở Im(f): các cột của A ban đầu ứng với các cột trụ (shape (m, r)).
        - Cơ sở Ker(f): các nghiệm cơ bản từ các biến tự do ứng với R x = 0 (shape (n, n - r)).
        - Thỏa mãn định lý hạng–số khuyết: dim(Im f) + dim(Ker f) = r + (n - r) = n.

    Tham số:
        A: Ma trận ánh xạ tuyến tính kích thước (m, n).
        tol: Ngưỡng nhận biết pivot bằng 0 (mặc định 1e-10).

    Giá trị trả về:
        (ker_basis, im_basis) với mỗi cột là một vector cơ sở:
        ker_basis có shape (n, n - r), im_basis có shape (m, r).

    Trường hợp biên:
        - Đơn ánh (r = n): ker_basis có shape (n, 0).
        - Ánh xạ không (r = 0): im_basis có shape (m, 0), ker_basis = I_n.

    Độ phức tạp:
        Thời gian O(m * n * min(m, n)), không gian O(m * n).
    """
    A_mat = _as_2d_array(A, name="A")
    m, n = A_mat.shape
    R, pivot_cols = _rref(A_mat, tol=tol)
    pivot_set = set(pivot_cols)
    free_cols = [c for c in range(n) if c not in pivot_set]

    im_basis = A_mat[:, pivot_cols].copy()
    ker_basis = np.zeros((n, len(free_cols)), dtype=np.float64)
    for k, free_c in enumerate(free_cols):
        ker_basis[free_c, k] = 1.0
        for row_idx, piv_c in enumerate(pivot_cols):
            ker_basis[piv_c, k] = -R[row_idx, free_c]

    return ker_basis, im_basis


def similar_matrix(A: np.ndarray, P: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Tính ma trận ánh xạ trong cơ sở mới theo công thức A' = P^-1 A P.

    Công thức (Định lý 5, mục 2.4.3):
        Nếu P = P(B -> B') thì A' = P^-1 @ A @ P (tái sử dụng `inverse_gj` từ Chương 1).

    Tham số:
        A: Ma trận vuông (n, n) của phép biến đổi tuyến tính trong cơ sở cũ B.
        P: Ma trận vuông (n, n) khả nghịch là ma trận chuyển cơ sở P(B -> B').
        tol: Ngưỡng kiểm tra tính khả nghịch của P.

    Giá trị trả về:
        Ma trận đồng dạng A' kích thước (n, n).

    Trường hợp biên:
        Ném ValueError nếu A hoặc P không vuông, khác kích thước, hoặc P suy biến.

    Độ phức tạp:
        Thời gian O(n^3), không gian O(n^2).
    """
    A_mat = _as_square_array(A, name="A")
    P_mat = _as_square_array(P, name="P")
    if A_mat.shape != P_mat.shape:
        raise ValueError(f"A và P phải cùng kích thước, nhận được {A_mat.shape} và {P_mat.shape}.")
    s_p = _scale(P_mat)
    P_inv = inverse_gj(P_mat / s_p, tol=tol) / s_p
    return (P_inv @ A_mat @ P_mat).astype(np.float64)


def characteristic_polynomial(A: np.ndarray) -> np.ndarray:
    """Lập hệ số đa thức đặc trưng p(lambda) = det(lambda * I - A) bằng Faddeev-LeVerrier.

    Công thức:
        p(lambda) = lambda^n + c_{n-1} lambda^{n-1} + ... + c_0,
        với M_1 = I, c_{n-1} = -trace(A),
        M_k = A M_{k-1} + c_{n-k+1} I, c_{n-k} = -(1/k) trace(A M_k).

    Tham số:
        A: Ma trận vuông thực kích thước (n, n).

    Giá trị trả về:
        Mảng 1D kích thước (n + 1,) chứa hệ số [1, c_{n-1}, ..., c_0] từ bậc cao đến bậc 0.

    Trường hợp biên:
        Ném ValueError nếu A không vuông hoặc rỗng.

    Độ phức tạp:
        Thời gian O(n^4), không gian O(n^2).
    """
    A_mat = _as_square_array(A, name="A")
    n = A_mat.shape[0]
    coeffs = np.zeros(n + 1, dtype=np.float64)
    coeffs[0] = 1.0
    I_n = np.eye(n, dtype=np.float64)
    M = np.zeros((n, n), dtype=np.float64)

    for k in range(1, n + 1):
        M = I_n if k == 1 else (A_mat @ M + coeffs[k - 1] * I_n)
        AM = A_mat @ M
        coeffs[k] = -matrix_trace(AM) / float(k)
    return coeffs


def eigenspace(A: np.ndarray, eigenvalue: float | complex, tol: float = 1e-8) -> np.ndarray:
    """Tìm cơ sở của không gian riêng N_lambda = Ker(A - lambda * I).

    Công thức (mục 2.5.3):
        N_lambda = {x : (A - lambda * I) x = 0}, tìm bằng RREF của (A - lambda * I).

    Tham số:
        A: Ma trận vuông kích thước (n, n) (thực hoặc phức).
        eigenvalue: Trị riêng lambda (thực hoặc phức).
        tol: Ngưỡng nhận biết pivot bằng 0 khi giải RREF.

    Giá trị trả về:
        Ma trận 2D shape (n, g) có các cột là các vector cơ sở trực chuẩn (hoặc đơn vị) của N_lambda,
        trong đó g là số bội hình học của lambda.

    Trường hợp biên:
        Nếu lambda không phải trị riêng (chỉ có nghiệm tầm thường), trả về shape (n, 0).

    Độ phức tạp:
        Thời gian O(n^3), không gian O(n^2).
    """
    tol_val = _validate_tol(tol)
    if isinstance(eigenvalue, (bool, np.bool_)) or not isinstance(
        eigenvalue, (int, float, complex, np.integer, np.floating, np.complexfloating)
    ):
        raise ValueError(f"Trị riêng phải là số thực hoặc phức, nhận được {eigenvalue!r}.")
    lam = complex(eigenvalue)
    scale = max(_scale(np.asarray(A)), abs(lam))
    use_complex = np.iscomplexobj(A) or abs(lam.imag) > tol_val * scale
    A_mat = _as_square_array(A, allow_complex=use_complex, name="A")
    n = A_mat.shape[0]

    if use_complex:
        shift = A_mat.astype(np.complex128) - lam * np.eye(n, dtype=np.complex128)
        R, pivot_cols = _rref(shift, tol=tol_val, allow_complex=True, scale=scale)
        dtype = np.complex128
    else:
        shift = A_mat.astype(np.float64) - lam.real * np.eye(n, dtype=np.float64)
        R, pivot_cols = _rref(shift, tol=tol_val, allow_complex=False, scale=scale)
        dtype = np.float64

    pivot_set = set(pivot_cols)
    free_cols = [c for c in range(n) if c not in pivot_set]
    basis = np.zeros((n, len(free_cols)), dtype=dtype)
    for k, free_c in enumerate(free_cols):
        basis[free_c, k] = 1.0
        for row_idx, piv_c in enumerate(pivot_cols):
            basis[piv_c, k] = -R[row_idx, free_c]

    # Trực chuẩn hóa các cột cơ sở của N_lambda để kết quả gọn và ổn định
    if basis.shape[1] > 0:
        for k in range(basis.shape[1]):
            col = basis[:, k]
            for prev in range(k):
                q_prev = basis[:, prev]
                proj = np.sum(np.conjugate(q_prev) * col)
                col = col - proj * q_prev
            nrm = norm_l2(col)
            if nrm > tol_val:
                basis[:, k] = col / nrm
    return basis


def orthogonal_diagonalize(A: np.ndarray, tol: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    """Chéo hóa trực giao ma trận đối xứng thực A: trả về (P, D) với P^T A P = D.

    Thuật toán:
        Thuật toán quay Jacobi cho ma trận đối xứng thực (tự cài từ đầu, không dùng np.linalg.eigh):
        lặp tìm phần tử ngoài đường chéo lớn nhất |S_{pq}| và áp dụng phép quay Givens góc theta
        để khử S_{pq} về 0, cập nhật đồng thời ma trận trực giao P.

    Tham số:
        A: Ma trận vuông đối xứng thực kích thước (n, n).
        tol: Ngưỡng kiểm tra đối xứng và điều kiện dừng Jacobi (mặc định 1e-10).

    Giá trị trả về:
        (P, D):
            - P: Ma trận trực giao kích thước (n, n) (P^T P = I_n), cột j là vector riêng ứng với D[j, j].
            - D: Ma trận đường chéo kích thước (n, n) chứa các trị riêng thực sắp tăng dần.

    Trường hợp biên:
        Ném ValueError nếu A không vuông, rỗng, hoặc không đối xứng thực trong ngưỡng `tol`.

    Độ phức tạp:
        Thời gian O(n^3) mỗi lượt quét (hội tụ bậc hai), không gian O(n^2).
    """
    tol_val = _validate_tol(tol)
    A_mat = _as_square_array(A, allow_complex=False, name="A")
    s_a = _scale(A_mat)
    if not is_symmetric(A_mat / s_a, tol=tol_val):
        raise ValueError("Ma trận A không đối xứng thực, không thể chéo hóa trực giao (Định lý 2, mục 2.6.2).")

    n = A_mat.shape[0]
    S = 0.5 * (A_mat + A_mat.T) / s_a
    P = np.eye(n, dtype=np.float64)
    if n == 1:
        return P, S * s_a

    scale = max(1.0, norm_frobenius(S))
    stop_tol = min(tol_val, 1e-13) * scale
    max_iters = max(200, 100 * n * n)

    for _ in range(max_iters):
        # Tìm phần tử ngoài đường chéo có trị tuyệt đối lớn nhất
        abs_off = np.abs(S)
        np.fill_diagonal(abs_off, 0.0)
        flat_idx = int(np.argmax(abs_off))
        p, q = divmod(flat_idx, n)
        max_val = abs_off[p, q]
        if max_val <= stop_tol:
            break
        if p > q:
            p, q = q, p

        a_pp = S[p, p]
        a_qq = S[q, q]
        a_pq = S[p, q]
        if abs(a_pq) <= stop_tol:
            break

        tau = (a_qq - a_pp) / (2.0 * a_pq)
        if tau >= 0.0:
            t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
        else:
            t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
        c = 1.0 / math.sqrt(1.0 + t * t)
        s = t * c

        # Cập nhật S = G^T S G chỉ trên hàng/cột p và q
        S[p, p] = a_pp - t * a_pq
        S[q, q] = a_qq + t * a_pq
        S[p, q] = 0.0
        S[q, p] = 0.0

        for r in range(n):
            if r != p and r != q:
                s_rp = S[r, p]
                s_rq = S[r, q]
                new_rp = c * s_rp - s * s_rq
                new_rq = s * s_rp + c * s_rq
                S[r, p] = new_rp
                S[p, r] = new_rp
                S[r, q] = new_rq
                S[q, r] = new_rq

        # Cập nhật ma trận trực giao P <- P @ G
        p_col = P[:, p].copy()
        q_col = P[:, q].copy()
        P[:, p] = c * p_col - s * q_col
        P[:, q] = s * p_col + c * q_col

    eigvals = np.diag(S).copy()
    order = np.argsort(eigvals)
    eigvals = eigvals[order]
    P = P[:, order].copy()
    D = np.diag(eigvals * s_a)
    return P, D


def _householder_hessenberg(A: np.ndarray) -> np.ndarray:
    """Đưa ma trận vuông thực A về dạng Hessenberg trên bằng biến đổi Householder."""
    n = A.shape[0]
    H = A.copy()
    for k in range(n - 2):
        x = H[k + 1 :, k].copy()
        norm_x = norm_l2(x)
        if norm_x == 0.0:
            continue
        v = x.copy()
        v[0] = v[0] + (norm_x if x[0] >= 0.0 else -norm_x)
        v_norm = norm_l2(v)
        if v_norm == 0.0:
            continue
        v = v / v_norm
        # H[k+1:, k:] <- H[k+1:, k:] - 2 v (v^T H[k+1:, k:])
        sub_right = H[k + 1 :, k:]
        H[k + 1 :, k:] = sub_right - 2.0 * np.outer(v, v @ sub_right)
        # H[:, k+1:] <- H[:, k+1:] - 2 (H[:, k+1:] v) v^T
        sub_left = H[:, k + 1 :]
        H[:, k + 1 :] = sub_left - 2.0 * np.outer(sub_left @ v, v)
        H[k + 2 :, k] = 0.0
    return H


def _givens_coeffs(a: float, b: float) -> tuple[float, float]:
    """Tính hệ số quay Givens (c, s) sao cho [[c, s], [-s, c]]^T [a, b]^T = [r, 0]^T."""
    if b == 0.0:
        return 1.0, 0.0
    if abs(b) > abs(a):
        t = a / b
        s = math.copysign(1.0 / math.sqrt(1.0 + t * t), b)
        c = s * t
    else:
        t = b / a
        c = math.copysign(1.0 / math.sqrt(1.0 + t * t), a)
        s = c * t
    return c, s


def _qr_eigenvalues_real(A: np.ndarray, tol: float = 1e-12) -> list[complex]:
    """Tìm toàn bộ n trị riêng (thực hoặc phức) của ma trận vuông thực A bằng Hessenberg + QR dịch bước."""
    n = A.shape[0]
    if n == 1:
        return [complex(A[0, 0])]
    H = _householder_hessenberg(A)
    eigs: list[complex] = []
    m = n
    scale = max(1.0, norm_frobenius(H))
    eps = 1e-13 * scale
    iter_count = 0
    max_iters = 500 * max(1, n)

    while m > 0:
        if m == 1:
            eigs.append(complex(H[0, 0]))
            break
        if m == 2:
            a11, a12 = H[0, 0], H[0, 1]
            a21, a22 = H[1, 0], H[1, 1]
            tr = a11 + a22
            det2 = a11 * a22 - a12 * a21
            disc = tr * tr - 4.0 * det2
            if disc >= 0.0:
                sqrt_d = math.sqrt(disc)
                eigs.append(complex(0.5 * (tr + sqrt_d), 0.0))
                eigs.append(complex(0.5 * (tr - sqrt_d), 0.0))
            else:
                sqrt_d = math.sqrt(-disc)
                eigs.append(complex(0.5 * tr, 0.5 * sqrt_d))
                eigs.append(complex(0.5 * tr, -0.5 * sqrt_d))
            break

        # Kiểm tra tách khối (deflation) tại hàng dưới cùng hoặc thứ hai từ dưới lên
        sub_last = abs(H[m - 1, m - 2])
        diag_sum_1 = max(scale, abs(H[m - 2, m - 2]) + abs(H[m - 1, m - 1]))
        if sub_last <= eps * diag_sum_1 / scale:
            eigs.append(complex(H[m - 1, m - 1]))
            m -= 1
            iter_count = 0
            continue

        sub_prev = abs(H[m - 2, m - 3])
        if sub_prev <= eps:
            a11, a12 = H[m - 2, m - 2], H[m - 2, m - 1]
            a21, a22 = H[m - 1, m - 2], H[m - 1, m - 1]
            tr = a11 + a22
            det2 = a11 * a22 - a12 * a21
            disc = tr * tr - 4.0 * det2
            if disc >= 0.0:
                sqrt_d = math.sqrt(disc)
                eigs.append(complex(0.5 * (tr + sqrt_d), 0.0))
                eigs.append(complex(0.5 * (tr - sqrt_d), 0.0))
            else:
                sqrt_d = math.sqrt(-disc)
                eigs.append(complex(0.5 * tr, 0.5 * sqrt_d))
                eigs.append(complex(0.5 * tr, -0.5 * sqrt_d))
            m -= 2
            iter_count = 0
            continue

        # Chọn bước Francis Double-Shift (từ khối 2x2 góc dưới phải)
        iter_count += 1
        if iter_count > max_iters:
            raise ValueError("QR Francis không hội tụ; không trả về trị riêng xấp xỉ sai.")

        if iter_count % 10 == 0:
            # Dịch đặc biệt (exceptional shift) phá chu kỳ đối xứng như ma trận hoán vị vòng
            s_shift = abs(H[m - 1, m - 2]) + abs(H[m - 2, m - 3])
            p_shift = (0.75 * s_shift) ** 2 + H[m - 1, m - 1] ** 2
            tr = 1.5 * s_shift
            det2 = p_shift
        else:
            a11, a12 = H[m - 2, m - 2], H[m - 2, m - 1]
            a21, a22 = H[m - 1, m - 2], H[m - 1, m - 1]
            tr = a11 + a22
            det2 = a11 * a22 - a12 * a21

        # Tìm vị trí khởi đầu l của vùng Hessenberg không tách
        l_idx = 0
        for idx in range(m - 2, 0, -1):
            if abs(H[idx, idx - 1]) <= eps:
                l_idx = idx
                break

        # Cột đầu của đa thức bước kép (H^2 - tr*H + det2*I) e_1 trên khối [l_idx : m]
        if m - l_idx >= 3:
            h00, h01 = H[l_idx, l_idx], H[l_idx, l_idx + 1]
            h10, h11 = H[l_idx + 1, l_idx], H[l_idx + 1, l_idx + 1]
            h21 = H[l_idx + 2, l_idx + 1]
            x = h00 * h00 + h01 * h10 - tr * h00 + det2
            y = h10 * (h00 + h11 - tr)
            z = h10 * h21

            for k in range(l_idx, m - 1):
                # Áp dụng phép biến đổi Householder cấp 3 (hoặc 2 ở bước cuối)
                end_r = min(k + 3, m)
                v_vec = np.array([x, y, z][: end_r - k], dtype=np.float64)
                v_norm = norm_l2(v_vec)
                if v_norm > 0.0:
                    v_vec[0] = v_vec[0] + (v_norm if v_vec[0] >= 0.0 else -v_norm)
                    vn = norm_l2(v_vec)
                    if vn > 0.0:
                        v_vec = v_vec / vn
                        col_start = max(l_idx, k - 1)
                        sub_r = H[k:end_r, col_start:m]
                        H[k:end_r, col_start:m] = sub_r - 2.0 * np.outer(v_vec, v_vec @ sub_r)
                        row_end = min(k + 4, m)
                        sub_l = H[l_idx:row_end, k:end_r]
                        H[l_idx:row_end, k:end_r] = sub_l - 2.0 * np.outer(sub_l @ v_vec, v_vec)
                if k + 1 < m - 1:
                    x = H[k + 1, k]
                    y = H[k + 2, k]
                    z = H[k + 3, k] if k + 3 < m else 0.0
        else:
            # Khối 2x2: bước QR đơn Wilkinson
            c, s = _givens_coeffs(H[l_idx, l_idx] - H[m - 1, m - 1], H[l_idx + 1, l_idx])
            G = np.array([[c, -s], [s, c]], dtype=np.float64)
            H[l_idx:m, l_idx:m] = G.T @ H[l_idx:m, l_idx:m] @ G

    return eigs


def eigenvalues_eigenvectors(A: np.ndarray, tol: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    """Tìm trị riêng và vector riêng của ma trận vuông A.

    Thuật toán:
        - Nếu A đối xứng thực: chéo hóa trực giao Jacobi cho n trị riêng thực và n vector riêng trực chuẩn.
        - Nếu A tổng quát: dùng Hessenberg + Francis Double-Shift QR để giải phương trình đặc trưng
          det(A - lambda I) = 0, sau đó giải hệ thuần nhất (A - lambda I)x = 0 bằng RREF để tìm
          các không gian riêng N_lambda.

    Tham số:
        A: Ma trận vuông thực kích thước (n, n).
        tol: Ngưỡng gom cụm trị riêng và ngưỡng pivot trong RREF (mặc định 1e-8).

    Giá trị trả về:
        (eigenvalues, eigenvectors):
            - eigenvalues: Mảng 1D các trị riêng (float64 nếu toàn bộ thực, complex128 nếu có nghiệm phức).
            - eigenvectors: Ma trận 2D (n, k) với mỗi cột j là vector riêng đơn vị ứng với eigenvalues[j],
              thỏa A @ v_j = eigenvalues[j] * v_j (với ma trận chéo hóa được thì k = n).

    Trường hợp biên:
        - Ma trận có trị riêng bội: tìm đủ số chiều không gian riêng N_lambda.
        - Ma trận khuyết (defective): trả về các vector riêng độc lập tuyến tính hiện có (k < n).
        - Ném ValueError nếu A không vuông hoặc rỗng.

    Độ phức tạp:
        Thời gian O(n^3), không gian O(n^2).
    """
    tol_val = _validate_tol(tol)
    A_mat = _as_square_array(A, allow_complex=False, name="A")
    s_a = _scale(A_mat)
    A_mat = A_mat / s_a  # trị riêng được nhân lại s_a trước khi trả về
    if is_symmetric(A_mat, tol=tol_val):
        P, D = orthogonal_diagonalize(A_mat, tol=tol_val)
        return np.diag(D) * s_a, P

    raw_eigs = _qr_eigenvalues_real(A_mat)
    scale = max(1.0, norm_frobenius(A_mat))
    cluster_tol = max(1e-6, tol_val * scale)

    # Gom cụm các trị riêng trùng nhau trong ngưỡng cluster_tol
    clusters: list[list[complex]] = []
    for lam in raw_eigs:
        placed = False
        for grp in clusters:
            mean_val = sum(grp) / len(grp)
            if abs(lam - mean_val) <= cluster_tol:
                grp.append(lam)
                placed = True
                break
        if not placed:
            clusters.append([lam])

    distinct_eigs: list[complex] = []
    for grp in clusters:
        mean_lam = sum(grp) / len(grp)
        if abs(mean_lam.imag) <= cluster_tol:
            mean_lam = complex(mean_lam.real, 0.0)
        distinct_eigs.append(mean_lam)

    has_complex = any(abs(lam.imag) > cluster_tol for lam in distinct_eigs)
    eig_list: list[complex] = []
    vec_cols: list[np.ndarray] = []

    rref_tol = max(1e-7, tol_val * scale)
    for lam in distinct_eigs:
        basis = eigenspace(A_mat, lam, tol=rref_tol)
        for j in range(basis.shape[1]):
            eig_list.append(lam)
            vec_cols.append(basis[:, j])

    n = A_mat.shape[0]
    if not vec_cols:
        dtype = np.complex128 if has_complex else np.float64
        return np.array([], dtype=dtype), np.zeros((n, 0), dtype=dtype)

    if has_complex:
        eig_arr = np.array(eig_list, dtype=np.complex128) * s_a
        vec_arr = np.column_stack([v.astype(np.complex128) for v in vec_cols])
    else:
        eig_arr = np.array([v.real for v in eig_list], dtype=np.float64) * s_a
        vec_arr = np.column_stack([v.real.astype(np.float64) for v in vec_cols])
    return eig_arr, vec_arr


def matrix_power_diagonalized(A: np.ndarray, k: int, tol: float = 1e-10) -> np.ndarray:
    """Tính A^k cho ma trận đối xứng thực A bằng chéo hóa trực giao: A^k = P D^k P^T.

    Công thức (Nhận xét 2, mục 2.6.2):
        Nếu P^-1 A P = D thì A^k = P D^k P^-1 = P D^k P^T (với P trực giao).
        Hỗ trợ k nguyên >= 0, và cả k < 0 khi mọi trị riêng khác 0 (A khả nghịch).

    Tham số:
        A: Ma trận vuông đối xứng thực kích thước (n, n).
        k: Số mũ nguyên.
        tol: Ngưỡng kiểm tra đối xứng và khả nghịch.

    Giá trị trả về:
        Ma trận (n, n) là A^k.

    Trường hợp biên:
        Ném ValueError nếu k không phải số nguyên, A không đối xứng, hoặc k < 0 khi A suy biến.

    Độ phức tạp:
        Thời gian O(n^3), không gian O(n^2).
    """
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)):
        raise ValueError(f"Số mũ k phải là số nguyên, nhận được k={k!r}.")
    exp = int(k)
    P, D = orthogonal_diagonalize(A, tol=tol)
    diag_vals = np.diag(D)
    if exp < 0 and np.any(np.abs(diag_vals) <= _validate_tol(tol)):
        raise ValueError("Ma trận suy biến (có trị riêng = 0), không thể tính lũy thừa âm A^k.")
    if exp == 0:
        return np.eye(A.shape[0], dtype=np.float64)
    pow_diag = np.diag(diag_vals**exp)
    return (P @ pow_diag @ P.T).astype(np.float64)


def is_positive_definite_sylvester(A: np.ndarray, tol: float = 1e-10) -> bool:
    """Kiểm tra ma trận đối xứng A có xác định dương theo tiêu chuẩn Sylvester không.

    Công thức (Tính chất 3, mục 2.6.3):
        Với ma trận đối xứng A = (a_{ij})_{n x n}, chuẩn hóa A_unit = A / scale(A):
        A xác định dương <=> mọi ma trận vuông con góc trái A_k = A_unit[:k, :k] (k = 1..n)
        đều có det(A_k) / det(A_{k-1}) > tol (tính bằng `det_gauss` từ Chương 1, quy ước det(A_0) = 1).

    Tham số:
        A: Ma trận vuông thực kích thước (n, n).
        tol: Ngưỡng kiểm tra đối xứng và dương nghiêm ngặt tương đối (mặc định 1e-10).

    Giá trị trả về:
        True nếu A đối xứng và xác định dương; False nếu ngược lại.

    Trường hợp biên:
        Ma trận không đối xứng trả về False. Ném ValueError nếu A không vuông, rỗng, hoặc tol <= 0.

    Độ phức tạp:
        Thời gian O(n^4), không gian O(n^2).
    """
    tol_val = _validate_tol(tol)
    A_mat = _as_square_array(A, allow_complex=False, name="A")
    A_unit = A_mat / _scale(A_mat)
    if not is_symmetric(A_unit, tol=tol_val):
        return False
    n = len(A_unit)
    prev = 1.0
    for k in range(1, n + 1):
        minor = det_gauss(A_unit[:k, :k], tol=min(tol_val, 1e-12))
        if minor / prev <= tol_val:
            return False
        prev = minor
    return True

def cholesky_decomposition(A: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Khai triển Cholesky A = L L^H cho ma trận xác định dương; trả về ma trận tam giác dưới L.

    Công thức (Tính chất 5, mục 2.6.3):
        L_{jj} = sqrt(Re(A_{jj}) - sum_{k=0}^{j-1} |L_{jk}|^2),
        L_{ij} = (1 / L_{jj}) * (A_{ij} - sum_{k=0}^{j-1} L_{ik} * conj(L_{jk})) với i > j.

    Tham số:
        A: Ma trận vuông đối xứng thực hoặc Hermitian phức xác định dương kích thước (n, n).
        tol: Ngưỡng kiểm tra đối xứng/Hermitian và tính xác định dương (mặc định 1e-10).

    Giá trị trả về:
        Ma trận tam giác dưới L kích thước (n, n) với các phần tử đường chéo thực dương sao cho L @ L^H = A.

    Trường hợp biên:
        Ném ValueError nếu A không vuông, không đối xứng/Hermitian, hoặc không xác định dương.

    Độ phức tạp:
        Thời gian O(n^3), không gian O(n^2).
    """
    tol_val = _validate_tol(tol)
    is_cplx = np.iscomplexobj(A)
    A_mat = _as_square_array(A, allow_complex=True, name="A")
    if is_cplx:
        if not is_hermitian(A_mat, tol=tol_val):
            raise ValueError("Ma trận phức không phải Hermitian, không thể khai triển Cholesky.")
    else:
        if not is_symmetric(A_mat, tol=tol_val):
            raise ValueError("Ma trận thực không đối xứng, không thể khai triển Cholesky.")

    n = A_mat.shape[0]
    L = np.zeros((n, n), dtype=A_mat.dtype)
    threshold = tol_val * _scale(A_mat)
    for j in range(n):
        row_sum = float(np.sum(np.abs(L[j, :j]) ** 2))
        diag_sq = float(np.real(A_mat[j, j])) - row_sum
        if diag_sq <= threshold:
            raise ValueError(
                f"Ma trận không xác định dương tại bước j={j} (phần tử dưới căn = {diag_sq:.3e} <= {threshold:.3e})."
            )
        diag_val = math.sqrt(diag_sq)
        L[j, j] = diag_val
        for i in range(j + 1, n):
            dot_prev = np.sum(L[i, :j] * np.conjugate(L[j, :j]))
            L[i, j] = (A_mat[i, j] - dot_prev) / diag_val
    return L


def matrix_trace(A: np.ndarray) -> float:
    """Tính vết (trace) của ma trận vuông A.

    Công thức (mục 2.6.4):
        trace(A) = sum_{i=0}^{n-1} a_{ii}.

    Tham số:
        A: Ma trận vuông thực kích thước (n, n).

    Giá trị trả về:
        Số thực float là tổng các phần tử trên đường chéo chính.

    Trường hợp biên:
        Ném ValueError nếu A không vuông hoặc rỗng.

    Độ phức tạp:
        Thời gian O(n), không gian O(n^2) cho bản sao kiểm tra hợp lệ.
    """
    A_mat = _as_square_array(A, allow_complex=False, name="A")
    n = A_mat.shape[0]
    total = 0.0
    for i in range(n):
        total += float(A_mat[i, i])
    return total

def _scale(A: np.ndarray) -> float:
    """Trả về độ lớn phần tử lớn nhất của ma trận (tối thiểu 1.0 nếu ma trận toàn 0)."""
    m = float(np.max(np.abs(A)))
    return m if m > 0.0 else 1.0
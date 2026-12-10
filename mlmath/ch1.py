"""Chương 1: Ma trận và Định thức (tự cài đặt không dùng @, np.dot, np.matmul, np.linalg.*)."""

import numpy as np


def _validate_tol(tol: float) -> float:
    """Kiểm tra ngưỡng sai số tol > 0 hợp lệ."""
    if isinstance(tol, bool) or not isinstance(tol, (int, float, np.floating)):
        raise ValueError(f"Tham số tol phải là số thực dương, nhận được {type(tol).__name__}.")
    tol_val = float(tol)
    if not np.isfinite(tol_val) or tol_val <= 0.0:
        raise ValueError(f"Tham số tol phải lớn hơn 0 và hữu hạn, nhận được tol={tol}.")
    return tol_val


def _as_2d_array(
    A: np.ndarray, *, allow_complex: bool = False, non_empty: bool = True
) -> np.ndarray:
    """Chuẩn hóa đầu vào thành bản sao mảng 2D (float64 hoặc complex128) và kiểm tra hợp lệ."""
    raw = np.asarray(A)
    if raw.ndim != 2:
        raise ValueError(f"Yêu cầu mảng 2 chiều, nhận được ndim={raw.ndim} với shape={raw.shape}.")
    if non_empty and (raw.shape[0] == 0 or raw.shape[1] == 0):
        raise ValueError(f"Ma trận không được rỗng, nhận được shape={raw.shape}.")
    if np.iscomplexobj(raw):
        if not allow_complex:
            raise ValueError("Hàm chỉ hỗ trợ ma trận thực, nhận được mảng số phức.")
        return np.array(raw, dtype=np.complex128, copy=True)
    return np.array(raw, dtype=np.float64, copy=True)


def _as_square_array(A: np.ndarray, *, allow_complex: bool = False) -> np.ndarray:
    """Chuẩn hóa đầu vào thành bản sao ma trận vuông 2D khác rỗng."""
    arr = _as_2d_array(A, allow_complex=allow_complex, non_empty=True)
    if arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Yêu cầu ma trận vuông (n x n), nhận được shape={arr.shape}.")
    return arr


def _minor_matrix(A: np.ndarray, row: int, col: int) -> np.ndarray:
    """Tạo ma trận con bằng cách xóa hàng `row` và cột `col` của ma trận vuông A."""
    n = A.shape[0]
    row_mask = [r for r in range(n) if r != row]
    col_mask = [c for c in range(n) if c != col]
    return A[np.ix_(row_mask, col_mask)]


def transpose(A: np.ndarray) -> np.ndarray:
    """Chuyển vị ma trận thực hoặc phức A (shape m x n -> n x m).

    Công thức:
        (A^T)_{ji} = A_{ij}, với 0 <= i < m, 0 <= j < n.

    Tham số:
        A: Mảng 2D kích thước (m, n), phần tử thực hoặc phức.

    Giá trị trả về:
        Bản sao mảng 2D kích thước (n, m) là chuyển vị của A.

    Trường hợp biên:
        Ném ValueError nếu A không phải mảng 2D hoặc có kích thước 0.

    Độ phức tạp:
        Thời gian O(m * n), không gian O(m * n).
    """
    A_arr = _as_2d_array(A, allow_complex=True)
    m, n = A_arr.shape
    res = np.zeros((n, m), dtype=A_arr.dtype)
    for i in range(m):
        for j in range(n):
            res[j, i] = A_arr[i, j]
    return res


def conjugate_transpose(A: np.ndarray) -> np.ndarray:
    """Chuyển vị liên hợp A^H của ma trận thực hoặc phức A.

    Công thức:
        (A^H)_{ji} = conjugate(A_{ij}), với 0 <= i < m, 0 <= j < n.

    Tham số:
        A: Mảng 2D kích thước (m, n), phần tử thực hoặc phức.

    Giá trị trả về:
        Mảng 2D kích thước (n, m) là chuyển vị liên hợp của A.

    Trường hợp biên:
        Ném ValueError nếu A không phải mảng 2D hoặc có kích thước 0.

    Độ phức tạp:
        Thời gian O(m * n), không gian O(m * n).
    """
    A_arr = _as_2d_array(A, allow_complex=True)
    m, n = A_arr.shape
    res = np.zeros((n, m), dtype=A_arr.dtype)
    is_cplx = np.iscomplexobj(A_arr)
    for i in range(m):
        for j in range(n):
            res[j, i] = np.conjugate(A_arr[i, j]) if is_cplx else A_arr[i, j]
    return res


def matrix_add(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Cộng hai ma trận thực cùng kích thước.

    Công thức:
        C_{ij} = A_{ij} + B_{ij}.

    Tham số:
        A: Ma trận 2D thực kích thước (m, n).
        B: Ma trận 2D thực kích thước (m, n).

    Giá trị trả về:
        Ma trận 2D float64 kích thước (m, n) là tổng A + B.

    Trường hợp biên:
        Ném ValueError nếu A hoặc B không phải mảng 2D, rỗng, hoặc khác shape.

    Độ phức tạp:
        Thời gian O(m * n), không gian O(m * n).
    """
    A_arr = _as_2d_array(A)
    B_arr = _as_2d_array(B)
    if A_arr.shape != B_arr.shape:
        raise ValueError(
            f"Hai ma trận phải cùng kích thước để cộng, nhận được {A_arr.shape} và {B_arr.shape}."
        )
    m, n = A_arr.shape
    C = np.zeros((m, n), dtype=np.float64)
    for i in range(m):
        for j in range(n):
            C[i, j] = A_arr[i, j] + B_arr[i, j]
    return C


def matrix_mul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Nhân hai ma trận theo định nghĩa c_ij = sum_k a_ik * b_kj (không dùng @ hay np.dot).

    Công thức:
        c_{ij} = sum_{k=0}^{p-1} a_{ik} * b_{kj}.

    Tham số:
        A: Ma trận 2D thực kích thước (m, p).
        B: Ma trận 2D thực kích thước (p, n).

    Giá trị trả về:
        Ma trận 2D float64 kích thước (m, n) là tích A * B.

    Trường hợp biên:
        Ném ValueError nếu ndim != 2, ma trận rỗng, hoặc số cột A khác số hàng B.

    Độ phức tạp:
        Thời gian O(m * p * n), không gian O(m * n).
    """
    A_arr = _as_2d_array(A)
    B_arr = _as_2d_array(B)
    m, p_a = A_arr.shape
    p_b, n = B_arr.shape
    if p_a != p_b:
        raise ValueError(
            f"Không thể nhân ma trận kích thước ({m}, {p_a}) với ({p_b}, {n})."
        )
    C = np.zeros((m, n), dtype=np.float64)
    for i in range(m):
        for k in range(p_a):
            a_ik = A_arr[i, k]
            if a_ik != 0.0:
                C[i, :] += a_ik * B_arr[k, :]
    return C


def matrix_power(A: np.ndarray, k: int) -> np.ndarray:
    """Tính lũy thừa A^k với ma trận vuông A và số nguyên k >= 0.

    Công thức:
        A^0 = I_n; với k > 0 dùng lũy thừa nhị phân trên phép nhân `matrix_mul`.

    Tham số:
        A: Ma trận vuông 2D thực kích thước (n, n).
        k: Số mũ nguyên không âm (k >= 0).

    Giá trị trả về:
        Ma trận 2D float64 kích thước (n, n) là A^k.

    Trường hợp biên:
        Ném ValueError nếu A không vuông hoặc k không phải số nguyên >= 0.

    Độ phức tạp:
        Thời gian O(n^3 * log(k)), không gian O(n^2).
    """
    A_arr = _as_square_array(A)
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or int(k) < 0:
        raise ValueError(f"Số mũ k phải là số nguyên không âm (>= 0), nhận được k={k!r}.")
    n = A_arr.shape[0]
    exp = int(k)
    result = np.eye(n, dtype=np.float64)
    base = A_arr
    while exp > 0:
        if exp % 2 == 1:
            result = matrix_mul(result, base)
        exp //= 2
        if exp > 0:
            base = matrix_mul(base, base)
    return result


def is_echelon(A: np.ndarray, tol: float = 1e-10) -> bool:
    """Kiểm tra ma trận A có ở dạng bậc thang hàng (Row Echelon Form) hay không.

    Điều kiện toán học:
        1. Mọi hàng toàn 0 (|a_ij| <= tol với mọi j) phải nằm bên dưới các hàng khác 0.
        2. Chỉ số cột phần tử khác 0 đầu tiên (leading entry) của hàng dưới phải lớn hơn ngặt
           chỉ số cột leading entry của hàng ngay trên nó.

    Tham số:
        A: Ma trận 2D thực kích thước (m, n).
        tol: Ngưỡng coi giá trị bằng 0 (tol > 0).

    Giá trị trả về:
        True nếu A ở dạng bậc thang, ngược lại False.

    Trường hợp biên:
        Ném ValueError nếu A không phải mảng 2D, rỗng, hoặc tol <= 0. Ma trận toàn 0 trả về True.

    Độ phức tạp:
        Thời gian O(m * n), không gian O(m * n) cho bản sao chuẩn hóa.
    """
    A_arr = _as_2d_array(A)
    tol_val = _validate_tol(tol)
    m, n = A_arr.shape
    prev_lead = -1
    seen_zero_row = False
    for i in range(m):
        lead = -1
        for j in range(n):
            if abs(A_arr[i, j]) > tol_val:
                lead = j
                break
        if lead == -1:
            seen_zero_row = True
        else:
            if seen_zero_row or lead <= prev_lead:
                return False
            prev_lead = lead
    return True


def is_upper_triangular(A: np.ndarray, tol: float = 1e-10) -> bool:
    """Kiểm tra ma trận vuông A có là tam giác trên hay không.

    Công thức:
        |a_{ij}| <= tol với mọi i > j.

    Tham số:
        A: Ma trận vuông 2D thực kích thước (n, n).
        tol: Ngưỡng dung sai (> 0).

    Giá trị trả về:
        True nếu A là ma trận tam giác trên, ngược lại False.

    Trường hợp biên:
        Ném ValueError nếu A không vuông hoặc tol <= 0. Ma trận 1x1 luôn là True.

    Độ phức tạp:
        Thời gian O(n^2), không gian O(n^2).
    """
    A_arr = _as_square_array(A)
    tol_val = _validate_tol(tol)
    n = A_arr.shape[0]
    for i in range(n):
        for j in range(i):
            if abs(A_arr[i, j]) > tol_val:
                return False
    return True


def is_lower_triangular(A: np.ndarray, tol: float = 1e-10) -> bool:
    """Kiểm tra ma trận vuông A có là tam giác dưới hay không.

    Công thức:
        |a_{ij}| <= tol với mọi i < j.

    Tham số:
        A: Ma trận vuông 2D thực kích thước (n, n).
        tol: Ngưỡng dung sai (> 0).

    Giá trị trả về:
        True nếu A là ma trận tam giác dưới, ngược lại False.

    Trường hợp biên:
        Ném ValueError nếu A không vuông hoặc tol <= 0. Ma trận 1x1 luôn là True.

    Độ phức tạp:
        Thời gian O(n^2), không gian O(n^2).
    """
    A_arr = _as_square_array(A)
    tol_val = _validate_tol(tol)
    n = A_arr.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            if abs(A_arr[i, j]) > tol_val:
                return False
    return True


def is_diagonal(A: np.ndarray, tol: float = 1e-10) -> bool:
    """Kiểm tra ma trận vuông A có là ma trận đường chéo hay không.

    Công thức:
        |a_{ij}| <= tol với mọi i != j (vừa là tam giác trên vừa là tam giác dưới).

    Tham số:
        A: Ma trận vuông 2D thực kích thước (n, n).
        tol: Ngưỡng dung sai (> 0).

    Giá trị trả về:
        True nếu A là ma trận đường chéo, ngược lại False.

    Trường hợp biên:
        Ném ValueError nếu A không vuông hoặc tol <= 0.

    Độ phức tạp:
        Thời gian O(n^2), không gian O(n^2).
    """
    return is_upper_triangular(A, tol=tol) and is_lower_triangular(A, tol=tol)


def is_symmetric(A: np.ndarray, tol: float = 1e-10) -> bool:
    """Kiểm tra ma trận vuông thực A có đối xứng (A = A^T) hay không.

    Công thức:
        |a_{ij} - a_{ji}| <= tol với mọi 0 <= i < j < n.

    Tham số:
        A: Ma trận vuông 2D thực kích thước (n, n).
        tol: Ngưỡng dung sai (> 0).

    Giá trị trả về:
        True nếu A đối xứng trong ngưỡng tol, ngược lại False.

    Trường hợp biên:
        Ném ValueError nếu A không vuông, chứa số phức, hoặc tol <= 0.

    Độ phức tạp:
        Thời gian O(n^2), không gian O(n^2).
    """
    A_arr = _as_square_array(A)
    tol_val = _validate_tol(tol)
    n = A_arr.shape[0]
    for i in range(n):
        for j in range(i + 1, n):
            if abs(A_arr[i, j] - A_arr[j, i]) > tol_val:
                return False
    return True


def is_hermitian(A: np.ndarray, tol: float = 1e-10) -> bool:
    """Kiểm tra ma trận vuông phức/thực A có là Hermitian (A = A^H) hay không.

    Công thức:
        |a_{ij} - conjugate(a_{ji})| <= tol với mọi 0 <= i <= j < n.

    Tham số:
        A: Ma trận vuông 2D thực hoặc phức kích thước (n, n).
        tol: Ngưỡng dung sai (> 0).

    Giá trị trả về:
        True nếu A là ma trận Hermitian, ngược lại False.

    Trường hợp biên:
        Ném ValueError nếu A không vuông hoặc tol <= 0. Đường chéo có phần ảo khác 0 trả về False.

    Độ phức tạp:
        Thời gian O(n^2), không gian O(n^2).
    """
    A_arr = _as_square_array(A, allow_complex=True)
    tol_val = _validate_tol(tol)
    n = A_arr.shape[0]
    for i in range(n):
        for j in range(i, n):
            if abs(A_arr[i, j] - np.conjugate(A_arr[j, i])) > tol_val:
                return False
    return True


def _det_laplace_recursive(A: np.ndarray) -> float:
    """Hàm đệ quy nội bộ tính định thức Laplace sau khi đã kiểm tra đầu vào."""
    n = A.shape[0]
    if n == 1:
        return float(A[0, 0])
    if n == 2:
        return float(A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0])

    total = 0.0
    for j in range(n):
        a_0j = A[0, j]
        if a_0j == 0.0:
            continue
        sign = 1.0 if j % 2 == 0 else -1.0
        sub = _minor_matrix(A, 0, j)
        total += sign * a_0j * _det_laplace_recursive(sub)
    return float(total)


def det_laplace(A: np.ndarray) -> float:
    """Tính định thức bằng khai triển Laplace đệ quy theo hàng đầu tiên (độ phức tạp O(n!)).

    Công thức:
        det(A) = sum_{j=0}^{n-1} (-1)^j * a_{0j} * det(M_{0j}),
        với M_{0j} là ma trận con xóa hàng 0 và cột j.

    Tham số:
        A: Ma trận vuông 2D thực kích thước (n, n).

    Giá trị trả về:
        Giá trị định thức det(A) kiểu float.

    Trường hợp biên:
        - Ném ValueError nếu A không phải ma trận vuông 2D hoặc rỗng.
        - Ma trận 1x1 trả về A[0, 0].
        - Chỉ phù hợp với kích thước nhỏ (n <= 10) do tăng trưởng giai thừa O(n!).

    Độ phức tạp:
        Thời gian O(n!), không gian O(n^2) trên mỗi mức đệ quy (độ sâu O(n)).
    """
    A_arr = _as_square_array(A)
    return _det_laplace_recursive(A_arr)


def det_gauss(A: np.ndarray, tol: float = 1e-12) -> float:
    """Tính định thức bằng biến đổi sơ cấp về tam giác trên (O(n^3), theo dõi dấu hoán vị).

    Công thức:
        Đưa A về tam giác trên U bằng hoán vị hàng (đảo dấu sign *= -1) và khử Gauss
        (R_r <- R_r - alpha * R_i, giữ nguyên định thức), có chọn phần tử trụ (partial pivoting).
        Khi đó det(A) = sign * prod_{i=0}^{n-1} U_{ii}.

    Tham số:
        A: Ma trận vuông 2D thực kích thước (n, n).
        tol: Ngưỡng nhận biết phần tử trụ bằng 0 (tol > 0).

    Giá trị trả về:
        Giá trị định thức det(A) kiểu float; trả về 0.0 nếu ma trận suy biến.

    Trường hợp biên:
        - Ném ValueError nếu A không vuông, rỗng, hoặc tol <= 0.
        - Xử lý phần tử đường chéo bằng 0 bằng hoán vị hàng nếu phía dưới có phần tử khác 0.
        - Không làm thay đổi mảng đầu vào A.

    Độ phức tạp:
        Thời gian O(n^3), không gian O(n^2).
    """
    U = _as_square_array(A)
    tol_val = _validate_tol(tol)
    n = U.shape[0]
    sign = 1.0

    for i in range(n):
        pivot_rel = int(np.argmax(np.abs(U[i:, i])))
        pivot_row = i + pivot_rel
        if abs(U[pivot_row, i]) <= tol_val:
            return 0.0
        if pivot_row != i:
            U[[i, pivot_row]] = U[[pivot_row, i]]
            sign *= -1.0

        pivot_val = U[i, i]
        for r in range(i + 1, n):
            factor = U[r, i] / pivot_val
            if factor != 0.0:
                U[r, i:] -= factor * U[i, i:]

    det_val = sign
    for i in range(n):
        det_val *= U[i, i]
    return float(det_val)


def matrix_rank(A: np.ndarray, tol: float = 1e-10) -> int:
    """Tìm hạng của ma trận bằng biến đổi sơ cấp về dạng bậc thang (Row Echelon Form).

    Công thức:
        rank(A) = số hàng khác 0 (số phần tử trụ pivot) sau khi khử Gauss với partial pivoting.

    Tham số:
        A: Ma trận 2D thực bất kỳ kích thước (m, n).
        tol: Ngưỡng coi phần tử bằng 0 (tol > 0).

    Giá trị trả về:
        Số nguyên không âm thuộc [0, min(m, n)] là hạng của ma trận A.

    Trường hợp biên:
        - Ném ValueError nếu A không phải mảng 2D, rỗng, hoặc tol <= 0.
        - Ma trận toàn 0 trả về 0; hỗ trợ ma trận chữ nhật m > n và m < n.
        - Không làm thay đổi mảng đầu vào A.

    Độ phức tạp:
        Thời gian O(m * n * min(m, n)), không gian O(m * n).
    """
    U = _as_2d_array(A)
    tol_val = _validate_tol(tol)
    m, n = U.shape
    row = 0

    for col in range(n):
        if row >= m:
            break
        pivot_rel = int(np.argmax(np.abs(U[row:, col])))
        pivot_row = row + pivot_rel
        if abs(U[pivot_row, col]) <= tol_val:
            continue
        if pivot_row != row:
            U[[row, pivot_row]] = U[[pivot_row, row]]

        pivot_val = U[row, col]
        for r in range(row + 1, m):
            factor = U[r, col] / pivot_val
            if factor != 0.0:
                U[r, col:] -= factor * U[row, col:]
        row += 1

    return int(row)


def inverse_gj(A: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Tìm nghịch đảo bằng Gauss-Jordan trên (A | I) có chọn pivot; ném ValueError nếu det(A)=0.

    Công thức:
        [A | I_n] --(biến đổi sơ cấp hàng với partial pivoting)--> [I_n | A^{-1}].

    Tham số:
        A: Ma trận vuông 2D thực kích thước (n, n).
        tol: Ngưỡng kiểm tra phần tử trụ bằng 0 / ma trận suy biến (tol > 0).

    Giá trị trả về:
        Ma trận nghịch đảo A^{-1} kích thước (n, n) kiểu float64.

    Trường hợp biên:
        - Ném ValueError nếu A không vuông, rỗng, tol <= 0, hoặc det(A) = 0 (|pivot| <= tol).
        - Xử lý đúng khi phần tử đường chéo ban đầu bằng 0 nhưng có pivot khác 0 ở hàng dưới.
        - Không làm thay đổi mảng đầu vào A.

    Độ phức tạp:
        Thời gian O(n^3), không gian O(n^2).
    """
    A_arr = _as_square_array(A)
    tol_val = _validate_tol(tol)
    n = A_arr.shape[0]

    aug = np.zeros((n, 2 * n), dtype=np.float64)
    aug[:, :n] = A_arr
    for i in range(n):
        aug[i, n + i] = 1.0

    for i in range(n):
        pivot_rel = int(np.argmax(np.abs(aug[i:, i])))
        pivot_row = i + pivot_rel
        if abs(aug[pivot_row, i]) <= tol_val:
            raise ValueError("Ma trận suy biến (det(A) = 0), không tồn tại ma trận nghịch đảo.")
        if pivot_row != i:
            aug[[i, pivot_row]] = aug[[pivot_row, i]]

        aug[i, i:] = aug[i, i:] / aug[i, i]
        for r in range(n):
            if r != i and aug[r, i] != 0.0:
                factor = aug[r, i]
                aug[r, i:] -= factor * aug[i, i:]

    return aug[:, n:].copy()


def inverse_adjugate(A: np.ndarray, tol: float = 1e-12) -> np.ndarray:
    """Tìm nghịch đảo bằng công thức A^{-1} = adj(A) / det(A); ném ValueError nếu det(A)=0.

    Công thức:
        C_{ij} = (-1)^{i+j} * det(M_{ij}),
        adj(A) = C^T,
        A^{-1} = adj(A) / det(A).
        (Sử dụng `det_gauss` để tính định thức và các định thức con.)

    Tham số:
        A: Ma trận vuông 2D thực kích thước (n, n).
        tol: Ngưỡng kiểm tra det(A) = 0 (tol > 0).

    Giá trị trả về:
        Ma trận nghịch đảo A^{-1} kích thước (n, n) kiểu float64.

    Trường hợp biên:
        - Ném ValueError nếu A không vuông, rỗng, tol <= 0, hoặc |det(A)| <= tol.
        - Xử lý riêng trường hợp n = 1: A^{-1} = [[1 / a_{00}]].
        - Không làm thay đổi mảng đầu vào A.

    Độ phức tạp:
        Thời gian O(n^5) (tính n^2 định thức con cấp n-1 bằng Gauss), không gian O(n^2).
    """
    A_arr = _as_square_array(A)
    tol_val = _validate_tol(tol)
    det_val = det_gauss(A_arr, tol=tol_val)
    if abs(det_val) <= tol_val:
        raise ValueError("Ma trận suy biến (det(A) = 0), không tồn tại ma trận nghịch đảo.")

    n = A_arr.shape[0]
    if n == 1:
        return np.array([[1.0 / A_arr[0, 0]]], dtype=np.float64)

    inv = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(n):
            sign = 1.0 if (i + j) % 2 == 0 else -1.0
            cofactor = sign * det_gauss(_minor_matrix(A_arr, i, j), tol=tol_val)
            inv[j, i] = cofactor / det_val
    return inv

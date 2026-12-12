"""Chương 6: Các đặc trưng mẫu và các phương pháp ước lượng."""

import numpy as np
from scipy.stats import chi2, norm, t as student_t

from mlmath.ch1 import matrix_mul, transpose


def _as_1d_float(x: np.ndarray, *, min_len: int = 1, name: str = "x") -> np.ndarray:
    """Chuẩn hóa đầu vào thành bản sao mảng 1D float64 hữu hạn với độ dài tối thiểu."""
    raw = np.asarray(x)
    if raw.ndim != 1:
        raise ValueError(f"Yêu cầu mảng 1 chiều cho `{name}`, nhận được ndim={raw.ndim}.")
    if raw.shape[0] < min_len:
        raise ValueError(
            f"Tham số `{name}` cần tối thiểu {min_len} phần tử, nhận được {raw.shape[0]}."
        )
    if np.iscomplexobj(raw):
        raise ValueError(f"Tham số `{name}` chỉ hỗ trợ số thực, nhận được mảng phức.")
    arr = np.array(raw, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Tham số `{name}` chứa giá trị NaN hoặc vô cực (inf).")
    return arr


def _as_2d_float(
    X: np.ndarray, *, min_rows: int = 1, min_cols: int = 1, name: str = "X"
) -> np.ndarray:
    """Chuẩn hóa đầu vào thành bản sao mảng 2D float64 hữu hạn."""
    raw = np.asarray(X)
    if raw.ndim != 2:
        raise ValueError(f"Yêu cầu mảng 2 chiều cho `{name}`, nhận được ndim={raw.ndim}.")
    if raw.shape[0] < min_rows or raw.shape[1] < min_cols:
        raise ValueError(
            f"Ma trận `{name}` cần kích thước tối thiểu ({min_rows}, {min_cols}), nhận được {raw.shape}."
        )
    if np.iscomplexobj(raw):
        raise ValueError(f"Tham số `{name}` chỉ hỗ trợ số thực, nhận được mảng phức.")
    arr = np.array(raw, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"Tham số `{name}` chứa giá trị NaN hoặc vô cực (inf).")
    return arr


def _validate_positive_float(val: float, name: str) -> float:
    """Kiểm tra tham số số thực dương hữu hạn (không nhận bool)."""
    if isinstance(val, bool) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise ValueError(f"Tham số `{name}` phải là số thực dương, nhận được {type(val).__name__}.")
    fval = float(val)
    if not np.isfinite(fval) or fval <= 0.0:
        raise ValueError(f"Tham số `{name}` phải > 0 và hữu hạn, nhận được {val}.")
    return fval


def _validate_int(
    val: int, name: str, *, min_val: int | None = None, max_val: int | None = None
) -> int:
    """Kiểm tra số nguyên (không nhận bool) trong đoạn [min_val, max_val]."""
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise ValueError(f"Tham số `{name}` phải là số nguyên, nhận được {val!r}.")
    ival = int(val)
    if min_val is not None and ival < min_val:
        raise ValueError(f"Tham số `{name}` phải >= {min_val}, nhận được {ival}.")
    if max_val is not None and ival > max_val:
        raise ValueError(f"Tham số `{name}` phải <= {max_val}, nhận được {ival}.")
    return ival


def _validate_confidence_and_side(confidence: float, side: str) -> tuple[float, str]:
    """Kiểm tra mức tin cậy trong (0, 1) và loại khoảng tin cậy thuộc {'two', 'left', 'right'}."""
    if isinstance(confidence, bool) or not isinstance(
        confidence, (int, float, np.integer, np.floating)
    ):
        raise ValueError(
            f"Tham số `confidence` phải là số thực trong (0, 1), nhận được {confidence!r}."
        )
    conf = float(confidence)
    if not np.isfinite(conf) or conf <= 0.0 or conf >= 1.0:
        raise ValueError(f"Tham số `confidence` phải nằm trong khoảng (0, 1), nhận được {confidence}.")
    if side not in {"two", "left", "right"}:
        raise ValueError(
            f"Tham số `side` phải thuộc {{'two', 'left', 'right'}}, nhận được {side!r}."
        )
    return conf, side


def sample_mean(x: np.ndarray) -> float:
    """Tính trung bình mẫu X_bar.

    Công thức:
        X_bar = (1 / n) * sum_{i=0}^{n-1} x_i.

    Tham số:
        x: Mảng 1D kích thước (n,) chứa các quan sát thực (n >= 1).

    Giá trị trả về:
        Giá trị trung bình mẫu kiểu float.

    Trường hợp biên:
        Ném ValueError nếu x không phải mảng 1D, rỗng, hoặc chứa NaN/inf.

    Độ phức tạp:
        Thời gian O(n), không gian O(n).
    """
    arr = _as_1d_float(x, min_len=1, name="x")
    return float(np.sum(arr) / float(arr.shape[0]))


def sample_variance(x: np.ndarray, unbiased: bool = True) -> float:
    """Tính phương sai mẫu: unbiased=False -> S^2 (chia n); unbiased=True -> S'^2 (chia n-1).

    Công thức:
        - Có chệch (unbiased=False): S^2 = (1 / n) * sum (x_i - X_bar)^2
        - Không chệch (unbiased=True): S'^2 = (1 / (n - 1)) * sum (x_i - X_bar)^2

    Tham số:
        x: Mảng 1D kích thước (n,).
        unbiased: True để chia cho n - 1 (S'^2), False để chia cho n (S^2).

    Giá trị trả về:
        Phương sai mẫu kiểu float (>= 0).

    Trường hợp biên:
        Ném ValueError nếu x không phải mảng 1D, rỗng, hoặc unbiased=True với n < 2.

    Độ phức tạp:
        Thời gian O(n), không gian O(n).
    """
    if not isinstance(unbiased, bool):
        raise ValueError(f"Tham số `unbiased` phải là bool, nhận được {type(unbiased).__name__}.")
    min_len = 2 if unbiased else 1
    arr = _as_1d_float(x, min_len=min_len, name="x")
    n = arr.shape[0]
    mean_x = float(np.sum(arr) / float(n))
    sq_diff = float(np.sum((arr - mean_x) ** 2))
    denom = float(n - 1 if unbiased else n)
    return float(sq_diff / denom)


def sample_stats_grouped(midpoints: np.ndarray, frequencies: np.ndarray) -> dict[str, float]:
    """Tính trung bình mẫu, S^2 và S'^2 từ bảng tần số / bảng khoảng.

    Công thức:
        N = sum n_j,
        X_bar = (1 / N) * sum (n_j * x_j),
        S^2 = (1 / N) * sum n_j * (x_j - X_bar)^2,
        S'^2 = (1 / (N - 1)) * sum n_j * (x_j - X_bar)^2.

    Tham số:
        midpoints: Mảng 1D giá trị đại diện (tâm khoảng) x_j.
        frequencies: Mảng 1D tần số n_j >= 0 tương ứng (tổng N >= 2).

    Giá trị trả về:
        Dict gồm 3 khóa: `'mean'`, `'var_biased'`, `'var_unbiased'`.

    Trường hợp biên:
        Ném ValueError nếu lệch kích thước, tần số âm, hoặc tổng tần số N < 2.

    Độ phức tạp:
        Thời gian O(m), không gian O(m) với m là số nhóm.
    """
    mids = _as_1d_float(midpoints, min_len=1, name="midpoints")
    freqs = _as_1d_float(frequencies, min_len=1, name="frequencies")
    if mids.shape != freqs.shape:
        raise ValueError(
            f"`midpoints` và `frequencies` phải cùng kích thước, nhận được {mids.shape} và {freqs.shape}."
        )
    if np.any(freqs < 0.0):
        raise ValueError("Các giá trị tần số trong `frequencies` không được âm.")
    total_n = float(np.sum(freqs))
    if total_n < 2.0:
        raise ValueError(f"Tổng tần số N phải >= 2 để tính S'^2, nhận được N={total_n}.")

    mean_x = float(np.sum(mids * freqs) / total_n)
    sq_diff = float(np.sum(freqs * ((mids - mean_x) ** 2)))
    return {
        "mean": mean_x,
        "var_biased": float(sq_diff / total_n),
        "var_unbiased": float(sq_diff / (total_n - 1.0)),
    }


def sample_mean_and_cov_matrix(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Tính vector trung bình mẫu và ma trận hiệp phương sai mẫu cho ma trận dữ liệu X (n x k).

    Công thức:
        mu_hat = (1 / n) * sum_{i=0}^{n-1} X[i, :],
        Sigma = (1 / (n - 1)) * (X - 1 * mu_hat^T)^T (X - 1 * mu_hat^T),
        tái sử dụng `transpose` và `matrix_mul` từ `mlmath.ch1`.

    Tham số:
        X: Ma trận dữ liệu 2D kích thước (n, k) với n >= 2, k >= 1.

    Giá trị trả về:
        Tuple (mean_vec, cov_matrix) kích thước (k,) và (k, k) kiểu float64.

    Trường hợp biên:
        Ném ValueError nếu X không phải mảng 2D, n < 2, k < 1, hoặc chứa NaN/inf.

    Độ phức tạp:
        Thời gian O(n * k^2), không gian O(n * k + k^2).
    """
    X_arr = _as_2d_float(X, min_rows=2, min_cols=1, name="X")
    n, _ = X_arr.shape
    mean_vec = np.sum(X_arr, axis=0) / float(n)
    X_centered = X_arr - mean_vec
    cov_mat = matrix_mul(transpose(X_centered), X_centered) / float(n - 1)
    return mean_vec, cov_mat


def ci_mean_known_var(
    x: np.ndarray, sigma: float, confidence: float = 0.95, side: str = "two"
) -> tuple[float, float]:
    """Khoảng tin cậy cho trung bình khi đã biết phương sai tổng thể sigma^2.

    Công thức (alpha = 1 - confidence, z_q = norm.ppf(q)):
        - side='two': (X_bar - z_{1 - alpha/2} * sigma/sqrt(n), X_bar + z_{1 - alpha/2} * sigma/sqrt(n))
        - side='left': (X_bar - z_{1 - alpha} * sigma/sqrt(n), +inf)
        - side='right': (-inf, X_bar + z_{1 - alpha} * sigma/sqrt(n))

    Tham số:
        x: Mảng dữ liệu 1D kích thước (n,) với n >= 1.
        sigma: Độ lệch chuẩn tổng thể đã biết (> 0).
        confidence: Độ tin cậy trong (0, 1).
        side: Loại khoảng ('two', 'left', 'right').

    Giá trị trả về:
        Tuple (lower, upper) kiểu (float, float).

    Trường hợp biên:
        Ném ValueError nếu x không hợp lệ, sigma <= 0, confidence ngoài (0, 1), hoặc side sai.

    Độ phức tạp:
        Thời gian O(n), không gian O(n).
    """
    arr = _as_1d_float(x, min_len=1, name="x")
    sigma_val = _validate_positive_float(sigma, "sigma")
    conf_val, side_val = _validate_confidence_and_side(confidence, side)
    n = arr.shape[0]
    mean_x = sample_mean(arr)
    se = sigma_val / float(np.sqrt(n))
    alpha = 1.0 - conf_val

    if side_val == "two":
        z = float(norm.ppf(1.0 - alpha / 2.0))
        return (mean_x - z * se, mean_x + z * se)
    z = float(norm.ppf(1.0 - alpha))
    if side_val == "left":
        return (mean_x - z * se, float("inf"))
    return (float("-inf"), mean_x + z * se)


def ci_mean_unknown_var(
    x: np.ndarray, confidence: float = 0.95, side: str = "two"
) -> tuple[float, float]:
    """Khoảng tin cậy cho trung bình khi chưa biết sigma^2 (dùng phân vị Student).

    Công thức (df = n - 1, s' = sqrt(S'^2), alpha = 1 - confidence):
        - side='two': X_bar +- t_{n-1, 1 - alpha/2} * s' / sqrt(n)
        - side='left': (X_bar - t_{n-1, 1 - alpha} * s' / sqrt(n), +inf)
        - side='right': (-inf, X_bar + t_{n-1, 1 - alpha} * s' / sqrt(n))

    Tham số:
        x: Mảng dữ liệu 1D kích thước (n,) với n >= 2.
        confidence: Độ tin cậy trong (0, 1).
        side: Loại khoảng ('two', 'left', 'right').

    Giá trị trả về:
        Tuple (lower, upper) kiểu (float, float).

    Trường hợp biên:
        Ném ValueError nếu n < 2, confidence ngoài (0, 1), hoặc side không hợp lệ.

    Độ phức tạp:
        Thời gian O(n), không gian O(n).
    """
    arr = _as_1d_float(x, min_len=2, name="x")
    conf_val, side_val = _validate_confidence_and_side(confidence, side)
    n = arr.shape[0]
    mean_x = sample_mean(arr)
    s_unbiased = float(np.sqrt(sample_variance(arr, unbiased=True)))
    se = s_unbiased / float(np.sqrt(n))
    alpha = 1.0 - conf_val
    df = n - 1

    if side_val == "two":
        t_crit = float(student_t.ppf(1.0 - alpha / 2.0, df=df))
        return (mean_x - t_crit * se, mean_x + t_crit * se)
    t_crit = float(student_t.ppf(1.0 - alpha, df=df))
    if side_val == "left":
        return (mean_x - t_crit * se, float("inf"))
    return (float("-inf"), mean_x + t_crit * se)


def ci_proportion(
    k: int, n: int, confidence: float = 0.95, side: str = "two"
) -> tuple[float, float]:
    """Khoảng tin cậy cho tỷ lệ tổng thể (xấp xỉ chuẩn Wald, kẹp kết quả trong [0, 1]).

    Công thức (p_hat = k / n, SE = sqrt(p_hat * (1 - p_hat) / n)):
        - side='two': [max(0, p_hat - z_{1 - alpha/2} * SE), min(1, p_hat + z_{1 - alpha/2} * SE)]
        - side='left': [max(0, p_hat - z_{1 - alpha} * SE), 1.0]
        - side='right': [0.0, min(1, p_hat + z_{1 - alpha} * SE)]

    Tham số:
        k: Số phần tử mang tính chất đang xét (0 <= k <= n).
        n: Kích thước mẫu (n >= 1).
        confidence: Độ tin cậy trong (0, 1).
        side: Loại khoảng ('two', 'left', 'right').

    Giá trị trả về:
        Tuple (lower, upper) nằm trong [0.0, 1.0].

    Trường hợp biên:
        Ném ValueError nếu n < 1, k ngoài [0, n], k/n không nguyên, confidence hoặc side sai.

    Độ phức tạp:
        Thời gian O(1), không gian O(1).
    """
    n_val = _validate_int(n, "n", min_val=1)
    k_val = _validate_int(k, "k", min_val=0, max_val=n_val)
    conf_val, side_val = _validate_confidence_and_side(confidence, side)

    p_hat = float(k_val) / float(n_val)
    se = float(np.sqrt(p_hat * (1.0 - p_hat) / float(n_val)))
    alpha = 1.0 - conf_val

    if side_val == "two":
        z = float(norm.ppf(1.0 - alpha / 2.0))
        return (max(0.0, p_hat - z * se), min(1.0, p_hat + z * se))
    z = float(norm.ppf(1.0 - alpha))
    if side_val == "left":
        return (max(0.0, p_hat - z * se), 1.0)
    return (0.0, min(1.0, p_hat + z * se))


def ci_variance(
    x: np.ndarray, confidence: float = 0.95, side: str = "two"
) -> tuple[float, float]:
    """Khoảng tin cậy cho phương sai tổng thể dùng phân phối Chi-bình phương.

    Công thức (df = n - 1, S'^2 là phương sai mẫu không chệch):
        - side='two': ((n-1)*S'^2 / chi2_{n-1, 1 - alpha/2}, (n-1)*S'^2 / chi2_{n-1, alpha/2})
        - side='left': ((n-1)*S'^2 / chi2_{n-1, 1 - alpha}, +inf)
        - side='right': (0.0, (n-1)*S'^2 / chi2_{n-1, alpha})

    Tham số:
        x: Mảng dữ liệu 1D kích thước (n,) với n >= 2.
        confidence: Độ tin cậy trong (0, 1).
        side: Loại khoảng ('two', 'left', 'right').

    Giá trị trả về:
        Tuple (lower, upper) kiểu (float, float).

    Trường hợp biên:
        Ném ValueError nếu n < 2, phương sai mẫu bằng 0, hoặc confidence/side sai.

    Độ phức tạp:
        Thời gian O(n), không gian O(n).
    """
    arr = _as_1d_float(x, min_len=2, name="x")
    conf_val, side_val = _validate_confidence_and_side(confidence, side)
    n = arr.shape[0]
    df = n - 1
    s2_unbiased = sample_variance(arr, unbiased=True)
    if s2_unbiased <= 0.0:
        raise ValueError("Phương sai mẫu bằng 0, không thể xây dựng khoảng tin cậy Chi-bình phương.")

    num = float(df) * s2_unbiased
    alpha = 1.0 - conf_val

    if side_val == "two":
        q_low = float(chi2.ppf(alpha / 2.0, df=df))
        q_high = float(chi2.ppf(1.0 - alpha / 2.0, df=df))
        return (num / q_high, num / q_low)
    if side_val == "left":
        q_high = float(chi2.ppf(1.0 - alpha, df=df))
        return (num / q_high, float("inf"))
    q_low = float(chi2.ppf(alpha, df=df))
    return (0.0, num / q_low)


def simulate_ci_coverage(
    true_mu: float, true_sigma: float, n: int, confidence: float = 0.95, n_sim: int = 10000
) -> float:
    """Mô phỏng độ phủ thực nghiệm của KTC hai phía (Student) qua tối thiểu 10.000 mẫu lặp.

    Công thức:
        Sinh `n_sim` mẫu độc lập kích thước `n` từ N(true_mu, true_sigma^2),
        lập KTC hai phía theo phân phối Student bậc tự do n - 1, và tính tỷ lệ
        số khoảng chứa `true_mu`.

    Tham số:
        true_mu: Giá trị trung bình thực của tổng thể.
        true_sigma: Độ lệch chuẩn thực của tổng thể (> 0).
        n: Kích thước mỗi mẫu (n >= 2).
        confidence: Độ tin cậy danh nghĩa trong (0, 1).
        n_sim: Số lần lặp mô phỏng (tối thiểu 10000).

    Giá trị trả về:
        Tỷ lệ độ phủ thực nghiệm thuộc [0.0, 1.0].

    Trường hợp biên:
        Ném ValueError nếu true_sigma <= 0, n < 2, n_sim < 10000, hoặc confidence ngoài (0, 1).

    Độ phức tạp:
        Thời gian O(n_sim * n), không gian O(n).
    """
    if isinstance(true_mu, bool) or not isinstance(
        true_mu, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"Tham số `true_mu` phải là số thực, nhận được {true_mu!r}.")
    mu_val = float(true_mu)
    if not np.isfinite(mu_val):
        raise ValueError(f"Tham số `true_mu` phải hữu hạn, nhận được {true_mu}.")

    sigma_val = _validate_positive_float(true_sigma, "true_sigma")
    n_val = _validate_int(n, "n", min_val=2)
    conf_val, _ = _validate_confidence_and_side(confidence, "two")
    n_sim_val = _validate_int(n_sim, "n_sim", min_val=10000)

    rng = np.random.default_rng()
    alpha = 1.0 - conf_val
    t_crit = float(student_t.ppf(1.0 - alpha / 2.0, df=n_val - 1))
    sqrt_n = float(np.sqrt(n_val))

    covered = 0
    for _ in range(n_sim_val):
        sample = rng.normal(loc=mu_val, scale=sigma_val, size=n_val)
        mean_x = sample_mean(sample)
        s_unbiased = float(np.sqrt(sample_variance(sample, unbiased=True)))
        margin = t_crit * (s_unbiased / sqrt_n)
        if (mean_x - margin) <= mu_val <= (mean_x + margin):
            covered += 1

    return float(covered) / float(n_sim_val)


def ols_simple(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Hồi quy tuyến tính đơn giản f(x) = a + bx bằng công thức đóng."""
    raise NotImplementedError


def ols_general(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """OLS tổng quát bằng phương trình chuẩn w = (X^T X)^-1 X^T y (dùng inverse_gj ở Ch1)."""
    raise NotImplementedError


def mle_normal_1d(x: np.ndarray) -> tuple[float, float]:
    """Ước lượng MLE cho phân phối chuẩn 1D: (mu_hat, sigma2_hat = S^2)."""
    raise NotImplementedError


def mle_normal_multivariate(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ước lượng MLE cho phân phối chuẩn nhiều chiều: (mu_hat, Lambda_hat).

    Công thức:
        mu_hat = (1 / n) * sum_{i=0}^{n-1} X[i, :],
        Lambda_hat = (1 / n) * (X - 1 * mu_hat^T)^T (X - 1 * mu_hat^T),
        tái sử dụng `transpose` và `matrix_mul` từ `mlmath.ch1`.

    Tham số:
        X: Ma trận dữ liệu 2D kích thước (n, k) với n >= 1, k >= 1.

    Giá trị trả về:
        Tuple (mu_hat, Lambda_hat) kích thước (k,) và (k, k) kiểu float64.

    Trường hợp biên:
        Ném ValueError nếu X không phải mảng 2D, rỗng, hoặc chứa NaN/inf.

    Độ phức tạp:
        Thời gian O(n * k^2), không gian O(n * k + k^2).
    """
    X_arr = _as_2d_float(X, min_rows=1, min_cols=1, name="X")
    n, _ = X_arr.shape
    mu_hat = np.sum(X_arr, axis=0) / float(n)
    X_centered = X_arr - mu_hat
    lambda_hat = matrix_mul(transpose(X_centered), X_centered) / float(n)
    return mu_hat, lambda_hat


def mle_categorical(counts: np.ndarray) -> np.ndarray:
    """Ước lượng MLE cho phân phối categorical: lambda_i = X_i / n.

    Công thức:
        n = sum_{i=0}^{K-1} counts[i],
        lambda_hat[i] = counts[i] / n.

    Tham số:
        counts: Mảng 1D kích thước (K,) chứa số lần xuất hiện không âm (tổng > 0).

    Giá trị trả về:
        Mảng 1D float64 kích thước (K,) thỏa lambda_hat >= 0 và sum(lambda_hat) = 1.

    Trường hợp biên:
        Ném ValueError nếu counts không phải mảng 1D, rỗng, có phần tử âm hoặc tổng <= 0.

    Độ phức tạp:
        Thời gian O(K), không gian O(K).
    """
    arr = _as_1d_float(counts, min_len=1, name="counts")
    if np.any(arr < 0.0):
        raise ValueError("Các phần tử trong `counts` không được âm.")
    total = float(np.sum(arr))
    if total <= 0.0:
        raise ValueError("Tổng số quan sát trong `counts` phải > 0.")
    return arr / total


def mle_poisson(x: np.ndarray) -> float:
    """Ước lượng MLE cho phân phối Poisson: lambda_hat = X_bar."""
    raise NotImplementedError


def map_beta_bernoulli(m: int, n: int, alpha: float, beta: float) -> float:
    """Ước lượng MAP cho mô hình Beta-Bernoulli: (m + alpha - 1) / (n + alpha + beta - 2)."""
    raise NotImplementedError

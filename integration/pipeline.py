"""Pipeline ML end-to-end tích hợp các phương pháp trong mlmath.ch1..ch6.

Luồng chính: sinh dữ liệu Gaussian -> chuẩn hóa train -> PCA -> Logistic Regression
(MLE/MAP) -> đánh giá trên test. Module chỉ dùng NumPy và thư viện mlmath; các
oracle độc lập (NumPy.linalg/SciPy) được đặt riêng trong tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from mlmath import ch1, ch2, ch3, ch4, ch5, ch6


@dataclass(frozen=True)
class Standardizer:
    """Thống kê Z-score đã fit trên train: mean và độ lệch chuẩn từng đặc trưng."""

    mean: np.ndarray
    scale: np.ndarray


@dataclass(frozen=True)
class PCAProjection:
    """Phép chiếu PCA; components có shape (n_components, n_features)."""

    mean: np.ndarray
    components: np.ndarray
    eigenvalues: np.ndarray
    explained_variance_ratio: float


@dataclass(frozen=True)
class Preprocessor:
    """Hai phép biến đổi đã fit chỉ từ tập huấn luyện."""

    standardizer: Standardizer
    pca: PCAProjection


@dataclass(frozen=True)
class LogisticModel:
    """Kết quả Logistic Regression: hệ số gồm intercept ở vị trí đầu tiên."""

    weights: np.ndarray
    l2: float
    loss: float
    history: tuple[float, ...]
    hessian_positive_definite: bool


def _as_features(X: np.ndarray, *, min_rows: int = 1, name: str = "X") -> np.ndarray:
    """Kiểm tra và sao chép ma trận đặc trưng thực, hữu hạn, kiểu float64."""
    raw = np.asarray(X)
    if raw.ndim != 2 or raw.shape[0] < min_rows or raw.shape[1] < 1:
        raise ValueError(f"{name} phải có shape (n, d), n >= {min_rows}, d >= 1.")
    if np.iscomplexobj(raw):
        raise ValueError(f"{name} phải chứa số thực.")
    values = np.array(raw, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} chứa NaN hoặc inf.")
    return values


def _as_binary_labels(y: np.ndarray, n_samples: int, *, require_both: bool = False) -> np.ndarray:
    """Kiểm tra vector nhãn nhị phân và sao chép thành float64."""
    raw = np.asarray(y)
    if raw.ndim != 1 or raw.shape[0] != n_samples:
        raise ValueError("y phải là vector 1D có cùng số phần tử với số hàng của X.")
    if np.iscomplexobj(raw):
        raise ValueError("Nhãn y phải là số thực nhị phân 0/1.")
    labels = np.array(raw, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(labels)) or not np.all((labels == 0.0) | (labels == 1.0)):
        raise ValueError("Nhãn y chỉ được chứa 0 và 1.")
    if require_both and np.unique(labels).size != 2:
        raise ValueError("Tập huấn luyện phải có đủ cả hai lớp 0 và 1.")
    return labels


def _validate_l2(l2: float) -> float:
    """Kiểm tra hệ số L2 hữu hạn và không âm."""
    if isinstance(l2, (bool, np.bool_)) or not isinstance(l2, (int, float, np.integer, np.floating)):
        raise TypeError("l2 phải là số thực không âm.")
    value = float(l2)
    if not np.isfinite(value) or value < 0.0:
        raise ValueError("l2 phải hữu hạn và không âm.")
    return value


def generate_gaussian_classification(
    n_samples: int = 800,
    n_features: int = 4,
    seed: int = 42,
    separation: float = 1.0,
    correlation: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Sinh dữ liệu nhị phân từ hai phân phối chuẩn nhiều chiều.

    Mỗi lớp có phân phối N(mu_c, Sigma), với Sigma[i,j] = correlation**|i-j|.
    Chương 4 sinh các biến chuẩn độc lập; ma trận Cholesky tự cài ở Chương 2 biến
    chúng thành mẫu Gaussian có hiệp phương sai Sigma.

    Args:
        n_samples: Tổng số mẫu, tối thiểu 4 để mỗi lớp có ít nhất 2 mẫu.
        n_features: Số đặc trưng, tối thiểu 2.
        seed: Seed tái lập cho numpy.random.Generator.
        separation: Độ lớn nửa khoảng cách giữa hai vector trung bình.
        correlation: Tương quan AR(1), phải nằm trong (-1, 1).

    Returns:
        (X, y), với X shape (n_samples, n_features), y shape (n_samples,).

    Raises:
        ValueError nếu kích thước hoặc tham số phân phối không hợp lệ.

    Complexity: O(n_samples * n_features^2 + n_features^3) thời gian.
    """
    if isinstance(n_samples, (bool, np.bool_)) or not isinstance(n_samples, (int, np.integer)):
        raise TypeError("n_samples phải là số nguyên.")
    if isinstance(n_features, (bool, np.bool_)) or not isinstance(n_features, (int, np.integer)):
        raise TypeError("n_features phải là số nguyên.")
    if n_samples < 4 or n_features < 2:
        raise ValueError("Cần n_samples >= 4 và n_features >= 2.")
    if not np.isfinite(separation) or separation <= 0.0:
        raise ValueError("separation phải hữu hạn và dương.")
    if not np.isfinite(correlation) or not -1.0 < correlation < 1.0:
        raise ValueError("correlation phải nằm trong (-1, 1).")

    rng = np.random.default_rng(int(seed))
    covariance = np.fromfunction(
        lambda i, j: np.power(correlation, np.abs(i - j).astype(np.int64)),
        (int(n_features), int(n_features)),
        dtype=np.float64,
    ).astype(np.float64, copy=False)
    cholesky = ch2.cholesky_decomposition(covariance)

    direction = np.linspace(1.0, 0.45, int(n_features), dtype=np.float64)
    direction = direction / np.sqrt(np.sum(direction * direction))
    offset = float(separation) * direction
    n_class_0 = int(n_samples) // 2
    n_class_1 = int(n_samples) - n_class_0

    z0 = ch4.sample_normal(0.0, 1.0, (n_class_0, int(n_features)), rng)
    z1 = ch4.sample_normal(0.0, 1.0, (n_class_1, int(n_features)), rng)
    x0 = z0 @ cholesky.T - offset
    x1 = z1 @ cholesky.T + offset
    X = np.concatenate((x0, x1), axis=0).astype(np.float64, copy=False)
    y = np.concatenate(
        (np.zeros(n_class_0, dtype=np.float64), np.ones(n_class_1, dtype=np.float64))
    )
    permutation = rng.permutation(int(n_samples))
    return np.array(X[permutation], dtype=np.float64, copy=True), np.array(
        y[permutation], dtype=np.float64, copy=True
    )


def train_test_split(
    X: np.ndarray,
    y: np.ndarray,
    train_fraction: float = 0.75,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Chia train/test có phân tầng để giữ cả hai lớp trong mỗi tập.

    Args:
        X: Ma trận dữ liệu (n, d).
        y: Nhãn nhị phân (n,).
        train_fraction: Tỷ lệ train nằm trong (0, 1).
        seed: Seed cho phép tái lập việc chia dữ liệu.

    Returns:
        X_train, X_test, y_train, y_test; các mảng là bản sao float64.

    Raises:
        ValueError nếu dữ liệu hoặc tỷ lệ chia không hợp lệ.

    Complexity: O(n*d + n log n) thời gian, O(n*d) bộ nhớ.
    """
    features = _as_features(X, min_rows=4)
    labels = _as_binary_labels(y, features.shape[0], require_both=True)
    if not np.isfinite(train_fraction) or not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction phải nằm trong (0, 1).")

    rng = np.random.default_rng(int(seed))
    train_parts: list[np.ndarray] = []
    test_parts: list[np.ndarray] = []
    for class_value in (0.0, 1.0):
        class_indices = np.flatnonzero(labels == class_value)
        if class_indices.size < 2:
            raise ValueError("Mỗi lớp cần tối thiểu 2 mẫu để chia train/test.")
        shuffled = rng.permutation(class_indices)
        n_train = int(np.floor(class_indices.size * float(train_fraction)))
        n_train = min(max(n_train, 1), class_indices.size - 1)
        train_parts.append(shuffled[:n_train])
        test_parts.append(shuffled[n_train:])

    train_indices = rng.permutation(np.concatenate(train_parts))
    test_indices = rng.permutation(np.concatenate(test_parts))
    return (
        np.array(features[train_indices], dtype=np.float64, copy=True),
        np.array(features[test_indices], dtype=np.float64, copy=True),
        np.array(labels[train_indices], dtype=np.float64, copy=True),
        np.array(labels[test_indices], dtype=np.float64, copy=True),
    )


def fit_standardizer(X_train: np.ndarray) -> Standardizer:
    """Fit Z-score trên train: mean_j và std_j chỉ được tính từ X_train.

    Đặc trưng có std bằng 0 được gán scale=1 để phép biến đổi vẫn hữu hạn.
    Không sửa X_train.

    Complexity: O(n*d) thời gian và O(d) bộ nhớ ngoài bản sao đầu vào.
    """
    X = _as_features(X_train, min_rows=2, name="X_train")
    mean = np.mean(X, axis=0, dtype=np.float64)
    std = np.std(X, axis=0, dtype=np.float64)
    scale = np.where(std > np.finfo(np.float64).eps, std, 1.0).astype(np.float64)
    return Standardizer(
        mean=np.array(mean, dtype=np.float64, copy=True),
        scale=np.array(scale, dtype=np.float64, copy=True),
    )


def transform_standardizer(X: np.ndarray, scaler: Standardizer) -> np.ndarray:
    """Áp dụng Z-score với mean/scale đã fit; không tính lại thống kê từ X."""
    features = _as_features(X, name="X")
    if scaler.mean.shape != (features.shape[1],) or scaler.scale.shape != (features.shape[1],):
        raise ValueError("Kích thước scaler không khớp số đặc trưng của X.")
    if np.any(scaler.scale <= 0.0) or not np.all(np.isfinite(scaler.mean)):
        raise ValueError("Scaler chứa thống kê không hợp lệ.")
    return np.asarray((features - scaler.mean) / scaler.scale, dtype=np.float64)


def fit_pca(X_train: np.ndarray, n_components: int = 2) -> PCAProjection:
    """Fit PCA trên train bằng covariance Chương 6 và chéo hóa trực giao Chương 2.

    Chọn n_components vector riêng ứng với trị riêng lớn nhất. Eigenvalues được
    lưu theo thứ tự giảm dần; explained_variance_ratio là tổng phương sai giữ lại.

    Complexity: O(n*d^2 + d^3) thời gian và O(n*d + d^2) bộ nhớ.
    """
    X = _as_features(X_train, min_rows=2, name="X_train")
    if isinstance(n_components, (bool, np.bool_)) or not isinstance(n_components, (int, np.integer)):
        raise TypeError("n_components phải là số nguyên.")
    if n_components < 1 or n_components > X.shape[1]:
        raise ValueError("n_components phải thuộc [1, số đặc trưng].")

    mean, covariance = ch6.sample_mean_and_cov_matrix(X)
    eigenvectors, diagonal = ch2.orthogonal_diagonalize(covariance)
    eigenvalues = np.diag(diagonal).astype(np.float64, copy=True)
    order = np.argsort(eigenvalues)[::-1]
    selected = order[: int(n_components)]
    total_variance = float(np.sum(eigenvalues))
    if not np.isfinite(total_variance) or total_variance <= np.finfo(np.float64).eps:
        raise ValueError("Không thể fit PCA khi tổng phương sai không dương.")

    components = eigenvectors[:, selected].T
    selected_values = eigenvalues[selected]
    ratio = float(np.sum(selected_values) / total_variance)
    return PCAProjection(
        mean=np.array(mean, dtype=np.float64, copy=True),
        components=np.array(components, dtype=np.float64, copy=True),
        eigenvalues=np.array(selected_values, dtype=np.float64, copy=True),
        explained_variance_ratio=ratio,
    )


def transform_pca(X: np.ndarray, pca: PCAProjection) -> np.ndarray:
    """Chiếu dữ liệu bằng PCA đã fit: (X - mean_train) @ components.T."""
    features = _as_features(X, name="X")
    if pca.mean.shape != (features.shape[1],) or pca.components.ndim != 2:
        raise ValueError("PCA model không tương thích với số đặc trưng của X.")
    if pca.components.shape[1] != features.shape[1]:
        raise ValueError("Số cột components không khớp số đặc trưng của X.")
    return np.asarray((features - pca.mean) @ pca.components.T, dtype=np.float64)


def fit_preprocessor(X_train: np.ndarray, n_components: int = 2) -> Preprocessor:
    """Fit tuần tự Z-score và PCA chỉ trên X_train, không nhận dữ liệu test."""
    scaler = fit_standardizer(X_train)
    standardized_train = transform_standardizer(X_train, scaler)
    pca = fit_pca(standardized_train, n_components=n_components)
    return Preprocessor(standardizer=scaler, pca=pca)


def transform_preprocessor(X: np.ndarray, preprocessor: Preprocessor) -> np.ndarray:
    """Áp dụng scaler và PCA đã fit lên một tập dữ liệu bất kỳ."""
    standardized = transform_standardizer(X, preprocessor.standardizer)
    return transform_pca(standardized, preprocessor.pca)


def _design_matrix(X: np.ndarray) -> np.ndarray:
    """Thêm cột intercept ở vị trí đầu tiên."""
    features = _as_features(X, name="X")
    return np.column_stack((np.ones(features.shape[0], dtype=np.float64), features))


def _sigmoid(logits: np.ndarray) -> np.ndarray:
    """Sigmoid với logits được chặn để tránh overflow của exp."""
    clipped = np.clip(logits, -700.0, 700.0)
    return np.asarray(1.0 / (1.0 + np.exp(-clipped)), dtype=np.float64)


def logistic_loss(weights: np.ndarray, X: np.ndarray, y: np.ndarray, l2: float = 0.0) -> float:
    """Negative log-likelihood trung bình cộng penalty MAP (không phạt intercept).

    L(w) = mean(log(1+exp(X_b w)) - y*(X_b w)) + 0.5*l2*||w[1:]||^2.
    l2=0 tương ứng MLE; l2>0 tương ứng MAP với prior Gaussian trên hệ số góc.

    Complexity: O(n*d) thời gian, O(n*d) bộ nhớ cho design matrix.
    """
    penalty = _validate_l2(l2)
    design = _design_matrix(X)
    labels = _as_binary_labels(y, design.shape[0], require_both=False)
    coef = np.asarray(weights, dtype=np.float64)
    if coef.ndim != 1 or coef.shape[0] != design.shape[1] or not np.all(np.isfinite(coef)):
        raise ValueError("weights phải là vector hữu hạn có chiều bằng số cột design matrix.")
    logits = design @ coef
    data_loss = float(np.mean(np.logaddexp(0.0, logits) - labels * logits))
    return float(data_loss + 0.5 * penalty * np.sum(coef[1:] * coef[1:]))


def logistic_gradient(weights: np.ndarray, X: np.ndarray, y: np.ndarray, l2: float = 0.0) -> np.ndarray:
    """Gradient giải tích của logistic_loss; thành phần intercept không bị regularize."""
    penalty = _validate_l2(l2)
    design = _design_matrix(X)
    labels = _as_binary_labels(y, design.shape[0], require_both=False)
    coef = np.asarray(weights, dtype=np.float64)
    if coef.ndim != 1 or coef.shape[0] != design.shape[1] or not np.all(np.isfinite(coef)):
        raise ValueError("weights phải là vector hữu hạn có chiều bằng số cột design matrix.")
    residual = _sigmoid(design @ coef) - labels
    penalty_mask = np.concatenate((np.zeros(1, dtype=np.float64), np.ones(design.shape[1] - 1)))
    return np.asarray((design.T @ residual) / design.shape[0] + penalty * penalty_mask * coef, dtype=np.float64)


def logistic_hessian(weights: np.ndarray, X: np.ndarray, l2: float = 0.0) -> np.ndarray:
    """Hessian giải tích của logistic_loss dùng kiểm tra Sylvester ở Chương 2.

    H = X_b.T diag(p*(1-p)) X_b / n + l2*diag(0,1,...,1).
    Complexity: O(n*d^2) thời gian và O(n*d + d^2) bộ nhớ.
    """
    penalty = _validate_l2(l2)
    design = _design_matrix(X)
    coef = np.asarray(weights, dtype=np.float64)
    if coef.ndim != 1 or coef.shape[0] != design.shape[1] or not np.all(np.isfinite(coef)):
        raise ValueError("weights phải là vector hữu hạn có chiều bằng số cột design matrix.")
    probabilities = _sigmoid(design @ coef)
    curvature = probabilities * (1.0 - probabilities)
    weighted_design = design * curvature[:, np.newaxis]
    penalty_mask = np.concatenate((np.zeros(1, dtype=np.float64), np.ones(design.shape[1] - 1)))
    hessian = (design.T @ weighted_design) / design.shape[0]
    return np.asarray(hessian + penalty * np.diag(penalty_mask), dtype=np.float64)


def check_gradient(
    X: np.ndarray,
    y: np.ndarray,
    l2: float = 0.0,
    weights: np.ndarray | None = None,
    delta: float = 1e-5,
) -> float:
    """Đối chiếu gradient giải tích với sai phân trung tâm Chương 3.

    Returns:
        Sai số tuyệt đối lớn nhất giữa hai vector gradient.

    Complexity: O(d) lần đánh giá hàm loss, mỗi lần O(n*d).
    """
    design = _design_matrix(X)
    labels = _as_binary_labels(y, design.shape[0], require_both=False)
    initial = (
        np.zeros(design.shape[1], dtype=np.float64)
        if weights is None
        else np.array(weights, dtype=np.float64, copy=True)
    )
    objective: Callable[[np.ndarray], float] = lambda candidate: logistic_loss(candidate, X, labels, l2)
    analytic = logistic_gradient(initial, X, labels, l2)
    numerical = ch3.numerical_gradient_central(objective, initial, delta=delta)
    return float(np.max(np.abs(analytic - numerical)))


def hessian_is_positive_definite(
    X: np.ndarray,
    weights: np.ndarray | None = None,
    l2: float = 0.0,
    tol: float = 1e-10,
) -> bool:
    """Kiểm tra Hessian logistic bằng tiêu chuẩn Sylvester của Chương 2."""
    design = _design_matrix(X)
    point = np.zeros(design.shape[1], dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    hessian = logistic_hessian(point, X, l2=l2)
    return ch2.is_positive_definite_sylvester(hessian, tol=tol)


def fit_logistic_regression(
    X_train: np.ndarray,
    y_train: np.ndarray,
    l2: float = 0.0,
    learning_rate: float = 1.0,
    max_iter: int = 20000,
    tol: float = 1e-9,
) -> LogisticModel:
    """Huấn luyện Logistic Regression bằng Gradient Descent của Chương 5.

    l2=0 huấn luyện MLE; l2>0 huấn luyện MAP. Tối ưu hóa dùng backtracking, không
    gọi scipy.optimize.minimize. Hàm lưu lịch sử loss và trạng thái Hessian tại w=0.

    Complexity: O(K*n*d) thời gian (K là số vòng GD), O(K*d) cho history.
    """
    penalty = _validate_l2(l2)
    features = _as_features(X_train, min_rows=2, name="X_train")
    labels = _as_binary_labels(y_train, features.shape[0], require_both=True)
    initial = np.zeros(features.shape[1] + 1, dtype=np.float64)
    objective: Callable[[np.ndarray], float] = lambda weights: logistic_loss(weights, features, labels, penalty)
    gradient: Callable[[np.ndarray], np.ndarray] = lambda weights: logistic_gradient(
        weights, features, labels, penalty
    )
    optimum, points = ch5.gradient_descent(
        objective,
        gradient,
        initial,
        lr=learning_rate,
        max_iter=max_iter,
        tol=tol,
        strategy="backtracking",
        momentum=0.0,
    )
    losses = tuple(float(objective(point)) for point in points)
    positive_definite = hessian_is_positive_definite(features, weights=initial, l2=penalty)
    return LogisticModel(
        weights=np.array(optimum, dtype=np.float64, copy=True),
        l2=penalty,
        loss=float(objective(optimum)),
        history=losses,
        hessian_positive_definite=positive_definite,
    )


def predict_proba(X: np.ndarray, model: LogisticModel | np.ndarray) -> np.ndarray:
    """Tính xác suất thuộc lớp 1 từ LogisticModel hoặc vector hệ số."""
    design = _design_matrix(X)
    weights = model.weights if isinstance(model, LogisticModel) else np.asarray(model, dtype=np.float64)
    if weights.ndim != 1 or weights.shape[0] != design.shape[1]:
        raise ValueError("Số hệ số không khớp số đặc trưng đầu vào.")
    return _sigmoid(design @ weights)


def predict(X: np.ndarray, model: LogisticModel | np.ndarray) -> np.ndarray:
    """Dự đoán nhãn 0/1 với ngưỡng xác suất 0.5."""
    return (predict_proba(X, model) >= 0.5).astype(np.float64)


def accuracy_with_confidence_interval(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidence: float = 0.95,
) -> tuple[float, tuple[float, float]]:
    """Tính accuracy và khoảng tin cậy tỷ lệ bằng mlmath.ch6.ci_proportion."""
    truth = _as_binary_labels(y_true, np.asarray(y_true).size)
    predicted = _as_binary_labels(y_pred, truth.size)
    if truth.size < 1:
        raise ValueError("Tập đánh giá không được rỗng.")
    correct = int(np.sum(truth == predicted))
    accuracy = float(correct / truth.size)
    interval = ch6.ci_proportion(correct, int(truth.size), confidence=confidence, side="two")
    return accuracy, (float(interval[0]), float(interval[1]))


def solve_ols_normal_eq(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Baseline OLS bằng phương trình chuẩn và nghịch đảo Gauss-Jordan Chương 1.

    w = (X_b.T X_b)^(-1) X_b.T y, trong đó X_b có thêm cột intercept.
    Hàm có thể báo ValueError nếu X_b.T X_b suy biến; không dùng np.linalg.

    Complexity: O(n*d^2 + d^3) thời gian và O(d^2) bộ nhớ ngoài design.
    """
    design = _design_matrix(X)
    targets = np.asarray(y, dtype=np.float64)
    if targets.ndim != 1 or targets.shape[0] != design.shape[0] or not np.all(np.isfinite(targets)):
        raise ValueError("y phải là vector hữu hạn có cùng số phần tử với số hàng X.")
    gram = design.T @ design
    inverse = ch1.inverse_gj(gram)
    return np.asarray(inverse @ design.T @ targets, dtype=np.float64)
